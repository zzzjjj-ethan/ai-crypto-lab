"""Wall Street / Bloomberg-style dual-mode (Paper & Live) Web Dashboard & 10s Watchdog Server."""

from __future__ import annotations

import argparse
import calendar
import dataclasses
import json
import shutil
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from ai_committee import (
    build_market_digest,
    consult_gemini_committee,
    fetch_fear_and_greed,
    parse_committee_json,
    summarize_intel_events,
)
from binance_client import BinanceClient
from config import BASE_DIR, DATA_3YR_DIR, DATA_DIR, INITIAL_CAPITAL_USDT, REPORTS_DIR, SLIPPAGE_RATE, SYMBOLS
from env_loader import LIVE_CONFIRM_PHRASES, LOGS_DIR, RuntimeConfig, STATE_DIR, load_runtime_config
from intel_monitor import IntelMonitor
from macro_calendar import MacroCalendar
from notifier import EmailNotifier
from portfolio_v2 import FUTURES_TREND_UNIVERSE, RANGE_GRID_UNIVERSE, SPOT_CORE_UNIVERSE
from risk_guardian import DEFAULT_WEIGHTS_V21, guard_committee_decision, is_kill_switch_active, validate_committee_decision
from core.alpha_factors import DerivativesFactorCache
from core.attribution import compute_ai_alpha_scorecard, compute_execution_microstructure
from core.ws_feed import BinanceRealtimeFeed
from shadow_arena import ShadowArena, V21PortfolioLedger, compute_market_snapshots, diagnose_4h_signals


DASHBOARD_HTML_PATH = BASE_DIR / "dashboard" / "index.html"


def _ensure_isolated_paper_migration(
    base_state_dir: Path = STATE_DIR,
    base_logs_dir: Path = LOGS_DIR,
) -> None:
    """One-time non-destructive migration of root state/logs into state/paper & logs/paper."""
    paper_state = base_state_dir / "paper" / "runtime_state.json"
    legacy_state = base_state_dir / "runtime_state.json"
    if not paper_state.exists() and legacy_state.exists():
        (base_state_dir / "paper").mkdir(parents=True, exist_ok=True)
        for fname in ("runtime_state.json", "latest_digest.json", "latest_snapshots.json", "external_decision.json"):
            src = base_state_dir / fname
            if src.exists():
                shutil.copy2(src, base_state_dir / "paper" / fname)
        (base_logs_dir / "paper").mkdir(parents=True, exist_ok=True)
        for fname in ("decisions.jsonl", "trades.jsonl"):
            src = base_logs_dir / fname
            if src.exists():
                shutil.copy2(src, base_logs_dir / "paper" / fname)


def _read_jsonl(path: Path, limit: int = 200) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[-limit:] if limit > 0 else rows


def _load_sparklines() -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for sym in SYMBOLS:
        k_path = DATA_3YR_DIR / f"klines_{sym}_4h.json"
        if k_path.exists():
            try:
                ks = json.loads(k_path.read_text(encoding="utf-8"))
                out[sym] = [float(k["close"]) for k in ks[-24:]]
            except Exception:
                out[sym] = []
        else:
            out[sym] = []
    return out


def _resolve_symbol_atr(
    sym: str,
    entry: float,
    stop: float,
    sleeve: str,
    live_snapshots: dict[str, dict[str, Any]] | None,
    digest_coins: dict[str, Any],
) -> float:
    ls = (live_snapshots or {}).get(sym) or {}
    if float(ls.get("atr", 0.0) or 0.0) > 0:
        return float(ls["atr"])
    dc = digest_coins.get(sym) or {}
    dc_px = float(dc.get("px", 0.0) or 0.0)
    dc_atr_pct = float(dc.get("atr_pct", 0.0) or 0.0)
    if dc_px > 0 and dc_atr_pct > 0:
        return dc_px * (dc_atr_pct / 100.0)
    div = 5.0 if sleeve == "SPOT_CORE" else 3.0
    return abs(entry - stop) / div if stop > 0 and entry > 0 else 0.0


def _format_deriv_hint(
    sym: str,
    live_snapshots: dict[str, dict[str, Any]] | None,
    digest_coins: dict[str, Any],
) -> str:
    snap = (live_snapshots or {}).get(sym) or {}
    df = snap.get("deriv_factor") if isinstance(snap.get("deriv_factor"), dict) else {}
    dc = digest_coins.get(sym) if isinstance(digest_coins.get(sym), dict) else {}
    g_ls = df.get("global_ls_ratio", dc.get("global_ls"))
    t_ls = df.get("top_pos_ls_ratio", dc.get("top_pos_ls"))
    oi_chg = df.get("oi_chg_pct", dc.get("oi_chg"))
    sq = df.get("squeeze_risk", dc.get("squeeze_risk"))
    parts: list[str] = []
    if oi_chg is not None:
        parts.append(f"4H OI {float(oi_chg):+.2f}%")
    if t_ls is not None and g_ls is not None:
        parts.append(f"大户持仓比 {float(t_ls):.2f} vs 散户人数比 {float(g_ls):.2f}")
    elif g_ls is not None:
        parts.append(f"散户多空人数比 {float(g_ls):.2f}")
    if sq == "LONG_SQUEEZE_RISK":
        parts.append("多头拥挤防爆预警")
    elif sq == "SHORT_SQUEEZE_RISK":
        parts.append("空头轧空预警")
    return " · ".join(parts)


def _build_open_position_logic(
    sleeve: str,
    sym: str,
    pos: dict[str, Any],
    *,
    entry: float,
    mark: float,
    stop: float | None,
    notional: float,
    ledger: V21PortfolioLedger,
    live_snapshots: dict[str, dict[str, Any]] | None,
    digest_coins: dict[str, Any],
) -> dict[str, Any]:
    snap = (live_snapshots or {}).get(sym) or {}
    dc = digest_coins.get(sym) if isinstance(digest_coins.get(sym), dict) else {}
    side_int = int(pos.get("side", 1) or 1)
    side_cn = "做多" if side_int == 1 else "做空"
    entry_mode = str(pos.get("entry_mode") or "")
    ema60 = snap.get("ema60", dc.get("ema60"))
    r7 = pos.get("signal_ret7")
    if r7 is None:
        r7 = snap.get("ret_7d")
        if r7 is None and dc.get("r7d") is not None:
            r7 = float(dc["r7d"]) / 100.0
    r14 = pos.get("signal_ret14")
    if r14 is None:
        r14 = snap.get("ret_14d")
        if r14 is None and dc.get("r14d") is not None:
            r14 = float(dc["r14d"]) / 100.0
    adx = pos.get("signal_adx")
    if adx is None:
        adx = snap.get("adx", dc.get("adx"))
    atr_pct = dc.get("atr_pct")
    if atr_pct is None and snap.get("atr") and mark > 0:
        atr_pct = (float(snap["atr"]) / mark) * 100.0
    deriv_hint = _format_deriv_hint(sym, live_snapshots, digest_coins)

    if sleeve == "RANGE_GRID" and entry_mode == "XS_LS_V2":
        hb = int(pos.get("bars_held", 0) or 0)
        mh = int(pos.get("xs_hold_bars", 18) or 18)
        spread = float(pos.get("xs_spread", 0.0) or 0.0)
        peer_sym = str(pos.get("xs_pair_with") or "")
        peer_notional = 0.0
        if not peer_sym:
            for other_s, other_p in ledger.grid_positions.items():
                if other_s != sym and other_p.get("entry_mode") == "XS_LS_V2":
                    peer_sym = other_s
                    break
        if peer_sym and peer_sym in ledger.grid_positions:
            op = ledger.grid_positions[peer_sym]
            peer_px = float(((live_snapshots or {}).get(peer_sym) or {}).get("close", op.get("entry_price", 0.0)) or 0.0)
            peer_notional = float(op.get("qty", 0.0)) * peer_px
        leg_w = pos.get("xs_leg_weight")
        if leg_w is None and (notional + peer_notional) > 0:
            leg_w = notional / (notional + peer_notional)
        rank_desc = "全池最强第 1 名（站上 EMA60）" if side_int == 1 else "全池最弱倒数第 1 名（跌破 EMA60）"
        peer_desc = f"与{'空腿' if side_int == 1 else '多腿'} {peer_sym.replace('USDT', '')} 组成市场中性对冲配对" if peer_sym else "市场中性多强空弱配对"
        spread_txt = f"（强弱得分差 {spread:.3f} ≥ 0.14 门槛）" if spread > 0 else ""
        bullets = []
        mom_parts = []
        if ema60 is not None:
            rel = ">" if mark >= float(ema60) else "<"
            mom_parts.append(f"现价 {mark:.4g} {rel} EMA60 {float(ema60):.4g}")
        if r7 is not None and r14 is not None:
            mom_parts.append(f"7D {float(r7)*100:+.2f}% / 14D {float(r14)*100:+.2f}%")
        if atr_pct is not None:
            mom_parts.append(f"4H ATR波动 {float(atr_pct):.2f}%")
        if mom_parts:
            bullets.append("选币依据：" + " · ".join(mom_parts))
        if leg_w is not None:
            bullets.append(
                f"波动率平价配仓：按 1/波动率 反比配权（当前占配对约 {float(leg_w)*100:.0f}%，名义 {notional:.1f}U），使高低波动双腿每日风险敞口平衡"
            )
        if deriv_hint:
            bullets.append(f"衍生品情绪：{deriv_hint}")
        bullets.append(
            f"止损与出场：不设单腿小止盈以保持中性对冲；持满 {mh} 根 4H K线（{mh*4//24}天，当前 {hb}/{mh} 期）双腿统一轮动平仓，单腿挂币安 3.0×ATR 标记价硬止损"
            + (f"（{stop:.4g}）" if stop else "")
        )
        return {
            "strategy_name": f"XS_LS_V2 波动率中性配对（{'多强腿' if side_int == 1 else '空弱腿'}）",
            "summary": f"在 10 币候选池按波动率调整 7D/14D 混合动量评为{rank_desc}，{peer_desc}{spread_txt}。",
            "bullets": bullets,
        }

    if sleeve == "FUTURES_TREND":
        is_wf = entry_mode == "WATERFALL_BREAKOUT"
        mode_cn = "瀑布破位立刻追击 (WATERFALL_BREAKOUT)" if is_wf else "0.70×ATR 回调 Maker 限价成交"
        bullets = []
        sig_parts = []
        if ema60 is not None:
            sig_parts.append(f"EMA60 {float(ema60):.4g}")
        if adx is not None and float(adx) > 0:
            sig_parts.append(f"ADX {float(adx):.1f}（≥18 趋势确认）")
        if r14 is not None:
            sig_parts.append(f"14D 涨跌 {float(r14)*100:+.2f}%")
        if sig_parts:
            bullets.append("趋势触发：" + " · ".join(sig_parts))
        if is_wf:
            bullets.append("入场机制：价格突破 20 根 4H 极值且放量 ≥ 1.5x（且未触发挤仓护栏），绕过反弹挂单直接 Maker 优先追单防踏空")
        else:
            bullets.append("入场机制：顺势趋势成立后挂出 0.70×ATR 回调 Maker 限价单，博弈更优价格并已回踩成交")
        if deriv_hint:
            bullets.append(f"衍生品因子（±20% 选币加权）：{deriv_hint}")
        tp1_txt = "已触发 TP1 半仓锁利并移至保本追踪" if pos.get("tp1_done") else "盈利达 +6.0×ATR 自动半仓止盈（TP1）并移至保本追踪"
        bullets.append(
            f"止损与止盈：交易所挂 3.2×ATR 标记价移动止损" + (f"（当前 {stop:.4g}）" if stop else "") + f"；{tp1_txt}；跌破/站回 EMA60 趋势反转或滞涨 36 期自动离场"
        )
        return {
            "strategy_name": f"V2.3 合约趋势{side_cn} · {mode_cn}",
            "summary": f"主趋势舱（65% 权重）识别到明确{side_cn}单边趋势，经波动率平价与相关性去重入选后入场。",
            "bullets": bullets,
        }

    if sleeve == "SPOT_CORE":
        bullets = [
            "入场条件：价格站上 EMA60 与 EMA300 牛市双均线，且 14 日动量达标，现货无杠杆顺势持有",
            f"移动保护：挂出 5.0×ATR 宽幅追踪止损（当前 {stop:.4g}）防止震荡洗盘，跌破 EMA60 且 EMA20 死叉时止盈离场" if stop else "移动保护：5.0×ATR 追踪止损 + 均线死叉离场",
        ]
        return {
            "strategy_name": "现货趋势核心舱（DEFENSE_POOL）",
            "summary": "牛市主升浪现货趋势仓位，零资金费率磨损，赚取中长线趋势收益。",
            "bullets": bullets,
        }

    if sleeve == "FUNDING_ARB":
        return {
            "strategy_name": "期现资金费率套利（DELTA_NEUTRAL）",
            "summary": "现货买入 + 永续等量做空锁定高正资金费率，剥离币价涨跌方向风险。",
            "bullets": [
                "入场条件：目标币种近 6 期年化资金费率显著高于 14%，启动零方向敞口吃费率模式",
                "退出机制：当近 6 期年化费率回落至 4% 以下时自动双腿同步平仓",
            ],
        }

    return {
        "strategy_name": f"{sleeve} {side_cn}仓位",
        "summary": f"按系统量化信号开立的{side_cn}持仓，受交易所硬止损与组合风控保护。",
        "bullets": ([f"衍生品情绪：{deriv_hint}"] if deriv_hint else []),
    }


def _build_pending_order_logic(
    sleeve: str,
    sym: str,
    po: dict[str, Any],
    *,
    limit_px: float,
    mark: float,
    stop_est: float,
    atr_mult: float,
    rem_sec: float,
    live_snapshots: dict[str, dict[str, Any]] | None,
    digest_coins: dict[str, Any],
) -> dict[str, Any]:
    snap = (live_snapshots or {}).get(sym) or {}
    dc = digest_coins.get(sym) if isinstance(digest_coins.get(sym), dict) else {}
    side_int = int(po.get("side", 1) or 1)
    side_cn = "做多" if side_int == 1 else "做空"
    sig_close = float(po.get("signal_close", limit_px) or limit_px)
    sig_ema60 = po.get("signal_ema60", snap.get("ema60", dc.get("ema60")))
    sig_score = po.get("signal_score")
    adx = po.get("signal_adx") or snap.get("adx") or dc.get("adx")
    r14 = po.get("signal_ret14")
    if r14 is None:
        r14 = snap.get("ret_14d")
        if r14 is None and dc.get("r14d") is not None:
            r14 = float(dc["r14d"]) / 100.0
    deriv_hint = _format_deriv_hint(sym, live_snapshots, digest_coins)
    rem_h = max(rem_sec / 3600.0, 0.0)

    if sleeve == "FUTURES_TREND":
        sig_parts = []
        if sig_ema60 is not None:
            rel = ">" if sig_close >= float(sig_ema60) else "<"
            sig_parts.append(f"触发价 {sig_close:.4g} {rel} EMA60 {float(sig_ema60):.4g}")
        if adx is not None and float(adx) > 0:
            sig_parts.append(f"ADX {float(adx):.1f}（≥18）")
        if r14 is not None:
            sig_parts.append(f"14D {float(r14)*100:+.2f}%")
        if sig_score is not None and float(sig_score) > 0:
            sig_parts.append(f"综合得分 {float(sig_score):.3f}")
        bullets = []
        if sig_parts:
            bullets.append("入选依据：" + " · ".join(sig_parts))
        bullets.append(
            f"为什么是挂单而非市价追单：未触发瀑布破位放量追单（或受挤仓护栏保护），按 {atr_mult:.2f}×ATR 挂被动{'回调' if side_int == 1 else '反弹'} Maker 限价单 @{limit_px:.4g}，省手续费并拿更好成本价"
        )
        bullets.append(
            f"自动撤单防踏空：挂单剩余有效期 {rem_h:.1f}h；满 4h 后若现价跑离挂单超 2.0×ATR 或均线趋势反转，将自动撤单重算"
        )
        if deriv_hint:
            bullets.append(f"衍生品因子（±20% 选币加权）：{deriv_hint}")
        bullets.append(
            f"成交后风控：立刻挂币安 3.2×ATR 标记价硬止损（预估 {stop_est:.4g}），盈利达 +6.0×ATR 半仓止盈（TP1）并移至保本追踪"
        )
        return {
            "strategy_name": f"V2.3 合约趋势{side_cn} · {atr_mult:.2f}×ATR 回调限价挂单",
            "summary": f"主趋势舱判定{sym.replace('USDT', '')}处于明确{side_cn}趋势并排入前 3 槽位，现挂被动限价单等待价格{'回踩' if side_int == 1 else '反抽'}成交。",
            "bullets": bullets,
        }

    return {
        "strategy_name": f"网格 Maker 限价{side_cn}挂单",
        "summary": f"在 {limit_px:.4g} 挂出被动限价单等待成交（剩余 {rem_h:.1f}h）。",
        "bullets": ([f"衍生品情绪：{deriv_hint}"] if deriv_hint else []),
    }


def _extract_open_positions(
    ledger: V21PortfolioLedger,
    prices: dict[str, float],
    live_snapshots: dict[str, dict[str, Any]] | None = None,
    digest_cache: dict[str, Any] | None = None,
    include_entry_logic: bool = False,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    digest_coins = (digest_cache or {}).get("coins") or {}

    for sym, pos in ledger.spot_positions.items():
        mark = float(prices.get(sym, pos["entry_price"]))
        entry = float(pos["entry_price"])
        qty = float(pos["qty"])
        stop = float(pos["stop_price"])
        notional = qty * mark
        unr = qty * (mark - entry) - float(pos.get("entry_fee", 0.0))
        unr_pct = ((mark / entry) - 1.0) * 100.0 if entry > 0 else 0.0
        dist_stop = ((mark - stop) / mark) * 100.0 if mark > 0 else 0.0
        cur_atr = _resolve_symbol_atr(sym, entry, stop, "SPOT_CORE", live_snapshots, digest_coins)
        ema60_ref = (live_snapshots or {}).get(sym, {}).get("ema60")
        if stop > entry > 0:
            est_tp_mode = "LOCKED_TRAIL"
            est_tp_price = stop
            est_tp_label = "已锁保底止盈"
            est_tp_dist_pct = ((stop - entry) / entry) * 100.0
        else:
            est_tp_mode = "TRAIL_START"
            est_tp_price = entry + 5.0 * cur_atr
            est_tp_label = "预计止盈启动"
            est_tp_dist_pct = ((est_tp_price - mark) / mark) * 100.0 if mark > 0 else 0.0
        item_spot = {
            "sleeve": "SPOT_CORE",
            "symbol": sym,
            "side": "LONG",
            "qty": qty,
            "notional": round(notional, 2),
            "entry_price": entry,
            "mark_price": mark,
            "stop_price": stop,
            "tp_price": None,
            "est_tp_price": round(est_tp_price, 6) if est_tp_price else None,
            "est_tp_mode": est_tp_mode,
            "est_tp_label": est_tp_label,
            "est_tp_dist_pct": round(est_tp_dist_pct, 2),
            "ema60_ref": float(ema60_ref) if ema60_ref is not None else None,
            "unrealized_pnl": round(unr, 4),
            "unrealized_pct": round(unr_pct, 2),
            "dist_to_stop_pct": round(dist_stop, 2),
            "entry_fee": round(float(pos.get("entry_fee", 0.0)), 4),
        }
        if include_entry_logic:
            item_spot["entry_logic"] = _build_open_position_logic(
                "SPOT_CORE", sym, pos, entry=entry, mark=mark, stop=stop, notional=notional,
                ledger=ledger, live_snapshots=live_snapshots, digest_coins=digest_coins,
            )
        items.append(item_spot)

    for bucket, pdict in (("FUTURES_TREND", ledger.fut_positions), ("RANGE_GRID", ledger.grid_positions)):
        for sym, pos in pdict.items():
            mark = float(prices.get(sym, pos["entry_price"]))
            entry = float(pos["entry_price"])
            qty = float(pos["qty"])
            side_int = int(pos["side"])
            stop = float(pos["stop_price"])
            tp = pos.get("tp_price")
            notional = qty * mark
            unr = side_int * qty * (mark - entry)
            unr_pct = side_int * ((mark / entry) - 1.0) * 100.0 if entry > 0 else 0.0
            if mark > 0:
                dist_stop = ((mark - stop) / mark) * 100.0 if side_int == 1 else ((stop - mark) / mark) * 100.0
            else:
                dist_stop = 0.0
            ema60_ref = (live_snapshots or {}).get(sym, {}).get("ema60")
            if bucket == "RANGE_GRID" and pos.get("entry_mode") == "XS_LS_V2":
                hb = int(pos.get("bars_held", 0) or 0)
                mh = int(pos.get("xs_hold_bars", 18) or 18)
                est_tp_mode = "XS_REBAL"
                est_tp_price = None
                est_tp_label = f"中性配对轮动({hb}/{mh}期)"
                est_tp_dist_pct = 0.0
            elif bucket == "RANGE_GRID" and tp is not None and float(tp) > 0:
                est_tp_mode = "FIXED_TP"
                est_tp_price = float(tp)
                est_tp_label = "目标止盈"
                est_tp_dist_pct = (
                    ((est_tp_price - mark) / mark) * 100.0
                    if side_int == 1
                    else ((mark - est_tp_price) / mark) * 100.0
                ) if mark > 0 else 0.0
            else:
                tp1_done = bool(pos.get("tp1_done", False))
                locked = (side_int == 1 and stop > entry > 0) or (side_int == -1 and 0 < stop < entry)
                if locked:
                    est_tp_mode = "LOCKED_TRAIL"
                    est_tp_price = stop
                    est_tp_label = "TP1已落袋保底" if tp1_done else "已锁保底止盈"
                    est_tp_dist_pct = (abs(stop - entry) / entry) * 100.0 if entry > 0 else 0.0
                else:
                    cur_atr = _resolve_symbol_atr(sym, entry, stop, bucket, live_snapshots, digest_coins)
                    est_tp_mode = "TRAIL_START"
                    est_tp_price = (entry + 3.2 * cur_atr) if side_int == 1 else max(entry - 3.2 * cur_atr, entry * 0.2)
                    est_tp_label = "预计止盈启动"
                    est_tp_dist_pct = (
                        ((est_tp_price - mark) / mark) * 100.0
                        if side_int == 1
                        else ((mark - est_tp_price) / mark) * 100.0
                    ) if mark > 0 else 0.0
            item_fg = {
                "sleeve": bucket,
                "symbol": sym,
                "side": "LONG" if side_int == 1 else "SHORT",
                "qty": qty,
                "notional": round(notional, 2),
                "entry_price": entry,
                "mark_price": mark,
                "stop_price": stop,
                "tp_price": float(tp) if tp is not None else None,
                "tp1_done": bool(pos.get("tp1_done", False)),
                "bars_held": int(pos.get("bars_held", 0)),
                "est_tp_price": round(est_tp_price, 6) if est_tp_price else None,
                "est_tp_mode": est_tp_mode,
                "est_tp_label": est_tp_label,
                "est_tp_dist_pct": round(est_tp_dist_pct, 2),
                "ema60_ref": float(ema60_ref) if ema60_ref is not None else None,
                "unrealized_pnl": round(unr, 4),
                "unrealized_pct": round(unr_pct, 2),
                "dist_to_stop_pct": round(dist_stop, 2),
                "entry_fee": round(float(pos.get("entry_fee", 0.0)), 4),
            }
            if include_entry_logic:
                item_fg["entry_logic"] = _build_open_position_logic(
                    bucket, sym, pos, entry=entry, mark=mark, stop=stop, notional=notional,
                    ledger=ledger, live_snapshots=live_snapshots, digest_coins=digest_coins,
                )
            items.append(item_fg)

    if ledger.arb_pos is not None:
        arb = ledger.arb_pos
        sym = arb["symbol"]
        mark = float(prices.get(sym, arb["spot_entry_price"]))
        qty = float(arb["qty"])
        item_arb = {
            "sleeve": "FUNDING_ARB",
            "symbol": sym,
            "side": "DELTA_NEUTRAL",
            "qty": qty,
            "notional": round(qty * mark, 2),
            "entry_price": float(arb["spot_entry_price"]),
            "mark_price": mark,
            "stop_price": None,
            "tp_price": None,
            "est_tp_price": None,
            "est_tp_mode": "FUNDING_DECAY",
            "est_tp_label": "费率<4%退出",
            "est_tp_dist_pct": None,
            "ema60_ref": None,
            "unrealized_pnl": round(float(arb.get("funding_pnl", 0.0)), 4),
            "unrealized_pct": 0.0,
            "dist_to_stop_pct": 100.0,
            "entry_fee": round(float(arb.get("entry_fee", 0.0)), 4),
        }
        if include_entry_logic:
            item_arb["entry_logic"] = _build_open_position_logic(
                "FUNDING_ARB", sym, arb, entry=float(arb["spot_entry_price"]), mark=mark, stop=None,
                notional=qty * mark, ledger=ledger, live_snapshots=live_snapshots, digest_coins=digest_coins,
            )
        items.append(item_arb)

    return items


def _extract_pending_orders(
    ledger: V21PortfolioLedger,
    prices: dict[str, float],
    live_snapshots: dict[str, dict[str, Any]] | None = None,
    digest_cache: dict[str, Any] | None = None,
    include_entry_logic: bool = False,
) -> list[dict[str, Any]]:
    now_ts = time.time()
    out: list[dict[str, Any]] = []
    digest_coins = (digest_cache or {}).get("coins") or {}
    sources = (
        ("FUTURES_TREND", getattr(ledger, "pending_fut_orders", None) or {}),
        ("RANGE_GRID", getattr(ledger, "pending_grid_orders", None) or {}),
    )
    for sleeve, order_map in sources:
        for sym, po in order_map.items():
            limit_px = float(po.get("limit_price", 0.0) or 0.0)
            mark = float(prices.get(sym, po.get("signal_close", limit_px)) or limit_px)
            side = int(po.get("side", 1))
            qty = float(po.get("qty", 0.0) or 0.0)
            notional = float(po.get("notional", qty * limit_px) or 0.0)
            gap_pct = (((limit_px / mark) - 1.0) * 100.0) if mark > 0 and limit_px > 0 else 0.0
            rem_sec = max(float(po.get("expires_at", 0.0) or 0.0) - now_ts, 0.0)
            stop_est = float(po.get("stop_price_est", 0.0) or 0.0)
            atr_m = float(po.get("atr_mult", 1.5 if sleeve == "RANGE_GRID" else 0.70) or 0.70)
            row = {
                "sleeve": sleeve,
                "symbol": sym,
                "side": "LONG" if side == 1 else "SHORT",
                "qty": qty,
                "notional": round(notional, 2),
                "limit_price": limit_px,
                "tp_price": po.get("tp_price"),
                "signal_close": float(po.get("signal_close", limit_px) or limit_px),
                "mark_price": mark,
                "gap_pct": round(gap_pct, 2),
                "stop_price_est": stop_est,
                "atr_mult": atr_m,
                "remaining_sec": round(rem_sec, 0),
                "expires_at": float(po.get("expires_at", 0.0) or 0.0),
                "order_id": po.get("order_id"),
                "order_status": str(po.get("order_status", "NEW")),
                "entry_mode": str(po.get("entry_mode", "GRID_MAKER" if sleeve == "RANGE_GRID" else "ATR_PULLBACK")),
            }
            if include_entry_logic:
                row["entry_logic"] = _build_pending_order_logic(
                    sleeve, sym, po, limit_px=limit_px, mark=mark, stop_est=stop_est,
                    atr_mult=atr_m, rem_sec=rem_sec, live_snapshots=live_snapshots, digest_coins=digest_coins,
                )
            out.append(row)
    return out


_BJT = timezone(timedelta(hours=8))


def _to_bjt_dt(ts_iso: str) -> datetime | None:
    if not ts_iso:
        return None
    try:
        return datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00")).astimezone(_BJT)
    except Exception:
        return None


def _build_daily_pnl_calendar(
    history: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    initial_capital: float,
    current_eq: float,
    group_c_name: str,
    now_bjt: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate daily equity deltas & trade counts by Beijing calendar day for the active month."""
    now_loc = (now_bjt or datetime.now(_BJT)).astimezone(_BJT)
    ym_prefix = now_loc.strftime("%Y-%m-")
    today_str = now_loc.strftime("%Y-%m-%d")
    first_wd_sun0, days_in_month = calendar.monthrange(now_loc.year, now_loc.month)
    # calendar.monthrange returns 0=Mon..6=Sun; UI grid uses Mon..Sun (0..6)
    first_weekday = first_wd_sun0

    daily_pts: dict[str, list[float]] = {}
    prev_day_close: float | None = None
    for pt in history:
        dt = _to_bjt_dt(str(pt.get("ts", "")))
        if dt is None:
            continue
        eq = float(pt.get("eq_c", initial_capital))
        d_str = dt.strftime("%Y-%m-%d")
        if d_str < ym_prefix + "01":
            prev_day_close = eq
        elif d_str.startswith(ym_prefix):
            daily_pts.setdefault(d_str, []).append(eq)

    trades_by_day: dict[str, list[float]] = {}
    for tr in trades:
        if tr.get("group") != group_c_name:
            continue
        dt = _to_bjt_dt(str(tr.get("ts", "")))
        if dt is None:
            continue
        d_str = dt.strftime("%Y-%m-%d")
        if d_str.startswith(ym_prefix):
            trades_by_day.setdefault(d_str, []).append(float(tr.get("pnl_usdt", 0.0)))

    # Walk chronologically so each day's open_eq chains cleanly from prior day close (or initial_capital)
    days_map: dict[str, dict[str, Any]] = {}
    carry_eq = prev_day_close if prev_day_close is not None else float(initial_capital)
    month_pnl = 0.0
    win_days = 0
    loss_days = 0

    for day_num in range(1, days_in_month + 1):
        d_str = f"{now_loc.year:04d}-{now_loc.month:02d}-{day_num:02d}"
        pts = daily_pts.get(d_str)
        day_trades = trades_by_day.get(d_str, [])
        is_today = d_str == today_str
        if pts is None and not is_today and not day_trades:
            continue
        if pts:
            open_eq = carry_eq if prev_day_close is not None or len(days_map) > 0 else float(initial_capital)
            close_eq = float(current_eq) if is_today else float(pts[-1])
        else:
            open_eq = carry_eq
            close_eq = float(current_eq) if is_today else carry_eq
        pnl_u = close_eq - open_eq
        pnl_pct = ((close_eq / open_eq) - 1.0) * 100.0 if open_eq > 0 else 0.0
        carry_eq = close_eq
        month_pnl += pnl_u
        if pnl_u > 0.005:
            win_days += 1
        elif pnl_u < -0.005:
            loss_days += 1
        days_map[d_str] = {
            "date": d_str,
            "day": day_num,
            "open_eq": round(open_eq, 2),
            "close_eq": round(close_eq, 2),
            "pnl_usdt": round(pnl_u, 2),
            "pnl_pct": round(pnl_pct, 2),
            "trades": len(day_trades),
            "realized_usdt": round(sum(day_trades), 2),
            "is_today": is_today,
        }

    return {
        "year": now_loc.year,
        "month": now_loc.month,
        "month_label": now_loc.strftime("%Y年%m月"),
        "today": today_str,
        "days_in_month": days_in_month,
        "first_weekday": first_weekday,
        "month_pnl_usdt": round(month_pnl, 2),
        "win_days": win_days,
        "loss_days": loss_days,
        "days": days_map,
    }


def _build_chart_events(
    trades: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    intel_events: list[dict[str, Any]],
    group_c_name: str,
) -> list[dict[str, Any]]:
    """Build unified timeline markers (trades, AI weight shifts, RT signals, critical alerts) for the hero curve."""
    events: list[dict[str, Any]] = []
    for tr in trades:
        if tr.get("group") != group_c_name:
            continue
        ts = str(tr.get("ts", ""))
        if not ts:
            continue
        pnl = float(tr.get("pnl_usdt", tr.get("pnl", 0.0)) or 0.0)
        sym = str(tr.get("symbol", "")).replace("USDT", "")
        side_cn = "多" if tr.get("side") == "LONG" else "空"
        events.append({
            "ts": ts,
            "kind": "TRADE_WIN" if pnl >= 0 else "TRADE_LOSS",
            "label": f"平{side_cn} {sym} {pnl:+.2f}U",
            "detail": f"{tr.get('reason', '')} | 净盈亏 {pnl:+.2f} U",
        })

    for dec in decisions:
        ts = str(dec.get("ts", ""))
        if not ts:
            continue
        ai_st = str(dec.get("ai_status", ""))
        wts = dec.get("weights") or {}
        wt_txt = f"{int(round(float(wts.get('DEFENSE_POOL', 0))*100))}/{int(round(float(wts.get('FUTURES_TREND', 0))*100))}/{int(round(float(wts.get('RANGE_GRID', 0))*100))}"
        if ai_st == "RT_10S_TRIGGER":
            events.append({
                "ts": ts,
                "kind": "RT_SIGNAL",
                "label": "10秒实时触发",
                "detail": str(dec.get("reasoning", ""))[:90],
            })
        elif ai_st in ("AGENT_CHAIR", "OK"):
            events.append({
                "ts": ts,
                "kind": "AI_DECISION",
                "label": f"AI调仓 {wt_txt}",
                "detail": f"{dec.get('regime', '')} · {str(dec.get('reasoning', ''))[:70]}",
            })

    for ev in intel_events:
        if str(ev.get("severity", "")).upper() != "CRITICAL":
            continue
        ts = str(ev.get("ts", ""))
        if not ts:
            continue
        events.append({
            "ts": ts,
            "kind": "INTEL_ALERT",
            "label": str(ev.get("title", "链上/宏观预警"))[:26],
            "detail": str(ev.get("detail", ""))[:80],
        })

    events.sort(key=lambda x: x["ts"])
    return events[-80:]


def build_dashboard_payload(
    arena: ShadowArena,
    cfg: RuntimeConfig,
    live_prices: dict[str, float],
    digest_cache: dict[str, Any] | None = None,
    sparklines: dict[str, list[float]] | None = None,
    tick_history: list[dict[str, Any]] | None = None,
    btc_5m_chg: float = 0.0,
    last_tick_iso: str = "",
    last_error: str = "",
    poll_interval: int = 30,
    view_mode: str = "paper",
    engine_status: dict[str, Any] | None = None,
    live_snapshots: dict[str, dict[str, Any]] | None = None,
    scan_meta: dict[str, Any] | None = None,
    live_r24h: dict[str, float] | None = None,
    ui_turbo_active: bool = False,
    intel_feed: dict[str, Any] | None = None,
    binance_real_wallet: dict[str, Any] | None = None,
    stop_audit: dict[str, Any] | None = None,
    macro_calendar: dict[str, Any] | None = None,
    ws_status: dict[str, Any] | None = None,
    derivatives_factors: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble full JSON payload for the Wall Street live dashboard."""
    state = arena.state
    gb: V21PortfolioLedger = state["group_b"]
    gc: V21PortfolioLedger = state["group_c"]
    ga = state["group_a"]
    gd = state["group_d"]
    dec = state.get("last_decision") or {}

    price_snaps = {s: {"close": float(live_prices.get(s, 0.0))} for s in SYMBOLS}
    if ga.get("initialized"):
        eq_a = float(ga.get("cash", 70.0)) + float(ga.get("btc_qty", 0.0)) * float(live_prices.get("BTCUSDT", 0.0))
    else:
        eq_a = float(ga.get("initial_capital", INITIAL_CAPITAL_USDT))
    eq_b = gb.total_equity(price_snaps)
    eq_c = gc.total_equity(price_snaps)

    open_c = _extract_open_positions(gc, live_prices, live_snapshots=live_snapshots, digest_cache=digest_cache, include_entry_logic=True)
    open_b = _extract_open_positions(gb, live_prices, live_snapshots=live_snapshots, digest_cache=digest_cache, include_entry_logic=True)
    pending_c = _extract_pending_orders(gc, live_prices, live_snapshots=live_snapshots, digest_cache=digest_cache, include_entry_logic=True)
    pending_b = _extract_pending_orders(gb, live_prices, live_snapshots=live_snapshots, digest_cache=digest_cache, include_entry_logic=True)

    unr_c = sum(p["unrealized_pnl"] for p in open_c)
    unr_b = sum(p["unrealized_pnl"] for p in open_b)
    gross_fut_c = gc.gross_futures_notional(price_snaps)
    gross_fut_b = gb.gross_futures_notional(price_snaps)

    dd_c = ((eq_c - gc.risk_state.peak_equity) / gc.risk_state.peak_equity) * 100.0 if gc.risk_state.peak_equity > 0 else 0.0
    dd_b = ((eq_b - gb.risk_state.peak_equity) / gb.risk_state.peak_equity) * 100.0 if gb.risk_state.peak_equity > 0 else 0.0

    decisions = _read_jsonl(arena.logs_dir / "decisions.jsonl", limit=500)
    trades = _read_jsonl(arena.logs_dir / "trades.jsonl", limit=200)
    ai_alpha_scorecard = compute_ai_alpha_scorecard(
        decisions,
        trades,
        eq_b=eq_b,
        eq_c=eq_c,
        initial_capital=gc.initial_capital,
        started_at_iso=str(state.get("started_at") or ""),
        ai_cost_usd=gc.ai_cost_usd,
        prompt_tokens=gc.prompt_tokens,
        output_tokens=gc.output_tokens,
        group_b_name=gb.name,
        group_c_name=gc.name,
        primary_model=cfg.gemini_model,
    )
    execution_microstructure = compute_execution_microstructure(
        trades,
        group_b_ledger=gb,
        group_c_ledger=gc,
        live_prices=live_prices,
        group_c_name=gc.name,
        ws_status=ws_status,
    )
    persisted_eq = _read_jsonl(arena.logs_dir / "equity_history.jsonl", limit=2000)
    intel_rows = (intel_feed or {}).get("recent_events") or []

    coin_realized_c: dict[str, float] = {s: 0.0 for s in SYMBOLS}
    coin_trades_c: dict[str, int] = {s: 0 for s in SYMBOLS}
    for tr in trades:
        if tr.get("group") == gc.name:
            sym = str(tr.get("symbol", ""))
            if sym in coin_realized_c:
                coin_realized_c[sym] += float(tr.get("pnl_usdt", 0.0))
                coin_trades_c[sym] += 1

    coin_unr_c: dict[str, float] = {s: 0.0 for s in SYMBOLS}
    coin_side_c: dict[str, str] = {s: "" for s in SYMBOLS}
    for op in open_c:
        sym = op["symbol"]
        coin_unr_c[sym] = coin_unr_c.get(sym, 0.0) + op["unrealized_pnl"]
        coin_side_c[sym] = op["side"]

    digest_coins = (digest_cache or {}).get("coins") or {}
    per_coin_scan = (scan_meta or {}).get("per_coin") or {}
    coins_list: list[dict[str, Any]] = []
    for sym in SYMBOLS:
        dc = digest_coins.get(sym) or {}
        ls = (live_snapshots or {}).get(sym)
        px = float(live_prices.get(sym, (ls or {}).get("close", dc.get("px", 0.0))))
        sp = list((sparklines or {}).get(sym) or [])
        if px > 0:
            sp = (sp[-23:] + [px]) if sp else [px]
        realized = coin_realized_c.get(sym, 0.0)
        unr = coin_unr_c.get(sym, 0.0)
        stags: list[str] = []
        if sym in SPOT_CORE_UNIVERSE:
            stags.append("现货防守")
        if sym in FUTURES_TREND_UNIVERSE:
            stags.append("双向趋势")
        if sym in RANGE_GRID_UNIVERSE:
            stags.append("区间网格")
        cs = per_coin_scan.get(sym) or {}
        if cs:
            scan_status = str(cs.get("status", "IDLE"))
            scan_detail = str(cs.get("detail", "等待扫盘"))
        elif coin_side_c.get(sym):
            scan_status = f"HOLDING_{coin_side_c[sym]}"
            scan_detail = "持仓实时盯盘中"
        else:
            scan_status = "IDLE"
            scan_detail = "等待首次 10s 扫盘"
        coins_list.append({
            "symbol": sym,
            "price": px,
            "r24h": round(float(live_r24h[sym]), 2) if (live_r24h and sym in live_r24h) else (round(float(ls["ret_24h"]) * 100.0, 2) if ls else float(dc.get("r24h", 0.0))),
            "r7d": round(float(ls["ret_7d"]) * 100.0, 2) if ls else float(dc.get("r7d", 0.0)),
            "r14d": round(float(ls["ret_14d"]) * 100.0, 2) if ls else float(dc.get("r14d", 0.0)),
            "adx": round(float(ls["adx"]), 1) if ls else float(dc.get("adx", 0.0)),
            "rsi": round(float(ls["rsi"]), 1) if ls else float(dc.get("rsi", 50.0)),
            "fund7d_ann": round(float(ls["funding_7d_ann"]) * 100.0, 1) if ls else float(dc.get("fund7d_ann", 0.0)),
            "sparkline": sp,
            "strategy_tags": stags,
            "pos_side_c": coin_side_c.get(sym, ""),
            "scan_status": scan_status,
            "scan_detail": scan_detail,
            "unrealized_pnl_c": round(unr, 4),
            "realized_pnl_c": round(realized, 4),
            "total_pnl_c": round(unr + realized, 4),
            "trades_c": coin_trades_c.get(sym, 0),
        })

    merged_pts: dict[str, dict[str, Any]] = {}
    for d in decisions:
        ts = str(d.get("ts", ""))
        if ts:
            merged_pts[ts] = {"ts": ts, "eq_a": float(d.get("eq_a", 140.0)), "eq_b": float(d.get("eq_b", 140.0)), "eq_c": float(d.get("eq_c", 140.0))}
    for p in persisted_eq:
        ts = str(p.get("ts", ""))
        if ts:
            merged_pts[ts] = {"ts": ts, "eq_a": float(p.get("eq_a", 140.0)), "eq_b": float(p.get("eq_b", 140.0)), "eq_c": float(p.get("eq_c", 140.0))}
    for p in (tick_history or [])[-120:]:
        ts = str(p.get("ts", ""))
        if ts:
            merged_pts[ts] = {"ts": ts, "eq_a": float(p.get("eq_a", 140.0)), "eq_b": float(p.get("eq_b", 140.0)), "eq_c": float(p.get("eq_c", 140.0))}
    history = [merged_pts[k] for k in sorted(merged_pts.keys())]
    if not history:
        history.append({"ts": state.get("last_updated", ""), "eq_a": round(eq_a, 2), "eq_b": round(eq_b, 2), "eq_c": round(eq_c, 2)})

    # Monthly progress & pace vs calendar time
    now_local = datetime.now(timezone(timedelta(hours=8)))
    days_in_month = calendar.monthrange(now_local.year, now_local.month)[1]
    time_progress_pct = round((now_local.day / days_in_month) * 100.0, 1)
    profit_usdt = round(eq_c - gc.initial_capital, 4)
    profit_pct = round(((eq_c / gc.initial_capital) - 1.0) * 100.0, 2) if gc.initial_capital > 0 else 0.0
    goal_pct = 3.0
    goal_usdt = round(gc.initial_capital * 0.03, 2)
    goal_completion_pct = round(max(0.0, (profit_pct / goal_pct) * 100.0), 1)
    if profit_pct >= goal_pct:
        pace_label = "已达成本月目标"
    elif goal_completion_pct >= time_progress_pct + 5.0:
        pace_label = "显著领先时间进度"
    elif goal_completion_pct >= time_progress_pct - 10.0:
        pace_label = "与时间进度基本同步"
    else:
        pace_label = "暂落后本月时间进度"

    # Overall holistic risk conclusion
    ks_active = is_kill_switch_active(arena.state_path.parent)
    gross_lev = (gross_fut_c / eq_c) if eq_c > 0 else 0.0
    min_stop_dist = min((float(p["dist_to_stop_pct"]) for p in open_c), default=100.0)
    if ks_active:
        risk_assessment = {"level": "HIGH", "label": "高风险 · 紧急停机已激活", "summary": "已锁定全平保护并暂停开新仓，需手动解除后恢复。"}
    elif dd_c <= -12.0 or gross_lev >= 1.25 or min_stop_dist < 1.5:
        risk_assessment = {"level": "HIGH", "label": "高风险 · 接近风控警戒线", "summary": f"当前回撤 {dd_c:.2f}% / 杠杆 {gross_lev:.2f}x / 最小止损缓冲 {min_stop_dist:.2f}%，请密切关注。"}
    elif dd_c <= -6.0 or gross_lev >= 0.80 or min_stop_dist < 3.5:
        risk_assessment = {"level": "MEDIUM", "label": "中等风险 · 关注盘中波动", "summary": f"当前杠杆 {gross_lev:.2f}x，持仓止损距离 {min_stop_dist:.2f}%，处于安全可控区间。"}
    else:
        buf_txt = f"最小止损缓冲 {min_stop_dist:.2f}%" if open_c else "当前空仓现金防守"
        risk_assessment = {"level": "LOW", "label": "低风险 · 运行平稳", "summary": f"杠杆 {gross_lev:.2f}x（上限1.50x），回撤 {dd_c:.2f}%，{buf_txt}。"}

    target_weights = dec.get("weights") or dict(DEFAULT_WEIGHTS_V21)
    d_eq = gc.defense_equity(price_snaps)
    f_eq = gc.fut_equity(price_snaps)
    g_eq = gc.grid_equity(price_snaps)

    ga_init = float(ga.get("initial_capital", gc.initial_capital))
    gd_init = float(gd.get("initial_capital", gc.initial_capital))
    groups_payload = {
        "A": {
            "label": "50% BTC + 50% USDT (躺平基准)",
            "equity": round(eq_a, 2),
            "return_pct": round(((eq_a / ga_init) - 1.0) * 100.0, 2) if ga_init > 0 else 0.0,
            "unrealized_pnl": round(eq_a - ga_init, 4),
            "realized_pnl": 0.0,
            "fees_paid": 0.07,
            "funding_net": 0.0,
            "ai_cost_usd": 0.0,
            "net_after_ai": round(eq_a, 2),
            "trades_count": 1,
            "win_rate": None,
        },
        "B": {
            "label": "纯代码 V2.1 (固定 30/45/25)",
            "equity": round(eq_b, 2),
            "return_pct": round(((eq_b / gb.initial_capital) - 1.0) * 100.0, 2),
            "unrealized_pnl": round(unr_b, 4),
            "realized_pnl": round(gb.realized_pnl, 4),
            "fees_paid": round(gb.fees_paid, 4),
            "funding_net": round(gb.funding_net, 4),
            "ai_cost_usd": 0.0,
            "net_after_ai": round(eq_b, 2),
            "trades_count": gb.trades_count,
            "win_rate": round((gb.wins_count / gb.trades_count) * 100.0, 1) if gb.trades_count else 0.0,
            "gross_leverage": round(gross_fut_b / eq_b, 2) if eq_b > 0 else 0.0,
            "drawdown_pct": round(dd_b, 2),
        },
        "C": {
            "label": "V2.1 + AI 投委会 (主策略)",
            "equity": round(eq_c, 2),
            "return_pct": round(((eq_c / gc.initial_capital) - 1.0) * 100.0, 2),
            "unrealized_pnl": round(unr_c, 4),
            "realized_pnl": round(gc.realized_pnl, 4),
            "fees_paid": round(gc.fees_paid, 4),
            "funding_net": round(gc.funding_net, 4),
            "ai_cost_usd": round(gc.ai_cost_usd, 4),
            "net_after_ai": round(eq_c - gc.ai_cost_usd, 2),
            "trades_count": gc.trades_count,
            "win_rate": round((gc.wins_count / gc.trades_count) * 100.0, 1) if gc.trades_count else 0.0,
            "gross_futures_notional": round(gross_fut_c, 2),
            "gross_leverage": round(gross_fut_c / eq_c, 2) if eq_c > 0 else 0.0,
            "drawdown_pct": round(dd_c, 2),
            "peak_equity": round(gc.risk_state.peak_equity, 2),
            "cb_triggers": gc.risk_state.cb_triggers,
            "cooldown_bars": gc.risk_state.cooldown_bars,
            "prompt_tokens": gc.prompt_tokens,
            "output_tokens": gc.output_tokens,
        },
    }
    if cfg.enable_group_d:
        eq_d = float(gd["cash"]) + sum(
            p["side"] * p["qty"] * (float(live_prices.get(s, p["ep"])) - p["ep"])
            for s, p in gd["positions"].items()
        )
        groups_payload["D"] = {
            "label": "纯 AI 自由盯盘对照",
            "equity": round(eq_d, 2),
            "return_pct": round(((eq_d / gd_init) - 1.0) * 100.0, 2) if gd_init > 0 else 0.0,
            "fees_paid": round(float(gd.get("fees_paid", 0.0)), 4),
            "ai_cost_usd": round(float(gd.get("ai_cost_usd", 0.0)), 4),
            "net_after_ai": round(eq_d - float(gd.get("ai_cost_usd", 0.0)), 2),
            "trades_count": int(gd.get("trades_count", 0)),
        }

    default_es = {
        "paper_running": view_mode == "paper",
        "live_running": bool(cfg.is_live_armed),
        "live_keys_configured": bool(cfg.binance_api_key and cfg.binance_api_secret),
    }
    now_sec = time.time()
    cur_slot = int(now_sec // 14400)
    next_4h_ts = (cur_slot + 1) * 14400
    sm = scan_meta or {}
    strategy_monitor = {
        "scan_count": int(sm.get("scan_count", 0)),
        "last_scan_iso": str(sm.get("last_scan_iso", last_tick_iso or "")),
        "next_4h_close_iso": datetime.fromtimestamp(next_4h_ts, tz=timezone.utc).isoformat(),
        "next_4h_countdown_sec": max(0, int(next_4h_ts - now_sec)),
        "auto_4h_count": int(sm.get("auto_4h_count", 0)),
        "rt_triggers_count": int(sm.get("rt_triggers_count", 0)),
        "confirm_ticks": int(sm.get("confirm_ticks", 3)),
        "confirm_seconds": int(sm.get("confirm_ticks", 3)) * int(poll_interval),
        "holding_count": int(sm.get("holding_count", len(open_c))),
        "signal_count": int(sm.get("signal_count", 0)),
        "near_count": int(sm.get("near_count", 0)),
        "last_rt_event": str(sm.get("last_rt_event", "")),
    }
    return {
        "meta": {
            "view_mode": view_mode,
            "mode": "LIVE" if view_mode == "live" and cfg.is_live_armed else ("LIVE_STANDBY" if view_mode == "live" else "PAPER"),
            "is_live_armed": cfg.is_live_armed,
            "initial_capital": round(gc.initial_capital, 2),
            "capital_cap": cfg.bot_capital_cap_usdt,
            "cycles": state.get("cycles", 0),
            "started_at": state.get("started_at", ""),
            "last_updated": state.get("last_updated", ""),
            "last_tick_iso": last_tick_iso or datetime.now(timezone.utc).isoformat(),
            "poll_interval": poll_interval,
            "ui_turbo_active": bool(ui_turbo_active),
            "active_refresh_sec": 1 if ui_turbo_active else int(poll_interval),
            "kill_switch_active": is_kill_switch_active(arena.state_path.parent),
            "btc_5m_chg_pct": round(btc_5m_chg * 100.0, 2),
            "last_error": last_error,
            "fear_greed": (digest_cache or {}).get("fear_greed"),
            "target_monthly_pct": 3.0,
            "target_monthly_usdt": round(gc.initial_capital * 0.03, 2),
        },
        "engine_status": engine_status or default_es,
        "strategy_monitor": strategy_monitor,
        "monthly_progress": {
            "day_of_month": now_local.day,
            "days_in_month": days_in_month,
            "time_progress_pct": time_progress_pct,
            "profit_usdt": profit_usdt,
            "profit_pct": profit_pct,
            "goal_pct": goal_pct,
            "goal_usdt": goal_usdt,
            "goal_completion_pct": goal_completion_pct,
            "pace_label": pace_label,
            "cny_estimate": round(eq_c * 7.20, 2),
        },
        "risk_assessment": risk_assessment,
        "groups": groups_payload,
        "buckets_c": [
            {
                "name": "DEFENSE_POOL",
                "label": "现货防守 + 套利缓冲",
                "equity": round(d_eq, 2),
                "cash": round(gc.defense_cash, 2),
                "target_pct": round(float(target_weights.get("DEFENSE_POOL", DEFAULT_WEIGHTS_V21["DEFENSE_POOL"])) * 100.0, 1),
                "actual_pct": round((d_eq / eq_c) * 100.0, 1) if eq_c > 0 else 0.0,
            },
            {
                "name": "FUTURES_TREND",
                "label": "双向期货趋势引擎",
                "equity": round(f_eq, 2),
                "cash": round(gc.fut_cash, 2),
                "target_pct": round(float(target_weights.get("FUTURES_TREND", DEFAULT_WEIGHTS_V21["FUTURES_TREND"])) * 100.0, 1),
                "actual_pct": round((f_eq / eq_c) * 100.0, 1) if eq_c > 0 else 0.0,
            },
            {
                "name": "RANGE_GRID",
                "label": "市场中性多空配对 (XS L/S)",
                "equity": round(g_eq, 2),
                "cash": round(gc.grid_cash, 2),
                "target_pct": round(float(target_weights.get("RANGE_GRID", DEFAULT_WEIGHTS_V21["RANGE_GRID"])) * 100.0, 1),
                "actual_pct": round((g_eq / eq_c) * 100.0, 1) if eq_c > 0 else 0.0,
            },
        ],
        "open_positions_c": open_c,
        "open_positions_b": open_b,
        "pending_orders_c": pending_c,
        "pending_orders_b": pending_b,
        "coins": coins_list,
        "equity_history": history,
        "latest_decision": dec,
        "recent_decisions": list(reversed(decisions[-12:])),
        "recent_trades": list(reversed([t for t in trades if not t.get("group") or t.get("group") == gc.name][-30:])),
        "intel_feed": intel_feed or {"running": False, "ai_wakeup_ready": False, "stats": {}, "recent_events": []},
        "daily_pnl_calendar": _build_daily_pnl_calendar(history, trades, gc.initial_capital, eq_c, gc.name, now_local),
        "chart_events": _build_chart_events(trades, decisions, intel_rows, gc.name),
        "binance_real_wallet": binance_real_wallet or {"synced": False},
        "stop_audit": stop_audit or {"ts": "", "checked": 0, "repaired": [], "errors": [], "ok": True},
        "macro_calendar": macro_calendar or {"danger_active": False, "danger_event": None, "next_event": None, "next_3": [], "upcoming_7d": []},
        "ai_alpha_scorecard": ai_alpha_scorecard,
        "execution_microstructure": execution_microstructure,
        "ws_feed": ws_status or {"enabled": False, "mode": "REST_FALLBACK", "connected": False, "msgs_received": 0},
        "derivatives_factors": derivatives_factors or {},
    }


class DashboardRuntime:
    """Thread-safe dual-mode (Paper + Live) watchdog, controller, and HTTP state provider."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        client: BinanceClient | None = None,
        poll_interval: int = 30,
        offline_smoke: bool = False,
        base_state_dir: Path = STATE_DIR,
        base_logs_dir: Path = LOGS_DIR,
        base_reports_dir: Path = REPORTS_DIR,
        env_path: Path | None = None,
        email_transport: Any = None,
        fast_poll_interval: float = 1.0,
        ui_active_ttl: float = 8.0,
        enable_fast_ui_poll: bool = False,
    ) -> None:
        self.base_state_dir = base_state_dir
        self.base_logs_dir = base_logs_dir
        self.base_reports_dir = base_reports_dir
        self.env_path = env_path
        _ensure_isolated_paper_migration(base_state_dir, base_logs_dir)

        self.paper_cfg = dataclasses.replace(cfg, run_mode="paper", live_confirm="NO")
        self.live_cfg = dataclasses.replace(cfg)
        self.public_client = client or BinanceClient(self.paper_cfg)
        self.live_client = client or BinanceClient(self.live_cfg)

        self.notifier = EmailNotifier(
            self.live_cfg,
            env_path=self.env_path or (BASE_DIR / ".env"),
            logs_dir=base_logs_dir / "live",
            transport=email_transport,
        )
        self.macro_calendar = MacroCalendar(enable_live_fetch=not offline_smoke)
        use_gemini_direct = (not offline_smoke) and bool(self.live_cfg.gemini_api_key.strip())
        self.intel_monitor = IntelMonitor(
            logs_dir=base_logs_dir / "live",
            get_prices=lambda: dict(self.live_prices),
            on_critical_event=self._on_critical_intel_event,
            poll_interval_sec=180.0,
            ai_cooldown_sec=1800.0,
            global_ai_cooldown_sec=1800.0,
            get_last_decision_ts=self._get_last_ai_decision_ts,
            on_ai_wakeup=(self._on_intel_gemini_wakeup if use_gemini_direct else None),
            enabled=not offline_smoke,
            macro_calendar=self.macro_calendar,
            scan_native_evm_blocks=False,
        )
        self._consecutive_poll_errors: int = 0
        self._consecutive_live_poll_errors: int = 0
        self._last_stop_audit_ts: float = 0.0
        self.last_stop_audit: dict[str, Any] = {"ts": "", "checked": 0, "repaired": [], "errors": [], "ok": True}
        self._last_wallet_reconcile_ts: float = 0.0
        self._last_r24h_ts: float = 0.0
        self.r24h_refresh_interval: float = 120.0
        self.binance_real_wallet: dict[str, Any] = {"synced": False}
        self._daily_report_state_path = base_state_dir / "live" / "daily_report_state.json"
        self._last_daily_report_date: str = self._load_daily_report_date()

        self.arenas: dict[str, ShadowArena] = {
            "paper": ShadowArena(
                state_path=base_state_dir / "paper" / "runtime_state.json",
                logs_dir=base_logs_dir / "paper",
                reports_dir=base_reports_dir,
            ),
            "live": ShadowArena(
                state_path=base_state_dir / "live" / "runtime_state.json",
                logs_dir=base_logs_dir / "live",
                reports_dir=base_reports_dir,
                initial_capital=self.live_cfg.bot_capital_cap_usdt,
                on_trades_logged=(None if offline_smoke else self._on_live_trades_logged),
                on_position_opened=(None if offline_smoke else self._on_live_position_opened),
            ),
        }
        self.running: dict[str, bool] = {
            "paper": True,
            "live": bool(self.live_cfg.is_live_armed),
        }

        self.poll_interval = max(poll_interval, 2)
        self.offline_smoke = offline_smoke
        self.lock = threading.Lock()
        self.sparklines = _load_sparklines()
        self.live_prices: dict[str, float] = {
            s: (self.sparklines[s][-1] if self.sparklines.get(s) else 0.0)
            for s in SYMBOLS
        }
        self.live_r24h: dict[str, float] = {}
        self.digest_caches: dict[str, dict[str, Any]] = {
            "paper": self._load_digest_cache("paper"),
            "live": self._load_digest_cache("live"),
        }
        for sym, c in (self.digest_caches["paper"].get("coins") or {}).items():
            if self.live_prices.get(sym, 0.0) <= 0:
                self.live_prices[sym] = float(c.get("px", 0.0))

        self.tick_history: dict[str, deque[dict[str, Any]]] = {
            "paper": deque(maxlen=120),
            "live": deque(maxlen=120),
        }
        self._last_persisted_eq: dict[str, tuple[float, float]] = {}
        self._closed_klines: dict[str, list[dict[str, Any]]] = {}
        self._forming_bars: dict[str, dict[str, Any]] = {}
        self._funding_cache: dict[str, list[tuple[int, float]]] = {}
        self._last_4h_slot_fetched: int = 0
        self._last_auto_4h_slot: dict[str, int] = {
            "paper": self._init_mode_4h_slot("paper"),
            "live": self._init_mode_4h_slot("live"),
        }
        self._rt_trackers: dict[str, dict[str, Any]] = {
            "paper": {"streaks": {}, "cooldowns": {}},
            "live": {"streaks": {}, "cooldowns": {}},
        }
        self._last_ext_mtime: dict[str, float] = {
            "paper": self._get_ext_mtime("paper"),
            "live": self._get_ext_mtime("live"),
        }
        self._auto_4h_retry_after: dict[str, float] = {"paper": 0.0, "live": 0.0}
        self.scan_meta: dict[str, dict[str, Any]] = {
            "paper": {"scan_count": 0, "last_scan_iso": "", "rt_triggers_count": 0, "auto_4h_count": 0, "per_coin": {}, "holding_count": 0, "signal_count": 0, "near_count": 0, "last_rt_event": "", "confirm_ticks": 3},
            "live": {"scan_count": 0, "last_scan_iso": "", "rt_triggers_count": 0, "auto_4h_count": 0, "per_coin": {}, "holding_count": 0, "signal_count": 0, "near_count": 0, "last_rt_event": "", "confirm_ticks": 3},
        }
        self.live_snapshots: dict[str, dict[str, Any]] = {}
        self.btc_window: list[tuple[float, float]] = []
        self.btc_5m_chg = 0.0
        self.last_tick_iso = ""
        self.last_error = ""
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self.fast_poll_interval = max(float(fast_poll_interval), 0.5)
        self.ui_active_ttl = max(float(ui_active_ttl), 2.0)
        self.enable_fast_ui_poll = bool(enable_fast_ui_poll)
        self._last_ui_seen_ts: float = 0.0
        self._last_full_poll_ts: float = 0.0
        self._gemini_busy = threading.Event()
        self._last_hourly_gemini_ts: float = self._get_last_ai_decision_ts()
        self._thread: threading.Thread | None = None
        self.deriv_factors = DerivativesFactorCache(
            ttl_sec=300.0,
            history_dir=(None if offline_smoke else (DATA_DIR / "derivatives")),
        )
        self._deriv_refresh_busy = threading.Event()
        self.ws_feed = BinanceRealtimeFeed(
            SYMBOLS,
            on_price_tick=self._on_ws_price_tick,
            on_user_event=self._on_ws_user_event,
            binance_client=(self.live_client if self.live_cfg.is_live_armed else None),
            enable_user_stream=(not offline_smoke and self.live_cfg.is_live_armed),
            enabled=(not offline_smoke),
        )

    def _on_ws_price_tick(self, symbol: str, mid_price: float, bid: float, ask: float) -> None:
        """Update real-time quote map from Binance bookTicker WebSocket (millisecond latency)."""
        now_ts = time.time()
        with self.lock:
            self.live_prices[symbol] = mid_price
            self.last_tick_iso = datetime.now(timezone.utc).isoformat()
            if symbol == "BTCUSDT" and mid_price > 0:
                self.btc_window.append((now_ts, mid_price))
                self.btc_window = [(t, p) for t, p in self.btc_window if now_ts - t <= 300]
                if self.btc_window and self.btc_window[0][1] > 0:
                    self.btc_5m_chg = (mid_price / self.btc_window[0][1]) - 1.0

    def _on_ws_user_event(self, evt: dict[str, Any]) -> None:
        """Wake reconciliation loop immediately when Binance pushes ORDER_TRADE_UPDATE."""
        if evt.get("event_type") == "ORDER_TRADE_UPDATE" and evt.get("status") in ("FILLED", "PARTIALLY_FILLED", "CANCELED", "EXPIRED"):
            self._wake_event.set()

    def _get_last_ai_decision_ts(self) -> float:
        """Return Unix timestamp of most recent non-RT AI committee decision across modes."""
        best = 0.0
        for mode in ("live", "paper"):
            arena = getattr(self, "arenas", {}).get(mode)
            if arena is not None:
                dec = (arena.state or {}).get("last_decision") or {}
                if dec and str(dec.get("ai_status", "")) != "RT_10S_TRIGGER" and dec.get("ts"):
                    try:
                        ts_val = datetime.fromisoformat(str(dec["ts"]).replace("Z", "+00:00")).timestamp()
                        best = max(best, ts_val)
                    except Exception:
                        pass
            ext_p = self.base_state_dir / mode / "external_decision.json"
            if ext_p.exists():
                try:
                    best = max(best, ext_p.stat().st_mtime)
                except Exception:
                    pass
        return best

    def mark_ui_active(self) -> None:
        self._last_ui_seen_ts = time.time()
        self._wake_event.set()

    def is_ui_active(self, now_ts: float | None = None) -> bool:
        if not self.enable_fast_ui_poll:
            return False
        t = now_ts if now_ts is not None else time.time()
        return self._last_ui_seen_ts > 0.0 and (t - self._last_ui_seen_ts) <= self.ui_active_ttl

    def poll_prices_fast(self) -> bool:
        """1-second lightweight quote refresh while dashboard browser tab is active."""
        if self.offline_smoke:
            return False
        try:
            if hasattr(self.public_client, "fetch_fast_market_prices"):
                prices = self.public_client.fetch_fast_market_prices(SYMBOLS)
            else:
                prices = self.public_client.fetch_ticker_prices(SYMBOLS)
            if not prices:
                return False
            now_ts = time.time()
            now_iso = datetime.now(timezone.utc).isoformat()
            with self.lock:
                self.live_prices.update(prices)
                self.last_tick_iso = now_iso
                btc_px = self.live_prices.get("BTCUSDT", 0.0)
                if btc_px > 0:
                    self.btc_window.append((now_ts, btc_px))
                    self.btc_window = [(t, p) for t, p in self.btc_window if now_ts - t <= 300]
                    if self.btc_window and self.btc_window[0][1] > 0:
                        self.btc_5m_chg = (btc_px / self.btc_window[0][1]) - 1.0
            return True
        except Exception:
            return False

    @staticmethod
    def _current_4h_slot(ts_sec: float | None = None) -> int:
        return int((ts_sec if ts_sec is not None else time.time()) // 14400)

    def _init_mode_4h_slot(self, mode: str) -> int:
        arena = self.arenas[mode]
        if int(arena.state.get("cycles", 0)) <= 0:
            return 0
        last_up = str(arena.state.get("last_updated", ""))
        if not last_up:
            return 0
        try:
            dt = datetime.fromisoformat(last_up.replace("Z", "+00:00"))
            return int(dt.timestamp() // 14400)
        except Exception:
            return 0

    def _fetch_4h_base_data(self) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, list[tuple[int, float]]]]:
        closed_k: dict[str, list[dict[str, Any]]] = {}
        forming: dict[str, dict[str, Any]] = {}
        funding: dict[str, list[tuple[int, float]]] = {}
        if self.offline_smoke:
            for sym in SYMBOLS:
                kp = DATA_3YR_DIR / f"klines_{sym}_4h.json"
                fp = DATA_3YR_DIR / f"funding_{sym}.json"
                if kp.exists():
                    raw_k = json.loads(kp.read_text(encoding="utf-8"))[-320:]
                    closed_k[sym] = raw_k[:-1]
                    forming[sym] = dict(raw_k[-1])
                if fp.exists():
                    raw_f = json.loads(fp.read_text(encoding="utf-8"))[-30:]
                    funding[sym] = [(int(x["funding_time"]), float(x["funding_rate"])) for x in raw_f]
            return closed_k, forming, funding

        now_ms = int(time.time() * 1000)
        slot_start_ms = (now_ms // 14_400_000) * 14_400_000
        for sym in SYMBOLS:
            raw_k = self.public_client.fetch_recent_klines(sym, interval="4h", limit=330)
            closed = [k for k in raw_k if int(k["close_time"]) <= now_ms][-320:]
            open_bars = [k for k in raw_k if int(k["close_time"]) > now_ms]
            closed_k[sym] = closed
            if open_bars:
                forming[sym] = dict(open_bars[-1])
            elif closed:
                prev_c = float(closed[-1]["close"])
                forming[sym] = {
                    "open_time": slot_start_ms,
                    "open": prev_c,
                    "high": prev_c,
                    "low": prev_c,
                    "close": prev_c,
                    "volume": 0.0,
                    "close_time": slot_start_ms + 14_399_999,
                }
            funding[sym] = self.public_client.fetch_recent_funding(sym, limit=30)
        return closed_k, forming, funding

    def _attach_deriv_factors(self, snaps: dict[str, dict[str, Any]] | None) -> None:
        if not snaps:
            return
        df_map = self.deriv_factors.get_snapshot()
        if not df_map:
            return
        for sym_k, sn_v in snaps.items():
            if sym_k in df_map:
                sn_v["deriv_factor"] = df_map[sym_k]

    def _build_live_4h_snapshots(self, prices: dict[str, float]) -> dict[str, dict[str, Any]] | None:
        if not self._closed_klines or len(self._closed_klines) < len(SYMBOLS):
            return None
        k_live: dict[str, list[dict[str, Any]]] = {}
        for sym in SYMBOLS:
            closed = self._closed_klines.get(sym) or []
            if len(closed) < 310:
                return None
            bar = dict(self._forming_bars.get(sym) or closed[-1])
            px = float(prices.get(sym, 0.0))
            if px > 0:
                bar["high"] = max(float(bar["high"]), px)
                bar["low"] = min(float(bar["low"]), px)
                bar["close"] = px
            k_live[sym] = list(closed[-319:]) + [bar]
        return compute_market_snapshots(k_live, self._funding_cache)

    def check_and_run_auto_4h(self, cur_slot: int | None = None) -> list[str]:
        """Run automatic 4H bar-close cycle for any active mode whose last cycle is behind cur_slot."""
        slot = cur_slot if cur_slot is not None else self._current_4h_slot()
        executed: list[str] = []
        if not self._closed_klines or len(self._closed_klines) < len(SYMBOLS):
            return executed
        if any(len(self._closed_klines.get(s) or []) < 310 for s in SYMBOLS):
            return executed

        closed_snaps = compute_market_snapshots(self._closed_klines, self._funding_cache)
        self._attach_deriv_factors(closed_snaps)
        now_ts = time.time()
        for mode in ("paper", "live"):
            with self.lock:
                if not self.running[mode]:
                    continue
                if mode == "live" and not self.live_cfg.is_live_armed:
                    continue
                if self._last_auto_4h_slot[mode] >= slot:
                    continue
                if now_ts < self._auto_4h_retry_after.get(mode, 0.0):
                    continue
                arena = self.arenas[mode]
                cfg_m = self.live_cfg if mode == "live" else self.paper_cfg
                cli_m = self.live_client if mode == "live" else None
                try:
                    arena.prepare_digest(closed_snaps, cfg_m, fetch_fng=not self.offline_smoke)
                    ext_path = arena.state_path.parent / "external_decision.json"
                    use_ext = ext_path if (ext_path.exists() and not cfg_m.gemini_api_key) else None
                    _, ctx_4h = self._build_rich_gemini_context(mode, closed_snaps, "AUTO_4H_CYCLE")
                    arena.run_cycle(
                        closed_snaps,
                        cfg_m,
                        client=cli_m,
                        external_decision_path=use_ext,
                        intel_context=ctx_4h,
                        trigger_reason="AUTO_4H_CYCLE",
                    )
                    self._last_auto_4h_slot[mode] = slot
                    self._auto_4h_retry_after[mode] = 0.0
                    self.scan_meta[mode]["auto_4h_count"] = int(self.scan_meta[mode].get("auto_4h_count", 0)) + 1
                    executed.append(mode)
                except Exception as exc:
                    arena.save()
                    self._auto_4h_retry_after[mode] = now_ts + 120.0
                    self.last_error = f"{mode.upper()} 4H 巡检异常: {type(exc).__name__}: {str(exc)[:120]}"
                    if mode == "live":
                        self.notifier.notify_system_alert(
                            "live_4h_error",
                            "CRITICAL",
                            "实盘 4H 自动巡检异常",
                            f"{type(exc).__name__}: {str(exc)[:300]}",
                            self._build_live_account_snapshot_unlocked(),
                        )
        return executed

    def _load_digest_cache(self, mode: str) -> dict[str, Any]:
        for p in (self.base_state_dir / mode / "latest_digest.json", self.base_state_dir / "latest_digest.json"):
            if p.exists():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
        return {}

    def _get_ext_mtime(self, mode: str) -> float:
        p = self.base_state_dir / mode / "external_decision.json"
        if p.exists():
            try:
                return float(p.stat().st_mtime)
            except Exception:
                return 0.0
        return 0.0

    def _sync_live_wallets_locked(
        self,
        target_weights: dict[str, float],
        snaps: dict[str, dict[str, Any]],
        force: bool = False,
    ) -> dict[str, Any] | None:
        if self.offline_smoke or not self.live_cfg.is_live_armed or self.live_client is None:
            return None
        arena = self.arenas["live"]
        gc: V21PortfolioLedger = arena.state["group_c"]
        try:
            rec = gc.sync_live_wallet_split(
                target_weights,
                snaps,
                self.live_client,
                min_interval_sec=1800.0,
                deadband_pct=0.06,
                force=force,
            )
        except Exception as exc:
            self.notifier.notify_system_alert(
                "live_transfer_error",
                "WARNING",
                "现货与合约钱包自动划转失败",
                f"{type(exc).__name__}: {str(exc)[:260]}",
                self._build_live_account_snapshot_unlocked(),
            )
            return None
        if rec is not None:
            arena._append_jsonl("transfers.jsonl", [rec])
        return rec

    def _apply_committee_decision_locked(
        self,
        mode: str,
        val_dec: Any,
        snaps_for_rebalance: dict[str, dict[str, Any]],
        ai_status: str,
        ai_reason: str,
        ai_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arena = self.arenas[mode]
        arena.reload_if_changed()
        gc: V21PortfolioLedger = arena.state["group_c"]
        gb: V21PortfolioLedger = arena.state["group_b"]
        ga = arena.state["group_a"]
        is_live = mode == "live" and self.live_cfg.is_live_armed
        cli_m = self.live_client if is_live else None
        trades_log: list[dict[str, Any]] = []

        filters = None
        if gc.pending_fut_orders or gc.pending_grid_orders:
            filters = cli_m.fetch_exchange_filters(SYMBOLS) if (is_live and cli_m is not None) else None
            gc.enforce_pending_budget(val_dec.target_weights, snaps_for_rebalance, is_live, cli_m, filters)
        gc._rebalance_cash(val_dec.target_weights, snaps_for_rebalance)
        if is_live:
            self._sync_live_wallets_locked(
                val_dec.target_weights,
                snaps_for_rebalance,
                force=(val_dec.macro_override == "RISK_OFF"),
            )
        if val_dec.macro_override == "RISK_OFF" and (gc.fut_positions or gc.grid_positions or gc.pending_fut_orders):
            if filters is None and is_live and cli_m is not None:
                filters = cli_m.fetch_exchange_filters(SYMBOLS)
            gc.cancel_all_pending_fut_orders("MACRO_RISK_OFF", is_live, cli_m, filters, snaps_for_rebalance)
            for sym in list(gc.fut_positions.keys()):
                side = gc.fut_positions[sym]["side"]
                gc._close_fut("FUTURES_TREND", gc.fut_positions, sym, snaps_for_rebalance[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), "MACRO_RISK_OFF", False, is_live, cli_m, filters, trades_log)
            for sym in list(gc.grid_positions.keys()):
                side = gc.grid_positions[sym]["side"]
                gc._close_fut("RANGE_GRID", gc.grid_positions, sym, snaps_for_rebalance[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), "MACRO_RISK_OFF", False, is_live, cli_m, filters, trades_log)
            gc._rebalance_cash(val_dec.target_weights, snaps_for_rebalance)

        in_tok = int((ai_meta or {}).get("prompt_tokens", 0) or 0)
        out_tok = int((ai_meta or {}).get("output_tokens", 0) or 0)
        cost_usd = float((ai_meta or {}).get("cost_usd", 0.0) or 0.0)
        gc.prompt_tokens += in_tok
        gc.output_tokens += out_tok
        gc.ai_cost_usd += cost_usd

        eq_a = (
            float(ga.get("cash", 70.0)) + float(ga.get("btc_qty", 0.0)) * float(snaps_for_rebalance["BTCUSDT"]["close"])
            if ga.get("initialized")
            else float(ga.get("initial_capital", INITIAL_CAPITAL_USDT))
        )
        eq_b = gb.total_equity(snaps_for_rebalance)
        eq_c = gc.total_equity(snaps_for_rebalance)
        now_iso = datetime.now(timezone.utc).isoformat()
        dec_record = {
            "ts": now_iso,
            "cycle": arena.state["cycles"],
            "mode": "LIVE" if is_live else "PAPER",
            "ai_status": ai_status,
            "ai_reason": ai_reason,
            "prompt_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": cost_usd,
            "regime": val_dec.regime_assessment,
            "macro_override": val_dec.macro_override,
            "weights": val_dec.target_weights,
            "blacklist": val_dec.blacklist,
            "confidence": val_dec.confidence,
            "reasoning": val_dec.reasoning_summary,
            "clamped_notes": val_dec.clamped_notes,
            "eq_a": round(eq_a, 2),
            "eq_b": round(eq_b, 2),
            "eq_c": round(eq_c, 2),
        }
        arena.state["last_decision"] = dec_record
        arena.state["last_updated"] = now_iso
        arena._append_jsonl("trades.jsonl", trades_log)
        arena._append_jsonl("decisions.jsonl", [dec_record])
        arena.save()
        return dec_record

    def _sync_external_decision_locked(self, mode: str, snaps_for_rebalance: dict[str, dict[str, Any]]) -> bool:
        ext_path = self.base_state_dir / mode / "external_decision.json"
        cfg_m = self.live_cfg if mode == "live" else self.paper_cfg
        if not ext_path.exists() or cfg_m.gemini_api_key:
            return False
        cur_mtime = self._get_ext_mtime(mode)
        if cur_mtime <= self._last_ext_mtime.get(mode, 0.0) + 1e-6:
            return False

        raw_dec = parse_committee_json(ext_path.read_text(encoding="utf-8"))
        val_dec = validate_committee_decision(raw_dec)
        self._apply_committee_decision_locked(
            mode,
            val_dec,
            snaps_for_rebalance,
            "AGENT_CHAIR",
            "external_decision.json (热更新调仓)",
        )
        self._last_ext_mtime[mode] = cur_mtime
        return True

    def _build_rich_gemini_context(
        self,
        primary_mode: str,
        snaps: dict[str, dict[str, Any]],
        trigger_reason: str,
        trigger_event: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Assemble full institutional portfolio, previous decision & 2H intel summary for Gemini."""
        arena_p = self.arenas[primary_mode]
        gc_p: V21PortfolioLedger = arena_p.state["group_c"]
        prices_map = {s: float(self.live_prices.get(s) or snaps[s]["close"]) for s in SYMBOLS if s in snaps}
        eq_now = gc_p.total_equity(snaps)
        init_cap = max(float(gc_p.initial_capital), 1.0)
        peak_eq = max(float(gc_p.risk_state.peak_equity), eq_now, 1.0)
        dd_pct = ((eq_now / peak_eq) - 1.0) * 100.0
        open_detail = _extract_open_positions(
            gc_p,
            prices_map,
            live_snapshots=snaps,
            digest_cache=self.digest_caches.get(primary_mode),
        )
        gross_exp = sum(float(x.get("notional", 0.0) or 0.0) for x in open_detail)
        cash_free = gc_p.defense_cash + gc_p.fut_cash + gc_p.grid_cash

        portfolio_summary: dict[str, Any] = {
            "mode": primary_mode.upper(),
            "equity": round(eq_now, 2),
            "initial_capital": round(init_cap, 2),
            "total_return_pct": round(((eq_now / init_cap) - 1.0) * 100.0, 2),
            "drawdown_from_peak_pct": round(dd_pct, 2),
            "realized_pnl": round(gc_p.realized_pnl, 2),
            "fees_paid": round(gc_p.fees_paid, 2),
            "ai_cost_usd": round(gc_p.ai_cost_usd, 4),
            "defense_cash": round(gc_p.defense_cash, 2),
            "fut_cash": round(gc_p.fut_cash, 2),
            "grid_cash": round(gc_p.grid_cash, 2),
            "gross_exposure_usdt": round(gross_exp, 2),
            "gross_leverage": round(gross_exp / max(eq_now, 1.0), 2),
            "usdt_buffer_pct": round(cash_free / max(eq_now, 1.0) * 100.0, 1),
            "open_spot": list(gc_p.spot_positions.keys()),
            "open_fut": {k: ("L" if v["side"] == 1 else "S") for k, v in gc_p.fut_positions.items()},
            "open_grid": {k: ("L" if v["side"] == 1 else "S") for k, v in gc_p.grid_positions.items()},
            "open_positions_detail": open_detail,
        }
        if primary_mode == "live":
            portfolio_summary["stop_audit"] = {
                "ok": self.last_stop_audit.get("ok"),
                "checked": self.last_stop_audit.get("checked", 0),
                "repaired_count": len(self.last_stop_audit.get("repaired") or []),
            }
            if self.binance_real_wallet.get("synced"):
                portfolio_summary["real_wallet"] = {
                    k: self.binance_real_wallet.get(k)
                    for k in ("spot_usdt", "futures_wallet_usdt", "real_total_equity", "drift_usdt")
                }

        # Previous non-RT committee decision + recent history
        raw_decs = _read_jsonl(arena_p.logs_dir / "decisions.jsonl", limit=20)
        non_rt = [d for d in raw_decs if str(d.get("ai_status") or "") != "RT_10S_TRIGGER"]
        last_dec = non_rt[-1] if non_rt else (arena_p.state.get("last_decision") or {})
        prev_dec_obj: dict[str, Any] | None = None
        if isinstance(last_dec, dict) and last_dec:
            mins_ago = None
            if last_dec.get("ts"):
                try:
                    t_d = datetime.fromisoformat(str(last_dec["ts"]).replace("Z", "+00:00")).timestamp()
                    mins_ago = round(max(time.time() - t_d, 0.0) / 60.0, 1)
                except Exception:
                    mins_ago = None
            prev_dec_obj = {
                "ts": last_dec.get("ts"),
                "minutes_ago": mins_ago,
                "ai_status": last_dec.get("ai_status"),
                "regime": last_dec.get("regime"),
                "macro_override": last_dec.get("macro_override"),
                "weights": last_dec.get("weights"),
                "blacklist": last_dec.get("blacklist"),
                "confidence": last_dec.get("confidence"),
                "reasoning": last_dec.get("reasoning"),
            }
        recent_decs_brief = [
            {
                "ts": d.get("ts"),
                "regime": d.get("regime"),
                "macro_override": d.get("macro_override"),
                "weights": d.get("weights"),
                "ai_status": d.get("ai_status"),
            }
            for d in reversed(non_rt[-3:])
        ]

        # Strategy 4H signal scan meta
        sm_p = self.scan_meta.get(primary_mode) or {}
        per_coin_raw = sm_p.get("per_coin") or {}
        active_sigs = {
            s: {"status": v.get("status"), "detail": v.get("detail")}
            for s, v in per_coin_raw.items()
            if str(v.get("status") or "IDLE") != "IDLE"
        }
        strategy_signals = {
            "holding_count": int(sm_p.get("holding_count", 0)),
            "signal_count": int(sm_p.get("signal_count", 0)),
            "near_count": int(sm_p.get("near_count", 0)),
            "non_idle_coins": active_sigs,
        }

        # Merge disk intel log (last 60) + memory deque so 2H aggregation sees repeated pairs
        disk_events = _read_jsonl(self.base_logs_dir / "live" / "intel_events.jsonl", limit=60)
        mem_events = list(self.intel_monitor.recent_events)
        seen_keys: set[tuple[str, str]] = set()
        merged_events: list[dict[str, Any]] = []
        for ev in mem_events + list(reversed(disk_events)):
            key = (str(ev.get("ts") or ""), str(ev.get("title") or ""))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged_events.append(ev)

        macro_st = self.macro_calendar.get_status_payload() or {}
        intel_context: dict[str, Any] = {
            "trigger_reason": trigger_reason,
            "btc_5m_chg_pct": round(self.btc_5m_chg * 100.0, 2),
            "macro_calendar": {
                "in_danger_window": macro_st.get("in_danger_window", False),
                "next_event": macro_st.get("next_event"),
                "upcoming_events": (macro_st.get("upcoming_events") or [])[:3],
            },
            "previous_decision": prev_dec_obj,
            "recent_decisions_brief": recent_decs_brief,
            "strategy_signals": strategy_signals,
            "intel_summary": summarize_intel_events(merged_events, window_hours=2.0),
            "trigger_event": trigger_event,
        }
        return portfolio_summary, intel_context

    def run_gemini_committee_now(
        self,
        trigger_reason: str = "HOURLY_SCHEDULE",
        trigger_event: dict[str, Any] | None = None,
        gemini_transport: Any = None,
    ) -> tuple[bool, dict[str, Any]]:
        """Execute Google AI Studio Gemini Committee evaluation and hot-apply to active portfolios."""
        if not self.live_cfg.gemini_api_key and gemini_transport is None:
            return False, {"ok": False, "error": "未配置 GEMINI_API_KEY"}
        if self._gemini_busy.is_set():
            return False, {"ok": False, "error": "Gemini 研判正在执行中"}
        self._gemini_busy.set()
        try:
            with self.lock:
                primary_mode = "live" if (self.running.get("live") and self.live_cfg.is_live_armed) else "paper"
                snaps = dict(self.live_snapshots) if self.live_snapshots else (self._build_live_4h_snapshots(self.live_prices) or {})
                if not snaps or "BTCUSDT" not in snaps:
                    return False, {"ok": False, "error": "4H 行情快照尚未就绪"}
                portfolio_summary, intel_context = self._build_rich_gemini_context(
                    primary_mode,
                    snaps,
                    trigger_reason,
                    trigger_event=trigger_event,
                )

            fng = (
                fetch_fear_and_greed()
                if (not self.offline_smoke and gemini_transport is None and self.live_cfg.enable_news_feed)
                else None
            )
            digest = build_market_digest(snaps, portfolio_summary, fng)
            raw_dec, ai_meta = consult_gemini_committee(
                digest,
                self.live_cfg,
                transport=gemini_transport,
                intel_context=intel_context,
                trigger_reason=trigger_reason,
            )
            if ai_meta.get("status") != "OK":
                return False, {"ok": False, "error": ai_meta.get("reason", "Gemini 调用失败"), "ai_meta": ai_meta}

            val_dec = validate_committee_decision(raw_dec)
            with self.lock:
                primary_gc: V21PortfolioLedger = self.arenas[primary_mode].state["group_c"]
                open_sides = [int(p.get("side", 0)) for p in primary_gc.fut_positions.values()] + [
                    int(p.get("side", 0)) for p in primary_gc.grid_positions.values()
                ]
                trig_bias = str((trigger_event or {}).get("bias") or "")
                trig_title_low = str((trigger_event or {}).get("title") or "").lower()
                is_outage = any(k in trig_title_low for k in ("depeg", "insolv", "halt", "withdraw", "outage", "binance down"))
                in_danger = bool(((intel_context.get("macro_calendar") or {}).get("in_danger_window")))
                val_dec = guard_committee_decision(
                    val_dec,
                    open_position_sides=open_sides,
                    prev_decision=self.arenas[primary_mode].state.get("last_decision"),
                    trigger_bias=trig_bias,
                    is_exchange_outage=is_outage,
                    in_macro_danger_window=in_danger,
                )
                snaps_apply = dict(self.live_snapshots) if self.live_snapshots else snaps
                target_modes = [
                    m for m in ("live", "paper")
                    if self.running.get(m) and (m != "live" or self.live_cfg.is_live_armed)
                ] or [primary_mode]
                dec_out: dict[str, Any] = {}
                for m in target_modes:
                    meta_m = ai_meta if m == primary_mode else None
                    model_lbl = str(ai_meta.get("reason") or ai_meta.get("model_used") or self.live_cfg.gemini_model)
                    rec = self._apply_committee_decision_locked(
                        m,
                        val_dec,
                        snaps_apply,
                        "GEMINI_AUTO",
                        f"{trigger_reason} ({model_lbl})",
                        ai_meta=meta_m,
                    )
                    if m == primary_mode or not dec_out:
                        dec_out = rec
                    try:
                        dpath = self.arenas[m].state_path.parent / "latest_digest.json"
                        dpath.parent.mkdir(parents=True, exist_ok=True)
                        dpath.write_text(json.dumps(digest, ensure_ascii=False, indent=2), encoding="utf-8")
                    except Exception:
                        pass
                self._last_hourly_gemini_ts = time.time()
            return True, {"ok": True, "decision": dec_out, "ai_meta": ai_meta}
        finally:
            self._gemini_busy.clear()

    def _on_intel_gemini_wakeup(self, event_dict: dict[str, Any]) -> tuple[bool, str]:
        cat = str(event_dict.get("category") or "INTEL")
        ok, res = self.run_gemini_committee_now(
            trigger_reason=f"INTEL:{cat}",
            trigger_event={
                "ts": event_dict.get("ts"),
                "category": cat,
                "symbol": event_dict.get("symbol"),
                "title": event_dict.get("title"),
                "bias": event_dict.get("bias"),
                "amount_usd": event_dict.get("amount_usd"),
            },
        )
        if ok:
            mdl = (res.get("ai_meta") or {}).get("model_used", self.live_cfg.gemini_model)
            return True, f"Gemini 紧急研判完成 ({mdl})"
        return False, str(res.get("error", "Gemini 调用失败"))

    def sync_external_decision_if_changed(self, mode: str, snaps_for_rebalance: dict[str, dict[str, Any]]) -> bool:
        """Hot-reload external_decision.json and immediately rebalance target bucket weights."""
        with self.lock:
            return self._sync_external_decision_locked(mode, snaps_for_rebalance)

    def _build_live_account_snapshot_unlocked(self) -> dict[str, Any]:
        """Build live Group-C account summary without acquiring self.lock (safe inside trade hooks)."""
        live_arena = self.arenas["live"]
        gc: V21PortfolioLedger = live_arena.state["group_c"]
        prices = dict(self.live_prices)
        price_snaps = {s: {"close": float(prices.get(s, 0.0))} for s in SYMBOLS}
        eq = gc.total_equity(price_snaps)
        init_cap = float(gc.initial_capital)
        tot_pnl = eq - init_cap
        tot_pct = ((eq / init_cap) - 1.0) * 100.0 if init_cap > 0 else 0.0
        open_pos = _extract_open_positions(
            gc,
            prices,
            live_snapshots=self.live_snapshots or None,
            digest_cache=self.digest_caches.get("live"),
        )
        win_rate = (gc.wins_count / gc.trades_count) * 100.0 if gc.trades_count > 0 else 0.0
        return {
            "equity": round(eq, 2),
            "cny_estimate": round(eq * 7.20, 2),
            "initial_capital": round(init_cap, 2),
            "total_profit_usdt": round(tot_pnl, 2),
            "total_profit_pct": round(tot_pct, 2),
            "realized_pnl": round(gc.realized_pnl, 2),
            "trades_count": gc.trades_count,
            "wins_count": gc.wins_count,
            "win_rate": round(win_rate, 1),
            "open_positions": open_pos,
        }

    def _on_live_trades_logged(self, rows: list[dict[str, Any]]) -> None:
        if self.offline_smoke or not self.live_cfg.is_live_armed:
            return
        gc_name = self.arenas["live"].state["group_c"].name
        matched = [r for r in rows if r.get("group") == gc_name]
        if not matched:
            return
        acct = self._build_live_account_snapshot_unlocked()
        for row in matched:
            self.notifier.notify_trade_closed(row, acct, async_send=True)

    def _on_live_position_opened(self, trade: dict[str, Any]) -> None:
        if self.offline_smoke or not self.live_cfg.is_live_armed:
            return
        gc_name = self.arenas["live"].state["group_c"].name
        if trade.get("group") != gc_name:
            return
        acct = self._build_live_account_snapshot_unlocked()
        self.notifier.notify_trade_opened(trade, acct, async_send=True)

    def _on_critical_intel_event(self, event: dict[str, Any], ai_woken: bool) -> None:
        # User receives only service-health & open/close trade emails; intel/news stay on dashboard + AI wakeup only.
        return

    def send_test_email(self) -> tuple[bool, dict[str, Any]]:
        with self.lock:
            acct = self._build_live_account_snapshot_unlocked()
        ok, msg = self.notifier.send_test_email(acct)
        return ok, {"ok": ok, "message": msg, "email_to": self.notifier.cfg.alert_email_to}

    def _load_daily_report_date(self) -> str:
        if self._daily_report_state_path.exists():
            try:
                data = json.loads(self._daily_report_state_path.read_text(encoding="utf-8"))
                return str(data.get("last_sent_date", ""))
            except Exception:
                return ""
        return ""

    def _save_daily_report_date(self, date_str: str) -> None:
        try:
            self._daily_report_state_path.parent.mkdir(parents=True, exist_ok=True)
            self._daily_report_state_path.write_text(
                json.dumps({"last_sent_date": date_str, "updated_at": datetime.now(timezone.utc).isoformat()}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def run_stop_audit_now(self) -> dict[str, Any]:
        """Audit live open positions against Binance protective stop orders and repair any missing."""
        if not self.live_cfg.is_live_armed or self.live_client is None:
            return {"ts": "", "checked": 0, "repaired": [], "errors": [], "ok": True}
        with self.lock:
            arena = self.arenas["live"]
            gc: V21PortfolioLedger = arena.state["group_c"]
            filters = self.live_client.fetch_exchange_filters(SYMBOLS)
            res = gc.audit_and_repair_live_stops(self.live_client, filters)
            self.last_stop_audit = res
            self._last_stop_audit_ts = time.time()
            if res.get("repaired") or res.get("cleared"):
                arena.state["last_updated"] = datetime.now(timezone.utc).isoformat()
                arena.save()
            acct = self._build_live_account_snapshot_unlocked() if (res.get("repaired") or res.get("errors")) else None
        if res.get("repaired") or res.get("errors"):
            detail_parts: list[str] = []
            if res.get("repaired"):
                detail_parts.append("自动补挂保护单: " + ", ".join(f"{r['symbol']}({r['action']})" for r in res["repaired"]))
            if res.get("errors"):
                detail_parts.append("修复/检查报错: " + "; ".join(res["errors"]))
            self.notifier.notify_system_alert(
                "stop_audit_repair",
                "CRITICAL",
                "防裸奔巡检发现保护单缺失并触发自动处理",
                " | ".join(detail_parts),
                acct,
            )
        return res

    def reconcile_real_wallet_now(self) -> dict[str, Any]:
        """Fetch real Binance Spot + Futures wallet balances and check drift vs Group-C ledger."""
        if not self.live_cfg.is_live_armed or self.live_client is None:
            return {"synced": False}
        with self.lock:
            arena = self.arenas["live"]
            gc: V21PortfolioLedger = arena.state["group_c"]
            prices = dict(self.live_prices)
            fut_pos = dict(gc.fut_positions)
            grid_pos = dict(gc.grid_positions)
            price_snaps = {s: {"close": float(prices.get(s, 0.0))} for s in SYMBOLS}
            ledger_eq = gc.total_equity(price_snaps)

        spot_bal = self.live_client.get_spot_balances()
        fut_bal = self.live_client.get_futures_usdt_balance()
        spot_usdt = float(spot_bal.get("USDT", 0.0))
        # Value EVERY spot asset (Earn LD* wrappers and dust included) so the reconciled total
        # matches Binance's own "总资产". Tracked spot_positions are exchange balances already,
        # therefore they must not be added on top or they would be double counted.
        other_assets = {
            str(asset).strip().upper(): float(qty or 0.0)
            for asset, qty in (spot_bal or {}).items()
            if str(asset).strip().upper() != "USDT" and abs(float(qty or 0.0)) > 0.0
        }
        spot_other_eq = 0.0
        if other_assets:
            price_fn = getattr(self.live_client, "get_spot_asset_prices", None)
            if callable(price_fn):
                try:
                    asset_px = price_fn(sorted(other_assets)) or {}
                except Exception:
                    asset_px = {}
                spot_other_eq = sum(
                    qty * float(asset_px.get(asset, 0.0) or 0.0) for asset, qty in other_assets.items()
                )
        spot_real_eq = spot_usdt + spot_other_eq

        fut_wallet = float(fut_bal.get("total_wallet_usdt", 0.0))
        fut_avail = float(fut_bal.get("available_usdt", 0.0))
        fut_unr = fut_bal.get("unrealized_pnl")
        if fut_unr is None:
            fut_unr = sum(
                int(p["side"]) * float(p["qty"]) * (float(prices.get(s, p["entry_price"])) - float(p["entry_price"]))
                for pdict in (fut_pos, grid_pos)
                for s, p in pdict.items()
            )
        real_total = spot_real_eq + max(fut_wallet + float(fut_unr), 0.0)
        drift = real_total - ledger_eq
        payload = {
            "synced": True,
            "last_sync_iso": datetime.now(timezone.utc).isoformat(),
            "spot_usdt": round(spot_usdt, 2),
            "spot_other_eq": round(spot_other_eq, 2),
            "spot_real_eq": round(spot_real_eq, 2),
            "futures_wallet_usdt": round(fut_wallet, 2),
            "futures_avail_usdt": round(fut_avail, 2),
            "futures_unr_pnl": round(float(fut_unr), 4),
            "real_total_equity": round(real_total, 2),
            "ledger_equity": round(ledger_eq, 2),
            "drift_usdt": round(drift, 2),
        }
        with self.lock:
            self.binance_real_wallet = payload
            self._last_wallet_reconcile_ts = time.time()
            acct = self._build_live_account_snapshot_unlocked() if abs(drift) >= 5.0 else None
        if abs(drift) >= 5.0:
            self.notifier.notify_system_alert(
                "wallet_drift",
                "WARNING",
                f"实盘账本与币安钱包净值偏差 {drift:+.2f} U",
                f"币安真实总净值 {real_total:.2f} U vs 策略账本 {ledger_eq:.2f} U（请核查是否有外部划转、手动平仓或未同步扣费）。",
                acct,
            )
        return payload

    def check_and_send_daily_heartbeat(
        self,
        now_bjt: datetime | None = None,
        force: bool = False,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send 21:00 BJT LIVE daily heartbeat digest email once per Beijing calendar day."""
        if not force and (self.offline_smoke or not self.running.get("live") or not self.live_cfg.is_live_armed):
            return False, "实盘未运行"
        cur_bjt = (now_bjt or datetime.now(_BJT)).astimezone(_BJT)
        today_str = cur_bjt.strftime("%Y-%m-%d")
        if not force:
            if cur_bjt.hour != 21:
                return False, "未到 21:00 日报窗口"
            if today_str == self._last_daily_report_date:
                return False, "今日心跳日报已发送"

        with self.lock:
            acct = self._build_live_account_snapshot_unlocked()
            arena = self.arenas["live"]
            gc: V21PortfolioLedger = arena.state["group_c"]
            trades = _read_jsonl(arena.logs_dir / "trades.jsonl", limit=100)
            persisted_eq = _read_jsonl(arena.logs_dir / "equity_history.jsonl", limit=2000)
            cal = _build_daily_pnl_calendar(persisted_eq, trades, gc.initial_capital, acct["equity"], gc.name, cur_bjt)
            daily_info = (cal.get("days") or {}).get(today_str)
            real_w = dict(self.binance_real_wallet)
            stop_a = dict(self.last_stop_audit)
        intel_sum = self.intel_monitor.get_status_payload()
        macro_st = self.macro_calendar.get_status_payload()
        ok, msg = self.notifier.send_daily_heartbeat_report(
            acct,
            real_wallet=real_w,
            intel_summary=intel_sum,
            macro_status=macro_st,
            stop_audit=stop_a,
            daily_pnl=daily_info,
            async_send=async_send,
        )
        if ok:
            self._last_daily_report_date = today_str
            self._save_daily_report_date(today_str)
        return ok, msg

    def _engine_status_dict(self) -> dict[str, Any]:
        return {
            "paper_running": self.running["paper"],
            "live_running": self.running["live"],
            "live_keys_configured": bool(self.live_cfg.binance_api_key and self.live_cfg.binance_api_secret),
            "live_armed": self.live_cfg.is_live_armed,
        }

    def poll_once(self) -> None:
        try:
            now_ts = time.time()
            cur_slot = self._current_4h_slot(now_ts)
            r24h_map: dict[str, float] = {}
            if self.offline_smoke:
                prices = dict(self.live_prices)
            elif (
                hasattr(self.public_client, "fetch_live_market_tickers")
                and (
                    not self.live_r24h
                    or (now_ts - self._last_r24h_ts) >= self.r24h_refresh_interval
                    or not hasattr(self.public_client, "fetch_fast_market_prices")
                )
            ):
                prices, r24h_map = self.public_client.fetch_live_market_tickers(SYMBOLS)
                if r24h_map:
                    self._last_r24h_ts = now_ts
            elif hasattr(self.public_client, "fetch_fast_market_prices"):
                prices = self.public_client.fetch_fast_market_prices(SYMBOLS)
            else:
                prices = self.public_client.fetch_ticker_prices(SYMBOLS)

            need_4h = False
            with self.lock:
                if not self._closed_klines:
                    need_4h = True
                elif not self.offline_smoke:
                    if cur_slot > self._last_4h_slot_fetched and (now_ts % 14400) >= 15.0:
                        need_4h = True
                    elif any(
                        self.running[m] and (m == "paper" or self.live_cfg.is_live_armed) and self._last_auto_4h_slot[m] < cur_slot
                        for m in ("paper", "live")
                    ):
                        need_4h = True

            if need_4h:
                closed_k, forming, funding = self._fetch_4h_base_data()
                with self.lock:
                    if closed_k:
                        self._closed_klines = closed_k
                        self._forming_bars = forming
                        self._funding_cache = funding
                        self._last_4h_slot_fetched = cur_slot
                        for s, ks in closed_k.items():
                            if ks:
                                self.sparklines[s] = [float(k["close"]) for k in ks[-24:]]
                                if self.offline_smoke and self.live_prices.get(s, 0.0) <= 0:
                                    self.live_prices[s] = float(ks[-1]["close"])

            if not self.offline_smoke:
                self.check_and_run_auto_4h(cur_slot)
                if not self._deriv_refresh_busy.is_set():
                    def _bg_refresh_deriv() -> None:
                        self._deriv_refresh_busy.set()
                        try:
                            snaps_for_deriv = self.live_snapshots or (
                                compute_market_snapshots(self._closed_klines, self._funding_cache)
                                if self._closed_klines and len(self._closed_klines) >= len(SYMBOLS)
                                else None
                            )
                            self.deriv_factors.refresh_universe(
                                self.public_client,
                                SYMBOLS,
                                snapshots=snaps_for_deriv,
                            )
                        except Exception:
                            pass
                        finally:
                            self._deriv_refresh_busy.clear()

                    threading.Thread(target=_bg_refresh_deriv, name="deriv-factors-bg", daemon=True).start()

            mode_errors: list[str] = []
            with self.lock:
                if not self.offline_smoke:
                    self.live_prices.update(prices)
                    if r24h_map:
                        self.live_r24h.update(r24h_map)
                self.digest_caches["paper"] = self._load_digest_cache("paper")
                self.digest_caches["live"] = self._load_digest_cache("live")
                now_iso = datetime.now(timezone.utc).isoformat()
                live_snaps = self._build_live_4h_snapshots(self.live_prices)
                if live_snaps is not None:
                    self._attach_deriv_factors(live_snaps)
                    self.live_snapshots = live_snaps

                for mode in ("paper", "live"):
                    try:
                        arena = self.arenas[mode]
                        arena.reload_if_changed()
                        if not self.running[mode]:
                            continue
                        if mode == "live" and not self.live_cfg.is_live_armed:
                            continue
                        if self.offline_smoke:
                            price_snaps = {s: {"close": self.live_prices[s]} for s in SYMBOLS}
                            ga = arena.state["group_a"]
                            eq_a = (
                                float(ga.get("cash", 70.0)) + float(ga.get("btc_qty", 0.0)) * self.live_prices.get("BTCUSDT", 0.0)
                                if ga.get("initialized")
                                else float(ga.get("initial_capital", INITIAL_CAPITAL_USDT))
                            )
                            eq_b = arena.state["group_b"].total_equity(price_snaps)
                            eq_c = arena.state["group_c"].total_equity(price_snaps)
                            if live_snaps is not None:
                                diag = diagnose_4h_signals(live_snaps, arena.state["group_c"], arena._decision_for_c())
                                per_c = diag["per_coin"]
                                sm = self.scan_meta[mode]
                                sm["scan_count"] = int(sm.get("scan_count", 0)) + 1
                                sm["last_scan_iso"] = now_iso
                                sm["per_coin"] = per_c
                                sm["holding_count"] = sum(1 for v in per_c.values() if v["status"].startswith("HOLDING"))
                                sm["signal_count"] = sum(1 for v in per_c.values() if v["status"].startswith(("SIGNAL", "CONFIRMING")))
                                sm["near_count"] = sum(1 for v in per_c.values() if v["status"] == "NEAR")
                        else:
                            price_snaps_m = {s: {"close": self.live_prices[s]} for s in SYMBOLS}
                            self._sync_external_decision_locked(mode, live_snaps or price_snaps_m)
                            cfg_m = self.live_cfg if mode == "live" else self.paper_cfg
                            cli_m = self.live_client if mode == "live" else None
                            res = arena.watch_tick(
                                self.live_prices,
                                cfg_m,
                                client=cli_m,
                                write_dashboard=(mode == "paper" or self.running["live"]),
                                live_snapshots=live_snaps,
                                rt_tracker=self._rt_trackers[mode],
                                confirm_ticks=3,
                                reentry_cooldown_sec=1800.0,
                            )
                            eq_a, eq_b, eq_c = res["eq_a"], res["eq_b"], res["eq_c"]
                            ssum = res.get("scan_summary") or {}
                            sm = self.scan_meta[mode]
                            sm["scan_count"] = int(sm.get("scan_count", 0)) + 1
                            sm["last_scan_iso"] = now_iso
                            sm["per_coin"] = ssum.get("per_coin") or {}
                            sm["holding_count"] = int(ssum.get("holding_count", 0))
                            sm["signal_count"] = int(ssum.get("signal_count", 0))
                            sm["near_count"] = int(ssum.get("near_count", 0))
                            rt_evs = ssum.get("rt_events") or []
                            if rt_evs:
                                sm["rt_triggers_count"] = int(sm.get("rt_triggers_count", 0)) + len(rt_evs)
                                sm["last_rt_event"] = ", ".join(rt_evs)
                            if mode == "live":
                                if res.get("cb_triggered") or res.get("kill_switch"):
                                    self.notifier.notify_system_alert(
                                        "live_risk_halt",
                                        "CRITICAL",
                                        "实盘触发风控熔断或紧急停机",
                                        f"触发事件: {res.get('events')}",
                                        self._build_live_account_snapshot_unlocked(),
                                    )
                                gc_live: V21PortfolioLedger = arena.state["group_c"]
                                for sym_p, pos_p in list(gc_live.fut_positions.items()) + list(gc_live.grid_positions.items()) + list(gc_live.spot_positions.items()):
                                    err_txt = str(pos_p.get("stop_order_error") or pos_p.get("tp_order_error") or "").strip()
                                    if err_txt:
                                        self.notifier.notify_system_alert(
                                            f"protective_order:{sym_p}",
                                            "CRITICAL",
                                            f"{sym_p} 币安保护单挂单失败",
                                            err_txt,
                                            self._build_live_account_snapshot_unlocked(),
                                        )
                        pt = {"ts": now_iso, "eq_a": round(eq_a, 2), "eq_b": round(eq_b, 2), "eq_c": round(eq_c, 2)}
                        self.tick_history[mode].append(pt)
                        if not self.offline_smoke:
                            now_mono = time.time()
                            prev_t, prev_eq = self._last_persisted_eq.get(mode, (0.0, -9999.0))
                            if (now_mono - prev_t >= 300.0) or abs(eq_c - prev_eq) >= 0.02:
                                arena._append_jsonl("equity_history.jsonl", [pt])
                                self._last_persisted_eq[mode] = (now_mono, eq_c)
                    except Exception as exc:
                        mode_errors.append(f"{mode.upper()}: {type(exc).__name__}: {str(exc)[:110]}")
                        if mode == "live":
                            self._consecutive_live_poll_errors += 1
                            if self._consecutive_live_poll_errors >= 3:
                                self.notifier.notify_system_alert(
                                    "live_poll_error",
                                    "CRITICAL",
                                    "实盘 10 秒扫盘执行异常",
                                    f"连续 {self._consecutive_live_poll_errors} 次失败 · {type(exc).__name__}: {str(exc)[:280]}",
                                    self._build_live_account_snapshot_unlocked(),
                                )
                    else:
                        if mode == "live":
                            self._consecutive_live_poll_errors = 0

                btc_px = self.live_prices.get("BTCUSDT", 0.0)
                if btc_px > 0:
                    self.btc_window.append((now_ts, btc_px))
                    self.btc_window = [(t, p) for t, p in self.btc_window if now_ts - t <= 300]
                    if self.btc_window and self.btc_window[0][1] > 0:
                        self.btc_5m_chg = (btc_px / self.btc_window[0][1]) - 1.0

                self.last_tick_iso = now_iso
                if mode_errors:
                    self.last_error = " | ".join(mode_errors)
                elif self._auto_4h_retry_after.get("live", 0.0) <= now_ts and self._auto_4h_retry_after.get("paper", 0.0) <= now_ts:
                    self.last_error = ""
                    self._consecutive_poll_errors = 0
                    # Only announce recovery after every alert has been silent for the quiet
                    # window; a still-firing alert keeps its key fresh and blocks this call.
                    # The notifier persists its own cooldown, so restarts cannot re-send.
                    self.notifier.maybe_send_recovery(self._build_live_account_snapshot_unlocked())

            if not self.offline_smoke and self.running.get("live") and self.live_cfg.is_live_armed:
                if now_ts - self._last_stop_audit_ts >= 300.0:
                    try:
                        self.run_stop_audit_now()
                    except Exception:
                        pass
                if now_ts - self._last_wallet_reconcile_ts >= 60.0:
                    try:
                        self.reconcile_real_wallet_now()
                    except Exception:
                        pass
                try:
                    self.check_and_send_daily_heartbeat()
                except Exception:
                    pass
            if not self.offline_smoke and self.live_cfg.gemini_api_key and not self._gemini_busy.is_set():
                last_ai = max(self._last_hourly_gemini_ts, self._get_last_ai_decision_ts())
                if (now_ts - last_ai) >= 3600.0 and self.live_snapshots:
                    threading.Thread(
                        target=self.run_gemini_committee_now,
                        kwargs={"trigger_reason": "HOURLY_SCHEDULE"},
                        daemon=True,
                    ).start()
        except Exception as exc:
            with self.lock:
                self.last_error = f"{type(exc).__name__}: {str(exc)[:140]}"
                self._consecutive_poll_errors += 1
                err_cnt = self._consecutive_poll_errors
                if err_cnt >= 2:
                    self.notifier.notify_system_alert(
                        "market_poll_error",
                        "WARNING",
                        f"行情拉取/系统扫盘连续异常 ({err_cnt}次)",
                        f"{type(exc).__name__}: {str(exc)[:300]}",
                        self._build_live_account_snapshot_unlocked(),
                    )
        finally:
            self._last_full_poll_ts = time.time()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            now_ts = time.time()
            if now_ts - self._last_full_poll_ts >= self.poll_interval:
                self.poll_once()
            elif self.is_ui_active(now_ts):
                self.poll_prices_fast()

            if self.is_ui_active():
                wait_sec = self.fast_poll_interval
            else:
                rem = self.poll_interval - (time.time() - self._last_full_poll_ts)
                wait_sec = max(0.5, min(self.poll_interval, rem))
            self._wake_event.wait(wait_sec)
            self._wake_event.clear()

    def start(self) -> None:
        self.poll_once()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self.intel_monitor.start()
        self.ws_feed.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self.ws_feed.stop()
        self.intel_monitor.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_state_payload(self, view: str = "paper", mark_active: bool = False) -> dict[str, Any]:
        mode = "live" if str(view).lower() == "live" else "paper"
        if mark_active:
            self.mark_ui_active()
        turbo = self.is_ui_active()
        intel_payload = self.intel_monitor.get_status_payload()
        macro_payload = self.macro_calendar.get_status_payload()
        with self.lock:
            arena = self.arenas[mode]
            arena.reload_if_changed()
            d_cache = self._load_digest_cache(mode)
            if not d_cache:
                d_cache = self._load_digest_cache("paper")
            cfg_m = self.live_cfg if mode == "live" else self.paper_cfg
            return build_dashboard_payload(
                arena=arena,
                cfg=cfg_m,
                live_prices=dict(self.live_prices),
                digest_cache=d_cache,
                sparklines=self.sparklines,
                tick_history=list(self.tick_history[mode]),
                btc_5m_chg=self.btc_5m_chg,
                last_tick_iso=self.last_tick_iso,
                last_error=self.last_error,
                poll_interval=self.poll_interval,
                view_mode=mode,
                engine_status=self._engine_status_dict(),
                live_snapshots=self.live_snapshots or None,
                scan_meta=self.scan_meta.get(mode),
                live_r24h=dict(self.live_r24h) or None,
                ui_turbo_active=turbo,
                intel_feed=intel_payload,
                binance_real_wallet=(dict(self.binance_real_wallet) if mode == "live" else {"synced": False}),
                stop_audit=(dict(self.last_stop_audit) if mode == "live" else {"ts": "", "checked": 0, "repaired": [], "errors": [], "ok": True}),
                macro_calendar=macro_payload,
                ws_status=self.ws_feed.get_status(),
                derivatives_factors=self.deriv_factors.get_snapshot(),
            )

    def control_engine(self, mode: str, action: str, confirm: str = "") -> tuple[bool, dict[str, Any]]:
        m = mode.lower().strip()
        act = action.lower().strip()
        if m not in ("paper", "live") or act not in ("start", "pause"):
            return False, {"error": "Invalid mode or action"}

        with self.lock:
            if act == "pause":
                self.running[m] = False
                return True, {"ok": True, "engine_status": self._engine_status_dict()}

            if m == "paper":
                self.running["paper"] = True
                return True, {"ok": True, "engine_status": self._engine_status_dict()}

            # Starting LIVE engine from web UI requires .env Binance keys + explicit confirmation
            fresh = load_runtime_config(self.env_path) if self.env_path else load_runtime_config()
            if not fresh.binance_api_key or not fresh.binance_api_secret:
                return False, {
                    "error": "未检测到币安 API Key / Secret。请先在项目根目录 .env 中填入 BINANCE_API_KEY 与 BINANCE_API_SECRET（只开交易权限、禁提现、绑IP白名单）。"
                }
            if confirm.strip() not in LIVE_CONFIRM_PHRASES:
                return False, {"error": f"风险确认口令不匹配，请输入 YES_I_ACCEPT_LIVE_RISK 确认开启 {fresh.bot_capital_cap_usdt:.1f}U 实盘。"}

            fresh.run_mode = "live"
            fresh.live_confirm = confirm.strip()
            self.live_cfg = fresh
            self.live_client = BinanceClient(self.live_cfg)
            self.notifier.cfg = self.live_cfg
            live_state_file = self.base_state_dir / "live" / "runtime_state.json"
            if self.arenas["live"].state["cycles"] == 0 and not live_state_file.exists():
                self.arenas["live"] = ShadowArena(
                    state_path=live_state_file,
                    logs_dir=self.base_logs_dir / "live",
                    reports_dir=self.base_reports_dir,
                    initial_capital=self.live_cfg.bot_capital_cap_usdt,
                    on_trades_logged=(None if self.offline_smoke else self._on_live_trades_logged),
                )
            self.running["live"] = True
            cur_dec = self.arenas["live"].state.get("last_decision") or {}
            weights = cur_dec.get("weights") or dict(DEFAULT_WEIGHTS_V21)
            snaps_now = self.live_snapshots or {s: {"close": float(self.live_prices.get(s, 0.0))} for s in SYMBOLS}
            self._sync_live_wallets_locked(weights, snaps_now)
            return True, {"ok": True, "engine_status": self._engine_status_dict()}

    def run_cycle_now(self, mode: str) -> tuple[bool, dict[str, Any]]:
        m = mode.lower().strip()
        if m not in ("paper", "live"):
            return False, {"error": "Invalid mode"}
        if m == "live" and not self.live_cfg.is_live_armed:
            return False, {"error": "LIVE 实盘尚未启动，请先点击【启动 LIVE 实盘】完成安全验证。"}

        # Fetch 4H klines + funding outside lock, then execute under lock
        try:
            if self.offline_smoke:
                k_by_s = {s: json.loads((DATA_3YR_DIR / f"klines_{s}_4h.json").read_text(encoding="utf-8"))[-320:] for s in SYMBOLS}
                f_by_s = {s: [(int(x["funding_time"]), float(x["funding_rate"])) for x in json.loads((DATA_3YR_DIR / f"funding_{s}.json").read_text(encoding="utf-8"))[-30:]] for s in SYMBOLS}
            else:
                now_ms = int(time.time() * 1000)
                k_by_s = {}
                f_by_s = {}
                for sym in SYMBOLS:
                    raw_k = self.public_client.fetch_recent_klines(sym, interval="4h", limit=330)
                    k_by_s[sym] = [k for k in raw_k if int(k["close_time"]) <= now_ms][-320:]
                    f_by_s[sym] = self.public_client.fetch_recent_funding(sym, limit=30)
            snaps = compute_market_snapshots(k_by_s, f_by_s)
            self._attach_deriv_factors(snaps)
        except Exception as exc:
            return False, {"error": f"拉取 4H K 线失败: {exc}"}

        with self.lock:
            arena = self.arenas[m]
            cfg_m = self.live_cfg if m == "live" else self.paper_cfg
            cli_m = self.live_client if m == "live" else None
            arena.prepare_digest(snaps, cfg_m, fetch_fng=not self.offline_smoke)
            ext_path = arena.state_path.parent / "external_decision.json"
            use_ext = ext_path if (ext_path.exists() and not cfg_m.gemini_api_key) else None
            _, ctx_4h = self._build_rich_gemini_context(m, snaps, "MANUAL_4H_CYCLE")
            res = arena.run_cycle(
                snaps,
                cfg_m,
                client=cli_m,
                external_decision_path=use_ext,
                intel_context=ctx_4h,
                trigger_reason="MANUAL_4H_CYCLE",
            )
            return True, {"ok": True, "result": res}

    def run_live_check(self) -> dict[str, Any]:
        fresh = load_runtime_config(self.env_path) if self.env_path else load_runtime_config()
        checks: list[dict[str, str]] = []
        try:
            prices = self.public_client.fetch_ticker_prices(SYMBOLS)
            checks.append({"name": "币安公开行情连通", "status": "OK", "detail": f"成功拉取 {len(prices)}/10 币种实时报价"})
        except Exception as exc:
            checks.append({"name": "币安公开行情连通", "status": "FAIL", "detail": str(exc)[:120]})
            return {"checks": checks, "ready": False}

        has_keys = bool(fresh.binance_api_key and fresh.binance_api_secret)
        checks.append({
            "name": ".env 币安密钥配置",
            "status": "OK" if has_keys else "FAIL",
            "detail": "已配置 BINANCE_API_KEY / SECRET" if has_keys else "尚未在 .env 填入 BINANCE_API_KEY 与 SECRET",
        })
        if not has_keys:
            return {"checks": checks, "ready": False}

        check_cfg = dataclasses.replace(fresh, run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK")
        probe_client = BinanceClient(check_cfg)
        ready = True
        cap = fresh.bot_capital_cap_usdt
        rec_spot = round(cap * 0.30, 1)
        rec_fut = round(cap * 0.70, 1)
        try:
            spot_bal = probe_client.get_spot_balances()
            s_usdt = spot_bal.get("USDT", 0.0)
            checks.append({
                "name": "现货账户 USDT 余额",
                "status": "OK" if s_usdt >= rec_spot * 0.75 else "WARN",
                "detail": f"{s_usdt:.2f} USDT（按 {cap:.1f} U 总资金，建议现货留约 {rec_spot:.1f} U 用于防守池）",
            })
        except Exception as exc:
            ready = False
            checks.append({"name": "现货私钥接口校验", "status": "FAIL", "detail": str(exc)[:140]})

        try:
            fut_bal = probe_client.get_futures_usdt_balance()
            dual = probe_client.get_futures_dual_side_mode()
            checks.append({
                "name": "U本位合约钱包余额",
                "status": "OK" if fut_bal["total_wallet_usdt"] >= rec_fut * 0.80 else "WARN",
                "detail": f"钱包 {fut_bal['total_wallet_usdt']:.2f} USDT / 可用 {fut_bal['available_usdt']:.2f} USDT（建议合约划转约 {rec_fut:.1f} U）",
            })
            if dual:
                ready = False
            checks.append({
                "name": "合约持仓模式",
                "status": "FAIL" if dual else "OK",
                "detail": "当前为双向持仓(Hedge Mode)，请到币安合约设置改为单向持仓(One-Way Mode)" if dual else "单向持仓模式 (One-Way Mode) 正常",
            })
        except Exception as exc:
            ready = False
            checks.append({"name": "合约私钥接口校验", "status": "FAIL", "detail": str(exc)[:140]})

        try:
            perms = probe_client.get_api_permissions()
            has_xfer = bool(perms.get("permitsUniversalTransfer", False))
            checks.append({
                "name": "万向划转权限 (自动调仓)",
                "status": "OK" if has_xfer else "WARN",
                "detail": (
                    "已开启万向划转，系统可自动按投委会权重对齐现货/合约 USDT（提现仍禁止）"
                    if has_xfer
                    else "未检测到万向划转权限（系统将按现货真实可用余额封顶下单）"
                ),
            })
        except Exception as exc:
            checks.append({"name": "万向划转权限 (自动调仓)", "status": "WARN", "detail": f"权限读取跳过: {str(exc)[:100]}"})

        checks.append({
            "name": "防裸奔保护单巡检",
            "status": "OK" if self.last_stop_audit.get("ok", True) else "WARN",
            "detail": (
                f"已核查 {int(self.last_stop_audit.get('checked', 0))} 笔实盘持仓，自动补挂 {len(self.last_stop_audit.get('repaired') or [])} 笔"
                if self.last_stop_audit.get("ts")
                else "等待首次 5 分钟定时保护单巡检"
            ),
        })

        checks.append({
            "name": "邮件通知配置 (QQ SMTP)",
            "status": "OK" if fresh.is_email_configured else "WARN",
            "detail": (
                f"已就绪，结单、系统告警与每晚 21:00 心跳日报将发送至 {fresh.alert_email_to}"
                if fresh.is_email_configured
                else "尚未在 .env 填入 QQ 邮箱授权码 SMTP_PASSWORD（不影响实盘交易，填入后自动热生效）"
            ),
        })

        return {"checks": checks, "ready": ready}

    def close_position(self, mode: str, sleeve: str, symbol: str) -> tuple[bool, dict[str, Any]]:
        m = mode.lower().strip()
        if m not in ("paper", "live"):
            return False, {"error": "Invalid mode"}
        with self.lock:
            arena = self.arenas[m]
            gc: V21PortfolioLedger = arena.state["group_c"]
            is_live = m == "live" and self.live_cfg.is_live_armed
            cli = self.live_client if is_live else None
            filters = cli.fetch_exchange_filters(SYMBOLS) if is_live else None
            px = float(self.live_prices.get(symbol, 0.0))
            if px <= 0:
                return False, {"error": f"No live price for {symbol}"}
            trades_log: list[dict[str, Any]] = []
            if sleeve == "SPOT_CORE" and symbol in gc.spot_positions:
                gc._close_spot(symbol, px * (1.0 - SLIPPAGE_RATE), "WEB_MANUAL_CLOSE", is_live, cli, filters, trades_log)
            elif sleeve == "FUTURES_TREND" and symbol in gc.fut_positions:
                side = gc.fut_positions[symbol]["side"]
                gc._close_fut("FUTURES_TREND", gc.fut_positions, symbol, px * (1.0 - SLIPPAGE_RATE * side), "WEB_MANUAL_CLOSE", False, is_live, cli, filters, trades_log)
            elif sleeve == "RANGE_GRID" and symbol in gc.grid_positions:
                side = gc.grid_positions[symbol]["side"]
                gc._close_fut("RANGE_GRID", gc.grid_positions, symbol, px * (1.0 - SLIPPAGE_RATE * side), "WEB_MANUAL_CLOSE", False, is_live, cli, filters, trades_log)
            elif sleeve == "FUNDING_ARB" and gc.arb_pos and gc.arb_pos["symbol"] == symbol:
                gc._close_arb(px, "WEB_MANUAL_CLOSE", is_live, cli, filters, trades_log)
            else:
                return False, {"error": f"Position {sleeve}:{symbol} not found"}
            arena._append_jsonl("trades.jsonl", trades_log)
            arena.state["last_updated"] = datetime.now(timezone.utc).isoformat()
            arena.save()
            return True, {"ok": True, "closed": f"{sleeve}:{symbol}"}

    def cancel_pending_order(self, mode: str, symbol: str) -> tuple[bool, dict[str, Any]]:
        m = mode.lower().strip()
        if m not in ("paper", "live"):
            return False, {"error": "Invalid mode"}
        with self.lock:
            arena = self.arenas[m]
            gc: V21PortfolioLedger = arena.state["group_c"]
            bucket = (
                "FUTURES_TREND"
                if symbol in gc.pending_fut_orders
                else ("RANGE_GRID" if symbol in gc.pending_grid_orders else "")
            )
            if not bucket:
                return False, {"error": f"Pending order {symbol} not found"}
            is_live = m == "live" and self.live_cfg.is_live_armed
            cli = self.live_client if is_live else None
            filters = cli.fetch_exchange_filters(SYMBOLS) if (is_live and cli is not None) else None
            snaps_now = self.live_snapshots or {s: {"close": float(self.live_prices.get(s, 0.0))} for s in SYMBOLS}
            ev = gc.cancel_pending_order(bucket, symbol, "WEB_MANUAL_CANCEL", is_live, cli, filters, snaps_now)
            arena.state["last_updated"] = datetime.now(timezone.utc).isoformat()
            arena.save()
            return True, {"ok": True, "event": ev or f"CANCELED:{symbol}"}

    def toggle_kill_switch(self, mode: str, active: bool) -> dict[str, Any]:
        m = "live" if str(mode).lower() == "live" else "paper"
        arena = self.arenas[m]
        ks_path = arena.state_path.parent / "KILL_SWITCH"
        ks_path.parent.mkdir(parents=True, exist_ok=True)
        if active:
            ks_path.write_text(f"ACTIVATED_VIA_DASHBOARD {datetime.now(timezone.utc).isoformat()}\n", encoding="utf-8")
            if not self.offline_smoke:
                self.poll_once()
        else:
            if ks_path.exists():
                ks_path.unlink()
        return {"kill_switch_active": is_kill_switch_active(arena.state_path.parent)}


def _make_handler(runtime: DashboardRuntime) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path, _, qs = self.path.partition("?")
            params = parse_qs(qs)
            if path in ("/", "/index.html"):
                html = DASHBOARD_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/state":
                view = (params.get("view") or ["paper"])[0]
                mark_active = ((params.get("ui") or ["1"])[0] != "0")
                self._send_json(HTTPStatus.OK, runtime.get_state_payload(view=view, mark_active=mark_active))
                return
            if path == "/api/live-check":
                self._send_json(HTTPStatus.OK, runtime.run_live_check())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            data = self._read_json_body()
            if path == "/api/engine/control":
                ok, res = runtime.control_engine(
                    str(data.get("mode", "paper")),
                    str(data.get("action", "pause")),
                    str(data.get("confirm", "")),
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
                return
            if path == "/api/engine/run-cycle":
                ok, res = runtime.run_cycle_now(str(data.get("mode", "paper")))
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
                return
            if path == "/api/close-position":
                ok, res = runtime.close_position(
                    str(data.get("mode", "paper")),
                    str(data.get("sleeve", "")),
                    str(data.get("symbol", "")),
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
                return
            if path == "/api/cancel-pending-order":
                ok, res = runtime.cancel_pending_order(
                    str(data.get("mode", "paper")),
                    str(data.get("symbol", "")),
                )
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
                return
            if path == "/api/kill-switch":
                res = runtime.toggle_kill_switch(str(data.get("mode", "paper")), bool(data.get("active", True)))
                self._send_json(HTTPStatus.OK, res)
                return
            if path == "/api/test-email":
                ok, res = runtime.send_test_email()
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
                return
            if path == "/api/send-daily-report":
                ok, msg = runtime.check_and_send_daily_heartbeat(force=True, async_send=False)
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, {"ok": ok, "message": msg})
                return
            if path == "/api/run-gemini":
                ok, res = runtime.run_gemini_committee_now(trigger_reason=str(data.get("reason") or "MANUAL_GEMINI"))
                self._send_json(HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST, res)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return DashboardHandler


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="AI Crypto Lab Bloomberg Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default 8765)")
    parser.add_argument("--interval", type=int, default=30, help="Live price poll interval seconds (default 30)")
    parser.add_argument("--offline-smoke", action="store_true", help="Serve cached state without network or disk writes")
    parser.add_argument("--auto-live", action="store_true", help="Auto-arm LIVE engine on startup when Binance API keys exist in .env")
    args = parser.parse_args()

    cfg = load_runtime_config()
    if args.auto_live and not args.offline_smoke and cfg.binance_api_key and cfg.binance_api_secret:
        cfg.run_mode = "live"
        if cfg.live_confirm not in LIVE_CONFIRM_PHRASES:
            cfg.live_confirm = "YES_I_ACCEPT_LIVE_RISK"
    runtime = DashboardRuntime(cfg, poll_interval=args.interval, offline_smoke=args.offline_smoke)
    runtime.start()

    server = ThreadingHTTPServer((args.host, args.port), _make_handler(runtime))
    print("=" * 72, flush=True)
    print(f"Wall Street Terminal Live at: http://{args.host}:{args.port}", flush=True)
    print(
        f"PaperRunning={runtime.running['paper']} | LiveRunning={runtime.running['live']} | "
        f"Poll={runtime.poll_interval}s | OfflineSmoke={args.offline_smoke}",
        flush=True,
    )
    print("Press Ctrl+C to stop server.", flush=True)
    print("=" * 72, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...", flush=True)
    except Exception as exc:
        runtime.notifier.notify_system_alert(
            "server_crash",
            "CRITICAL",
            "量化交易服务异常崩溃退出",
            f"{type(exc).__name__}: {str(exc)[:300]}",
            runtime._build_live_account_snapshot_unlocked(),
            async_send=False,
        )
        raise
    finally:
        runtime.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
