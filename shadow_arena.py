"""Parallel Shadow Arena & V2.1 Live/Paper Portfolio State Manager."""

from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from ai_committee import (
    build_market_digest,
    consult_gemini_committee,
    consult_pure_ai_trader,
    fetch_fear_and_greed,
    parse_committee_json,
)
from binance_client import BinanceClient, round_step, round_tick
from config import (
    FUNDING_PERIODS_PER_YEAR,
    INITIAL_CAPITAL_USDT,
    PERP_FEE_RATE,
    PERP_MAKER_FEE_RATE,
    PERP_MIN_NOTIONAL,
    REPORTS_DIR,
    SLIPPAGE_RATE,
    SPOT_FEE_RATE,
    SPOT_MIN_NOTIONAL,
    SYMBOLS,
)
from env_loader import LOGS_DIR, RuntimeConfig, STATE_DIR
from indicators import adx, atr, ema, realized_vol, rsi
from portfolio_v2 import (
    FUNDING_ARB_UNIVERSE,
    FUTURES_TREND_UNIVERSE,
    RANGE_GRID_UNIVERSE,
    SPOT_CORE_UNIVERSE,
)
from risk_guardian import (
    CommitteeDecision,
    DEFAULT_WEIGHTS_V21,
    MAX_SINGLE_ORDER_USDT,
    RiskState,
    ValidatedDecision,
    check_drawdown_guard,
    check_order_guard,
    is_kill_switch_active,
    validate_committee_decision,
)
from core.signals import (
    compute_fut_initial_stop as _core_compute_fut_initial_stop,
    compute_fut_pullback_limit as _core_compute_fut_pullback_limit,
    compute_vol_scaled_slot_notional as _core_compute_vol_scaled_notional,
    filter_candidates_by_correlation as _core_filter_corr,
    grid_trend_guard_allows as _core_grid_trend_guard_allows,
    is_futures_waterfall_breakout as _core_is_waterfall_breakout,
    is_pending_order_drifted as _core_is_pending_drifted,
    is_waterfall_blocked_by_squeeze_guard as _core_is_squeeze_blocked,
    score_futures_trend_candidate as _core_score_fut_cand,
    select_vol_neutral_xs_ls_pair as _core_select_xs_ls_v2,
)

# Verified V2.3 strict-causal 6-phase production parameters
# (6-phase Mean +537.6% [Min +510%..+576%], Sharpe 1.68, MaxDD -29.5%, Calmar 3.06, Unseen-6 +41.5%)
FUTURES_MAX_SLOTS = 3
FUTURES_MAX_OPEN_MULT = 1.65
FUTURES_VOL_PARITY_ENABLED = True
FUTURES_STAG_BARS = 36
FUTURES_STAG_ATR_MULT = 1.2
FUTURES_TP1_ATR_MULT = 6.0
FUTURES_TP1_CLOSE_FRAC = 0.50
FUTURES_TP1_BE_ATR = 0.2
FUTURES_DRIFT_CANCEL_ATR = 2.0
FUTURES_DRIFT_CANCEL_MIN_AGE_SEC = 14400.0  # Require >= 1x 4H bar (matching backtest bar > created_bar) before drift-cancel
FUTURES_WATERFALL_IMM_ENABLED = True
FUTURES_WATERFALL_BODY_ATR = 1.2
FUTURES_WATERFALL_VOL_MULT = 1.5
SPOT_SLOW_ATR_MULT = 5.0
GRID_MAX_SLOTS = 2
GRID_LIMIT_TTL_SEC = 43200.0  # 3 * 4H bars (12h)
# Classic RSI Grid retired (lost -57.8% across all 6 strict-causal phases); replaced by Market-Neutral XS_LS_V2
GRID_CLASSIC_ENABLED = False
XS_LS_V2_ENABLED = True
XS_LS_NOTIONAL_FRAC = 0.55
XS_LS_MIN_SPREAD = 0.14
XS_LS_HOLD_BARS = 18
XS_LS_STOP_ATR = 3.0
# Disabled: drift-cancel (2.0*ATR) + waterfall breakout handles runaway markets more cleanly than arbitrary preemption
FUTURES_PREEMPT_ENABLED = False
FUTURES_PREEMPT_MIN_AGE_SEC = 43200.0
FUTURES_PREEMPT_MIN_DIST_ATR = 2.2
# Verified V2.2/V2.3 alpha factors (OI + Taker + Global Account L/S + Top Position L/S)
FUTURES_FUNDING_CROWD_STRENGTH = 0.35
FUTURES_FUNDING_CROWD_THRESH = 0.25
FUTURES_OI_FACTOR_WEIGHT = 0.20
FUTURES_CORR_DEDUP_MAX = 1.0


def _grid_trend_guard_allows(side: int, snap: dict[str, Any], btc_snap: dict[str, Any]) -> bool:
    """Delegate to shared core.signals.grid_trend_guard_allows for backtest-live parity."""
    return _core_grid_trend_guard_allows(side, snap, btc_snap)


def is_protective_order_conflict(exc: Exception) -> bool:
    """True when Binance rejected a stop because a closePosition conditional order already exists (-4130).

    A closePosition STOP_MARKET covers the whole symbol position, so the position is already
    protected; retrying would only rewrite ``stop_order_error`` every tick and feed the alert loop.
    """
    txt = str(exc)
    if "-4130" in txt:
        return True
    return "an open stop or take profit order" in txt.lower()


def compute_market_snapshots(
    klines_by_sym: dict[str, list[dict[str, Any]]],
    funding_by_sym: dict[str, list[tuple[int, float]]],
) -> dict[str, dict[str, Any]]:
    """Compute latest causal technical + funding snapshots from closed 4H klines."""
    snapshots: dict[str, dict[str, Any]] = {}
    for sym in SYMBOLS:
        ks = klines_by_sym.get(sym) or []
        if len(ks) < 310:
            raise ValueError(f"Need >= 310 closed klines for {sym}, got {len(ks)}")
        opens = [k["open"] for k in ks]
        highs = [k["high"] for k in ks]
        lows = [k["low"] for k in ks]
        closes = [k["close"] for k in ks]
        vols = [float(k.get("volume", 0.0) or 0.0) for k in ks]

        e20 = ema(closes, 20)[-1]
        e60 = ema(closes, 60)[-1]
        e120 = ema(closes, 120)[-1]
        e300 = ema(closes, 300)[-1]
        cur_atr = atr(highs, lows, closes, 14)[-1]
        cur_adx = adx(highs, lows, closes, 14)[-1]
        cur_rsi = rsi(closes, 14)[-1]
        cur_vol = realized_vol(closes, 84)[-1]
        if None in (e20, e60, e120, e300, cur_atr, cur_adx, cur_rsi, cur_vol):
            raise ValueError(f"Indicator warmup incomplete for {sym}")

        # Strictly causal prior-20-bar Donchian channel and volume ratio (excluding current bar ks[-1])
        don_hi20 = max(highs[-21:-1])
        don_lo20 = min(lows[-21:-1])
        avg_v20 = sum(vols[-21:-1]) / 20.0
        vol_ratio20 = (vols[-1] / avg_v20) if avg_v20 > 0 else 1.0

        c = closes[-1]
        fs = funding_by_sym.get(sym) or []
        f_rates = [r for _, r in fs]
        f_ts = fs[-1][0] if fs else 0
        f_7d_ann = (
            statistics.mean(f_rates[-21:]) * FUNDING_PERIODS_PER_YEAR
            if len(f_rates) >= 21
            else (statistics.mean(f_rates) * FUNDING_PERIODS_PER_YEAR if f_rates else 0.0)
        )

        snapshots[sym] = {
            "bar_open_ts": int(ks[-1]["open_time"]),
            "open": opens[-1],
            "high": highs[-1],
            "low": lows[-1],
            "close": c,
            "don_hi20": float(don_hi20),
            "don_lo20": float(don_lo20),
            "vol_ratio20": float(vol_ratio20),
            "ret_24h": (c / closes[-7]) - 1.0,
            "ret_7d": (c / closes[-43]) - 1.0,
            "ret_14d": (c / closes[-85]) - 1.0,
            "ema20": float(e20),
            "ema60": float(e60),
            "ema120": float(e120),
            "ema300": float(e300),
            "vs_ema60": (c / float(e60)) - 1.0,
            "vs_ema300": (c / float(e300)) - 1.0,
            "atr": float(cur_atr),
            "atr_pct": float(cur_atr) / c if c > 0 else 0.0,
            "adx": float(cur_adx),
            "rsi": float(cur_rsi),
            "vol": float(cur_vol),
            "funding_events": fs[-21:],
            "funding_last_6": f_rates[-6:],
            "funding_last_ts": int(f_ts),
            "funding_7d_ann": float(f_7d_ann),
            "recent_rets_42": [
                (closes[k] / closes[k - 1]) - 1.0
                for k in range(max(1, len(closes) - 42), len(closes))
                if closes[k - 1] > 0
            ],
        }
    return snapshots


_SLEEVE_CN_MAP = {
    "SPOT_CORE": "现货防守",
    "FUTURES_TREND": "双向趋势",
    "RANGE_GRID": "震荡网格",
    "FUNDING_ARB": "费率套利",
}


def _find_futures_trend_candidates(
    snapshots: dict[str, dict[str, Any]],
    ledger: V21PortfolioLedger,
    blacklist: set[str],
) -> list[tuple[float, int, str]]:
    """Return sorted (score, side, symbol) FUTURES_TREND entry candidates via shared core.signals."""
    btc_snap = snapshots["BTCUSDT"]
    cands: list[tuple[float, int, str]] = []
    for sym in FUTURES_TREND_UNIVERSE:
        if (
            sym in blacklist
            or sym in ledger.fut_positions
            or sym in ledger.pending_fut_orders
            or sym in ledger.grid_positions
            or sym in ledger.pending_grid_orders
            or sym not in snapshots
        ):
            continue
        snap = snapshots[sym]
        df = snap.get("deriv_factor") if isinstance(snap.get("deriv_factor"), dict) else None
        oi_sc = float(df.get("deriv_score", 0.0)) if df else 0.0
        scored = _core_score_fut_cand(
            sym,
            snap,
            btc_snap,
            adx_min=18.0,
            ret14_min=0.04,
            funding_crowd_strength=FUTURES_FUNDING_CROWD_STRENGTH,
            funding_crowd_thresh=FUTURES_FUNDING_CROWD_THRESH,
            oi_factor_score=oi_sc,
            oi_factor_weight=FUTURES_OI_FACTOR_WEIGHT if df else 0.0,
        )
        if scored is not None:
            cands.append((scored[0], scored[1], sym))
    cands.sort(reverse=True)
    if FUTURES_CORR_DEDUP_MAX < 1.0 and cands:
        rets_map = {
            s: sn["recent_rets_42"]
            for s, sn in snapshots.items()
            if isinstance(sn.get("recent_rets_42"), list) and len(sn["recent_rets_42"]) >= 8
        }
        if rets_map:
            active_syms = list(ledger.fut_positions.keys()) + list(ledger.pending_fut_orders.keys())
            cands = _core_filter_corr(
                cands,
                active_syms,
                rets_map,
                max_corr=FUTURES_CORR_DEDUP_MAX,
                max_picks=len(cands),
            )
    return cands


def diagnose_4h_signals(
    snapshots: dict[str, dict[str, Any]],
    ledger: V21PortfolioLedger,
    decision: ValidatedDecision,
    *,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Evaluate universe against V2.1 4H entry/exit/near-threshold & preemption rules without mutating state."""
    entries: list[tuple[str, str, int, float]] = []
    exits: list[tuple[str, str, str]] = []
    per_coin: dict[str, dict[str, Any]] = {}

    btc_snap = snapshots["BTCUSDT"]
    blacklist = set(decision.blacklist)
    in_cooldown = ledger.risk_state.cooldown_bars > 0
    risk_off = decision.macro_override == "RISK_OFF"

    # 1. Existing position exit checks
    exit_map: dict[str, tuple[str, str]] = {}
    for sym in ledger.spot_positions:
        snap = snapshots.get(sym)
        if snap and snap["close"] < snap["ema300"]:
            exits.append(("SPOT_CORE", sym, "TREND_EXIT"))
            exit_map[sym] = ("SPOT_CORE", "TREND_EXIT")

    for sym, pos in ledger.fut_positions.items():
        snap = snapshots.get(sym)
        if not snap:
            continue
        if pos["side"] == 1 and snap["close"] < snap["ema60"] and snap["ema20"] < snap["ema60"]:
            exits.append(("FUTURES_TREND", sym, "TREND_FLIP"))
            exit_map[sym] = ("FUTURES_TREND", "TREND_FLIP")
        elif pos["side"] == -1 and snap["close"] > snap["ema60"] and snap["ema20"] > snap["ema60"]:
            exits.append(("FUTURES_TREND", sym, "TREND_FLIP"))
            exit_map[sym] = ("FUTURES_TREND", "TREND_FLIP")

    # 2. Entry signals (only when neither cooldown nor RISK_OFF)
    entry_map: dict[str, tuple[str, int, float]] = {}
    if not in_cooldown and not risk_off:
        if ledger.arb_pos is None and ledger.defense_cash >= 40.0:
            best_arb = None
            best_ann = 0.14
            for sym in FUNDING_ARB_UNIVERSE:
                if sym in blacklist or sym not in snapshots:
                    continue
                last6 = snapshots[sym]["funding_last_6"]
                if len(last6) < 6 or any(r <= 0 for r in last6):
                    continue
                ann = snapshots[sym]["funding_7d_ann"]
                if ann > best_ann:
                    best_ann = ann
                    best_arb = sym
            if best_arb is not None:
                entries.append(("FUNDING_ARB", best_arb, 0, best_ann))
                entry_map[best_arb] = ("FUNDING_ARB", 0, best_ann)

        if btc_snap["close"] > btc_snap["ema300"] and len(ledger.spot_positions) < 2:
            for sym in SPOT_CORE_UNIVERSE:
                if sym in blacklist or sym in ledger.spot_positions or sym not in snapshots:
                    continue
                snap = snapshots[sym]
                if snap["close"] > snap["ema60"] and snap["ema60"] > snap["ema300"]:
                    entries.append(("SPOT_CORE", sym, 1, snap.get("vs_ema60", 0.0)))
                    entry_map.setdefault(sym, ("SPOT_CORE", 1, snap.get("vs_ema60", 0.0)))

        if decision.target_weights["FUTURES_TREND"] > 0.05 and (
            (len(ledger.fut_positions) + len(ledger.pending_fut_orders)) < FUTURES_MAX_SLOTS
            or ledger.pending_fut_orders
        ):
            slots_free = (len(ledger.fut_positions) + len(ledger.pending_fut_orders)) < FUTURES_MAX_SLOTS
            fut_cands = _find_futures_trend_candidates(snapshots, ledger, blacklist)
            for sc, side, sym in fut_cands:
                if not slots_free and ledger._find_preemptable_pending_fut(snapshots, sym, sc, now_ts=now_ts) is None:
                    continue
                entries.append(("FUTURES_TREND", sym, side, sc))
                entry_map.setdefault(sym, ("FUTURES_TREND", side, sc))

        if GRID_CLASSIC_ENABLED and btc_snap["adx"] < 26.0 and (len(ledger.grid_positions) + len(ledger.pending_grid_orders)) < GRID_MAX_SLOTS and decision.target_weights["RANGE_GRID"] > 0.05:
            for sym in RANGE_GRID_UNIVERSE:
                if (
                    sym in blacklist
                    or sym in ledger.grid_positions
                    or sym in ledger.pending_grid_orders
                    or sym in ledger.fut_positions
                    or sym in ledger.pending_fut_orders
                    or sym not in snapshots
                ):
                    continue
                snap = snapshots[sym]
                if snap["adx"] >= 22.0:
                    continue
                side = 0
                if snap["rsi"] < 30.0 and snap["close"] < snap["ema20"] - 1.5 * snap["atr"] and snap["close"] > snap["ema300"] * 0.92:
                    if snap["ema20"] > snap["close"] * 1.003 and _grid_trend_guard_allows(1, snap, btc_snap):
                        side = 1
                elif snap["rsi"] > 70.0 and snap["close"] > snap["ema20"] + 1.5 * snap["atr"] and snap["close"] < snap["ema300"] * 1.08:
                    if snap["ema20"] < snap["close"] * 0.997 and _grid_trend_guard_allows(-1, snap, btc_snap):
                        side = -1
                if side != 0:
                    sc = (30.0 - snap["rsi"]) if side == 1 else (snap["rsi"] - 70.0)
                    entries.append(("RANGE_GRID", sym, side, sc))
                    entry_map.setdefault(sym, ("RANGE_GRID", side, sc))

    # 3. Build human-readable per-coin status for the UI
    for sym in SYMBOLS:
        snap = snapshots.get(sym)
        if not snap:
            per_coin[sym] = {"status": "IDLE", "sleeve": "", "side": "", "detail": "无快照"}
            continue
        if sym in ledger.fut_positions:
            s_dir = "LONG" if ledger.fut_positions[sym]["side"] == 1 else "SHORT"
            detail = "触发反转平仓信号" if sym in exit_map else "持仓实时盯盘中"
            per_coin[sym] = {"status": f"HOLDING_{s_dir}", "sleeve": "FUTURES_TREND", "side": s_dir, "detail": detail}
        elif sym in ledger.pending_fut_orders:
            po = ledger.pending_fut_orders[sym]
            s_dir = "LONG" if int(po["side"]) == 1 else "SHORT"
            rem_h = max((float(po.get("expires_at", 0.0)) - time.time()) / 3600.0, 0.0)
            per_coin[sym] = {
                "status": f"PENDING_{s_dir}",
                "sleeve": "FUTURES_TREND",
                "side": s_dir,
                "detail": f"A方案回踩限价 @{float(po['limit_price']):.4f} (余{rem_h:.1f}h)",
            }
        elif sym in ledger.grid_positions:
            gpos = ledger.grid_positions[sym]
            s_dir = "LONG" if gpos["side"] == 1 else "SHORT"
            if gpos.get("entry_mode") == "XS_LS_V2":
                hb = int(gpos.get("bars_held", 0))
                mh = int(gpos.get("xs_hold_bars", XS_LS_HOLD_BARS))
                det = f"XS中性配对({'多' if gpos['side'] == 1 else '空'}腿 {hb}/{mh}期)"
            else:
                det = "网格持仓盯盘中"
            per_coin[sym] = {"status": f"HOLDING_{s_dir}", "sleeve": "RANGE_GRID", "side": s_dir, "detail": det}
        elif sym in ledger.pending_grid_orders:
            po = ledger.pending_grid_orders[sym]
            s_dir = "LONG" if int(po["side"]) == 1 else "SHORT"
            rem_h = max((float(po.get("expires_at", 0.0)) - time.time()) / 3600.0, 0.0)
            per_coin[sym] = {
                "status": f"PENDING_{s_dir}",
                "sleeve": "RANGE_GRID",
                "side": s_dir,
                "detail": f"网格Maker限价 @{float(po['limit_price']):.4f} (余{rem_h:.1f}h)",
            }
        elif sym in ledger.spot_positions:
            detail = "触发均线离场信号" if sym in exit_map else "现货防守持仓中"
            per_coin[sym] = {"status": "HOLDING_LONG", "sleeve": "SPOT_CORE", "side": "LONG", "detail": detail}
        elif ledger.arb_pos is not None and ledger.arb_pos["symbol"] == sym:
            per_coin[sym] = {"status": "HOLDING_ARB", "sleeve": "FUNDING_ARB", "side": "DELTA_NEUTRAL", "detail": "套利对冲收息中"}
        elif sym in entry_map:
            slv, sd, _ = entry_map[sym]
            dir_cn = "做多" if sd == 1 else ("做空" if sd == -1 else "套利")
            st = "SIGNAL_LONG" if sd == 1 else ("SIGNAL_SHORT" if sd == -1 else "SIGNAL_ARB")
            per_coin[sym] = {"status": st, "sleeve": slv, "side": "LONG" if sd == 1 else ("SHORT" if sd == -1 else "ARB"), "detail": f"触发{_SLEEVE_CN_MAP.get(slv, slv)}{dir_cn}"}
        elif sym in blacklist:
            per_coin[sym] = {"status": "IDLE", "sleeve": "", "side": "", "detail": "投委会黑名单观察"}
        elif risk_off:
            per_coin[sym] = {"status": "IDLE", "sleeve": "", "side": "", "detail": "宏观避险暂停开仓"}
        elif in_cooldown:
            per_coin[sym] = {"status": "COOLDOWN", "sleeve": "", "side": "", "detail": f"熔断冷却({ledger.risk_state.cooldown_bars}期)"}
        else:
            fut_open_full = (len(ledger.fut_positions) + len(ledger.pending_fut_orders)) >= FUTURES_MAX_SLOTS
            near_fut = (
                sym in FUTURES_TREND_UNIVERSE
                and not fut_open_full
                and decision.target_weights["FUTURES_TREND"] > 0.05
                and 15.0 <= snap["adx"] <= 18.0
                and (
                    (snap["close"] < snap["ema20"] and snap["ema20"] < snap["ema60"] and snap["ret_14d"] <= -0.03)
                    or (snap["close"] > snap["ema20"] and snap["ema20"] > snap["ema60"] and snap["ret_14d"] >= 0.03)
                )
            )
            near_grid = (
                sym in RANGE_GRID_UNIVERSE
                and (len(ledger.grid_positions) + len(ledger.pending_grid_orders)) < GRID_MAX_SLOTS
                and decision.target_weights["RANGE_GRID"] > 0.05
                and btc_snap["adx"] < 26.0
                and snap["adx"] < 22.0
                and (snap["rsi"] <= 34.0 or snap["rsi"] >= 66.0)
            )
            if near_fut:
                per_coin[sym] = {"status": "NEAR", "sleeve": "FUTURES_TREND", "side": "", "detail": f"差一点: ADX {snap['adx']:.1f}/18"}
            elif near_grid:
                per_coin[sym] = {"status": "NEAR", "sleeve": "RANGE_GRID", "side": "", "detail": f"接近网格: RSI {snap['rsi']:.1f}"}
            elif sym in FUTURES_TREND_UNIVERSE and snap["adx"] <= 18.0:
                per_coin[sym] = {"status": "IDLE", "sleeve": "", "side": "", "detail": f"观望 (ADX {snap['adx']:.1f}<18)"}
            elif sym == "BTCUSDT" and snap["close"] <= snap["ema300"]:
                per_coin[sym] = {"status": "IDLE", "sleeve": "", "side": "", "detail": f"观望 (低于年线 {snap['vs_ema300']*100:.1f}%)"}
            else:
                per_coin[sym] = {"status": "IDLE", "sleeve": "", "side": "", "detail": "条件未达"}

    return {"entries": entries, "exits": exits, "per_coin": per_coin}


_NON_EMERGENCY_CLOSE_REASONS = {
    "TREND_FLIP",
    "RT_TREND_FLIP",
    "TREND_EXIT",
    "RT_TREND_EXIT",
    "TIME_STOP",
    "STAGNATION_EXIT",
    "TP1_6.0ATR",
    "RT_TP1_6.0ATR",
    "TAKE_PROFIT",
    "RT_TAKE_PROFIT",
}


def _should_use_maker_first(is_live: bool, client: BinanceClient | None) -> bool:
    return (
        is_live
        and client is not None
        and hasattr(client, "execute_maker_first_order")
        and bool(getattr(getattr(client, "cfg", None), "enable_maker_first", True))
    )


def _lookup_recent_futures_close_fill(
    client: BinanceClient,
    sym: str,
    close_side: str,
    target_qty: float,
    order_id: int | str | None = None,
) -> tuple[float | None, float | None, bool | None]:
    """Query Binance recent futures userTrades to get actual fill price, USDT fee, and maker flag."""
    if not hasattr(client, "get_futures_user_trades"):
        return None, None, None
    try:
        rows = client.get_futures_user_trades(sym, limit=20)
    except Exception:
        return None, None, None
    if not rows:
        return None, None, None
    cutoff_ms = int((time.time() - 86400.0) * 1000)
    matched: list[dict[str, Any]] = []
    acc_qty = 0.0
    for tr in sorted(rows, key=lambda x: int(x.get("time", 0) or 0), reverse=True):
        if int(tr.get("time", 0) or 0) and int(tr.get("time", 0)) < cutoff_ms:
            continue
        if order_id is not None and str(tr.get("orderId", "")).strip():
            if str(tr.get("orderId", "")).strip() != str(order_id).strip():
                continue
        if str(tr.get("side", "")).upper() != close_side.upper():
            continue
        q = float(tr.get("qty", 0.0) or 0.0)
        px = float(tr.get("price", 0.0) or 0.0)
        if q <= 0 or px <= 0:
            continue
        matched.append(tr)
        acc_qty += q
        if target_qty > 0 and acc_qty >= target_qty * 0.95:
            break
    if not matched or acc_qty <= 0:
        return None, None, None
    tot_quote = sum(float(t.get("qty", 0.0) or 0.0) * float(t.get("price", 0.0) or 0.0) for t in matched)
    avg_px = tot_quote / acc_qty
    fee_usdt = sum(
        float(t.get("commission", 0.0) or 0.0)
        for t in matched
        if str(t.get("commissionAsset", "")).upper() == "USDT"
    )
    all_maker = all(bool(t.get("maker")) for t in matched)
    return avg_px, (fee_usdt if fee_usdt > 0 else None), all_maker


def _lookup_recent_spot_sell_fill(
    client: BinanceClient,
    sym: str,
    target_qty: float,
) -> tuple[float | None, float | None]:
    """Query Binance recent spot myTrades to get actual SELL fill price & fee."""
    if not hasattr(client, "get_spot_my_trades"):
        return None, None
    try:
        rows = client.get_spot_my_trades(sym, limit=20)
    except Exception:
        return None, None
    if not rows:
        return None, None
    cutoff_ms = int((time.time() - 86400.0) * 1000)
    matched: list[dict[str, Any]] = []
    acc_qty = 0.0
    for tr in sorted(rows, key=lambda x: int(x.get("time", 0) or 0), reverse=True):
        if int(tr.get("time", 0) or 0) and int(tr.get("time", 0)) < cutoff_ms:
            continue
        if tr.get("isBuyer") is not False:
            continue
        q = float(tr.get("qty", 0.0) or 0.0)
        px = float(tr.get("price", 0.0) or 0.0)
        if q <= 0 or px <= 0:
            continue
        matched.append(tr)
        acc_qty += q
        if target_qty > 0 and acc_qty >= target_qty * 0.95:
            break
    if not matched or acc_qty <= 0:
        return None, None
    tot_quote = sum(float(t.get("qty", 0.0) or 0.0) * float(t.get("price", 0.0) or 0.0) for t in matched)
    avg_px = tot_quote / acc_qty
    fee_usdt = sum(
        float(t.get("commission", 0.0) or 0.0)
        for t in matched
        if str(t.get("commissionAsset", "")).upper() == "USDT"
    )
    return avg_px, (fee_usdt if fee_usdt > 0 else None)


def _compute_fut_initial_stop(side: int, ep: float, cur_atr: float, ema60: float | None = None) -> float:
    """Delegate to shared core.signals.compute_fut_initial_stop for backtest-live parity."""
    return _core_compute_fut_initial_stop(side, ep, cur_atr, ema60=ema60)


def _compute_fut_pullback_limit(side: int, ref_close: float, cur_atr: float, atr_mult: float = 1.0) -> float:
    """Delegate to shared core.signals.compute_fut_pullback_limit for backtest-live parity."""
    return _core_compute_fut_pullback_limit(side, ref_close, cur_atr, atr_mult=atr_mult)


def _extract_futures_order_fill(resp: Any) -> tuple[float, float]:
    """Safely extract (executed_qty, avg_price) from a Binance futures order response."""
    if not isinstance(resp, dict):
        return 0.0, 0.0
    ex_q = float(resp.get("executedQty", 0.0) or 0.0)
    avg_px = float(resp.get("avgPrice", 0.0) or 0.0)
    if avg_px <= 0 and ex_q > 0:
        cum_q = float(resp.get("cumQuote", 0.0) or 0.0)
        if cum_q > 0:
            avg_px = cum_q / ex_q
        else:
            p_px = float(resp.get("price", 0.0) or 0.0)
            if p_px > 0:
                avg_px = p_px
    return ex_q, avg_px


@dataclass
class V21PortfolioLedger:
    """3-bucket V2.1 portfolio state supporting both paper simulation and live Binance dispatch."""

    name: str
    initial_capital: float = INITIAL_CAPITAL_USDT
    defense_cash: float = INITIAL_CAPITAL_USDT * 0.10
    fut_cash: float = INITIAL_CAPITAL_USDT * 0.75
    grid_cash: float = INITIAL_CAPITAL_USDT * 0.15
    spot_positions: dict[str, dict[str, Any]] = field(default_factory=dict)
    arb_pos: dict[str, Any] | None = None
    fut_positions: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_fut_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_grid_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    grid_positions: dict[str, dict[str, Any]] = field(default_factory=dict)
    risk_state: RiskState = field(default_factory=RiskState)
    last_funding_ts_by_sym: dict[str, int] = field(default_factory=dict)
    last_rebalance_ym: str = ""
    fees_paid: float = 0.0
    funding_net: float = 0.0
    realized_pnl: float = 0.0
    trades_count: int = 0
    wins_count: int = 0
    ai_cost_usd: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    rebalance_trimmed_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_wallet_transfer_ts: float = 0.0
    on_position_opened: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False, compare=False)

    def _emit_position_opened(
        self,
        *,
        is_live: bool,
        sleeve: str,
        symbol: str,
        side: str,
        qty: float,
        entry_price: float,
        entry_fee: float,
        stop_price: float = 0.0,
        tp_price: float = 0.0,
        entry_mode: str = "",
    ) -> None:
        if not is_live or self.on_position_opened is None:
            return
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "group": self.name,
            "sleeve": sleeve,
            "symbol": symbol,
            "side": side,
            "qty": float(qty),
            "entry_price": float(entry_price),
            "notional": round(float(qty) * float(entry_price), 4),
            "entry_fee": float(entry_fee),
            "stop_price": float(stop_price),
            "tp_price": float(tp_price),
            "entry_mode": entry_mode,
        }
        try:
            self.on_position_opened(payload)
        except Exception:
            pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "initial_capital": self.initial_capital,
            "defense_cash": self.defense_cash,
            "fut_cash": self.fut_cash,
            "grid_cash": self.grid_cash,
            "spot_positions": self.spot_positions,
            "arb_pos": self.arb_pos,
            "fut_positions": self.fut_positions,
            "pending_fut_orders": self.pending_fut_orders,
            "pending_grid_orders": self.pending_grid_orders,
            "grid_positions": self.grid_positions,
            "risk_state": self.risk_state.to_dict(),
            "last_funding_ts_by_sym": self.last_funding_ts_by_sym,
            "last_rebalance_ym": self.last_rebalance_ym,
            "fees_paid": self.fees_paid,
            "funding_net": self.funding_net,
            "realized_pnl": self.realized_pnl,
            "trades_count": self.trades_count,
            "wins_count": self.wins_count,
            "ai_cost_usd": self.ai_cost_usd,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "rebalance_trimmed_orders": self.rebalance_trimmed_orders,
            "last_wallet_transfer_ts": self.last_wallet_transfer_ts,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> V21PortfolioLedger:
        init_cap = float(d.get("initial_capital", INITIAL_CAPITAL_USDT))
        return cls(
            name=str(d["name"]),
            initial_capital=init_cap,
            defense_cash=float(d.get("defense_cash", init_cap * 0.10)),
            fut_cash=float(d.get("fut_cash", init_cap * 0.75)),
            grid_cash=float(d.get("grid_cash", init_cap * 0.15)),
            spot_positions=dict(d.get("spot_positions") or {}),
            arb_pos=d.get("arb_pos"),
            fut_positions=dict(d.get("fut_positions") or {}),
            pending_fut_orders=dict(d.get("pending_fut_orders") or {}),
            pending_grid_orders=dict(d.get("pending_grid_orders") or {}),
            grid_positions=dict(d.get("grid_positions") or {}),
            risk_state=RiskState.from_dict(d.get("risk_state") or {}, fallback_equity=init_cap),
            last_funding_ts_by_sym={k: int(v) for k, v in (d.get("last_funding_ts_by_sym") or {}).items()},
            last_rebalance_ym=str(d.get("last_rebalance_ym", "")),
            fees_paid=float(d.get("fees_paid", 0.0)),
            funding_net=float(d.get("funding_net", 0.0)),
            realized_pnl=float(d.get("realized_pnl", 0.0)),
            trades_count=int(d.get("trades_count", 0)),
            wins_count=int(d.get("wins_count", 0)),
            ai_cost_usd=float(d.get("ai_cost_usd", 0.0)),
            prompt_tokens=int(d.get("prompt_tokens", 0)),
            output_tokens=int(d.get("output_tokens", 0)),
            rebalance_trimmed_orders=dict(d.get("rebalance_trimmed_orders") or {}),
            last_wallet_transfer_ts=float(d.get("last_wallet_transfer_ts", 0.0) or 0.0),
        )

    def defense_equity(self, snapshots: dict[str, dict[str, Any]]) -> float:
        eq = self.defense_cash + sum(p["qty"] * snapshots[s]["close"] for s, p in self.spot_positions.items())
        if self.arb_pos is not None:
            px = snapshots[self.arb_pos["symbol"]]["close"]
            spot_v = self.arb_pos["qty"] * px
            perp_v = self.arb_pos["perp_margin"] + self.arb_pos["qty"] * (self.arb_pos["perp_entry_price"] - px)
            eq += max(spot_v + perp_v, 0.0)
        return max(eq, 0.0)

    def fut_equity(self, snapshots: dict[str, dict[str, Any]]) -> float:
        unr = sum(
            p["side"] * p["qty"] * (snapshots[s]["close"] - p["entry_price"])
            for s, p in self.fut_positions.items()
        )
        return max(self.fut_cash + unr, 0.0)

    def grid_equity(self, snapshots: dict[str, dict[str, Any]]) -> float:
        unr = sum(
            p["side"] * p["qty"] * (snapshots[s]["close"] - p["entry_price"])
            for s, p in self.grid_positions.items()
        )
        return max(self.grid_cash + unr, 0.0)

    def total_equity(self, snapshots: dict[str, dict[str, Any]]) -> float:
        return self.defense_equity(snapshots) + self.fut_equity(snapshots) + self.grid_equity(snapshots)

    def pending_futures_notional(self) -> float:
        return sum(float(p.get("notional", 0.0) or 0.0) for p in self.pending_fut_orders.values()) + sum(
            float(p.get("notional", 0.0) or 0.0) for p in self.pending_grid_orders.values()
        )

    def gross_futures_notional(self, snapshots: dict[str, dict[str, Any]]) -> float:
        n1 = sum(p["qty"] * snapshots[s]["close"] for s, p in self.fut_positions.items())
        n2 = sum(p["qty"] * snapshots[s]["close"] for s, p in self.grid_positions.items())
        n3 = (self.arb_pos["qty"] * snapshots[self.arb_pos["symbol"]]["close"]) if self.arb_pos else 0.0
        return n1 + n2 + n3

    def _record_trade(
        self,
        trades_log: list[dict[str, Any]],
        sleeve: str,
        symbol: str,
        side: str,
        notional: float,
        pnl: float,
        fee: float,
        reason: str,
        *,
        qty: float = 0.0,
        entry_price: float = 0.0,
        exit_price: float = 0.0,
        market_type: str = "",
        return_pct: float | None = None,
    ) -> None:
        self.trades_count += 1
        if pnl > 0:
            self.wins_count += 1
        self.realized_pnl += pnl
        eff_ret_pct = (
            float(return_pct)
            if return_pct is not None
            else ((pnl / notional) * 100.0 if notional > 0 else 0.0)
        )
        trades_log.append(
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "group": self.name,
                "sleeve": sleeve,
                "market_type": market_type,
                "symbol": symbol,
                "side": side,
                "qty": round(qty, 8),
                "entry_price": round(entry_price, 6),
                "exit_price": round(exit_price, 6),
                "notional": round(notional, 4),
                "pnl_usdt": round(pnl, 4),
                "return_pct": round(eff_ret_pct, 2),
                "fees_usdt": round(fee, 4),
                "reason": reason,
            }
        )

    def _cancel_and_record_rebalance_trim(
        self,
        sleeve: str,
        sym: str,
        po_snap: dict[str, Any],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        snapshots: dict[str, dict[str, Any]],
    ) -> str | None:
        ev = self.cancel_pending_order(sleeve, sym, "REBALANCE_TRIM", is_live, client, filters, snapshots)
        if ev == f"RT_LIMIT_CANCEL:REBALANCE_TRIM:{sym}" and float(po_snap.get("expires_at", 0.0) or 0.0) > 0:
            self.rebalance_trimmed_orders[f"{sleeve}:{sym}"] = {
                "side": int(po_snap["side"]),
                "created_at": float(po_snap.get("created_at", 0.0) or 0.0),
                "expires_at": float(po_snap["expires_at"]),
                "ttl_sec": float(po_snap.get("ttl_sec", 86400.0) or 86400.0),
                "bar_open_ts": int(po_snap.get("bar_open_ts", 0) or 0),
            }
        return ev

    def _resolve_pending_schedule(
        self,
        sleeve: str,
        sym: str,
        side: int,
        eff_now: float,
        default_ttl: float,
        bar_open_ts: int,
    ) -> tuple[float, float, float, int]:
        """Inherit remaining TTL when re-hanging a same-side order trimmed by rebalance."""
        rec = self.rebalance_trimmed_orders.pop(f"{sleeve}:{sym}", None)
        if (
            isinstance(rec, dict)
            and int(rec.get("side", 0) or 0) == int(side)
            and float(rec.get("expires_at", 0.0) or 0.0) > eff_now
        ):
            orig_exp = float(rec["expires_at"])
            orig_crt = float(rec.get("created_at") or eff_now)
            orig_ttl = max(float(rec.get("ttl_sec") or default_ttl), orig_exp - orig_crt)
            orig_bar = int(rec.get("bar_open_ts") or bar_open_ts)
            return orig_crt, orig_exp, orig_ttl, orig_bar
        return eff_now, eff_now + float(default_ttl), float(default_ttl), bar_open_ts

    def enforce_pending_budget(
        self,
        target_weights: dict[str, float],
        snapshots: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
    ) -> list[str]:
        """Cancel oversized or excess pending limit orders when a bucket weight is cut."""
        tot = self.total_equity(snapshots)
        if tot <= 0:
            return []
        events: list[str] = []
        specs = (
            ("FUTURES_TREND", self.fut_positions, self.pending_fut_orders, FUTURES_MAX_OPEN_MULT),
            ("RANGE_GRID", self.grid_positions, self.pending_grid_orders, 1.30),
        )
        for sleeve, pos_map, pending_map, max_mult in specs:
            if not pending_map:
                continue
            w = max(float(target_weights.get(sleeve, 0.0) or 0.0), 0.0)
            target_eq = tot * w
            max_open = target_eq * max_mult
            single_cap = max(target_eq * 1.0, 21.0) if sleeve == "RANGE_GRID" else (target_eq * 1.0)

            for sym in list(pending_map.keys()):
                po = pending_map.get(sym)
                if po is None:
                    continue
                pend_not = float(po.get("notional", 0.0) or 0.0)
                if w <= 0.05 or pend_not > single_cap + 1e-6:
                    ev = self._cancel_and_record_rebalance_trim(sleeve, sym, dict(po), is_live, client, filters, snapshots)
                    if ev:
                        events.append(ev)
                    continue
                # Refresh undersized DEFENSIVE-era pending orders when FUTURES_TREND weight recovers upward
                if sleeve == "FUTURES_TREND" and w >= 0.40 and target_eq >= 80.0:
                    normal_slot_floor = min(target_eq * 0.24, 35.0)
                    if pend_not > 0.0 and pend_not < normal_slot_floor:
                        ev = self.cancel_pending_order(sleeve, sym, "REBALANCE_UPSIZE", is_live, client, filters, snapshots)
                        if ev:
                            events.append(ev)

            while pending_map:
                open_notional = sum(
                    float(p["qty"]) * float((snapshots.get(s) or {}).get("close", p["entry_price"]))
                    for s, p in pos_map.items()
                )
                pend_notional = sum(float(po.get("notional", 0.0) or 0.0) for po in pending_map.values())
                if (open_notional + pend_notional) <= max_open + 1e-6:
                    break
                victim: str | None = None
                worst_rank: tuple[float, float] | None = None
                for sym, po in pending_map.items():
                    psnap = snapshots.get(sym) or {}
                    cur_px = float(psnap.get("close", 0.0) or 0.0)
                    cur_atr = float(psnap.get("atr", po.get("signal_atr", 0.0)) or 0.0)
                    dist_atr = (abs(float(po.get("limit_price", cur_px)) - cur_px) / cur_atr) if (cur_px > 0 and cur_atr > 0) else 0.0
                    rank = (dist_atr, float(po.get("notional", 0.0) or 0.0))
                    if worst_rank is None or rank > worst_rank:
                        worst_rank = rank
                        victim = sym
                if victim is None:
                    break
                ev = self._cancel_and_record_rebalance_trim(sleeve, victim, dict(pending_map[victim]), is_live, client, filters, snapshots)
                if ev:
                    events.append(ev)
        return events

    def _rebalance_cash(self, target_weights: dict[str, float], snapshots: dict[str, dict[str, Any]]) -> None:
        d_eq = self.defense_equity(snapshots)
        f_eq = self.fut_equity(snapshots)
        g_eq = self.grid_equity(snapshots)
        tot = d_eq + f_eq + g_eq
        if tot <= 0:
            return

        fut_open = sum(p["qty"] * snapshots[s]["close"] for s, p in self.fut_positions.items())
        grid_open = sum(p["qty"] * snapshots[s]["close"] for s, p in self.grid_positions.items())
        fut_pend = sum(float(po.get("notional", 0.0) or 0.0) for po in self.pending_fut_orders.values())
        grid_pend = sum(float(po.get("notional", 0.0) or 0.0) for po in self.pending_grid_orders.values())
        fut_unr = f_eq - self.fut_cash
        grid_unr = g_eq - self.grid_cash

        min_res = {
            "DEFENSE_POOL": 0.0,
            "FUTURES_TREND": max(0.55 * (fut_open + fut_pend) - fut_unr, 0.0),
            "RANGE_GRID": max(0.55 * (grid_open + grid_pend) - grid_unr, 0.0),
        }
        cur_eqs = {"DEFENSE_POOL": d_eq, "FUTURES_TREND": f_eq, "RANGE_GRID": g_eq}
        cur_cash = {"DEFENSE_POOL": self.defense_cash, "FUTURES_TREND": self.fut_cash, "RANGE_GRID": self.grid_cash}

        surpluses: dict[str, float] = {}
        deficits: dict[str, float] = {}
        for k in ("DEFENSE_POOL", "FUTURES_TREND", "RANGE_GRID"):
            diff = cur_eqs[k] - tot * target_weights[k]
            if diff > 0.25:
                avail = max(cur_cash[k] - min_res[k], 0.0)
                give = min(diff, avail)
                if give > 0.25:
                    surpluses[k] = give
            elif diff < -0.25:
                deficits[k] = -diff

        transfer = min(sum(surpluses.values()), sum(deficits.values()))
        if transfer <= 0.25:
            return
        tot_give = sum(surpluses.values())
        tot_need = sum(deficits.values())
        for k, val in surpluses.items():
            cur_cash[k] -= transfer * (val / tot_give)
        for k, val in deficits.items():
            cur_cash[k] += transfer * (val / tot_need)

        self.defense_cash = cur_cash["DEFENSE_POOL"]
        self.fut_cash = cur_cash["FUTURES_TREND"]
        self.grid_cash = cur_cash["RANGE_GRID"]

    def sync_live_wallet_split(
        self,
        target_weights: dict[str, float],
        snapshots: dict[str, dict[str, Any]],
        client: BinanceClient,
        min_transfer_usdt: float = 5.0,
        min_interval_sec: float = 0.0,
        deadband_pct: float = 0.0,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Align real Binance Spot vs USD-M Futures USDT split to DEFENSE_POOL weight safely."""
        now_ts = time.time()
        if (not force) and min_interval_sec > 0.0 and self.last_wallet_transfer_ts > 0.0:
            if (now_ts - self.last_wallet_transfer_ts) < min_interval_sec:
                return None

        spot_bal = client.get_spot_balances()
        spot_usdt = float(spot_bal.get("USDT", 0.0))
        fut_bal = client.get_futures_usdt_balance()
        fut_wallet = float(fut_bal.get("total_wallet_usdt", 0.0))
        fut_avail = float(fut_bal.get("available_usdt", 0.0))

        spot_pos_val = sum(
            float(p["qty"]) * float(snapshots[s]["close"])
            for s, p in self.spot_positions.items()
            if s in snapshots
        )
        if self.arb_pos is not None and self.arb_pos["symbol"] in snapshots:
            spot_pos_val += float(self.arb_pos["qty"]) * float(snapshots[self.arb_pos["symbol"]]["close"])

        fut_unr = sum(
            int(p["side"]) * float(p["qty"]) * (float(snapshots[s]["close"]) - float(p["entry_price"]))
            for pdict in (self.fut_positions, self.grid_positions)
            for s, p in pdict.items()
            if s in snapshots
        )

        spot_real_eq = spot_usdt + spot_pos_val
        fut_real_eq = max(fut_wallet + fut_unr, 0.0)
        total_real_eq = spot_real_eq + fut_real_eq
        if total_real_eq <= 10.0:
            return None

        target_spot_eq = total_real_eq * float(target_weights.get("DEFENSE_POOL", 0.10))
        delta = target_spot_eq - spot_real_eq
        effective_min_transfer = max(
            min_transfer_usdt,
            (total_real_eq * deadband_pct) if (not force and deadband_pct > 0.0) else 0.0,
        )
        if abs(delta) < effective_min_transfer:
            return None

        if delta > 0:
            fut_open = self.gross_futures_notional(snapshots)
            min_fut_reserve = max(fut_open * 0.60, 15.0)
            max_safe = max(min(fut_avail * 0.85, fut_wallet - min_fut_reserve), 0.0)
            amt = float(Decimal(round_step(min(delta, max_safe), "0.01")))
            if amt < min_transfer_usdt:
                return None
            res = client.transfer_usdt_between_spot_and_futures("FUTURES_TO_SPOT", amt)
        else:
            max_safe = max(spot_usdt - 1.0, 0.0)
            amt = float(Decimal(round_step(min(abs(delta), max_safe), "0.01")))
            if amt < min_transfer_usdt:
                return None
            res = client.transfer_usdt_between_spot_and_futures("SPOT_TO_FUTURES", amt)

        self.last_wallet_transfer_ts = now_ts
        return {
            "ts": datetime.now(timezone.utc).isoformat(),
            "direction": res["direction"],
            "type": res["type"],
            "amount": res["amount"],
            "tranId": res.get("tranId"),
            "spot_before": round(spot_real_eq, 2),
            "fut_before": round(fut_real_eq, 2),
            "target_spot_eq": round(target_spot_eq, 2),
        }

    def _close_spot(
        self,
        sym: str,
        fill_px: float,
        reason: str,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
        *,
        real_fee: float | None = None,
        allow_maker_first: bool = False,
    ) -> None:
        pos = self.spot_positions.pop(sym)
        if is_live and client is not None:
            try:
                client.cancel_all_open_orders(sym, "spot")
            except Exception:
                pass
            step = (filters or {}).get("spot", {}).get(sym, {}).get("stepSize", "0.0001")
            tick = (filters or {}).get("spot", {}).get(sym, {}).get("tickSize", "0.01")
            q_str = round_step(pos["qty"], step)
            if Decimal(q_str) > 0:
                if (allow_maker_first or str(reason or "").upper() in _NON_EMERGENCY_CLOSE_REASONS) and _should_use_maker_first(is_live, client):
                    mres = client.execute_maker_first_order(sym, "spot", "SELL", q_str, tick, step, reduce_only=False)
                    if float(mres.get("avg_price", 0.0) or 0.0) > 0:
                        fill_px = float(mres["avg_price"])
                else:
                    resp = client.place_spot_market_order(sym, "SELL", quantity=q_str)
                    if isinstance(resp, dict):
                        try:
                            ex_q = float(resp.get("executedQty", 0.0) or 0.0)
                            cq_q = float(resp.get("cummulativeQuoteQty", 0.0) or 0.0)
                            if ex_q > 0 and cq_q > 0:
                                fill_px = cq_q / ex_q
                        except Exception:
                            pass

        gross = pos["qty"] * fill_px
        fee = float(real_fee) if real_fee is not None else (gross * SPOT_FEE_RATE)
        proceeds = max(gross - fee, 0.0)
        self.defense_cash += proceeds
        self.fees_paid += fee
        pnl = proceeds - pos["entry_cost"]
        self._record_trade(
            trades_log,
            "SPOT_CORE",
            sym,
            "LONG",
            pos["qty"] * pos["entry_price"],
            pnl,
            pos["entry_fee"] + fee,
            reason,
            qty=pos["qty"],
            entry_price=pos["entry_price"],
            exit_price=fill_px,
            market_type="现货",
            return_pct=(pnl / pos["entry_cost"] * 100.0 if pos["entry_cost"] > 0 else 0.0),
        )

    def _close_fut(
        self,
        bucket: str,
        positions_dict: dict[str, dict[str, Any]],
        sym: str,
        fill_px: float,
        reason: str,
        is_maker: bool,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
        *,
        real_fee: float | None = None,
        allow_maker_first: bool = False,
    ) -> None:
        pos = positions_dict.pop(sym)
        blended_fee: float | None = None
        if is_live and client is not None:
            try:
                client.cancel_all_open_orders(sym, "futures")
            except Exception:
                pass
            step = (filters or {}).get("futures", {}).get(sym, {}).get("stepSize", "0.001")
            tick = (filters or {}).get("futures", {}).get(sym, {}).get("tickSize", "0.01")
            q_str = round_step(pos["qty"], step)
            if Decimal(q_str) > 0:
                close_side = "SELL" if pos["side"] == 1 else "BUY"
                if (allow_maker_first or str(reason or "").upper() in _NON_EMERGENCY_CLOSE_REASONS) and _should_use_maker_first(is_live, client):
                    mres = client.execute_maker_first_order(sym, "futures", close_side, q_str, tick, step, reduce_only=True)
                    if float(mres.get("avg_price", 0.0) or 0.0) > 0:
                        fill_px = float(mres["avg_price"])
                    is_maker = bool(mres.get("is_maker", False))
                    mq = float(mres.get("maker_qty", 0.0) or 0.0)
                    tq = float(mres.get("taker_qty", 0.0) or 0.0)
                    if mq + tq > 0 and fill_px > 0:
                        blended_fee = mq * fill_px * PERP_MAKER_FEE_RATE + tq * fill_px * PERP_FEE_RATE
                else:
                    resp = client.place_futures_market_order(sym, close_side, q_str, reduce_only=True)
                    if isinstance(resp, dict):
                        try:
                            avg_px = float(resp.get("avgPrice", 0.0) or 0.0)
                            if avg_px > 0:
                                fill_px = avg_px
                        except Exception:
                            pass

        raw_pnl = pos["side"] * pos["qty"] * (fill_px - pos["entry_price"])
        if real_fee is not None:
            fee = float(real_fee)
        elif blended_fee is not None:
            fee = blended_fee
        else:
            fee_rate = PERP_MAKER_FEE_RATE if is_maker else PERP_FEE_RATE
            fee = pos["qty"] * fill_px * fee_rate
        if bucket == "FUTURES_TREND":
            self.fut_cash += raw_pnl - fee
        else:
            self.grid_cash += raw_pnl - fee
        self.fees_paid += fee
        pnl = raw_pnl - pos["entry_fee"] - fee
        self._record_trade(
            trades_log,
            bucket,
            sym,
            "LONG" if pos["side"] == 1 else "SHORT",
            pos["qty"] * pos["entry_price"],
            pnl,
            pos["entry_fee"] + fee,
            reason,
            qty=pos["qty"],
            entry_price=pos["entry_price"],
            exit_price=fill_px,
            market_type="U本位永续合约",
        )

    def _replace_live_futures_stop(
        self,
        sym: str,
        pos: dict[str, Any],
        stop_px: float,
        client: BinanceClient,
        filters: dict[str, dict[str, dict[str, str]]] | None,
    ) -> None:
        """Replace Binance protective STOP_MARKET cleanly after a stop tightens."""
        close_side = "SELL" if int(pos["side"]) == 1 else "BUY"
        f_tick = (filters or {}).get("futures", {}).get(sym, {}).get("tickSize", "0.01")
        try:
            client.cancel_all_open_orders(sym, "futures")
        except Exception:
            pass
        try:
            client.place_futures_stop_market(sym, close_side, round_tick(stop_px, f_tick))
            pos.pop("stop_order_error", None)
        except Exception as exc:
            if is_protective_order_conflict(exc):
                pos.pop("stop_order_error", None)
            else:
                pos["stop_order_error"] = str(exc)[:140]

    def _partial_close_fut_tp1(
        self,
        sym: str,
        snap: dict[str, Any],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
        use_high_low: bool = True,
    ) -> str | None:
        """Close 50% of a winning FUTURES_TREND position at +6.0*ATR and move SL to breakeven+0.2*ATR."""
        pos = self.fut_positions.get(sym)
        cur_atr = float(snap.get("atr", 0.0) or 0.0)
        if not pos or pos.get("tp1_done") or cur_atr <= 0:
            return None
        side = int(pos["side"])
        ep = float(pos["entry_price"])
        old_qty = float(pos["qty"])
        if old_qty <= 0 or ep <= 0:
            return None
        tp1_target = ep + side * FUTURES_TP1_ATR_MULT * cur_atr
        ref_hi = float(snap.get("high", snap["close"]) if use_high_low else snap["close"])
        ref_lo = float(snap.get("low", snap["close"]) if use_high_low else snap["close"])
        hit = (side == 1 and ref_hi >= tp1_target) or (side == -1 and ref_lo <= tp1_target)
        if not hit:
            return None

        if use_high_low:
            o_px = float(snap.get("open", tp1_target) or tp1_target)
            fill_px = max(o_px, tp1_target) if side == 1 else min(o_px, tp1_target)
        else:
            fill_px = float(snap["close"])

        be_stop = ep + side * FUTURES_TP1_BE_ATR * cur_atr
        new_stop = max(float(pos["stop_price"]), be_stop) if side == 1 else min(float(pos["stop_price"]), be_stop)
        close_qty = old_qty * FUTURES_TP1_CLOSE_FRAC
        is_maker = True
        fee = close_qty * fill_px * PERP_MAKER_FEE_RATE
        did_partial = True

        if is_live and client is not None:
            f_step = (filters or {}).get("futures", {}).get(sym, {}).get("stepSize", "0.001")
            f_tick = (filters or {}).get("futures", {}).get(sym, {}).get("tickSize", "0.01")
            q_str = round_step(close_qty, f_step)
            step_qty = float(Decimal(q_str))
            rem_qty = old_qty - step_qty
            min_not = PERP_MIN_NOTIONAL.get(sym, 10.0)
            if step_qty <= 0 or (step_qty * fill_px) < min_not or (rem_qty * fill_px) < min_not:
                # Avoid splitting below Binance minimum notional; lock BE stop cleanly instead.
                did_partial = False
            else:
                close_side = "SELL" if side == 1 else "BUY"
                if _should_use_maker_first(is_live, client):
                    mres = client.execute_maker_first_order(sym, "futures", close_side, q_str, f_tick, f_step, reduce_only=True)
                    ex_q = float(mres.get("executed_qty", 0.0) or 0.0)
                    if ex_q <= 0:
                        return None
                    close_qty = min(ex_q, old_qty)
                    if float(mres.get("avg_price", 0.0) or 0.0) > 0:
                        fill_px = float(mres["avg_price"])
                    is_maker = bool(mres.get("is_maker", False))
                    mq = float(mres.get("maker_qty", 0.0) or 0.0)
                    tq = float(mres.get("taker_qty", 0.0) or 0.0)
                    if mq + tq > 0:
                        fee = mq * fill_px * PERP_MAKER_FEE_RATE + tq * fill_px * PERP_FEE_RATE
                    else:
                        fee = close_qty * fill_px * (PERP_MAKER_FEE_RATE if is_maker else PERP_FEE_RATE)
                else:
                    resp = client.place_futures_market_order(sym, close_side, q_str, reduce_only=True)
                    close_qty = min(step_qty, old_qty)
                    if isinstance(resp, dict) and float(resp.get("avgPrice", 0.0) or 0.0) > 0:
                        fill_px = float(resp["avgPrice"])
                    is_maker = False
                    fee = close_qty * fill_px * PERP_FEE_RATE

        pos["tp1_done"] = True
        pos["tp1_price"] = fill_px
        stop_moved = (side == 1 and new_stop > float(pos["stop_price"])) or (side == -1 and new_stop < float(pos["stop_price"]))
        if stop_moved:
            pos["stop_price"] = new_stop
        if did_partial and close_qty > 0:
            frac = min(max(close_qty / old_qty, 0.0), 1.0)
            entry_fee_part = float(pos.get("entry_fee", 0.0)) * frac
            pos["entry_fee"] = max(float(pos.get("entry_fee", 0.0)) - entry_fee_part, 0.0)
            raw_pnl = side * close_qty * (fill_px - ep)
            self.fut_cash += raw_pnl - fee
            self.fees_paid += fee
            pnl = raw_pnl - entry_fee_part - fee
            pos["qty"] = max(old_qty - close_qty, 0.0)
            reason = "TP1_6.0ATR" if use_high_low else "RT_TP1_6.0ATR"
            self._record_trade(
                trades_log,
                "FUTURES_TREND",
                sym,
                "LONG" if side == 1 else "SHORT",
                close_qty * ep,
                pnl,
                entry_fee_part + fee,
                reason,
                qty=close_qty,
                entry_price=ep,
                exit_price=fill_px,
                market_type="U本位永续合约",
            )
            if pos["qty"] <= 1e-12:
                self.fut_positions.pop(sym, None)
        if is_live and client is not None and stop_moved and sym in self.fut_positions:
            self._replace_live_futures_stop(sym, pos, float(pos["stop_price"]), client, filters)
        return f"RT_TP1:FUT:{sym}" if did_partial else f"RT_TP1_BE:FUT:{sym}"

    def _close_arb(
        self,
        fill_px: float,
        reason: str,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
    ) -> None:
        if self.arb_pos is None:
            return
        arb = self.arb_pos
        self.arb_pos = None
        sym = arb["symbol"]
        if is_live and client is not None:
            spot_step = (filters or {}).get("spot", {}).get(sym, {}).get("stepSize", "0.0001")
            fut_step = (filters or {}).get("futures", {}).get(sym, {}).get("stepSize", "0.001")
            sq = round_step(arb["qty"], spot_step)
            fq = round_step(arb["qty"], fut_step)
            if Decimal(sq) > 0:
                client.place_spot_market_order(sym, "SELL", quantity=sq)
            if Decimal(fq) > 0:
                client.place_futures_market_order(sym, "BUY", fq, reduce_only=True)

        spot_fill = fill_px * (1.0 - SLIPPAGE_RATE)
        perp_fill = fill_px * (1.0 + SLIPPAGE_RATE)
        spot_gross = arb["qty"] * spot_fill
        s_fee = spot_gross * SPOT_FEE_RATE
        p_fee = arb["qty"] * perp_fill * PERP_FEE_RATE
        perp_pnl = arb["qty"] * (arb["perp_entry_price"] - perp_fill)
        returned = max(spot_gross - s_fee + arb["perp_margin"] + perp_pnl - p_fee, 0.0)
        self.defense_cash += returned
        self.fees_paid += s_fee + p_fee
        net_ex_fund = returned - (arb["qty"] * arb["spot_entry_price"] + arb["perp_margin"] + arb["entry_fee"])
        self._record_trade(
            trades_log,
            "FUNDING_ARB",
            sym,
            "DELTA_NEUTRAL",
            arb["qty"] * arb["spot_entry_price"],
            net_ex_fund,
            arb["entry_fee"] + s_fee + p_fee,
            reason,
            qty=arb["qty"],
            entry_price=arb["spot_entry_price"],
            exit_price=spot_fill,
            market_type="现货+合约期现套利",
        )

    def _bucket_pending_spec(
        self, bucket: str
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], int]:
        if bucket == "RANGE_GRID":
            return self.pending_grid_orders, self.grid_positions, GRID_MAX_SLOTS
        return self.pending_fut_orders, self.fut_positions, FUTURES_MAX_SLOTS

    def _promote_pending_limit_fill(
        self,
        bucket: str,
        sym: str,
        po: dict[str, Any],
        fill_qty: float,
        fill_px: float,
        fee: float,
        snapshots: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
    ) -> str:
        """Promote a filled pending Maker limit entry into an active protected FUTURES_TREND or RANGE_GRID position."""
        side = int(po["side"])
        snap = snapshots.get(sym) or {}
        cur_atr = float(snap.get("atr") or po.get("signal_atr") or 0.0)
        if bucket == "RANGE_GRID":
            stop_px = (
                (max(fill_px - 2.0 * cur_atr, fill_px * 0.85) if side == 1 else fill_px + 2.0 * cur_atr)
                if cur_atr > 0
                else float(po.get("stop_price_est", fill_px * (0.94 if side == 1 else 1.06)))
            )
            tp_px = float(po.get("tp_price") or snap.get("ema20") or fill_px * (1.03 if side == 1 else 0.97))
            self.grid_cash -= fee
            self.fees_paid += fee
            self.grid_positions[sym] = {
                "side": side,
                "qty": fill_qty,
                "entry_price": fill_px,
                "entry_fee": fee,
                "stop_price": stop_px,
                "tp_price": tp_px,
                "bars_held": 0,
                "entry_mode": "GRID_MAKER",
                "limit_price": float(po.get("limit_price", fill_px)),
            }
            if is_live and client is not None:
                close_side = "SELL" if side == 1 else "BUY"
                f_meta = (filters or {}).get("futures", {}).get(sym, {})
                f_tick = f_meta.get("tickSize", "0.01")
                f_step = f_meta.get("stepSize", "0.001")
                try:
                    client.place_futures_stop_market(sym, close_side, round_tick(stop_px, f_tick))
                except Exception as exc:
                    if is_protective_order_conflict(exc):
                        self.grid_positions[sym].pop("stop_order_error", None)
                    else:
                        self.grid_positions[sym]["stop_order_error"] = str(exc)[:140]
                try:
                    q_str = round_step(fill_qty, f_step)
                    if Decimal(q_str) > 0:
                        client.place_futures_limit_tp(sym, close_side, q_str, round_tick(tp_px, f_tick))
                except Exception as exc:
                    self.grid_positions[sym]["tp_order_error"] = str(exc)[:140]
            self._emit_position_opened(
                is_live=is_live,
                sleeve="RANGE_GRID",
                symbol=sym,
                side="LONG" if side == 1 else "SHORT",
                qty=fill_qty,
                entry_price=fill_px,
                entry_fee=fee,
                stop_price=stop_px,
                tp_price=tp_px,
                entry_mode="GRID_MAKER",
            )
            return f"RT_LIMIT_FILL:RANGE_GRID:{sym}:{'LONG' if side == 1 else 'SHORT'}"

        cur_e60 = snap.get("ema60", po.get("signal_ema60"))
        stop_px = _compute_fut_initial_stop(side, fill_px, cur_atr, float(cur_e60) if cur_e60 is not None else None)
        self.fut_cash -= fee
        self.fees_paid += fee
        self.fut_positions[sym] = {
            "side": side,
            "qty": fill_qty,
            "entry_price": fill_px,
            "entry_fee": fee,
            "stop_price": stop_px,
            "highest_high": fill_px,
            "lowest_low": fill_px,
            "bars_held": 0,
            "tp1_done": False,
            "entry_mode": "ATR_PULLBACK",
            "limit_price": float(po.get("limit_price", fill_px)),
            "signal_close": float(po.get("signal_close", fill_px)),
        }
        if is_live and client is not None:
            close_side = "SELL" if side == 1 else "BUY"
            f_tick = (filters or {}).get("futures", {}).get(sym, {}).get("tickSize", "0.01")
            try:
                client.place_futures_stop_market(sym, close_side, round_tick(stop_px, f_tick))
            except Exception as exc:
                if is_protective_order_conflict(exc):
                    self.fut_positions[sym].pop("stop_order_error", None)
                else:
                    self.fut_positions[sym]["stop_order_error"] = str(exc)[:140]
        self._emit_position_opened(
            is_live=is_live,
            sleeve="FUTURES_TREND",
            symbol=sym,
            side="LONG" if side == 1 else "SHORT",
            qty=fill_qty,
            entry_price=fill_px,
            entry_fee=fee,
            stop_price=stop_px,
            entry_mode="ATR_PULLBACK",
        )
        return f"RT_LIMIT_FILL:FUTURES_TREND:{sym}:{'LONG' if side == 1 else 'SHORT'}"

    def _promote_pending_fut_fill(
        self,
        sym: str,
        po: dict[str, Any],
        fill_qty: float,
        fill_px: float,
        fee: float,
        snapshots: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
    ) -> str:
        """Promote a filled Option-A limit entry into an active protected FUTURES_TREND position."""
        return self._promote_pending_limit_fill(
            "FUTURES_TREND", sym, po, fill_qty, fill_px, fee, snapshots, is_live, client, filters
        )

    def _finalize_live_pending_fill(
        self,
        sym: str,
        po: dict[str, Any],
        fill_qty: float,
        fill_px: float,
        snapshots: dict[str, dict[str, Any]],
        client: BinanceClient,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        bucket: str = "FUTURES_TREND",
    ) -> str:
        """Compute maker-aware fee from Binance trades when available and promote pending fill."""
        open_side = "BUY" if int(po["side"]) == 1 else "SELL"
        real_px, real_fee, real_maker = _lookup_recent_futures_close_fill(
            client, sym, open_side, fill_qty, order_id=po.get("order_id")
        )
        eff_px = float(real_px) if (real_px is not None and real_px > 0) else fill_px
        if real_fee is not None and real_fee > 0:
            eff_fee = float(real_fee)
        else:
            rate = PERP_MAKER_FEE_RATE if (real_maker is None or real_maker) else PERP_FEE_RATE
            eff_fee = fill_qty * eff_px * rate
        return self._promote_pending_limit_fill(bucket, sym, po, fill_qty, eff_px, eff_fee, snapshots, True, client, filters)

    def cancel_pending_order(
        self,
        bucket: str,
        sym: str,
        reason: str,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        snapshots: dict[str, dict[str, Any]],
    ) -> str | None:
        """Cancel an open pending limit order in a bucket cleanly, promoting any race-condition fill."""
        pending_map, _, _ = self._bucket_pending_spec(bucket)
        po = pending_map.pop(sym, None)
        if po is None:
            return None
        if is_live and client is not None and po.get("order_id") is not None:
            try:
                client.cancel_order(sym, po["order_id"], "futures")
            except Exception:
                pass
            try:
                st_resp = client.get_order_status(sym, po["order_id"], "futures")
                ex_q, ex_px = _extract_futures_order_fill(st_resp)
                if ex_q > 0:
                    fill_px = ex_px if ex_px > 0 else float(po["limit_price"])
                    return self._finalize_live_pending_fill(sym, po, ex_q, fill_px, snapshots, client, filters, bucket=bucket)
            except Exception:
                pass
        return f"RT_LIMIT_CANCEL:{reason}:{sym}"

    def cancel_pending_fut_order(
        self,
        sym: str,
        reason: str,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        snapshots: dict[str, dict[str, Any]],
    ) -> str | None:
        """Cancel an open pending FUTURES_TREND limit order cleanly, promoting any race-condition fill."""
        return self.cancel_pending_order("FUTURES_TREND", sym, reason, is_live, client, filters, snapshots)

    def cancel_all_pending_fut_orders(
        self,
        reason: str,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        snapshots: dict[str, dict[str, Any]],
    ) -> list[str]:
        evs: list[str] = []
        for bucket, pmap in (("FUTURES_TREND", self.pending_fut_orders), ("RANGE_GRID", self.pending_grid_orders)):
            for sym in list(pmap.keys()):
                ev = self.cancel_pending_order(bucket, sym, reason, is_live, client, filters, snapshots)
                if ev:
                    evs.append(ev)
        return evs

    def _process_pending_bucket_orders(
        self,
        bucket: str,
        price_snaps: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        live_snapshots: dict[str, dict[str, Any]] | None = None,
        now_ts: float | None = None,
        live_fut: dict[str, dict[str, Any]] | None = None,
        open_orders_by_id: dict[str, dict[str, Any]] | None = None,
    ) -> list[str]:
        """Reconcile fills, TTL expirations, and invalidations on pending Maker limit orders for a sleeve."""
        pending_map, pos_map, max_slots = self._bucket_pending_spec(bucket)
        if not pending_map:
            return []
        events: list[str] = []
        eff_now = time.time() if now_ts is None else float(now_ts)
        ref_snaps = live_snapshots if live_snapshots is not None else price_snaps
        fut_pos_map = live_fut if live_fut is not None else ({} if not (is_live and client is not None) else client.get_futures_positions())
        default_ttl = GRID_LIMIT_TTL_SEC if bucket == "RANGE_GRID" else 86400.0
        cash_avail = self.grid_cash if bucket == "RANGE_GRID" else self.fut_cash

        for sym in list(pending_map.keys()):
            po = pending_map[sym]
            if sym in pos_map or sym in self.fut_positions or sym in self.grid_positions:
                pending_map.pop(sym, None)
                continue
            side = int(po["side"])
            limit_px = float(po["limit_price"])
            ttl_sec = float(po.get("ttl_sec", default_ttl) or default_ttl)
            snap_ref = ref_snaps.get(sym) or price_snaps.get(sym) or {}
            px_snap = price_snaps.get(sym) or snap_ref

            cur_bar_ts = int(snap_ref.get("bar_open_ts", 0) or 0)
            po_bar_ts = int(po.get("bar_open_ts", 0) or 0)
            expired = (eff_now >= float(po.get("expires_at", 0.0))) or (
                cur_bar_ts > 0 and po_bar_ts > 0 and (cur_bar_ts - po_bar_ts) >= int(ttl_sec * 1000)
            )
            e20 = snap_ref.get("ema20")
            e60 = snap_ref.get("ema60")
            c_ref = snap_ref.get("close")
            if bucket == "RANGE_GRID":
                adx_v = snap_ref.get("adx")
                tp_ref = po.get("tp_price")
                invalidated = (
                    adx_v is not None and float(adx_v) >= 26.0
                ) or (
                    c_ref is not None
                    and tp_ref is not None
                    and ((side == 1 and float(c_ref) >= float(tp_ref)) or (side == -1 and float(c_ref) <= float(tp_ref)))
                )
            else:
                invalidated = (
                    e20 is not None
                    and e60 is not None
                    and c_ref is not None
                    and (
                        (side == 1 and float(c_ref) < float(e60) and float(e20) < float(e60))
                        or (side == -1 and float(c_ref) > float(e60) and float(e20) > float(e60))
                    )
                )
            # V2.3: Clear stale runaway FUTURES_TREND limits once aged >= 1 bar (4h) and price drifted >= 2.0*ATR
            live_px_cur = float((px_snap or {}).get("close", c_ref or 0.0) or 0.0)
            eff_atr_cur = float((snap_ref or {}).get("atr", po.get("signal_atr", 0.0)) or 0.0)
            order_age_sec = max(0.0, eff_now - float(po.get("created_at", eff_now) or eff_now))
            drifted = (
                bucket == "FUTURES_TREND"
                and FUTURES_DRIFT_CANCEL_ATR > 0.0
                and order_age_sec >= FUTURES_DRIFT_CANCEL_MIN_AGE_SEC
                and _core_is_pending_drifted(
                    side, limit_px, live_px_cur, eff_atr_cur, max_drift_atr=FUTURES_DRIFT_CANCEL_ATR
                )
            )

            if is_live and client is not None:
                oid = po.get("order_id")
                st_resp: dict[str, Any] = {}
                if oid is not None:
                    if open_orders_by_id is not None:
                        st_resp = open_orders_by_id.get(str(oid)) or {}
                    if not st_resp:
                        st_resp = client.get_order_status(sym, oid, "futures")
                st_up = str((st_resp or {}).get("status", "")).upper()
                ex_q, ex_px = _extract_futures_order_fill(st_resp)
                live_p = fut_pos_map.get(sym)

                if st_up == "FILLED" or (
                    live_p is not None and float(live_p.get("qty", 0.0) or 0.0) > 0 and st_up in ("CANCELED", "EXPIRED", "REJECTED")
                ):
                    fill_qty = ex_q if ex_q > 0 else float(live_p["qty"])
                    fill_px = ex_px if ex_px > 0 else (
                        float(live_p["entry_price"]) if live_p and float(live_p.get("entry_price", 0.0) or 0.0) > 0 else limit_px
                    )
                    pending_map.pop(sym, None)
                    events.append(self._finalize_live_pending_fill(sym, po, fill_qty, fill_px, ref_snaps, client, filters, bucket=bucket))
                    continue

                if st_up in ("CANCELED", "EXPIRED", "REJECTED"):
                    pending_map.pop(sym, None)
                    if ex_q > 0:
                        events.append(self._finalize_live_pending_fill(sym, po, ex_q, ex_px if ex_px > 0 else limit_px, ref_snaps, client, filters, bucket=bucket))
                    else:
                        events.append(f"RT_LIMIT_EXTERNAL_CANCEL:{sym}")
                    continue

                if invalidated or expired or drifted:
                    if invalidated:
                        reason = "GRID_INVALID" if bucket == "RANGE_GRID" else "TREND_FLIP"
                    elif expired:
                        reason = "EXPIRED"
                    else:
                        reason = "DRIFT_EXPIRED"
                    ev = self.cancel_pending_order(bucket, sym, reason, True, client, filters, ref_snaps)
                    if ev:
                        events.append(ev)
                    continue

                if st_up:
                    po["order_status"] = st_up
                po["filled_qty_so_far"] = ex_q
                continue

            if expired:
                pending_map.pop(sym, None)
                events.append(f"RT_LIMIT_CANCEL:EXPIRED:{sym}")
                continue

            px_bar_ts = int(px_snap.get("bar_open_ts", 0) or 0) if px_snap else 0
            same_or_earlier_bar = px_bar_ts > 0 and po_bar_ts > 0 and px_bar_ts <= po_bar_ts
            if px_snap and len(pos_map) < max_slots and not same_or_earlier_bar:
                o_px = float(px_snap.get("open", px_snap.get("close", 0.0)) or 0.0)
                h_px = float(px_snap.get("high", px_snap.get("close", 0.0)) or 0.0)
                l_px = float(px_snap.get("low", px_snap.get("close", 0.0)) or 0.0)
                hit = (side == 1 and l_px > 0 and l_px <= limit_px) or (side == -1 and h_px >= limit_px)
                if hit:
                    fill_px = min(o_px, limit_px) if (side == 1 and o_px > 0) else (max(o_px, limit_px) if (side == -1 and o_px > 0) else limit_px)
                    fill_qty = float(po["qty"])
                    fee = fill_qty * fill_px * PERP_MAKER_FEE_RATE
                    if fee < cash_avail:
                        pending_map.pop(sym, None)
                        events.append(self._promote_pending_limit_fill(bucket, sym, po, fill_qty, fill_px, fee, ref_snaps, False, None, None))
                        continue

            if invalidated:
                pending_map.pop(sym, None)
                reason = "GRID_INVALID" if bucket == "RANGE_GRID" else "TREND_FLIP"
                events.append(f"RT_LIMIT_CANCEL:{reason}:{sym}")
            elif drifted and not same_or_earlier_bar:
                pending_map.pop(sym, None)
                events.append(f"RT_LIMIT_CANCEL:DRIFT_EXPIRED:{sym}")

        return events

    def process_pending_fut_orders(
        self,
        price_snaps: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        live_snapshots: dict[str, dict[str, Any]] | None = None,
        now_ts: float | None = None,
    ) -> list[str]:
        """Reconcile fills, TTL expirations, and trend-flip cancellations on pending Futures & Grid limit orders."""
        if not self.pending_fut_orders and not self.pending_grid_orders:
            return []
        live_fut: dict[str, dict[str, Any]] | None = None
        open_orders_by_id: dict[str, dict[str, Any]] | None = None
        if is_live and client is not None:
            live_fut = client.get_futures_positions()
            total_pending = len(self.pending_fut_orders) + len(self.pending_grid_orders)
            if total_pending >= 2 and hasattr(client, "get_futures_open_orders"):
                try:
                    rows = client.get_futures_open_orders()
                    if isinstance(rows, list):
                        open_orders_by_id = {
                            str(o["orderId"]): o
                            for o in rows
                            if isinstance(o, dict) and o.get("orderId") is not None
                        }
                except Exception:
                    open_orders_by_id = None
        events: list[str] = []
        if self.pending_fut_orders:
            events.extend(
                self._process_pending_bucket_orders(
                    "FUTURES_TREND", price_snaps, is_live, client, filters,
                    live_snapshots=live_snapshots, now_ts=now_ts, live_fut=live_fut,
                    open_orders_by_id=open_orders_by_id,
                )
            )
        if self.pending_grid_orders:
            events.extend(
                self._process_pending_bucket_orders(
                    "RANGE_GRID", price_snaps, is_live, client, filters,
                    live_snapshots=live_snapshots, now_ts=now_ts, live_fut=live_fut,
                    open_orders_by_id=open_orders_by_id,
                )
            )
        return events

    def flatten_all(
        self,
        snapshots: dict[str, dict[str, Any]],
        reason: str,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
    ) -> None:
        self.cancel_all_pending_fut_orders(reason, is_live, client, filters, snapshots)
        for sym in list(self.spot_positions.keys()):
            self._close_spot(sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE), reason, is_live, client, filters, trades_log)
        for sym in list(self.fut_positions.keys()):
            side = self.fut_positions[sym]["side"]
            self._close_fut("FUTURES_TREND", self.fut_positions, sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), reason, False, is_live, client, filters, trades_log)
        for sym in list(self.grid_positions.keys()):
            side = self.grid_positions[sym]["side"]
            self._close_fut("RANGE_GRID", self.grid_positions, sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), reason, False, is_live, client, filters, trades_log)
        if self.arb_pos is not None:
            self._close_arb(snapshots[self.arb_pos["symbol"]]["close"], reason, is_live, client, filters, trades_log)

    def reconcile_live_positions(
        self,
        snapshots: dict[str, dict[str, Any]],
        client: BinanceClient,
        trades_log: list[dict[str, Any]],
    ) -> list[str]:
        """Sync local ledger against Binance reality so exchange-closed stops never trigger duplicate orders."""
        reconciled: list[str] = []
        live_fut = client.get_futures_positions() if (self.fut_positions or self.grid_positions or self.arb_pos) else {}
        live_spot = client.get_spot_balances() if (self.spot_positions or self.arb_pos) else {}

        for bucket, pos_dict in (("FUTURES_TREND", self.fut_positions), ("RANGE_GRID", self.grid_positions)):
            for sym in list(pos_dict.keys()):
                live_p = live_fut.get(sym)
                if live_p is None or live_p["qty"] <= 0:
                    pos = pos_dict[sym]
                    snap = snapshots[sym]
                    try:
                        client.cancel_all_open_orders(sym, "futures")
                    except Exception:
                        pass
                    side = pos["side"]
                    close_side = "SELL" if side == 1 else "BUY"
                    tp_px = pos.get("tp_price")
                    if side == 1 and snap["low"] <= pos["stop_price"]:
                        fill_px = min(snap["open"], pos["stop_price"]) * (1.0 - SLIPPAGE_RATE)
                        is_maker = False
                    elif side == 1 and tp_px is not None and snap["high"] >= tp_px:
                        fill_px = max(snap["open"], tp_px)
                        is_maker = True
                    elif side == -1 and snap["high"] >= pos["stop_price"]:
                        fill_px = max(snap["open"], pos["stop_price"]) * (1.0 + SLIPPAGE_RATE)
                        is_maker = False
                    elif side == -1 and tp_px is not None and snap["low"] <= tp_px:
                        fill_px = min(snap["open"], tp_px)
                        is_maker = True
                    else:
                        fill_px = snap["close"]
                        is_maker = False
                    real_px, real_fee, real_maker = _lookup_recent_futures_close_fill(client, sym, close_side, float(pos["qty"]))
                    if real_px is not None and real_px > 0:
                        fill_px = real_px
                    if real_maker is not None:
                        is_maker = real_maker
                    self._close_fut(
                        bucket, pos_dict, sym, fill_px, "EXCHANGE_AUTO_CLOSED",
                        is_maker, False, None, None, trades_log,
                        real_fee=real_fee,
                    )
                    reconciled.append(f"{bucket}:{sym}")

        for sym in list(self.spot_positions.keys()):
            pos = self.spot_positions[sym]
            base_asset = sym[:-4] if sym.endswith("USDT") else sym
            if live_spot.get(base_asset, 0.0) < pos["qty"] * 0.5:
                snap = snapshots[sym]
                try:
                    client.cancel_all_open_orders(sym, "spot")
                except Exception:
                    pass
                fill_px = (
                    min(snap["open"], pos["stop_price"]) * (1.0 - SLIPPAGE_RATE)
                    if snap["low"] <= pos["stop_price"]
                    else snap["close"] * (1.0 - SLIPPAGE_RATE)
                )
                real_px, real_fee = _lookup_recent_spot_sell_fill(client, sym, float(pos["qty"]))
                if real_px is not None and real_px > 0:
                    fill_px = real_px
                self._close_spot(sym, fill_px, "EXCHANGE_AUTO_CLOSED", False, None, None, trades_log, real_fee=real_fee)
                reconciled.append(f"SPOT_CORE:{sym}")

        return reconciled

    def audit_and_repair_live_stops(
        self,
        client: BinanceClient,
        filters: dict[str, dict[str, dict[str, str]]] | None,
    ) -> dict[str, Any]:
        """Audit all open live positions against Binance protective orders and re-place any missing stops."""
        now_iso = datetime.now(timezone.utc).isoformat()
        repaired: list[dict[str, Any]] = []
        errors: list[str] = []
        checked = 0
        cleared = False

        if self.fut_positions or self.grid_positions:
            open_algo: list[dict[str, Any]] = []
            open_std: list[dict[str, Any]] = []
            open_algo_ok = True
            open_std_ok = True
            try:
                open_algo = client.get_futures_open_algo_orders()
            except Exception as exc:
                open_algo_ok = False
                errors.append(f"futures:openAlgoOrders:{str(exc)[:120]}")
            if self.grid_positions and hasattr(client, "get_futures_open_orders"):
                try:
                    open_std = client.get_futures_open_orders()
                except Exception as exc:
                    open_std_ok = False
                    errors.append(f"futures:openOrders:{str(exc)[:120]}")

            for bucket, pos_dict in (("FUTURES_TREND", self.fut_positions), ("RANGE_GRID", self.grid_positions)):
                for sym, pos in pos_dict.items():
                    checked += 1
                    close_side = "SELL" if int(pos["side"]) == 1 else "BUY"
                    f_meta = (filters or {}).get("futures", {}).get(sym, {})
                    f_tick = f_meta.get("tickSize", "0.01")
                    f_step = f_meta.get("stepSize", "0.001")
                    has_stop = open_algo_ok and any(
                        str(o.get("symbol", "")).upper() == sym
                        and str(o.get("side", "")).upper() == close_side
                        and "STOP" in str(o.get("orderType") or o.get("type") or "").upper()
                        for o in open_algo
                    )
                    if open_algo_ok and not has_stop:
                        sp_str = round_tick(float(pos["stop_price"]), f_tick)
                        try:
                            client.place_futures_stop_market(sym, close_side, sp_str)
                            if pos.pop("stop_order_error", None) is not None:
                                cleared = True
                            repaired.append({
                                "market": "futures",
                                "bucket": bucket,
                                "symbol": sym,
                                "action": "REPAIRED_STOP_MARKET",
                                "stop_price": sp_str,
                            })
                        except Exception as exc:
                            if is_protective_order_conflict(exc):
                                if pos.pop("stop_order_error", None) is not None:
                                    cleared = True
                            else:
                                pos["stop_order_error"] = str(exc)[:140]
                                errors.append(f"futures:{sym}:STOP_MARKET:{str(exc)[:120]}")
                    elif has_stop:
                        # Exchange already holds a same-side STOP for this symbol: drop any stale error flag.
                        if pos.pop("stop_order_error", None) is not None:
                            cleared = True

                    if bucket == "RANGE_GRID" and pos.get("tp_price") and open_std_ok:
                        has_tp = any(
                            str(o.get("symbol", "")).upper() == sym
                            and str(o.get("side", "")).upper() == close_side
                            and str(o.get("type", "")).upper() == "LIMIT"
                            for o in open_std
                        )
                        if not has_tp:
                            tp_str = round_tick(float(pos["tp_price"]), f_tick)
                            q_str = round_step(float(pos["qty"]), f_step)
                            try:
                                if Decimal(q_str) > 0:
                                    client.place_futures_limit_tp(sym, close_side, q_str, tp_str)
                                    if pos.pop("tp_order_error", None) is not None:
                                        cleared = True
                                    repaired.append({
                                        "market": "futures",
                                        "bucket": bucket,
                                        "symbol": sym,
                                        "action": "REPAIRED_LIMIT_TP",
                                        "tp_price": tp_str,
                                    })
                            except Exception as exc:
                                pos["tp_order_error"] = str(exc)[:140]
                                errors.append(f"futures:{sym}:LIMIT_TP:{str(exc)[:120]}")
                        elif pos.pop("tp_order_error", None) is not None:
                            cleared = True

        if self.spot_positions:
            open_spot: list[dict[str, Any]] = []
            open_spot_ok = True
            if hasattr(client, "get_spot_open_orders"):
                try:
                    open_spot = client.get_spot_open_orders()
                except Exception as exc:
                    open_spot_ok = False
                    errors.append(f"spot:openOrders:{str(exc)[:120]}")
            for sym, pos in self.spot_positions.items():
                checked += 1
                s_meta = (filters or {}).get("spot", {}).get(sym, {})
                s_tick = s_meta.get("tickSize", "0.01")
                s_step = s_meta.get("stepSize", "0.0001")
                has_stop = open_spot_ok and any(
                    str(o.get("symbol", "")).upper() == sym
                    and str(o.get("side", "")).upper() == "SELL"
                    and "STOP" in str(o.get("type", "")).upper()
                    for o in open_spot
                )
                if open_spot_ok and not has_stop:
                    stop_px = float(pos["stop_price"])
                    q_str = round_step(float(pos["qty"]), s_step)
                    sp_str = round_tick(stop_px, s_tick)
                    lp_str = round_tick(stop_px * 0.995, s_tick)
                    try:
                        if Decimal(q_str) > 0:
                            client.place_spot_stop_limit(sym, q_str, sp_str, lp_str)
                            if pos.pop("stop_order_error", None) is not None:
                                cleared = True
                            repaired.append({
                                "market": "spot",
                                "bucket": "SPOT_CORE",
                                "symbol": sym,
                                "action": "REPAIRED_STOP_LOSS_LIMIT",
                                "stop_price": sp_str,
                            })
                    except Exception as exc:
                        pos["stop_order_error"] = str(exc)[:140]
                        errors.append(f"spot:{sym}:STOP_LOSS_LIMIT:{str(exc)[:120]}")
                elif has_stop:
                    if pos.pop("stop_order_error", None) is not None:
                        cleared = True

        return {
            "ts": now_iso,
            "checked": checked,
            "repaired": repaired,
            "cleared": cleared,
            "errors": errors,
            "ok": len(errors) == 0,
        }

    def _tighten_trailing_stops(
        self,
        snapshots: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        use_high_low: bool = True,
    ) -> list[str]:
        """Tighten trailing stops for active spot and futures trend positions."""
        moved: list[str] = []
        for sym, pos in self.spot_positions.items():
            snap = snapshots.get(sym)
            if not snap:
                continue
            ref_hi = snap["high"] if use_high_low else snap["close"]
            pos["highest_high"] = max(pos["highest_high"], ref_hi)
            old_stop = pos["stop_price"]
            new_stop = max(old_stop, pos["highest_high"] - SPOT_SLOW_ATR_MULT * snap["atr"])
            if new_stop > old_stop:
                pos["stop_price"] = new_stop
                if new_stop >= old_stop * 1.003:
                    moved.append(f"RT_TRAIL:SPOT:{sym}")
                if is_live and client is not None and new_stop >= old_stop * 1.005:
                    s_step = (filters or {}).get("spot", {}).get(sym, {}).get("stepSize", "0.0001")
                    s_tick = (filters or {}).get("spot", {}).get(sym, {}).get("tickSize", "0.01")
                    q_str = round_step(pos["qty"], s_step)
                    try:
                        client.cancel_all_open_orders(sym, "spot")
                    except Exception:
                        pass
                    if Decimal(q_str) > 0:
                        client.place_spot_stop_limit(sym, q_str, round_tick(new_stop, s_tick), round_tick(new_stop * 0.995, s_tick))

        for sym, pos in self.fut_positions.items():
            snap = snapshots.get(sym)
            if not snap:
                continue
            cur_atr = float(snap["atr"])
            if pos["side"] == 1:
                ref_hi = snap["high"] if use_high_low else snap["close"]
                pos["highest_high"] = max(pos["highest_high"], ref_hi)
                old_stop = pos["stop_price"]
                fav_move = pos["highest_high"] - float(pos["entry_price"])
                if fav_move >= 2.0 * cur_atr:
                    new_stop = max(old_stop, pos["highest_high"] - 3.2 * cur_atr)
                    if new_stop > old_stop:
                        pos["stop_price"] = new_stop
                        if new_stop >= old_stop * 1.003:
                            moved.append(f"RT_TRAIL:FUT:{sym}")
                            if is_live and client is not None:
                                self._replace_live_futures_stop(sym, pos, new_stop, client, filters)
            else:
                ref_lo = snap["low"] if use_high_low else snap["close"]
                pos["lowest_low"] = min(pos["lowest_low"], ref_lo)
                old_stop = pos["stop_price"]
                fav_move = float(pos["entry_price"]) - pos["lowest_low"]
                if fav_move >= 2.0 * cur_atr:
                    new_stop = min(old_stop, pos["lowest_low"] + 3.2 * cur_atr)
                    if new_stop < old_stop:
                        pos["stop_price"] = new_stop
                        if new_stop <= old_stop * 0.997:
                            moved.append(f"RT_TRAIL:FUT:{sym}")
                            if is_live and client is not None:
                                self._replace_live_futures_stop(sym, pos, new_stop, client, filters)
        return moved

    def _open_arb(
        self,
        sym: str,
        snapshots: dict[str, dict[str, Any]],
        cur_eq: float,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        capital_cap_usdt: float,
    ) -> bool:
        if self.arb_pos is not None or self.defense_cash < 40.0 or sym not in snapshots:
            return False
        budget = self.defense_cash * 0.80
        if is_live and client is not None:
            live_spot = client.get_spot_balances()
            fut_bal = client.get_futures_usdt_balance()
            real_leg_cap = min(float(live_spot.get("USDT", 0.0)) * 0.99, float(fut_bal.get("available_usdt", 0.0)) * 0.90)
            budget = min(budget, real_leg_cap * 2.0)
            if budget < 20.0:
                return False
        px = snapshots[sym]["close"]
        spot_fill = px * (1.0 + SLIPPAGE_RATE)
        perp_fill = px * (1.0 - SLIPPAGE_RATE)
        unit_cost = spot_fill * (1.0 + SPOT_FEE_RATE) + perp_fill * (1.0 + PERP_FEE_RATE)
        qty = budget / unit_cost
        s_not = qty * spot_fill
        p_not = qty * perp_fill
        g_spot = check_order_guard(s_not, sym, "spot", self.gross_futures_notional(snapshots), cur_eq, capital_cap_usdt)
        g_fut = check_order_guard(p_not, sym, "futures", self.gross_futures_notional(snapshots), cur_eq, capital_cap_usdt)
        if not (g_spot.allowed and g_fut.allowed):
            return False
        s_fee = s_not * SPOT_FEE_RATE
        p_fee = p_not * PERP_FEE_RATE
        total_cost = s_not + s_fee + p_not + p_fee
        if total_cost > self.defense_cash + 1e-9:
            return False
        if is_live and client is not None:
            s_step = (filters or {}).get("spot", {}).get(sym, {}).get("stepSize", "0.0001")
            f_step = (filters or {}).get("futures", {}).get(sym, {}).get("stepSize", "0.001")
            client.set_futures_leverage(sym, 2)
            client.place_spot_market_order(sym, "BUY", quantity=round_step(qty, s_step))
            client.place_futures_market_order(sym, "SELL", round_step(qty, f_step))
        self.defense_cash -= total_cost
        self.fees_paid += s_fee + p_fee
        self.arb_pos = {
            "symbol": sym,
            "qty": qty,
            "spot_entry_price": spot_fill,
            "perp_entry_price": perp_fill,
            "perp_margin": p_not,
            "entry_fee": s_fee + p_fee,
            "funding_pnl": 0.0,
        }
        self._emit_position_opened(
            is_live=is_live,
            sleeve="FUNDING_ARB",
            symbol=sym,
            side="HEDGED",
            qty=qty,
            entry_price=spot_fill,
            entry_fee=s_fee + p_fee,
            entry_mode="FUNDING_ARB",
        )
        return True

    def _open_spot(
        self,
        sym: str,
        snapshots: dict[str, dict[str, Any]],
        d_eq: float,
        scale: float,
        cur_eq: float,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        capital_cap_usdt: float,
    ) -> bool:
        if sym in self.spot_positions or len(self.spot_positions) >= 2 or sym not in snapshots:
            return False
        snap = snapshots[sym]
        alloc = min(d_eq * 0.48 * scale, self.defense_cash)
        fill = snap["close"] * (1.0 + SLIPPAGE_RATE)
        live_spot: dict[str, float] | None = None
        if is_live and client is not None:
            live_spot = client.get_spot_balances()
            alloc = min(alloc, float(live_spot.get("USDT", 0.0)) * 0.995)
        notional = alloc / (1.0 + SPOT_FEE_RATE)
        guard = check_order_guard(notional, sym, "spot", self.gross_futures_notional(snapshots), cur_eq, capital_cap_usdt)
        if not guard.allowed:
            return False
        fee = notional * SPOT_FEE_RATE
        cost = notional + fee
        if cost > self.defense_cash + 1e-9:
            return False
        qty = notional / fill
        stop_px = max(fill - SPOT_SLOW_ATR_MULT * snap["atr"], fill * 0.85)
        stop_err = ""
        if is_live and client is not None:
            s_step = (filters or {}).get("spot", {}).get(sym, {}).get("stepSize", "0.0001")
            s_tick = (filters or {}).get("spot", {}).get(sym, {}).get("tickSize", "0.01")
            q_str = round_step(qty, s_step)
            if Decimal(q_str) <= 0:
                return False
            filled_qty = float(Decimal(q_str))
            notional = filled_qty * fill
            if notional < SPOT_MIN_NOTIONAL.get(sym, 10.0):
                return False
            base_asset = sym[:-4] if sym.endswith("USDT") else sym
            if live_spot is None:
                live_spot = client.get_spot_balances()
            if live_spot.get(base_asset, 0.0) * fill >= SPOT_MIN_NOTIONAL.get(sym, 10.0):
                return False
            if _should_use_maker_first(is_live, client):
                mres = client.execute_maker_first_order(sym, "spot", "BUY", q_str, s_tick, s_step, reduce_only=False)
                ex_q = float(mres.get("executed_qty", 0.0) or 0.0)
                avg_p = float(mres.get("avg_price", 0.0) or 0.0)
                qty = ex_q if ex_q > 0 else filled_qty
                if avg_p > 0:
                    fill = avg_p
                q_str = round_step(qty, s_step)
                stop_px = max(fill - SPOT_SLOW_ATR_MULT * snap["atr"], fill * 0.85)
                notional = qty * fill
            else:
                client.place_spot_market_order(sym, "BUY", quantity=q_str)
                qty = filled_qty
            fee = notional * SPOT_FEE_RATE
            cost = notional + fee

        self.defense_cash -= cost
        self.fees_paid += fee
        self.spot_positions[sym] = {
            "qty": qty,
            "entry_price": fill,
            "entry_cost": cost,
            "entry_fee": fee,
            "stop_price": stop_px,
            "highest_high": fill,
        }
        if is_live and client is not None:
            try:
                client.place_spot_stop_limit(sym, q_str, round_tick(stop_px, s_tick), round_tick(stop_px * 0.995, s_tick))
            except Exception as exc:
                stop_err = str(exc)[:140]
                self.spot_positions[sym]["stop_order_error"] = stop_err
        self._emit_position_opened(
            is_live=is_live,
            sleeve="SPOT_CORE",
            symbol=sym,
            side="LONG",
            qty=qty,
            entry_price=fill,
            entry_fee=fee,
            stop_price=stop_px,
            entry_mode="MAKER_FIRST" if _should_use_maker_first(is_live, client) else "MARKET",
        )
        return True

    def _find_preemptable_pending_fut(
        self,
        snapshots: dict[str, dict[str, Any]],
        new_sym: str,
        new_score: float,
        *,
        now_ts: float | None = None,
    ) -> str | None:
        """Return the pending FUTURES_TREND symbol least likely to fill that a stronger signal may replace."""
        if (
            not FUTURES_PREEMPT_ENABLED
            or not self.pending_fut_orders
            or (len(self.fut_positions) + len(self.pending_fut_orders)) < FUTURES_MAX_SLOTS
            or new_sym in self.fut_positions
            or new_sym in self.pending_fut_orders
        ):
            return None
        eff_now = time.time() if now_ts is None else float(now_ts)
        best_rank: tuple[float, float, float] | None = None
        victim: str | None = None
        for psym, po in self.pending_fut_orders.items():
            age_sec = eff_now - float(po.get("created_at", eff_now) or eff_now)
            if age_sec < FUTURES_PREEMPT_MIN_AGE_SEC:
                continue
            psnap = snapshots.get(psym) or {}
            cur_px = float(psnap.get("close", 0.0) or 0.0)
            cur_atr = float(psnap.get("atr", po.get("signal_atr", 0.0)) or 0.0)
            if cur_px <= 0 or cur_atr <= 0:
                continue
            dist_atr = abs(float(po.get("limit_price", cur_px)) - cur_px) / cur_atr
            if dist_atr < FUTURES_PREEMPT_MIN_DIST_ATR:
                continue
            old_score = float(po.get("signal_score", 0.0) or 0.0)
            if old_score <= 0 and psnap:
                old_score = abs(float(psnap.get("ret_14d", 0.0) or 0.0)) / max(float(psnap.get("vol", 0.10) or 0.10), 0.10)
            if new_score < old_score:
                continue
            rank = (dist_atr, -old_score, age_sec)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                victim = psym
        return victim

    def _try_preempt_pending_fut(
        self,
        new_sym: str,
        new_score: float,
        snapshots: dict[str, dict[str, Any]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        *,
        now_ts: float | None = None,
    ) -> str | None:
        """If 3 slots are full, cancel the stale pending order least likely to fill for a stronger signal."""
        victim = self._find_preemptable_pending_fut(snapshots, new_sym, new_score, now_ts=now_ts)
        if victim is None:
            return None
        return self.cancel_pending_order("FUTURES_TREND", victim, f"PREEMPT_FOR_{new_sym}", is_live, client, filters, snapshots)

    def _submit_live_futures_limit_entry(
        self,
        sym: str,
        side: int,
        est_qty: float,
        limit_px: float,
        client: BinanceClient,
        filters: dict[str, dict[str, dict[str, str]]] | None,
    ) -> dict[str, Any] | None:
        """Validate Binance position/open-order uniqueness and submit a GTC Maker limit entry."""
        f_meta = (filters or {}).get("futures", {}).get(sym, {})
        f_step = f_meta.get("stepSize", "0.001")
        f_tick = f_meta.get("tickSize", "0.01")
        q_str = round_step(est_qty, f_step)
        px_str = round_tick(limit_px, f_tick)
        if Decimal(q_str) <= 0 or Decimal(px_str) <= 0:
            return None
        qty = float(Decimal(q_str))
        eff_px = float(Decimal(px_str))
        if qty * eff_px < PERP_MIN_NOTIONAL.get(sym, 10.0):
            return None
        live_fut = client.get_futures_positions()
        if sym in live_fut and live_fut[sym].get("qty", 0.0) > 0:
            return None
        if hasattr(client, "get_futures_open_orders"):
            existing_open = [
                o for o in client.get_futures_open_orders(sym)
                if not bool(o.get("reduceOnly")) and str(o.get("type", "")).upper() == "LIMIT"
            ]
            if existing_open:
                return None
        open_side = "BUY" if side == 1 else "SELL"
        client.set_futures_leverage(sym, 2)
        if hasattr(client, "place_futures_limit_order"):
            resp = client.place_futures_limit_order(sym, open_side, q_str, px_str, time_in_force="GTC", reduce_only=False)
        else:
            resp = client.place_futures_post_only_limit(sym, open_side, q_str, px_str, reduce_only=False)
        order_id = resp.get("orderId") if isinstance(resp, dict) else None
        order_status = str(resp.get("status", "NEW") or "NEW").upper() if isinstance(resp, dict) else "NEW"
        ex_q, ex_px = _extract_futures_order_fill(resp)
        if order_status in ("CANCELED", "EXPIRED", "REJECTED") and ex_q <= 0:
            return None
        return {
            "qty": qty,
            "limit_price": eff_px,
            "order_id": order_id,
            "order_status": order_status,
            "ex_q": ex_q,
            "ex_px": ex_px,
        }

    def _open_fut(
        self,
        sym: str,
        side: int,
        snapshots: dict[str, dict[str, Any]],
        f_eq: float,
        scale: float,
        cur_eq: float,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        capital_cap_usdt: float,
        *,
        entry_mode: str = "immediate",
        pullback_atr_mult: float = 1.0,
        pullback_ttl_sec: float = 86400.0,
        now_ts: float | None = None,
        allow_compounding: bool = True,
    ) -> bool:
        if (
            sym in self.fut_positions
            or sym in self.pending_fut_orders
            or sym in self.grid_positions
            or sym in self.pending_grid_orders
            or (len(self.fut_positions) + len(self.pending_fut_orders)) >= FUTURES_MAX_SLOTS
            or sym not in snapshots
        ):
            return False
        snap = snapshots[sym]
        if FUTURES_VOL_PARITY_ENABLED:
            base_notional = f_eq * (FUTURES_MAX_OPEN_MULT / max(FUTURES_MAX_SLOTS, 1)) * 0.85 * scale
            notional = _core_compute_vol_scaled_notional(base_notional, float(snap["vol"]), target_vol_ann=0.65)
        else:
            raw_frac = min(0.70, max(0.35, 0.55 * (0.60 / max(snap["vol"], 0.30))))
            notional = f_eq * raw_frac * scale
        fut_open = sum(p["qty"] * snapshots[s]["close"] for s, p in self.fut_positions.items()) + self.pending_futures_notional()
        eff_eq_cap = max(cur_eq, 0.0) if allow_compounding else min(cur_eq, capital_cap_usdt)
        max_single = max(MAX_SINGLE_ORDER_USDT, eff_eq_cap * 0.50)
        notional = min(notional, max(f_eq * FUTURES_MAX_OPEN_MULT - fut_open, 0.0), max_single)
        guard = check_order_guard(
            notional,
            sym,
            "futures",
            self.gross_futures_notional(snapshots) + self.pending_futures_notional(),
            cur_eq,
            capital_cap_usdt,
            allow_compounding=allow_compounding,
        )
        if not guard.allowed:
            return False

        eff_mode = str(entry_mode or "immediate").strip().lower()
        cur_atr = float(snap.get("atr", 0.0) or 0.0)
        is_waterfall = (
            eff_mode == "atr_pullback"
            and FUTURES_WATERFALL_IMM_ENABLED
            and _core_is_waterfall_breakout(
                side,
                snap,
                body_atr_mult=FUTURES_WATERFALL_BODY_ATR,
                vol_ratio_min=FUTURES_WATERFALL_VOL_MULT,
            )
            and not _core_is_squeeze_blocked(side, snap.get("deriv_factor"))
        )
        if is_waterfall:
            eff_mode = "waterfall_breakout"
        if eff_mode == "atr_pullback" and pullback_atr_mult > 0 and cur_atr > 0:
            eff_now = time.time() if now_ts is None else float(now_ts)
            sig_close = float(snap["close"])
            limit_px = _compute_fut_pullback_limit(side, sig_close, cur_atr, pullback_atr_mult)
            if limit_px <= 0:
                return False
            est_qty = notional / limit_px
            est_fee = notional * PERP_MAKER_FEE_RATE
            if est_fee >= self.fut_cash:
                return False

            order_id: int | str | None = None
            order_status = "NEW"
            qty = est_qty
            if is_live and client is not None:
                sub = self._submit_live_futures_limit_entry(sym, side, est_qty, limit_px, client, filters)
                if sub is None:
                    return False
                qty = sub["qty"]
                limit_px = sub["limit_price"]
                order_id = sub["order_id"]
                order_status = sub["order_status"]
                if order_status == "FILLED" and sub["ex_q"] > 0:
                    po_imm = {
                        "symbol": sym,
                        "side": side,
                        "qty": qty,
                        "notional": qty * limit_px,
                        "limit_price": limit_px,
                        "signal_close": sig_close,
                        "signal_atr": cur_atr,
                        "signal_ema60": float(snap["ema60"]) if snap.get("ema60") is not None else None,
                        "order_id": order_id,
                    }
                    self._finalize_live_pending_fill(
                        sym, po_imm, sub["ex_q"], sub["ex_px"] if sub["ex_px"] > 0 else limit_px, snapshots, client, filters, bucket="FUTURES_TREND"
                    )
                    return True

            stop_est = _compute_fut_initial_stop(side, limit_px, cur_atr, snap.get("ema60"))
            sig_score = abs(float(snap.get("ret_14d", 0.0) or 0.0)) / max(float(snap.get("vol", 0.10) or 0.10), 0.10)
            crt_ts, exp_ts, eff_ttl, eff_bar = self._resolve_pending_schedule(
                "FUTURES_TREND", sym, side, eff_now, pullback_ttl_sec, int(snap.get("bar_open_ts", 0) or 0)
            )
            df_s = snap.get("deriv_factor") if isinstance(snap.get("deriv_factor"), dict) else {}
            self.pending_fut_orders[sym] = {
                "symbol": sym,
                "side": side,
                "qty": qty,
                "notional": qty * limit_px,
                "limit_price": limit_px,
                "signal_close": sig_close,
                "signal_atr": cur_atr,
                "signal_ema60": float(snap["ema60"]) if snap.get("ema60") is not None else None,
                "signal_score": sig_score,
                "signal_adx": float(snap.get("adx", 0.0) or 0.0),
                "signal_ret14": float(snap.get("ret_14d", 0.0) or 0.0),
                "signal_deriv_score": float(df_s.get("deriv_score", 0.0) or 0.0) if df_s else None,
                "signal_squeeze_risk": str(df_s.get("squeeze_risk") or "NONE") if df_s else None,
                "stop_price_est": stop_est,
                "created_at": crt_ts,
                "expires_at": exp_ts,
                "ttl_sec": eff_ttl,
                "bar_open_ts": eff_bar,
                "atr_mult": float(pullback_atr_mult),
                "order_id": order_id,
                "order_status": order_status,
                "filled_qty_so_far": 0.0,
                "entry_mode": "ATR_PULLBACK",
            }
            return True

        ep = snap["close"] * (1.0 + SLIPPAGE_RATE * side)
        qty = notional / ep
        fee = notional * PERP_FEE_RATE
        if fee >= self.fut_cash:
            return False
        stop_px = _compute_fut_initial_stop(side, ep, float(snap["atr"]), snap.get("ema60"))
        if is_live and client is not None:
            f_step = (filters or {}).get("futures", {}).get(sym, {}).get("stepSize", "0.001")
            f_tick = (filters or {}).get("futures", {}).get(sym, {}).get("tickSize", "0.01")
            q_str = round_step(qty, f_step)
            if Decimal(q_str) <= 0:
                return False
            filled_qty = float(Decimal(q_str))
            if filled_qty * ep < PERP_MIN_NOTIONAL.get(sym, 10.0):
                return False
            live_fut = client.get_futures_positions()
            if sym in live_fut and live_fut[sym].get("qty", 0.0) > 0:
                return False
            open_side = "BUY" if side == 1 else "SELL"
            close_side = "SELL" if side == 1 else "BUY"
            client.set_futures_leverage(sym, 2)
            if _should_use_maker_first(is_live, client):
                mres = client.execute_maker_first_order(sym, "futures", open_side, q_str, f_tick, f_step, reduce_only=False)
                ex_q = float(mres.get("executed_qty", 0.0) or 0.0)
                avg_p = float(mres.get("avg_price", 0.0) or 0.0)
                qty = ex_q if ex_q > 0 else filled_qty
                if avg_p > 0:
                    ep = avg_p
                    stop_px = _compute_fut_initial_stop(side, ep, float(snap["atr"]), snap.get("ema60"))
                mq = float(mres.get("maker_qty", 0.0) or 0.0)
                tq = float(mres.get("taker_qty", 0.0) or 0.0)
                if mq + tq > 0:
                    fee = mq * ep * PERP_MAKER_FEE_RATE + tq * ep * PERP_FEE_RATE
                else:
                    fee = (qty * ep) * PERP_FEE_RATE
            else:
                client.place_futures_market_order(sym, open_side, q_str)
                qty = filled_qty
                fee = (qty * ep) * PERP_FEE_RATE

        self.fut_cash -= fee
        self.fees_paid += fee
        df_s = snap.get("deriv_factor") if isinstance(snap.get("deriv_factor"), dict) else {}
        self.fut_positions[sym] = {
            "side": side,
            "qty": qty,
            "entry_price": ep,
            "entry_fee": fee,
            "stop_price": stop_px,
            "highest_high": ep,
            "lowest_low": ep,
            "bars_held": 0,
            "tp1_done": False,
            "signal_adx": float(snap.get("adx", 0.0) or 0.0),
            "signal_ret14": float(snap.get("ret_14d", 0.0) or 0.0),
            "signal_deriv_score": float(df_s.get("deriv_score", 0.0) or 0.0) if df_s else None,
            "entry_mode": (
                "WATERFALL_BREAKOUT"
                if is_waterfall
                else ("MAKER_FIRST" if _should_use_maker_first(is_live, client) else "IMMEDIATE")
            ),
        }
        if is_live and client is not None:
            try:
                client.place_futures_stop_market(sym, close_side, round_tick(stop_px, f_tick))
            except Exception as exc:
                if is_protective_order_conflict(exc):
                    self.fut_positions[sym].pop("stop_order_error", None)
                else:
                    self.fut_positions[sym]["stop_order_error"] = str(exc)[:140]
        self._emit_position_opened(
            is_live=is_live,
            sleeve="FUTURES_TREND",
            symbol=sym,
            side="LONG" if side == 1 else "SHORT",
            qty=qty,
            entry_price=ep,
            entry_fee=fee,
            stop_price=stop_px,
            entry_mode=(
                "WATERFALL_BREAKOUT"
                if is_waterfall
                else ("MAKER_FIRST" if _should_use_maker_first(is_live, client) else "IMMEDIATE")
            ),
        )
        return True

    def _open_xs_ls_pair(
        self,
        snapshots: dict[str, dict[str, Any]],
        g_eq: float,
        scale: float,
        cur_eq: float,
        blacklist: set[str],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        capital_cap_usdt: float,
        *,
        allow_compounding: bool = True,
    ) -> list[str]:
        """Open V2.3 vol-neutral market-neutral Cross-Sectional L/S pair inside the RANGE_GRID sleeve."""
        if self.grid_positions or self.pending_grid_orders or g_eq <= 10.0:
            return []
        excluded = (
            set(blacklist)
            | set(self.fut_positions.keys())
            | set(self.pending_fut_orders.keys())
        )
        pair = _core_select_xs_ls_v2(
            snapshots,
            RANGE_GRID_UNIVERSE,
            excluded=excluded,
            min_score_spread=XS_LS_MIN_SPREAD,
            blend_7d_14d=True,
            vol_neutral=True,
        )
        if pair is None:
            return []
        l_sym, s_sym, spread, w_l, w_s = pair
        tot_pair_notional = g_eq * (2.0 * XS_LS_NOTIONAL_FRAC) * scale
        n_l = tot_pair_notional * w_l
        n_s = tot_pair_notional * w_s
        if (n_l + n_s) > g_eq * 1.60 + 1e-6:
            return []

        # Atomic pre-check of both legs so we never open an unhedged half-pair
        base_gross = self.gross_futures_notional(snapshots) + self.pending_futures_notional()
        g_l = check_order_guard(n_l, l_sym, "futures", base_gross, cur_eq, capital_cap_usdt, allow_compounding=allow_compounding)
        g_s = check_order_guard(n_s, s_sym, "futures", base_gross + n_l, cur_eq, capital_cap_usdt, allow_compounding=allow_compounding)
        if not (g_l.allowed and g_s.allowed):
            return []
        total_est_fee = (n_l + n_s) * PERP_FEE_RATE
        if total_est_fee >= self.grid_cash:
            return []

        opened: list[str] = []
        live_fut = client.get_futures_positions() if (is_live and client is not None) else {}
        if is_live and client is not None:
            for check_s in (l_sym, s_sym):
                if check_s in live_fut and float(live_fut[check_s].get("qty", 0.0) or 0.0) > 0:
                    return []

        for sym_leg, side_leg, leg_notional, pair_other, leg_w in (
            (l_sym, 1, n_l, s_sym, w_l),
            (s_sym, -1, n_s, l_sym, w_s),
        ):
            snap = snapshots[sym_leg]
            ep = float(snap["close"]) * (1.0 + SLIPPAGE_RATE * side_leg)
            cur_atr = float(snap.get("atr", ep * 0.03) or ep * 0.03)
            qty = leg_notional / ep
            fee = leg_notional * PERP_FEE_RATE
            stop_px = (
                max(ep - XS_LS_STOP_ATR * cur_atr, ep * 0.88)
                if side_leg == 1
                else ep + XS_LS_STOP_ATR * cur_atr
            )
            if is_live and client is not None:
                f_meta = (filters or {}).get("futures", {}).get(sym_leg, {})
                f_step = f_meta.get("stepSize", "0.001")
                f_tick = f_meta.get("tickSize", "0.01")
                q_str = round_step(qty, f_step)
                if Decimal(q_str) <= 0 or float(Decimal(q_str)) * ep < PERP_MIN_NOTIONAL.get(sym_leg, 10.0):
                    continue
                open_side = "BUY" if side_leg == 1 else "SELL"
                close_side = "SELL" if side_leg == 1 else "BUY"
                client.set_futures_leverage(sym_leg, 2)
                if _should_use_maker_first(is_live, client):
                    mres = client.execute_maker_first_order(sym_leg, "futures", open_side, q_str, f_tick, f_step, reduce_only=False)
                    ex_q = float(mres.get("executed_qty", 0.0) or 0.0)
                    avg_p = float(mres.get("avg_price", 0.0) or 0.0)
                    qty = ex_q if ex_q > 0 else float(Decimal(q_str))
                    if avg_p > 0:
                        ep = avg_p
                        stop_px = (
                            max(ep - XS_LS_STOP_ATR * cur_atr, ep * 0.88)
                            if side_leg == 1
                            else ep + XS_LS_STOP_ATR * cur_atr
                        )
                    mq = float(mres.get("maker_qty", 0.0) or 0.0)
                    tq = float(mres.get("taker_qty", 0.0) or 0.0)
                    fee = (mq * ep * PERP_MAKER_FEE_RATE + tq * ep * PERP_FEE_RATE) if (mq + tq > 0) else (qty * ep * PERP_FEE_RATE)
                else:
                    client.place_futures_market_order(sym_leg, open_side, q_str)
                    qty = float(Decimal(q_str))
                    fee = qty * ep * PERP_FEE_RATE

            self.grid_cash -= fee
            self.fees_paid += fee
            self.grid_positions[sym_leg] = {
                "side": side_leg,
                "qty": qty,
                "entry_price": ep,
                "entry_fee": fee,
                "stop_price": stop_px,
                "tp_price": 0.0,
                "bars_held": 0,
                "entry_mode": "XS_LS_V2",
                "xs_hold_bars": XS_LS_HOLD_BARS,
                "xs_spread": spread,
                "xs_pair_with": pair_other,
                "xs_leg_weight": round(float(leg_w), 4),
                "signal_ret7": float(snap.get("ret_7d", 0.0) or 0.0),
                "signal_ret14": float(snap.get("ret_14d", 0.0) or 0.0),
            }
            if is_live and client is not None:
                try:
                    client.place_futures_stop_market(sym_leg, close_side, round_tick(stop_px, f_tick))
                except Exception as exc:
                    if is_protective_order_conflict(exc):
                        self.grid_positions[sym_leg].pop("stop_order_error", None)
                    else:
                        self.grid_positions[sym_leg]["stop_order_error"] = str(exc)[:140]
            self._emit_position_opened(
                is_live=is_live,
                sleeve="RANGE_GRID",
                symbol=sym_leg,
                side="LONG" if side_leg == 1 else "SHORT",
                qty=qty,
                entry_price=ep,
                entry_fee=fee,
                stop_price=stop_px,
                entry_mode="XS_LS_V2",
            )
            opened.append(f"XS_OPEN:{sym_leg}:{'LONG' if side_leg == 1 else 'SHORT'}")
        return opened

    def _open_grid(
        self,
        sym: str,
        side: int,
        snapshots: dict[str, dict[str, Any]],
        g_eq: float,
        scale: float,
        cur_eq: float,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        capital_cap_usdt: float,
        *,
        now_ts: float | None = None,
    ) -> bool:
        if (
            sym in self.grid_positions
            or sym in self.pending_grid_orders
            or sym in self.fut_positions
            or sym in self.pending_fut_orders
            or (len(self.grid_positions) + len(self.pending_grid_orders)) >= GRID_MAX_SLOTS
            or sym not in snapshots
        ):
            return False
        snap = snapshots[sym]
        notional = g_eq * 0.50 * scale
        min_not = PERP_MIN_NOTIONAL.get(sym, 10.0)
        if notional < min_not:
            grid_open = sum(p["qty"] * snapshots[s]["close"] for s, p in self.grid_positions.items()) + sum(
                float(p.get("notional", 0.0) or 0.0) for p in self.pending_grid_orders.values()
            )
            if sym == "ETHUSDT" and g_eq >= 30.0 and grid_open + 20.5 <= g_eq * 1.30:
                notional = 20.5
            else:
                return False
        guard = check_order_guard(
            notional,
            sym,
            "futures",
            self.gross_futures_notional(snapshots) + self.pending_futures_notional(),
            cur_eq,
            capital_cap_usdt,
        )
        if not guard.allowed:
            return False

        # T3g passive Maker limit entry at EMA20 -/+ 1.5*ATR (clamped passive against current close), TTL 3 bars (12h)
        cur_atr = float(snap.get("atr", 0.0) or 0.0)
        tp_px = float(snap["ema20"])
        raw_lim = (tp_px - 1.5 * cur_atr) if side == 1 else (tp_px + 1.5 * cur_atr)
        limit_px = min(float(snap["close"]), raw_lim) if side == 1 else max(float(snap["close"]), raw_lim)
        if limit_px <= 0 or (side == 1 and tp_px <= limit_px * 1.003) or (side == -1 and tp_px >= limit_px * 0.997):
            return False
        est_qty = notional / limit_px
        est_fee = notional * PERP_MAKER_FEE_RATE
        if est_fee >= self.grid_cash:
            return False

        eff_now = time.time() if now_ts is None else float(now_ts)
        order_id: int | str | None = None
        order_status = "NEW"
        qty = est_qty
        if is_live and client is not None:
            sub = self._submit_live_futures_limit_entry(sym, side, est_qty, limit_px, client, filters)
            if sub is None:
                return False
            qty = sub["qty"]
            limit_px = sub["limit_price"]
            order_id = sub["order_id"]
            order_status = sub["order_status"]
            if order_status == "FILLED" and sub["ex_q"] > 0:
                po_imm = {
                    "symbol": sym,
                    "side": side,
                    "qty": qty,
                    "notional": qty * limit_px,
                    "limit_price": limit_px,
                    "tp_price": tp_px,
                    "signal_atr": cur_atr,
                    "order_id": order_id,
                }
                self._finalize_live_pending_fill(
                    sym, po_imm, sub["ex_q"], sub["ex_px"] if sub["ex_px"] > 0 else limit_px, snapshots, client, filters, bucket="RANGE_GRID"
                )
                return True

        stop_est = max(limit_px - 2.0 * cur_atr, limit_px * 0.85) if side == 1 else limit_px + 2.0 * cur_atr
        crt_ts, exp_ts, eff_ttl, eff_bar = self._resolve_pending_schedule(
            "RANGE_GRID", sym, side, eff_now, GRID_LIMIT_TTL_SEC, int(snap.get("bar_open_ts", 0) or 0)
        )
        self.pending_grid_orders[sym] = {
            "symbol": sym,
            "side": side,
            "qty": qty,
            "notional": qty * limit_px,
            "limit_price": limit_px,
            "tp_price": tp_px,
            "signal_close": float(snap["close"]),
            "signal_atr": cur_atr,
            "stop_price_est": stop_est,
            "created_at": crt_ts,
            "expires_at": exp_ts,
            "ttl_sec": eff_ttl,
            "bar_open_ts": eff_bar,
            "order_id": order_id,
            "order_status": order_status,
            "filled_qty_so_far": 0.0,
            "entry_mode": "GRID_MAKER",
        }
        return True

    def check_realtime_stops(
        self,
        prices: dict[str, float],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
        live_snapshots: dict[str, dict[str, Any]] | None = None,
        now_ts: float | None = None,
    ) -> list[str]:
        """Check pending Option-A limit fills/expiries, live SL/TP breaches, and trailing-stop updates."""
        events: list[str] = []
        price_snaps = {
            sym: {"open": px, "high": px, "low": px, "close": px}
            for sym, px in prices.items()
        }
        if self.pending_fut_orders or self.pending_grid_orders:
            events.extend(
                self.process_pending_fut_orders(
                    price_snaps, is_live, client, filters, live_snapshots=live_snapshots, now_ts=now_ts
                )
            )

        def _has_breach() -> bool:
            for sym, pos in self.spot_positions.items():
                px = prices.get(sym)
                if px is not None and px <= pos["stop_price"]:
                    return True
            for sym, pos in self.fut_positions.items():
                px = prices.get(sym)
                if px is None:
                    continue
                if (pos["side"] == 1 and px <= pos["stop_price"]) or (pos["side"] == -1 and px >= pos["stop_price"]):
                    return True
            for sym, pos in self.grid_positions.items():
                px = prices.get(sym)
                if px is None:
                    continue
                tp_p = float(pos.get("tp_price", 0.0) or 0.0)
                if (pos["side"] == 1 and (px <= pos["stop_price"] or (tp_p > 0.0 and px >= tp_p))) or (
                    pos["side"] == -1 and (px >= pos["stop_price"] or (tp_p > 0.0 and px <= tp_p))
                ):
                    return True
            return False

        if _has_breach():
            if is_live and client is not None:
                rec = self.reconcile_live_positions(price_snaps, client, trades_log)
                for item in rec:
                    events.append(f"RECONCILED:{item}")

            for sym in list(self.spot_positions.keys()):
                px = prices.get(sym)
                pos = self.spot_positions[sym]
                if px is not None and px <= pos["stop_price"]:
                    self._close_spot(sym, px * (1.0 - SLIPPAGE_RATE), "RT_STOP_LOSS", is_live, client, filters, trades_log)
                    events.append(f"RT_SL:SPOT:{sym}")

            for sym in list(self.fut_positions.keys()):
                px = prices.get(sym)
                pos = self.fut_positions[sym]
                if px is None:
                    continue
                if (pos["side"] == 1 and px <= pos["stop_price"]) or (pos["side"] == -1 and px >= pos["stop_price"]):
                    fill = px * (1.0 - SLIPPAGE_RATE * pos["side"])
                    self._close_fut("FUTURES_TREND", self.fut_positions, sym, fill, "RT_STOP_LOSS", False, is_live, client, filters, trades_log)
                    events.append(f"RT_SL:FUT:{sym}")

            for sym in list(self.grid_positions.keys()):
                px = prices.get(sym)
                pos = self.grid_positions[sym]
                if px is None:
                    continue
                tp_p = float(pos.get("tp_price", 0.0) or 0.0)
                if (pos["side"] == 1 and px <= pos["stop_price"]) or (pos["side"] == -1 and px >= pos["stop_price"]):
                    fill = px * (1.0 - SLIPPAGE_RATE * pos["side"])
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, fill, "RT_STOP_LOSS", False, is_live, client, filters, trades_log)
                    events.append(f"RT_SL:GRID:{sym}")
                elif tp_p > 0.0 and ((pos["side"] == 1 and px >= tp_p) or (pos["side"] == -1 and px <= tp_p)):
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, px, "RT_TAKE_PROFIT", True, is_live, client, filters, trades_log)
                    events.append(f"RT_TP:GRID:{sym}")

        if live_snapshots is not None and self.fut_positions:
            for sym in list(self.fut_positions.keys()):
                if sym in live_snapshots:
                    ev_tp1 = self._partial_close_fut_tp1(
                        sym, live_snapshots[sym], is_live, client, filters, trades_log, use_high_low=False
                    )
                    if ev_tp1:
                        events.append(ev_tp1)

        if live_snapshots is not None and (self.spot_positions or self.fut_positions):
            events.extend(self._tighten_trailing_stops(live_snapshots, is_live, client, filters, use_high_low=False))

        return events

    def step_realtime_strategy(
        self,
        snapshots: dict[str, dict[str, Any]],
        decision: ValidatedDecision,
        confirmed_entries: list[tuple[str, str, int, float]],
        confirmed_exits: list[tuple[str, str, str]],
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
        capital_cap_usdt: float = 140.0,
        *,
        fut_entry_mode: str = "immediate",
        fut_pullback_atr_mult: float = 1.0,
        fut_pullback_ttl_sec: float = 86400.0,
        now_ts: float | None = None,
        allow_compounding: bool = True,
    ) -> list[str]:
        """Execute confirmed intrabar 4H-rule entries and trend-flip exits on 10s ticks."""
        events: list[str] = []
        if decision.macro_override == "RISK_OFF" and (self.pending_fut_orders or self.pending_grid_orders):
            events.extend(self.cancel_all_pending_fut_orders("MACRO_RISK_OFF", is_live, client, filters, snapshots))
        if not confirmed_entries and not confirmed_exits:
            return events

        if is_live and client is not None:
            rec = self.reconcile_live_positions(snapshots, client, trades_log)
            events.extend(f"RECONCILED:{item}" for item in rec)

        for sleeve, sym, _ in confirmed_exits:
            if sym not in snapshots:
                continue
            if sleeve == "SPOT_CORE" and sym in self.spot_positions:
                self._close_spot(sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE), "RT_TREND_EXIT", is_live, client, filters, trades_log)
                events.append(f"RT_EXIT:SPOT_CORE:{sym}")
            elif sleeve == "FUTURES_TREND" and sym in self.fut_positions:
                side = self.fut_positions[sym]["side"]
                self._close_fut("FUTURES_TREND", self.fut_positions, sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), "RT_TREND_FLIP", False, is_live, client, filters, trades_log)
                events.append(f"RT_EXIT:FUTURES_TREND:{sym}")

        cur_eq = self.total_equity(snapshots)
        dd_res = check_drawdown_guard(cur_eq, self.risk_state)
        if dd_res.trigger_flatten:
            self.flatten_all(snapshots, "RT_CIRCUIT_BREAKER", is_live, client, filters, trades_log)
            events.append("RT_CIRCUIT_BREAKER")
            return events
        if dd_res.in_cooldown or decision.macro_override == "RISK_OFF" or not confirmed_entries:
            return events

        self._rebalance_cash(decision.target_weights, snapshots)
        scale = dd_res.scale_factor
        eff_cap = max(cur_eq, capital_cap_usdt) if allow_compounding else capital_cap_usdt

        for sleeve, sym, _, _ in confirmed_entries:
            if sleeve == "FUNDING_ARB" and self._open_arb(sym, snapshots, cur_eq, is_live, client, filters, eff_cap):
                events.append(f"RT_OPEN:FUNDING_ARB:{sym}:ARB")
            elif sleeve == "SPOT_CORE" and self._open_spot(sym, snapshots, self.defense_equity(snapshots), scale, cur_eq, is_live, client, filters, eff_cap):
                events.append(f"RT_OPEN:SPOT_CORE:{sym}:LONG")

        fut_entries = sorted((e for e in confirmed_entries if e[0] == "FUTURES_TREND"), key=lambda x: x[3], reverse=True)
        for _, sym, side, sc in fut_entries:
            if (len(self.fut_positions) + len(self.pending_fut_orders)) >= FUTURES_MAX_SLOTS:
                pre_ev = self._try_preempt_pending_fut(sym, sc, snapshots, is_live, client, filters, now_ts=now_ts)
                if pre_ev:
                    events.append(pre_ev)
            if self._open_fut(
                sym,
                side,
                snapshots,
                self.fut_equity(snapshots),
                scale,
                cur_eq,
                is_live,
                client,
                filters,
                eff_cap,
                entry_mode=fut_entry_mode,
                pullback_atr_mult=fut_pullback_atr_mult,
                pullback_ttl_sec=fut_pullback_ttl_sec,
                now_ts=now_ts,
                allow_compounding=allow_compounding,
            ):
                if sym in self.pending_fut_orders:
                    lpx = float(self.pending_fut_orders[sym]["limit_price"])
                    events.append(f"RT_LIMIT_PLACE:FUTURES_TREND:{sym}:{'LONG' if side == 1 else 'SHORT'}@{lpx:.4f}")
                else:
                    events.append(f"RT_OPEN:FUTURES_TREND:{sym}:{'LONG' if side == 1 else 'SHORT'}")

        for sleeve, sym, side, _ in confirmed_entries:
            if sleeve == "RANGE_GRID" and self._open_grid(sym, side, snapshots, self.grid_equity(snapshots), scale, cur_eq, is_live, client, filters, eff_cap, now_ts=now_ts):
                if sym in self.pending_grid_orders:
                    lpx = float(self.pending_grid_orders[sym]["limit_price"])
                    events.append(f"RT_LIMIT_PLACE:RANGE_GRID:{sym}:{'LONG' if side == 1 else 'SHORT'}@{lpx:.4f}")
                else:
                    events.append(f"RT_OPEN:RANGE_GRID:{sym}:{'LONG' if side == 1 else 'SHORT'}")

        return events

    def step_cycle(
        self,
        snapshots: dict[str, dict[str, Any]],
        decision: ValidatedDecision,
        is_live: bool,
        client: BinanceClient | None,
        filters: dict[str, dict[str, dict[str, str]]] | None,
        trades_log: list[dict[str, Any]],
        capital_cap_usdt: float = 140.0,
        *,
        fut_entry_mode: str = "immediate",
        fut_pullback_atr_mult: float = 1.0,
        fut_pullback_ttl_sec: float = 86400.0,
        now_ts: float | None = None,
        allow_compounding: bool = True,
    ) -> dict[str, Any]:
        """Run one 4H decision/execution cycle for this portfolio ledger."""
        # 0. Reconcile exchange-closed positions & pending Option-A limits before processing exits/entries
        if is_live and client is not None:
            self.reconcile_live_positions(snapshots, client, trades_log)
        if self.pending_fut_orders or self.pending_grid_orders:
            self.process_pending_fut_orders(snapshots, is_live, client, filters, live_snapshots=snapshots, now_ts=now_ts)

        # 1. Settle newly crossed 8H funding cashflows
        for sym, snap in snapshots.items():
            last_settled = self.last_funding_ts_by_sym.get(sym, 0)
            events = snap.get("funding_events") or []
            if last_settled == 0 and events:
                # Initialize cursor without retroactively crediting pre-launch events
                self.last_funding_ts_by_sym[sym] = events[-1][0]
                continue
            max_ts = last_settled
            for ft, rate in events:
                if ft <= last_settled:
                    continue
                max_ts = max(max_ts, ft)
                if sym in self.fut_positions:
                    p = self.fut_positions[sym]
                    cf = -p["side"] * p["qty"] * snap["close"] * rate
                    self.fut_cash += cf
                    self.funding_net += cf
                if sym in self.grid_positions:
                    p = self.grid_positions[sym]
                    cf = -p["side"] * p["qty"] * snap["close"] * rate
                    self.grid_cash += cf
                    self.funding_net += cf
                if self.arb_pos is not None and self.arb_pos["symbol"] == sym:
                    cf = self.arb_pos["qty"] * snap["close"] * rate
                    self.defense_cash += cf
                    self.arb_pos["funding_pnl"] += cf
                    self.funding_net += cf
            self.last_funding_ts_by_sym[sym] = max_ts

        # 2. Check protective stops, TP1 partial lock & stagnation exits on existing positions
        for sym in list(self.spot_positions.keys()):
            pos = self.spot_positions[sym]
            snap = snapshots[sym]
            if snap["low"] <= pos["stop_price"]:
                self._close_spot(sym, min(snap["open"], pos["stop_price"]) * (1.0 - SLIPPAGE_RATE), "STOP_LOSS", is_live, client, filters, trades_log)
            elif snap["close"] < snap["ema300"]:
                self._close_spot(sym, snap["close"] * (1.0 - SLIPPAGE_RATE), "TREND_EXIT", is_live, client, filters, trades_log)

        for sym in list(self.fut_positions.keys()):
            pos = self.fut_positions[sym]
            snap = snapshots[sym]
            pos["bars_held"] = int(pos.get("bars_held", 0)) + 1
            side = int(pos["side"])
            ep = float(pos["entry_price"])
            cur_atr = float(snap.get("atr", 0.0) or 0.0)
            if side == 1:
                pos["highest_high"] = max(float(pos.get("highest_high", ep)), float(snap["high"]))
                fav_move = float(pos["highest_high"]) - ep
                if snap["low"] <= pos["stop_price"]:
                    self._close_fut("FUTURES_TREND", self.fut_positions, sym, min(snap["open"], pos["stop_price"]) * (1.0 - SLIPPAGE_RATE), "STOP_LOSS", False, is_live, client, filters, trades_log)
                    continue
                if snap["close"] < snap["ema60"] and snap["ema20"] < snap["ema60"]:
                    self._close_fut("FUTURES_TREND", self.fut_positions, sym, snap["close"] * (1.0 - SLIPPAGE_RATE), "TREND_FLIP", False, is_live, client, filters, trades_log)
                    continue
            else:
                pos["lowest_low"] = min(float(pos.get("lowest_low", ep)), float(snap["low"]))
                fav_move = ep - float(pos["lowest_low"])
                if snap["high"] >= pos["stop_price"]:
                    self._close_fut("FUTURES_TREND", self.fut_positions, sym, max(snap["open"], pos["stop_price"]) * (1.0 + SLIPPAGE_RATE), "STOP_LOSS", False, is_live, client, filters, trades_log)
                    continue
                if snap["close"] > snap["ema60"] and snap["ema20"] > snap["ema60"]:
                    self._close_fut("FUTURES_TREND", self.fut_positions, sym, snap["close"] * (1.0 + SLIPPAGE_RATE), "TREND_FLIP", False, is_live, client, filters, trades_log)
                    continue
            if (
                int(pos["bars_held"]) >= FUTURES_STAG_BARS
                and not pos.get("tp1_done")
                and cur_atr > 0
                and fav_move < FUTURES_STAG_ATR_MULT * cur_atr
            ):
                self._close_fut("FUTURES_TREND", self.fut_positions, sym, snap["close"] * (1.0 - SLIPPAGE_RATE * side), "STAGNATION_EXIT", False, is_live, client, filters, trades_log)
                continue
            self._partial_close_fut_tp1(sym, snap, is_live, client, filters, trades_log, use_high_low=True)

        self._tighten_trailing_stops(snapshots, is_live, client, filters, use_high_low=True)

        for sym in list(self.grid_positions.keys()):
            pos = self.grid_positions[sym]
            snap = snapshots[sym]
            pos["bars_held"] = int(pos.get("bars_held", 0)) + 1
            is_xs = pos.get("entry_mode") == "XS_LS_V2"
            tp_p = float(pos.get("tp_price", 0.0) or 0.0)
            max_hold = int(pos.get("xs_hold_bars", XS_LS_HOLD_BARS)) if is_xs else 36
            if pos["side"] == 1:
                if snap["low"] <= pos["stop_price"]:
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, min(snap["open"], pos["stop_price"]) * (1.0 - SLIPPAGE_RATE), "XS_STOP" if is_xs else "STOP_LOSS", False, is_live, client, filters, trades_log)
                elif (not is_xs) and tp_p > 0.0 and snap["high"] >= tp_p:
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, max(snap["open"], tp_p), "TAKE_PROFIT", True, is_live, client, filters, trades_log)
                elif pos["bars_held"] >= max_hold:
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, snap["close"] * (1.0 - SLIPPAGE_RATE), "XS_REBAL" if is_xs else "TIME_STOP", False, is_live, client, filters, trades_log)
            else:
                if snap["high"] >= pos["stop_price"]:
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, max(snap["open"], pos["stop_price"]) * (1.0 + SLIPPAGE_RATE), "XS_STOP" if is_xs else "STOP_LOSS", False, is_live, client, filters, trades_log)
                elif (not is_xs) and tp_p > 0.0 and snap["low"] <= tp_p:
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, min(snap["open"], tp_p), "TAKE_PROFIT", True, is_live, client, filters, trades_log)
                elif pos["bars_held"] >= max_hold:
                    self._close_fut("RANGE_GRID", self.grid_positions, sym, snap["close"] * (1.0 + SLIPPAGE_RATE), "XS_REBAL" if is_xs else "TIME_STOP", False, is_live, client, filters, trades_log)

        if self.arb_pos is not None:
            sym = self.arb_pos["symbol"]
            last6 = snapshots[sym]["funding_last_6"]
            if last6 and (last6[-1] < 0 or statistics.mean(last6) * FUNDING_PERIODS_PER_YEAR < 0.04):
                self._close_arb(snapshots[sym]["close"], "FUNDING_DECAY", is_live, client, filters, trades_log)

        # 3. Trim oversized/excess pending limits under new weights, rebalance cash & align Binance wallets
        self.enforce_pending_budget(decision.target_weights, snapshots, is_live, client, filters)
        self._rebalance_cash(decision.target_weights, snapshots)
        if is_live and client is not None:
            try:
                self.sync_live_wallet_split(decision.target_weights, snapshots, client)
            except Exception:
                pass

        # 4. Drawdown guard check
        cur_eq = self.total_equity(snapshots)
        dd_res = check_drawdown_guard(cur_eq, self.risk_state)
        if dd_res.trigger_flatten:
            self.flatten_all(snapshots, "CIRCUIT_BREAKER", is_live, client, filters, trades_log)
            return {"equity": self.total_equity(snapshots), "dd_pct": dd_res.drawdown_pct, "cb_triggered": True}

        if dd_res.in_cooldown:
            return {"equity": cur_eq, "dd_pct": dd_res.drawdown_pct, "cb_triggered": False}

        # If Gemini ordered RISK_OFF, cancel pending limit entries & exit directional sleeves
        if decision.macro_override == "RISK_OFF":
            self.cancel_all_pending_fut_orders("MACRO_RISK_OFF", is_live, client, filters, snapshots)
            for sym in list(self.fut_positions.keys()):
                side = self.fut_positions[sym]["side"]
                self._close_fut("FUTURES_TREND", self.fut_positions, sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), "MACRO_RISK_OFF", False, is_live, client, filters, trades_log)
            for sym in list(self.grid_positions.keys()):
                side = self.grid_positions[sym]["side"]
                self._close_fut("RANGE_GRID", self.grid_positions, sym, snapshots[sym]["close"] * (1.0 - SLIPPAGE_RATE * side), "MACRO_RISK_OFF", False, is_live, client, filters, trades_log)
            return {"equity": self.total_equity(snapshots), "dd_pct": dd_res.drawdown_pct, "cb_triggered": False}

        blacklist = set(decision.blacklist)
        scale = dd_res.scale_factor
        eff_cap = max(cur_eq, capital_cap_usdt) if allow_compounding else capital_cap_usdt
        btc_snap = snapshots["BTCUSDT"]

        # 5A. DEFENSE_POOL: Opportunistic Funding Arb first, else Spot Core
        if self.arb_pos is None and self.defense_cash >= 40.0:
            best_arb = None
            best_ann = 0.14
            for sym in FUNDING_ARB_UNIVERSE:
                if sym in blacklist or sym not in snapshots:
                    continue
                last6 = snapshots[sym]["funding_last_6"]
                if len(last6) < 6 or any(r <= 0 for r in last6):
                    continue
                ann = snapshots[sym]["funding_7d_ann"]
                if ann > best_ann:
                    best_ann = ann
                    best_arb = sym
            if best_arb is not None:
                self._open_arb(best_arb, snapshots, cur_eq, is_live, client, filters, eff_cap)

        if btc_snap["close"] > btc_snap["ema300"] and len(self.spot_positions) < 2:
            d_eq = self.defense_equity(snapshots)
            for sym in SPOT_CORE_UNIVERSE:
                if sym in blacklist or sym in self.spot_positions or len(self.spot_positions) >= 2:
                    continue
                snap = snapshots[sym]
                if snap["close"] > snap["ema60"] and snap["ema60"] > snap["ema300"]:
                    self._open_spot(sym, snapshots, d_eq, scale, cur_eq, is_live, client, filters, eff_cap)

        # 5B. FUTURES_TREND entries (supports surgical preemption of stale >=12h, >=2.2*ATR pending orders)
        if decision.target_weights["FUTURES_TREND"] > 0.05 and (
            (len(self.fut_positions) + len(self.pending_fut_orders)) < FUTURES_MAX_SLOTS
            or self.pending_fut_orders
        ):
            cands = _find_futures_trend_candidates(snapshots, self, blacklist)
            for sc, side, sym in cands:
                if (len(self.fut_positions) + len(self.pending_fut_orders)) >= FUTURES_MAX_SLOTS:
                    self._try_preempt_pending_fut(sym, sc, snapshots, is_live, client, filters, now_ts=now_ts)
                if (len(self.fut_positions) + len(self.pending_fut_orders)) >= FUTURES_MAX_SLOTS:
                    break
                self._open_fut(
                    sym,
                    side,
                    snapshots,
                    self.fut_equity(snapshots),
                    scale,
                    cur_eq,
                    is_live,
                    client,
                    filters,
                    eff_cap,
                    entry_mode=fut_entry_mode,
                    pullback_atr_mult=fut_pullback_atr_mult,
                    pullback_ttl_sec=fut_pullback_ttl_sec,
                    now_ts=now_ts,
                    allow_compounding=allow_compounding,
                )

        # 5C. RANGE_GRID sleeve: V2.3 Market-Neutral Vol-Parity XS_LS_V2 (replaces bleeding classic RSI grid)
        if decision.target_weights["RANGE_GRID"] > 0.05:
            g_eq = self.grid_equity(snapshots)
            if XS_LS_V2_ENABLED and not self.grid_positions and not self.pending_grid_orders:
                self._open_xs_ls_pair(
                    snapshots, g_eq, scale, cur_eq, blacklist, is_live, client, filters, eff_cap,
                    allow_compounding=allow_compounding,
                )
            elif GRID_CLASSIC_ENABLED and btc_snap["adx"] < 26.0 and (len(self.grid_positions) + len(self.pending_grid_orders)) < GRID_MAX_SLOTS:
                for sym in RANGE_GRID_UNIVERSE:
                    if (
                        sym in blacklist
                        or sym in self.grid_positions
                        or sym in self.pending_grid_orders
                        or sym in self.fut_positions
                        or sym in self.pending_fut_orders
                        or (len(self.grid_positions) + len(self.pending_grid_orders)) >= GRID_MAX_SLOTS
                    ):
                        continue
                    snap = snapshots[sym]
                    if snap["adx"] >= 22.0:
                        continue
                    side = 0
                    if snap["rsi"] < 30.0 and snap["close"] < snap["ema20"] - 1.5 * snap["atr"] and snap["close"] > snap["ema300"] * 0.92 and _grid_trend_guard_allows(1, snap, btc_snap):
                        side = 1
                    elif snap["rsi"] > 70.0 and snap["close"] > snap["ema20"] + 1.5 * snap["atr"] and snap["close"] < snap["ema300"] * 1.08 and _grid_trend_guard_allows(-1, snap, btc_snap):
                        side = -1
                    if side != 0:
                        self._open_grid(sym, side, snapshots, g_eq, scale, cur_eq, is_live, client, filters, eff_cap, now_ts=now_ts)

        return {"equity": self.total_equity(snapshots), "dd_pct": dd_res.drawdown_pct, "cb_triggered": False}


class ShadowArena:
    """Coordinates Primary Group C alongside Shadow Benchmarks A, B, and optional D."""

    def __init__(
        self,
        state_path: Path | None = None,
        logs_dir: Path | None = None,
        reports_dir: Path | None = None,
        initial_capital: float = INITIAL_CAPITAL_USDT,
        on_trades_logged: Callable[[list[dict[str, Any]]], None] | None = None,
        on_position_opened: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.state_path = state_path or (STATE_DIR / "runtime_state.json")
        self.logs_dir = logs_dir or LOGS_DIR
        self.reports_dir = reports_dir or REPORTS_DIR
        self.initial_capital = float(initial_capital)
        self.on_trades_logged = on_trades_logged
        self.on_position_opened = on_position_opened
        self.state = self._load_or_init()
        self._bind_callbacks()
        self._last_mtime: float = self.state_path.stat().st_mtime if self.state_path.exists() else 0.0

    def _bind_callbacks(self) -> None:
        gc = (self.state or {}).get("group_c")
        if isinstance(gc, V21PortfolioLedger):
            gc.on_position_opened = self.on_position_opened

    def reload_if_changed(self) -> bool:
        """Reload state from disk if another process updated runtime_state.json."""
        if not self.state_path.exists():
            return False
        cur_mtime = self.state_path.stat().st_mtime
        if cur_mtime > self._last_mtime + 1e-6:
            self.state = self._load_or_init()
            self._bind_callbacks()
            self._last_mtime = cur_mtime
            return True
        return False

    def _load_or_init(self) -> dict[str, Any]:
        cap = self.initial_capital
        if self.state_path.exists():
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            return {
                "cycles": int(raw.get("cycles", 0)),
                "started_at": raw.get("started_at"),
                "last_updated": raw.get("last_updated"),
                "group_a": raw.get("group_a") or {},
                "group_b": V21PortfolioLedger.from_dict(raw["group_b"]),
                "group_c": V21PortfolioLedger.from_dict(raw["group_c"]),
                "group_d": raw.get("group_d") or {"cash": cap, "positions": {}, "fees_paid": 0.0, "ai_cost_usd": 0.0, "trades_count": 0, "initial_capital": cap},
                "last_decision": raw.get("last_decision"),
            }
        now = datetime.now(timezone.utc).isoformat()
        return {
            "cycles": 0,
            "started_at": now,
            "last_updated": now,
            "group_a": {"initialized": False, "cash": cap * 0.5, "btc_qty": 0.0, "initial_capital": cap},
            "group_b": V21PortfolioLedger(
                name="Group-B (Pure Code V2.1)",
                initial_capital=cap,
                defense_cash=cap * 0.10,
                fut_cash=cap * 0.75,
                grid_cash=cap * 0.15,
                risk_state=RiskState(peak_equity=cap),
            ),
            "group_c": V21PortfolioLedger(
                name="Group-C (V2.1 + Gemini)",
                initial_capital=cap,
                defense_cash=cap * 0.10,
                fut_cash=cap * 0.75,
                grid_cash=cap * 0.15,
                risk_state=RiskState(peak_equity=cap),
            ),
            "group_d": {"cash": cap, "positions": {}, "fees_paid": 0.0, "ai_cost_usd": 0.0, "trades_count": 0, "initial_capital": cap},
            "last_decision": None,
        }

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        serial = {
            "cycles": self.state["cycles"],
            "started_at": self.state["started_at"],
            "last_updated": self.state["last_updated"],
            "group_a": self.state["group_a"],
            "group_b": self.state["group_b"].to_dict(),
            "group_c": self.state["group_c"].to_dict(),
            "group_d": self.state["group_d"],
            "last_decision": self.state["last_decision"],
        }
        tmp_path = self.state_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(serial, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_path)
        self._last_mtime = self.state_path.stat().st_mtime

    def _append_jsonl(self, filename: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        path = self.logs_dir / filename
        with path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if filename == "trades.jsonl" and self.on_trades_logged is not None:
            try:
                self.on_trades_logged(list(rows))
            except Exception:
                pass

    def _step_group_a(self, snapshots: dict[str, dict[str, Any]]) -> float:
        ga = self.state["group_a"]
        btc_px = snapshots["BTCUSDT"]["close"]
        if not ga.get("initialized"):
            init_cap = float(ga.get("initial_capital", self.initial_capital))
            invest = init_cap * 0.50
            fee = invest * SPOT_FEE_RATE
            ga["btc_qty"] = (invest - fee) / (btc_px * (1.0 + SLIPPAGE_RATE))
            ga["cash"] = init_cap - invest
            ga["initialized"] = True
        return float(ga["cash"]) + float(ga["btc_qty"]) * btc_px

    def _step_group_d(
        self,
        snapshots: dict[str, dict[str, Any]],
        digest: dict[str, Any],
        cfg: RuntimeConfig,
        trades_log: list[dict[str, Any]],
        gemini_transport: Any = None,
    ) -> float:
        gd = self.state["group_d"]
        actions, meta = consult_pure_ai_trader(digest, gd["positions"], gd["cash"], cfg, transport=gemini_transport)
        gd["ai_cost_usd"] += float(meta.get("cost_usd", 0.0))
        for act in actions:
            sym = str(act.get("symbol", "")).upper()
            op = str(act.get("action", "")).upper()
            if sym not in snapshots:
                continue
            px = snapshots[sym]["close"]
            if op == "CLOSE" and sym in gd["positions"]:
                p = gd["positions"].pop(sym)
                fill = px * (1.0 - SLIPPAGE_RATE * p["side"])
                pnl = p["side"] * p["qty"] * (fill - p["ep"])
                fee = p["qty"] * fill * PERP_FEE_RATE
                gd["cash"] += pnl - fee
                gd["fees_paid"] += fee
                gd["trades_count"] += 1
                trades_log.append({"ts": datetime.now(timezone.utc).isoformat(), "group": "Group-D", "symbol": sym, "action": "CLOSE", "pnl": round(pnl - fee, 4)})
            elif op in ("OPEN_LONG", "OPEN_SHORT") and sym not in gd["positions"] and len(gd["positions"]) < 2:
                side = 1 if op == "OPEN_LONG" else -1
                notional = min(float(act.get("notional_usdt", 40.0)), 65.0)
                cur_gross = sum(p["qty"] * snapshots[s]["close"] for s, p in gd["positions"].items())
                eq_d = gd["cash"] + sum(p["side"] * p["qty"] * (snapshots[s]["close"] - p["ep"]) for s, p in gd["positions"].items())
                if notional >= PERP_MIN_NOTIONAL.get(sym, 10.0) and cur_gross + notional <= eq_d * 1.50:
                    fill = px * (1.0 + SLIPPAGE_RATE * side)
                    fee = notional * PERP_FEE_RATE
                    gd["cash"] -= fee
                    gd["fees_paid"] += fee
                    gd["positions"][sym] = {"side": side, "qty": notional / fill, "ep": fill}
                    gd["trades_count"] += 1
        return float(gd["cash"]) + sum(p["side"] * p["qty"] * (snapshots[s]["close"] - p["ep"]) for s, p in gd["positions"].items())

    def prepare_digest(
        self,
        snapshots: dict[str, dict[str, Any]],
        cfg: RuntimeConfig,
        out_dir: Path | None = None,
        fetch_fng: bool = True,
    ) -> tuple[Path, Path]:
        """Persist latest closed snapshots and compact digest for external Agent Chair review."""
        target_dir = out_dir or self.state_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        gc: V21PortfolioLedger = self.state["group_c"]
        fng = fetch_fear_and_greed() if (fetch_fng and cfg.enable_news_feed) else None
        digest = build_market_digest(
            snapshots,
            {
                "equity": round(gc.total_equity(snapshots), 2),
                "realized_pnl": round(gc.realized_pnl, 2),
                "fees_paid": round(gc.fees_paid, 2),
                "ai_cost_usd": round(gc.ai_cost_usd, 4),
                "open_spot": list(gc.spot_positions.keys()),
                "open_fut": {s: ("L" if p["side"] == 1 else "S") for s, p in gc.fut_positions.items()},
                "pending_fut": {s: f"{'L' if p['side'] == 1 else 'S'}@{round(float(p['limit_price']), 4)}" for s, p in gc.pending_fut_orders.items()},
                "open_grid": {s: ("L" if p["side"] == 1 else "S") for s, p in gc.grid_positions.items()},
            },
            fng=fng,
        )
        snaps_path = target_dir / "latest_snapshots.json"
        digest_path = target_dir / "latest_digest.json"
        snaps_path.write_text(
            json.dumps({"saved_at_ms": int(time.time() * 1000), "snapshots": snapshots}, indent=2),
            encoding="utf-8",
        )
        digest_path.write_text(json.dumps(digest, indent=2), encoding="utf-8")
        return snaps_path, digest_path

    def run_cycle(
        self,
        snapshots: dict[str, dict[str, Any]],
        cfg: RuntimeConfig,
        client: BinanceClient | None = None,
        gemini_transport: Any = None,
        state_dir: Path | None = None,
        external_decision_path: Path | None = None,
        intel_context: dict[str, Any] | None = None,
        trigger_reason: str = "AUTO_4H_CYCLE",
    ) -> dict[str, Any]:
        """Execute one synchronized Arena cycle across Groups A, B, C, and optional D."""
        trades_log: list[dict[str, Any]] = []
        eff_state_dir = state_dir or self.state_path.parent
        is_live = cfg.is_live_armed and client is not None
        filters = client.fetch_exchange_filters(SYMBOLS) if (is_live and client is not None) else None

        if is_kill_switch_active(eff_state_dir):
            self.state["group_c"].flatten_all(snapshots, "KILL_SWITCH", is_live, client, filters, trades_log)
            self.state["last_updated"] = datetime.now(timezone.utc).isoformat()
            self._append_jsonl("trades.jsonl", trades_log)
            self.save()
            return {"status": "KILL_SWITCH_ACTIVE", "trades": trades_log}

        # Static baseline decision for Group B
        b_decision = validate_committee_decision(CommitteeDecision(reasoning_summary="Static T3g 10/75/15"))

        # Committee decision for Group C (either external Agent Chair JSON or Gemini API)
        gc: V21PortfolioLedger = self.state["group_c"]
        fng = fetch_fear_and_greed() if (cfg.enable_news_feed and gemini_transport is None and cfg.gemini_api_key and external_decision_path is None) else None
        eq_now = gc.total_equity(snapshots)
        gross_exp = (
            sum(float(p["qty"]) * float(snapshots[s]["close"]) for s, p in gc.spot_positions.items() if s in snapshots)
            + sum(float(p["qty"]) * float(snapshots[s]["close"]) for s, p in gc.fut_positions.items() if s in snapshots)
            + sum(float(p["qty"]) * float(snapshots[s]["close"]) for s, p in gc.grid_positions.items() if s in snapshots)
        )
        open_details: list[dict[str, Any]] = []
        for bucket, pdict in (("FUTURES_TREND", gc.fut_positions), ("RANGE_GRID", gc.grid_positions)):
            for s, p in pdict.items():
                if s not in snapshots:
                    continue
                mk = float(snapshots[s]["close"])
                ep = float(p["entry_price"])
                st = float(p["stop_price"])
                sd = int(p["side"])
                dist_st = ((st - mk) / mk * 100.0) if sd == -1 else ((mk - st) / mk * 100.0)
                open_details.append({
                    "sleeve": bucket,
                    "symbol": s,
                    "side": "LONG" if sd == 1 else "SHORT",
                    "qty": p["qty"],
                    "notional": round(float(p["qty"]) * mk, 2),
                    "entry_price": round(ep, 4),
                    "mark_price": round(mk, 4),
                    "stop_price": round(st, 4),
                    "dist_to_stop_pct": round(dist_st, 2),
                    "ema60_ref": round(float(snapshots[s].get("ema60", mk)), 4),
                })
        digest = build_market_digest(
            snapshots,
            {
                "equity": round(eq_now, 2),
                "defense_cash": round(gc.defense_cash, 2),
                "fut_cash": round(gc.fut_cash, 2),
                "grid_cash": round(gc.grid_cash, 2),
                "gross_leverage": round(gross_exp / max(eq_now, 1.0), 2),
                "realized_pnl": round(gc.realized_pnl, 2),
                "fees_paid": round(gc.fees_paid, 2),
                "ai_cost_usd": round(gc.ai_cost_usd, 4),
                "open_spot": list(gc.spot_positions.keys()),
                "open_fut": {s: ("L" if p["side"] == 1 else "S") for s, p in gc.fut_positions.items()},
                "pending_fut": {s: f"{'L' if p['side'] == 1 else 'S'}@{round(float(p['limit_price']), 4)}" for s, p in gc.pending_fut_orders.items()},
                "open_grid": {s: ("L" if p["side"] == 1 else "S") for s, p in gc.grid_positions.items()},
                "open_positions_detail": open_details,
            },
            fng=fng,
        )
        if external_decision_path is not None:
            raw_text = external_decision_path.read_text(encoding="utf-8")
            raw_dec = parse_committee_json(raw_text)
            ai_meta = {
                "status": "AGENT_CHAIR",
                "reason": external_decision_path.name,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            }
        else:
            eff_ctx = dict(intel_context or {})
            if "previous_decision" not in eff_ctx and isinstance(self.state.get("last_decision"), dict):
                ld = self.state["last_decision"]
                eff_ctx["previous_decision"] = {
                    "ts": ld.get("ts"),
                    "regime": ld.get("regime"),
                    "macro_override": ld.get("macro_override"),
                    "weights": ld.get("weights"),
                    "reasoning": str(ld.get("reasoning") or "")[:240],
                }
            raw_dec, ai_meta = consult_gemini_committee(
                digest,
                cfg,
                transport=gemini_transport,
                intel_context=(eff_ctx or None),
                trigger_reason=trigger_reason,
            )
        val_dec = validate_committee_decision(raw_dec)
        gc.ai_cost_usd += float(ai_meta.get("cost_usd", 0.0))
        gc.prompt_tokens += int(ai_meta.get("prompt_tokens", 0))
        gc.output_tokens += int(ai_meta.get("output_tokens", 0))

        eq_a = self._step_group_a(snapshots)
        res_b = self.state["group_b"].step_cycle(
            snapshots,
            b_decision,
            False,
            None,
            None,
            trades_log,
            cfg.bot_capital_cap_usdt,
            fut_entry_mode=cfg.fut_entry_mode,
            fut_pullback_atr_mult=cfg.fut_pullback_atr_mult,
            fut_pullback_ttl_sec=cfg.fut_pullback_ttl_sec,
            allow_compounding=cfg.allow_compounding,
        )
        try:
            res_c = gc.step_cycle(
                snapshots,
                val_dec,
                is_live,
                client,
                filters,
                trades_log,
                cfg.bot_capital_cap_usdt,
                fut_entry_mode=cfg.fut_entry_mode,
                fut_pullback_atr_mult=cfg.fut_pullback_atr_mult,
                fut_pullback_ttl_sec=cfg.fut_pullback_ttl_sec,
                allow_compounding=cfg.allow_compounding,
            )
        except Exception:
            self._append_jsonl("trades.jsonl", trades_log)
            self.state["last_updated"] = datetime.now(timezone.utc).isoformat()
            self.save()
            raise
        eq_d = self._step_group_d(snapshots, digest, cfg, trades_log, gemini_transport=gemini_transport) if cfg.enable_group_d else None

        self.state["cycles"] += 1
        now_iso = datetime.now(timezone.utc).isoformat()
        self.state["last_updated"] = now_iso
        dec_record = {
            "ts": now_iso,
            "cycle": self.state["cycles"],
            "mode": "LIVE" if is_live else "PAPER",
            "ai_status": ai_meta["status"],
            "ai_reason": ai_meta.get("reason", ""),
            "prompt_tokens": ai_meta.get("prompt_tokens", 0),
            "output_tokens": ai_meta.get("output_tokens", 0),
            "cost_usd": ai_meta.get("cost_usd", 0.0),
            "regime": val_dec.regime_assessment,
            "macro_override": val_dec.macro_override,
            "weights": val_dec.target_weights,
            "blacklist": val_dec.blacklist,
            "confidence": val_dec.confidence,
            "reasoning": val_dec.reasoning_summary,
            "clamped_notes": val_dec.clamped_notes,
            "eq_a": round(eq_a, 2),
            "eq_b": round(res_b["equity"], 2),
            "eq_c": round(res_c["equity"], 2),
        }
        self.state["last_decision"] = dec_record

        self._append_jsonl("decisions.jsonl", [dec_record])
        self._append_jsonl("trades.jsonl", trades_log)
        self.save()
        self._render_dashboard(snapshots, cfg, eq_a, res_b["equity"], res_c["equity"], eq_d)
        return dec_record

    def _decision_for_c(self) -> ValidatedDecision:
        dec = self.state.get("last_decision") or {}
        if not dec:
            return validate_committee_decision(CommitteeDecision(reasoning_summary="Default T3g 10/75/15"))
        return validate_committee_decision(
            CommitteeDecision(
                regime_assessment=str(dec.get("regime", "CHOPPY")),
                macro_override=str(dec.get("macro_override", "NONE")),
                target_weights=dict(dec.get("weights") or DEFAULT_WEIGHTS_V21),
                blacklist=list(dec.get("blacklist") or []),
                confidence=float(dec.get("confidence", 0.5)),
                reasoning_summary=str(dec.get("reasoning", "")),
            )
        )

    def watch_tick(
        self,
        prices: dict[str, float],
        cfg: RuntimeConfig,
        client: BinanceClient | None = None,
        state_dir: Path | None = None,
        write_dashboard: bool = True,
        live_snapshots: dict[str, dict[str, Any]] | None = None,
        rt_tracker: dict[str, Any] | None = None,
        confirm_ticks: int = 3,
        reentry_cooldown_sec: float = 1800.0,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Real-time 10s loop: protective stops, pending limit orders, trailing-stop updates, confirmed entries/exits, CB & MTM."""
        self.reload_if_changed()
        eff_state_dir = state_dir or self.state_path.parent
        is_live = cfg.is_live_armed and client is not None
        price_snaps = {sym: {"open": px, "high": px, "low": px, "close": px} for sym, px in prices.items()}
        trades_log: list[dict[str, Any]] = []
        events: list[str] = []

        gb: V21PortfolioLedger = self.state["group_b"]
        gc: V21PortfolioLedger = self.state["group_c"]
        filters = None
        if is_live and client is not None and (
            gc.spot_positions or gc.fut_positions or gc.pending_fut_orders or gc.pending_grid_orders or gc.grid_positions or gc.arb_pos or is_kill_switch_active(eff_state_dir)
        ):
            filters = client.fetch_exchange_filters(SYMBOLS)

        if is_kill_switch_active(eff_state_dir):
            if gc.spot_positions or gc.fut_positions or gc.pending_fut_orders or gc.pending_grid_orders or gc.grid_positions or gc.arb_pos:
                gc.flatten_all(price_snaps, "KILL_SWITCH", is_live, client, filters, trades_log)
                events.append("KILL_SWITCH_FLATTEN")
                self._append_jsonl("trades.jsonl", trades_log)
                self.state["last_updated"] = datetime.now(timezone.utc).isoformat()
                self.save()
            return {
                "kill_switch": True,
                "cb_triggered": False,
                "events": events,
                "eq_a": self._step_group_a(price_snaps),
                "eq_b": gb.total_equity(price_snaps),
                "eq_c": gc.total_equity(price_snaps),
                "open_c": {},
                "scan_summary": {"per_coin": {}, "holding_count": 0, "signal_count": 0, "near_count": 0, "rt_events": []},
            }

        tracker = rt_tracker if rt_tracker is not None else {"streaks": {}, "cooldowns": {}}
        streaks: dict[str, int] = tracker.setdefault("streaks", {})
        cooldowns: dict[str, dict[str, float]] = tracker.setdefault("cooldowns", {})
        eff_now_ts = time.time() if now_ts is None else float(now_ts)

        ev_b = gb.check_realtime_stops(prices, False, None, None, trades_log, live_snapshots=live_snapshots, now_ts=eff_now_ts)
        ev_c = gc.check_realtime_stops(prices, is_live, client, filters, trades_log, live_snapshots=live_snapshots, now_ts=eff_now_ts)
        events.extend(f"B:{e}" for e in ev_b)
        events.extend(f"C:{e}" for e in ev_c)

        rt_events_all: list[str] = []
        rt_events_c: list[str] = []
        for grp_key, ev_list in (("B", ev_b), ("C", ev_c)):
            grp_cd = cooldowns.setdefault(grp_key, {})
            for e in ev_list:
                if e.startswith(("RT_SL:", "RT_TP:")):
                    sym = e.rsplit(":", 1)[-1]
                    grp_cd[sym] = eff_now_ts + reentry_cooldown_sec
                elif e.startswith(("RT_LIMIT_", "RT_TP1")):
                    rt_events_all.append(f"{grp_key}:{e}")
                    if grp_key == "C":
                        rt_events_c.append(e)

        eq_a = self._step_group_a(price_snaps)
        eq_b = gb.total_equity(price_snaps)
        eq_c = gc.total_equity(price_snaps)

        cb_triggered = False
        # Do not decrement 4H cooldown_bars on 10s ticks; only monitor hard -18% breach when active
        if gc.risk_state.cooldown_bars == 0:
            dd_res = check_drawdown_guard(eq_c, gc.risk_state)
            if dd_res.trigger_flatten:
                cb_triggered = True
                if is_live and client is not None and filters is None:
                    filters = client.fetch_exchange_filters(SYMBOLS)
                gc.flatten_all(price_snaps, "RT_CIRCUIT_BREAKER", is_live, client, filters, trades_log)
                events.append("C:RT_CIRCUIT_BREAKER")
                eq_c = gc.total_equity(price_snaps)

        scan_summary: dict[str, Any] = {
            "per_coin": {},
            "holding_count": len(gc.spot_positions) + len(gc.fut_positions) + len(gc.grid_positions) + (1 if gc.arb_pos else 0),
            "signal_count": 0,
            "near_count": 0,
            "rt_events": list(rt_events_all),
        }

        if live_snapshots is not None and not cb_triggered:
            b_dec = validate_committee_decision(CommitteeDecision(reasoning_summary="Static T3g 10/75/15"))
            c_dec = self._decision_for_c()
            req_ticks = max(int(confirm_ticks), 1)
            diag_map: dict[str, dict[str, Any]] = {}

            for grp_key, ledger, dec in (("B", gb, b_dec), ("C", gc, c_dec)):
                diag = diagnose_4h_signals(live_snapshots, ledger, dec, now_ts=eff_now_ts)
                diag_map[grp_key] = diag
                active_keys: dict[str, tuple[str, Any]] = {}
                for item in diag["entries"]:
                    active_keys[f"{grp_key}:OPEN:{item[0]}:{item[1]}:{item[2]}"] = ("OPEN", item)
                for item in diag["exits"]:
                    active_keys[f"{grp_key}:EXIT:{item[0]}:{item[1]}"] = ("EXIT", item)

                for k in [k for k in list(streaks.keys()) if k.startswith(f"{grp_key}:") and k not in active_keys]:
                    streaks.pop(k, None)

                grp_cd = cooldowns.setdefault(grp_key, {})
                conf_entries: list[tuple[str, str, int, float]] = []
                conf_exits: list[tuple[str, str, str]] = []
                for k, (kind, payload) in active_keys.items():
                    streaks[k] = streaks.get(k, 0) + 1
                    if streaks[k] >= req_ticks:
                        if kind == "OPEN":
                            if eff_now_ts >= grp_cd.get(payload[1], 0.0):
                                conf_entries.append(payload)
                        else:
                            conf_exits.append(payload)

                if conf_entries or conf_exits or (dec.macro_override == "RISK_OFF" and (ledger.pending_fut_orders or ledger.pending_grid_orders)):
                    if is_live and client is not None and filters is None:
                        filters = client.fetch_exchange_filters(SYMBOLS)
                    grp_is_live = is_live if grp_key == "C" else False
                    grp_cli = client if grp_key == "C" else None
                    rt_ev = ledger.step_realtime_strategy(
                        live_snapshots,
                        dec,
                        conf_entries,
                        conf_exits,
                        grp_is_live,
                        grp_cli,
                        filters,
                        trades_log,
                        cfg.bot_capital_cap_usdt,
                        fut_entry_mode=cfg.fut_entry_mode,
                        fut_pullback_atr_mult=cfg.fut_pullback_atr_mult,
                        fut_pullback_ttl_sec=cfg.fut_pullback_ttl_sec,
                        now_ts=eff_now_ts,
                        allow_compounding=cfg.allow_compounding,
                    )
                    for e in rt_ev:
                        events.append(f"{grp_key}:{e}")
                        rt_events_all.append(f"{grp_key}:{e}")
                        if grp_key == "C":
                            rt_events_c.append(e)
                        if e.startswith("RT_EXIT:"):
                            sym_ex = e.rsplit(":", 1)[-1]
                            grp_cd[sym_ex] = eff_now_ts + reentry_cooldown_sec
                            for sk in [x for x in list(streaks.keys()) if x.startswith(f"{grp_key}:") and f":{sym_ex}" in x]:
                                streaks.pop(sk, None)
                        elif e.startswith(("RT_OPEN:", "RT_LIMIT_PLACE:")):
                            sym_op = e.split(":")[2]
                            for sk in [x for x in list(streaks.keys()) if x.startswith(f"{grp_key}:") and f":{sym_op}:" in x]:
                                streaks.pop(sk, None)
                    # Refresh post-trade coin diagnostics
                    diag_map[grp_key] = diagnose_4h_signals(live_snapshots, ledger, dec)

            # Enrich Group C per-coin diagnostics with confirmation progress & cooldown
            diag_c = diag_map["C"]
            per_coin_c = diag_c["per_coin"]
            cd_c = cooldowns.get("C") or {}
            sig_cnt = 0
            near_cnt = 0
            hold_cnt = 0
            for sym, row in per_coin_c.items():
                st = row["status"]
                if st.startswith("HOLDING"):
                    hold_cnt += 1
                elif st.startswith("SIGNAL"):
                    sig_cnt += 1
                    best_streak = max(
                        (v for k, v in streaks.items() if k.startswith("C:OPEN:") and f":{sym}:" in k),
                        default=1,
                    )
                    if eff_now_ts < cd_c.get(sym, 0.0):
                        rem_min = max(1, int((cd_c[sym] - eff_now_ts + 59) // 60))
                        row["status"] = "COOLDOWN"
                        row["detail"] = f"平仓冷却中 ({rem_min}分)"
                    elif best_streak < req_ticks:
                        row["status"] = "CONFIRMING"
                        row["detail"] = f"{row['detail']} (确认 {best_streak}/{req_ticks})"
                elif st == "NEAR":
                    near_cnt += 1
                elif eff_now_ts < cd_c.get(sym, 0.0) and st == "IDLE":
                    rem_min = max(1, int((cd_c[sym] - eff_now_ts + 59) // 60))
                    row["status"] = "COOLDOWN"
                    row["detail"] = f"平仓冷却中 ({rem_min}分)"

            scan_summary = {
                "per_coin": per_coin_c,
                "holding_count": hold_cnt,
                "signal_count": sig_cnt,
                "near_count": near_cnt,
                "rt_events": rt_events_all,
            }
            eq_b = gb.total_equity(price_snaps)
            eq_c = gc.total_equity(price_snaps)

        eq_d = None
        if cfg.enable_group_d:
            gd = self.state["group_d"]
            eq_d = float(gd["cash"]) + sum(
                p["side"] * p["qty"] * (prices[s] - p["ep"])
                for s, p in gd["positions"].items() if s in prices
            )

        trail_moved = any("RT_TRAIL:" in e or "RT_LIMIT_" in e for e in events)
        if trades_log or cb_triggered or rt_events_all or trail_moved:
            self._append_jsonl("trades.jsonl", trades_log)
            self.state["last_updated"] = datetime.now(timezone.utc).isoformat()
            if rt_events_c:
                c_dec = self._decision_for_c()
                rt_dec = {
                    "ts": self.state["last_updated"],
                    "cycle": self.state["cycles"],
                    "mode": "LIVE" if is_live else "PAPER",
                    "ai_status": "RT_10S_TRIGGER",
                    "ai_reason": "10秒实时策略判定",
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "regime": c_dec.regime_assessment,
                    "macro_override": c_dec.macro_override,
                    "weights": c_dec.target_weights,
                    "blacklist": c_dec.blacklist,
                    "confidence": c_dec.confidence,
                    "reasoning": "10秒盘中实时策略触发: " + ", ".join(rt_events_c),
                    "clamped_notes": [],
                    "eq_a": round(eq_a, 2),
                    "eq_b": round(eq_b, 2),
                    "eq_c": round(eq_c, 2),
                }
                self._append_jsonl("decisions.jsonl", [rt_dec])
            self.save()

        if write_dashboard:
            self._render_dashboard(price_snaps, cfg, eq_a, eq_b, eq_c, eq_d)

        open_c = {
            **{f"SPOT:{s}": "LONG" for s in gc.spot_positions},
            **{f"FUT:{s}": ("LONG" if p["side"] == 1 else "SHORT") for s, p in gc.fut_positions.items()},
            **{f"GRID:{s}": ("LONG" if p["side"] == 1 else "SHORT") for s, p in gc.grid_positions.items()},
        }
        return {
            "kill_switch": False,
            "cb_triggered": cb_triggered,
            "events": events,
            "eq_a": round(eq_a, 2),
            "eq_b": round(eq_b, 2),
            "eq_c": round(eq_c, 2),
            "open_c": open_c,
            "scan_summary": scan_summary,
        }

    def _render_dashboard(
        self,
        snapshots: dict[str, dict[str, Any]],
        cfg: RuntimeConfig,
        eq_a: float,
        eq_b: float,
        eq_c: float,
        eq_d: float | None,
    ) -> None:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        gb: V21PortfolioLedger = self.state["group_b"]
        gc: V21PortfolioLedger = self.state["group_c"]
        gd = self.state["group_d"]
        dec = self.state.get("last_decision") or {}

        ga_cap = float(self.state["group_a"].get("initial_capital", self.initial_capital))
        gd_cap = float(gd.get("initial_capital", self.initial_capital))
        lines = [
            "# AI Crypto Lab — Live / Shadow Arena Dashboard",
            "",
            f"- **Mode**: `{'LIVE (BINANCE ARMED)' if cfg.is_live_armed else 'PAPER / SHADOW SIMULATION'}`",
            f"- **Capital Cap**: `{cfg.bot_capital_cap_usdt:.2f} USDT` | **Cycles Run**: `{self.state['cycles']}` | **Last Updated**: `{self.state['last_updated']}`",
            f"- **Gemini Model**: `{cfg.gemini_model}` | **Total AI Bill**: `${gc.ai_cost_usd:.4f}` (`{gc.prompt_tokens}` in / `{gc.output_tokens}` out tokens)",
            "",
            "## 1. Parallel Arena Comparison (Target: +3.00%/mo)",
            "",
            "| Group | Equity (U) | Return | Fees (U) | Funding Net (U) | AI Cost (U) | Net After AI (U) | Trades | Win Rate |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **Group A** (50% BTC + 50% USDT) | {eq_a:.2f} | {(eq_a / ga_cap - 1) * 100:+.2f}% | 0.07 | +0.00 | 0.0000 | {eq_a:.2f} | 1 | — |",
            f"| **Group B** (Pure Code T3g 10/75/15) | {eq_b:.2f} | {(eq_b / gb.initial_capital - 1) * 100:+.2f}% | {gb.fees_paid:.2f} | {gb.funding_net:+.2f} | 0.0000 | {eq_b:.2f} | {gb.trades_count} | {(gb.wins_count / gb.trades_count * 100) if gb.trades_count else 0.0:.1f}% |",
            f"| **Group C** (V2.1 + Gemini Committee) | {eq_c:.2f} | {(eq_c / gc.initial_capital - 1) * 100:+.2f}% | {gc.fees_paid:.2f} | {gc.funding_net:+.2f} | {gc.ai_cost_usd:.4f} | {eq_c - gc.ai_cost_usd:.2f} | {gc.trades_count} | {(gc.wins_count / gc.trades_count * 100) if gc.trades_count else 0.0:.1f}% |",
        ]
        if eq_d is not None:
            lines.append(
                f"| **Group D** (Pure Gemini Free Trader) | {eq_d:.2f} | {(eq_d / gd_cap - 1) * 100:+.2f}% | {gd['fees_paid']:.2f} | +0.00 | {gd['ai_cost_usd']:.4f} | {eq_d - gd['ai_cost_usd']:.2f} | {gd['trades_count']} | — |"
            )
        lines.extend([
            "",
            "## 2. Group C Buckets & Open Positions",
            "",
            f"- **DEFENSE_POOL**: `{gc.defense_equity(snapshots):.2f} U` (Cash `{gc.defense_cash:.2f} U`, Spot={list(gc.spot_positions.keys())}, Arb={gc.arb_pos['symbol'] if gc.arb_pos else 'None'})",
            f"- **FUTURES_TREND**: `{gc.fut_equity(snapshots):.2f} U` (Cash `{gc.fut_cash:.2f} U`, Open={ {s: ('LONG' if p['side']==1 else 'SHORT') for s, p in gc.fut_positions.items()} }, Pending={ {s: round(float(p['limit_price']), 4) for s, p in gc.pending_fut_orders.items()} })",
            f"- **RANGE_GRID**: `{gc.grid_equity(snapshots):.2f} U` (Cash `{gc.grid_cash:.2f} U`, Open={ {s: ('LONG' if p['side']==1 else 'SHORT') for s, p in gc.grid_positions.items()} })",
            f"- **Drawdown Guard**: Peak `{gc.risk_state.peak_equity:.2f} U`, CB Triggers `{gc.risk_state.cb_triggers}`, Cooldown `{gc.risk_state.cooldown_bars}` bars",
            "",
            "## 3. Latest Gemini Committee Decision",
            "",
            f"- **Status**: `{dec.get('ai_status', 'N/A')}` | **Regime**: `{dec.get('regime', 'N/A')}` | **Macro Override**: `{dec.get('macro_override', 'N/A')}` | **Confidence**: `{dec.get('confidence', 0.0):.2f}`",
            f"- **Target Weights**: `{dec.get('weights', {})}` | **Blacklist**: `{dec.get('blacklist', [])}`",
            f"- **Reasoning**: {dec.get('reasoning', '')}",
        ])
        if dec.get("clamped_notes"):
            lines.append(f"- **Risk Guardian Clamps**: `{dec['clamped_notes']}`")
        (self.reports_dir / "live_dashboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
