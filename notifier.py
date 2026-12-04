"""Pure-stdlib QQ Mail (SMTP_SSL / STARTTLS) email notifier for live trade closes & system alerts."""

from __future__ import annotations

import argparse
import html
import json
import smtplib
import ssl
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from email.header import Header
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import Any, Callable

from config import BASE_DIR
from env_loader import LOGS_DIR, RuntimeConfig, STATE_DIR, load_runtime_config


_BJT = timezone(timedelta(hours=8))

_SLEEVE_CN = {
    "FUTURES_TREND": "双向趋势合约",
    "RANGE_GRID": "震荡区间网格",
    "SPOT_CORE": "现货防守",
    "FUNDING_ARB": "期现费率套利",
}

_MARKET_BY_SLEEVE = {
    "FUTURES_TREND": "U本位永续合约",
    "RANGE_GRID": "U本位永续合约",
    "SPOT_CORE": "现货",
    "FUNDING_ARB": "现货+合约期现套利",
}

_SIDE_CN = {
    "LONG": "做多",
    "SHORT": "做空",
    "DELTA_NEUTRAL": "中性对冲",
}

_REASON_CN = {
    "TAKE_PROFIT": "网格限价止盈成交",
    "RT_TAKE_PROFIT": "盘中触发止盈目标平仓",
    "TREND_FLIP": "均线趋势反转主动平仓",
    "RT_TREND_FLIP": "10秒实时监测趋势反转平仓",
    "TREND_EXIT": "跌破中期均线防守平仓",
    "RT_TREND_EXIT": "10秒实时监测跌破均线平仓",
    "TIME_STOP": "震荡持仓超时平仓",
    "WEB_MANUAL_CLOSE": "看板手动市价平仓",
    "CIRCUIT_BREAKER": "触发账户回撤硬熔断平仓",
    "RT_CIRCUIT_BREAKER": "盘中触发账户回撤硬熔断平仓",
    "KILL_SWITCH": "紧急停机全平保护",
    "MACRO_RISK_OFF": "投委会宏观避险平仓",
    "FUNDING_DECAY": "资金费率衰减退出套利",
}


def _fmt_bjt(ts_iso: str = "") -> str:
    if ts_iso:
        try:
            dt = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
            return dt.astimezone(_BJT).strftime("%Y-%m-%d %H:%M:%S") + " (北京时间)"
        except Exception:
            pass
    return datetime.now(_BJT).strftime("%Y-%m-%d %H:%M:%S") + " (北京时间)"


def _fmt_px(px: float) -> str:
    if px <= 0:
        return "—"
    if px >= 1000:
        return f"{px:,.2f}"
    if px >= 10:
        return f"{px:,.3f}"
    if px >= 0.5:
        return f"{px:,.4f}"
    return f"{px:,.5f}"


def _translate_close_reason(reason: str, pnl_usdt: float) -> str:
    r = str(reason or "").upper()
    if r in ("STOP_LOSS", "RT_STOP_LOSS"):
        return "动态移动止盈触发" if pnl_usdt > 0 else "止损保护触发"
    if r == "EXCHANGE_AUTO_CLOSED":
        return "币安条件单自动止盈/手动平仓同步" if pnl_usdt > 0 else "币安条件单自动止损/手动平仓同步"
    return _REASON_CN.get(r, r or "策略信号平仓")


def _build_account_lines(account: dict[str, Any] | None) -> tuple[list[str], str]:
    """Return (plain_text_lines, html_block) for the live account snapshot."""
    if not account:
        return ["当前实盘账户快照暂不可用。"], "<p style='color:#94a3b8;font-size:13px;'>当前实盘账户快照暂不可用。</p>"

    eq = float(account.get("equity", 0.0))
    cny = float(account.get("cny_estimate", eq * 7.20))
    init_cap = float(account.get("initial_capital", 0.0))
    tot_pnl = float(account.get("total_profit_usdt", eq - init_cap))
    tot_pct = float(account.get("total_profit_pct", ((eq / init_cap - 1.0) * 100.0) if init_cap > 0 else 0.0))
    realized = float(account.get("realized_pnl", 0.0))
    trades_cnt = int(account.get("trades_count", 0))
    win_rate = float(account.get("win_rate", 0.0))
    open_pos = list(account.get("open_positions") or [])

    text_lines = [
        f"当前账户总资产: {eq:.2f} USDT (约 ¥{cny:.2f})",
        f"初始实盘本金: {init_cap:.2f} USDT | 累计总盈亏: {tot_pnl:+.2f} USDT ({tot_pct:+.2f}%)",
        f"已实现累计盈亏: {realized:+.2f} USDT | 累计结单: {trades_cnt} 笔 (胜率 {win_rate:.1f}%)",
    ]
    if open_pos:
        text_lines.append("当前剩余持仓:")
        for p in open_pos:
            slv = _SLEEVE_CN.get(str(p.get("sleeve", "")), str(p.get("sleeve", "")))
            mkt = _MARKET_BY_SLEEVE.get(str(p.get("sleeve", "")), "合约")
            sd = _SIDE_CN.get(str(p.get("side", "")), str(p.get("side", "")))
            unr = float(p.get("unrealized_pnl", 0.0))
            unr_pct = float(p.get("unrealized_pct", 0.0))
            text_lines.append(
                f"  - {p.get('symbol')} | {mkt}·{slv} {sd} | 数量 {p.get('qty')} | 开仓 {_fmt_px(float(p.get('entry_price', 0.0)))} | 现价 {_fmt_px(float(p.get('mark_price', 0.0)))} | 浮盈 {unr:+.2f} U ({unr_pct:+.2f}%)"
            )
    else:
        text_lines.append("当前剩余持仓: 无持仓（全额 USDT 现金防守待机中）")

    tot_color = "#10b981" if tot_pnl >= 0 else "#ef4444"
    pos_rows_html = ""
    if open_pos:
        rows = []
        for p in open_pos:
            slv = html.escape(_SLEEVE_CN.get(str(p.get("sleeve", "")), str(p.get("sleeve", ""))))
            sd = html.escape(_SIDE_CN.get(str(p.get("side", "")), str(p.get("side", ""))))
            unr = float(p.get("unrealized_pnl", 0.0))
            unr_pct = float(p.get("unrealized_pct", 0.0))
            uc = "#10b981" if unr >= 0 else "#ef4444"
            rows.append(
                f"<tr>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;font-weight:600;'>{html.escape(str(p.get('symbol','')))}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;'>{slv} · {sd}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;text-align:right;'>{_fmt_px(float(p.get('entry_price',0.0)))}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;text-align:right;'>{_fmt_px(float(p.get('mark_price',0.0)))}</td>"
                f"<td style='padding:6px 8px;border-bottom:1px solid #e2e8f0;text-align:right;color:{uc};font-weight:600;'>{unr:+.2f} U ({unr_pct:+.2f}%)</td>"
                f"</tr>"
            )
        pos_rows_html = (
            "<table style='width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;'>"
            "<thead><tr style='background:#f1f5f9;color:#475569;text-align:left;'>"
            "<th style='padding:6px 8px;'>币种</th><th style='padding:6px 8px;'>策略/方向</th>"
            "<th style='padding:6px 8px;text-align:right;'>开仓均价</th><th style='padding:6px 8px;text-align:right;'>最新价</th>"
            "<th style='padding:6px 8px;text-align:right;'>当前浮盈</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    else:
        pos_rows_html = "<div style='margin-top:8px;font-size:13px;color:#475569;'>当前剩余持仓：无持仓（全额 USDT 现金防守待机中）</div>"

    html_block = (
        "<div style='margin-top:16px;padding:14px 16px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;'>"
        "<div style='font-size:13px;font-weight:700;color:#0f172a;margin-bottom:8px;'>当前实盘整体账户状况</div>"
        "<div style='font-size:14px;color:#1e293b;line-height:1.7;'>"
        f"当前总资产：<strong>{eq:.2f} USDT</strong>（约合 <strong>¥{cny:.2f}</strong>）<br/>"
        f"初始本金：{init_cap:.2f} USDT &nbsp;|&nbsp; 累计总盈亏：<strong style='color:{tot_color};'>{tot_pnl:+.2f} USDT ({tot_pct:+.2f}%)</strong><br/>"
        f"已实现累计盈亏：{realized:+.2f} USDT &nbsp;|&nbsp; 累计结单：{trades_cnt} 笔（胜率 {win_rate:.1f}%）"
        "</div>"
        f"{pos_rows_html}"
        "</div>"
    )
    return text_lines, html_block


class EmailNotifier:
    """Thread-safe QQ SMTP notifier with hot-reload, alert deduplication, and audit log."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        env_path: Path | None = None,
        logs_dir: Path | None = None,
        transport: Callable[[EmailMessage, RuntimeConfig], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.env_path = env_path
        self.logs_dir = logs_dir or (LOGS_DIR / "live")
        self.transport = transport
        self._lock = threading.Lock()
        self._last_env_mtime = self._read_env_mtime()
        self._alert_last_sent: dict[str, float] = {}
        self._active_alerts: set[str] = set()
        # Recovery gating: an alert that keeps firing refreshes _alert_last_seen, so a persistent
        # fault can never be mistaken for "recovered"; the quiet window and the recovery cooldown
        # make sure at most ONE recovery mail goes out per genuine recovery.
        self._alert_last_seen: dict[str, float] = {}
        self._recovery_quiet_sec = max(float(getattr(cfg, "email_recovery_quiet_sec", 300) or 300), 30.0)
        self._recovery_cooldown_sec = max(
            float(getattr(cfg, "email_recovery_cooldown_sec", 21600) or 21600),
            self._recovery_quiet_sec,
        )
        self._recovery_state_path = self.logs_dir / "notify_state.json"
        self._last_recovered_ts = self._load_last_recovered_ts()
        self._threads: list[threading.Thread] = []

    def _read_env_mtime(self) -> float:
        if self.env_path and self.env_path.exists():
            try:
                return float(self.env_path.stat().st_mtime)
            except Exception:
                return 0.0
        return 0.0

    def reload_if_env_changed(self) -> bool:
        """Hot-reload SMTP settings from `.env` if modified on disk."""
        if not self.env_path or not self.env_path.exists():
            return False
        cur_mtime = self._read_env_mtime()
        with self._lock:
            if cur_mtime <= self._last_env_mtime + 1e-6:
                return False
            fresh = load_runtime_config(self.env_path)
            self.cfg.smtp_host = fresh.smtp_host
            self.cfg.smtp_port = fresh.smtp_port
            self.cfg.smtp_user = fresh.smtp_user
            self.cfg.smtp_password = fresh.smtp_password
            self.cfg.alert_email_to = fresh.alert_email_to
            self.cfg.email_notify_enabled = fresh.email_notify_enabled
            self.cfg.email_error_cooldown_sec = fresh.email_error_cooldown_sec
            self.cfg.email_recovery_quiet_sec = fresh.email_recovery_quiet_sec
            self.cfg.email_recovery_cooldown_sec = fresh.email_recovery_cooldown_sec
            self._recovery_quiet_sec = max(float(fresh.email_recovery_quiet_sec or 300), 30.0)
            self._recovery_cooldown_sec = max(
                float(fresh.email_recovery_cooldown_sec or 21600), self._recovery_quiet_sec
            )
            self._last_env_mtime = cur_mtime
            return True

    @property
    def has_active_alerts(self) -> bool:
        with self._lock:
            return bool(self._active_alerts)

    def _load_last_recovered_ts(self) -> float:
        """Read the persisted recovery timestamp so a restart never re-sends a stale recovery mail."""
        try:
            if self._recovery_state_path.exists():
                data = json.loads(self._recovery_state_path.read_text(encoding="utf-8"))
                return float(data.get("last_recovered_ts") or 0.0)
        except Exception:
            pass
        return 0.0

    def _save_recovery_state_locked(self) -> None:
        """Persist the last recovery timestamp (caller must already hold self._lock)."""
        try:
            self._recovery_state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "last_recovered_ts": self._last_recovered_ts,
                "last_recovered_iso": (
                    datetime.fromtimestamp(self._last_recovered_ts, tz=timezone.utc).isoformat()
                    if self._last_recovered_ts
                    else ""
                ),
                "recovery_quiet_sec": int(self._recovery_quiet_sec),
                "recovery_cooldown_sec": int(self._recovery_cooldown_sec),
            }
            tmp_path = self._recovery_state_path.with_name(self._recovery_state_path.name + ".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self._recovery_state_path)
        except Exception:
            pass

    def _log_event(self, event_type: str, subject: str, status: str, detail: str = "") -> None:
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            row = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "to": self.cfg.alert_email_to,
                "subject": subject,
                "status": status,
                "detail": detail[:240],
            }
            path = self.logs_dir / "notifications.jsonl"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    @staticmethod
    def _default_smtp_send(msg: EmailMessage, cfg: RuntimeConfig) -> None:
        ctx = ssl.create_default_context()
        if int(cfg.smtp_port) == 465:
            with smtplib.SMTP_SSL(cfg.smtp_host, int(cfg.smtp_port), timeout=15, context=ctx) as server:
                server.login(cfg.smtp_user, cfg.smtp_password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg.smtp_host, int(cfg.smtp_port), timeout=15) as server:
                server.ehlo()
                server.starttls(context=ctx)
                server.ehlo()
                server.login(cfg.smtp_user, cfg.smtp_password)
                server.send_message(msg)

    def _build_message(self, subject: str, text_body: str, html_body: str, cfg: RuntimeConfig) -> EmailMessage:
        msg = EmailMessage()
        sender_name = str(Header("AI 量化实盘助手", "utf-8"))
        msg["From"] = formataddr((sender_name, cfg.smtp_user))
        msg["To"] = cfg.alert_email_to
        msg["Subject"] = str(Header(subject, "utf-8"))
        msg.set_content(text_body, subtype="plain", charset="utf-8")
        msg.add_alternative(html_body, subtype="html", charset="utf-8")
        return msg

    def _dispatch(
        self,
        subject: str,
        text_body: str,
        html_body: str,
        event_type: str,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        self.reload_if_env_changed()
        cfg_snapshot = self.cfg
        if not cfg_snapshot.is_email_configured:
            if not cfg_snapshot.email_notify_enabled:
                return False, "邮件通知开关已关闭 (EMAIL_NOTIFY_ENABLED=false)"
            return False, "未配置 SMTP_PASSWORD 邮箱授权码，请先在 .env 中填入 QQ 邮箱授权码"

        msg = self._build_message(subject, text_body, html_body, cfg_snapshot)
        sender = self.transport or self._default_smtp_send

        def _send_once() -> tuple[bool, str]:
            try:
                sender(msg, cfg_snapshot)
                self._log_event(event_type, subject, "SENT")
                return True, f"邮件已发送至 {cfg_snapshot.alert_email_to}"
            except Exception as exc:
                err_txt = f"{type(exc).__name__}: {exc}"
                self._log_event(event_type, subject, "FAILED", err_txt)
                return False, f"邮件发送失败: {err_txt}"

        if async_send:
            t = threading.Thread(target=_send_once, daemon=True)
            t.start()
            with self._lock:
                self._threads = [x for x in self._threads if x.is_alive()]
                self._threads.append(t)
            return True, "已加入异步发送队列"
        return _send_once()

    def format_trade_closed_email(
        self,
        trade: dict[str, Any],
        account: dict[str, Any] | None,
    ) -> tuple[str, str, str]:
        """Build (subject, plain_text, html_body) for a closed LIVE Group-C trade."""
        sym = str(trade.get("symbol", "")).upper()
        sleeve = str(trade.get("sleeve", "FUTURES_TREND"))
        side = str(trade.get("side", ""))
        qty = float(trade.get("qty", 0.0))
        entry_px = float(trade.get("entry_price", 0.0))
        exit_px = float(trade.get("exit_price", 0.0))
        notional = float(trade.get("notional", 0.0))
        pnl = float(trade.get("pnl_usdt", 0.0))
        fees = float(trade.get("fees_usdt", 0.0))
        ret_pct = trade.get("return_pct")
        if ret_pct is None:
            ret_pct = (pnl / notional * 100.0) if notional > 0 else 0.0
        else:
            ret_pct = float(ret_pct)

        market_type = str(trade.get("market_type") or _MARKET_BY_SLEEVE.get(sleeve, "U本位永续合约"))
        sleeve_cn = _SLEEVE_CN.get(sleeve, sleeve)
        side_cn = _SIDE_CN.get(side, side)
        reason_cn = _translate_close_reason(str(trade.get("reason", "")), pnl)
        time_bjt = _fmt_bjt(str(trade.get("ts", "")))

        if pnl > 1e-6:
            outcome_tag = f"盈利 +{pnl:.2f} U"
            accent = "#10b981"
        elif pnl < -1e-6:
            outcome_tag = f"亏损 {pnl:.2f} U"
            accent = "#ef4444"
        else:
            outcome_tag = "平盘 0.00 U"
            accent = "#64748b"

        market_short = "现货" if sleeve == "SPOT_CORE" else ("套利" if sleeve == "FUNDING_ARB" else "合约")
        subject = f"【实盘结单 · {outcome_tag}】{sym} {market_short}{side_cn}已平仓"

        acct_lines, acct_html = _build_account_lines(account)
        entry_label = "买入均价" if (sleeve == "SPOT_CORE" or side == "LONG") else "开空均价"
        exit_label = "卖出均价" if (sleeve == "SPOT_CORE" or side == "LONG") else "平仓均价"

        text_lines = [
            f"交易结单通知 — {subject}",
            "-" * 48,
            f"平仓时间: {time_bjt}",
            f"交易标的: {sym}",
            f"交易品种: {market_type}（{sleeve_cn} · {side_cn}）",
            f"成交数量: {qty:g}",
            f"{entry_label}: {_fmt_px(entry_px)} USDT",
            f"{exit_label}: {_fmt_px(exit_px)} USDT",
            f"成交金额: {notional:.2f} USDT",
            f"本笔净盈亏: {pnl:+.2f} USDT ({ret_pct:+.2f}%)",
            f"双边手续费: {fees:.4f} USDT",
            f"平仓原因: {reason_cn}",
            "-" * 48,
            *acct_lines,
        ]
        text_body = "\n".join(text_lines)

        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            f"<div style='border-left:4px solid {accent};padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:#0f172a;'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>结单时间：{html.escape(time_bjt)}</div>"
            "</div>"
            "<table style='width:100%;border-collapse:collapse;font-size:14px;border:1px solid #e2e8f0;'>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;width:34%;border-bottom:1px solid #e2e8f0;'>交易标的</td><td style='padding:8px 12px;font-weight:700;border-bottom:1px solid #e2e8f0;'>{html.escape(sym)}</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>品种与策略</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{html.escape(market_type)}（{html.escape(sleeve_cn)} · {html.escape(side_cn)}）</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>成交数量 / 金额</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{qty:g} &nbsp;（约 {notional:.2f} USDT）</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>{html.escape(entry_label)}</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{_fmt_px(entry_px)} USDT</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>{html.escape(exit_label)}</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{_fmt_px(exit_px)} USDT</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>本笔净盈亏（已扣费）</td><td style='padding:8px 12px;font-weight:700;color:{accent};border-bottom:1px solid #e2e8f0;'>{pnl:+.2f} USDT ({ret_pct:+.2f}%) &nbsp;<span style='font-weight:400;color:#64748b;font-size:12px;'>手续费 {fees:.4f} U</span></td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;'>平仓触发原因</td><td style='padding:8px 12px;'>{html.escape(reason_cn)}</td></tr>"
            "</table>"
            f"{acct_html}"
            "</div>"
        )
        return subject, text_body, html_body

    def format_trade_opened_email(
        self,
        trade: dict[str, Any],
        account: dict[str, Any] | None,
    ) -> tuple[str, str, str]:
        """Build (subject, plain_text, html_body) for an opened LIVE Group-C position."""
        sym = str(trade.get("symbol", "")).upper()
        sleeve = str(trade.get("sleeve", "FUTURES_TREND"))
        side = str(trade.get("side", ""))
        qty = float(trade.get("qty", 0.0))
        entry_px = float(trade.get("entry_price", 0.0))
        notional = float(trade.get("notional", qty * entry_px))
        stop_px = float(trade.get("stop_price", 0.0) or 0.0)
        tp_px = float(trade.get("tp_price", 0.0) or 0.0)
        fee = float(trade.get("entry_fee", 0.0) or 0.0)
        entry_mode = str(trade.get("entry_mode", "") or "")

        market_type = str(trade.get("market_type") or _MARKET_BY_SLEEVE.get(sleeve, "U本位永续合约"))
        sleeve_cn = _SLEEVE_CN.get(sleeve, sleeve)
        side_cn = _SIDE_CN.get(side, side)
        time_bjt = _fmt_bjt(str(trade.get("ts", "")))

        market_short = "现货" if sleeve == "SPOT_CORE" else ("套利" if sleeve == "FUNDING_ARB" else "合约")
        accent = "#2563eb" if (side == "LONG" or sleeve == "SPOT_CORE") else "#d97706"
        action_cn = "买入建仓" if sleeve == "SPOT_CORE" else ("做多开仓" if side == "LONG" else ("做空开仓" if side == "SHORT" else "套利建仓"))
        subject = f"【实盘开仓】{sym} {market_short}{action_cn}"

        acct_lines, acct_html = _build_account_lines(account)
        stop_txt = f"{_fmt_px(stop_px)} USDT" if stop_px > 0 else "无"
        tp_txt = f"{_fmt_px(tp_px)} USDT" if tp_px > 0 else "跟踪/信号止盈"
        mode_txt = f" ({entry_mode})" if entry_mode else ""

        text_lines = [
            f"实盘开仓通知 — {subject}",
            "-" * 48,
            f"成交时间: {time_bjt}",
            f"交易标的: {sym}",
            f"交易品种: {market_type}（{sleeve_cn} · {side_cn}{mode_txt}）",
            f"成交数量: {qty:g}",
            f"成交均价: {_fmt_px(entry_px)} USDT",
            f"开仓名义价值: {notional:.2f} USDT (开仓手续费 {fee:.4f} USDT)",
            f"保护止损价: {stop_txt}",
            f"目标止盈价: {tp_txt}",
            "-" * 48,
            *acct_lines,
        ]
        text_body = "\n".join(text_lines)

        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            f"<div style='border-left:4px solid {accent};padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:#0f172a;'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>成交时间：{html.escape(time_bjt)}</div>"
            "</div>"
            "<table style='width:100%;border-collapse:collapse;font-size:14px;border:1px solid #e2e8f0;'>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;width:34%;border-bottom:1px solid #e2e8f0;'>交易标的</td><td style='padding:8px 12px;font-weight:700;border-bottom:1px solid #e2e8f0;'>{html.escape(sym)}</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>品种与策略</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{html.escape(market_type)}（{html.escape(sleeve_cn)} · {html.escape(side_cn)}{html.escape(mode_txt)}）</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>成交数量 / 金额</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{qty:g} &nbsp;（约 {notional:.2f} USDT）</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>成交均价</td><td style='padding:8px 12px;font-weight:700;color:{accent};border-bottom:1px solid #e2e8f0;'>{_fmt_px(entry_px)} USDT &nbsp;<span style='font-weight:400;color:#64748b;font-size:12px;'>手续费 {fee:.4f} U</span></td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;border-bottom:1px solid #e2e8f0;'>保护止损价</td><td style='padding:8px 12px;border-bottom:1px solid #e2e8f0;'>{html.escape(stop_txt)}</td></tr>"
            f"<tr><td style='padding:8px 12px;background:#f8fafc;color:#475569;'>目标止盈价</td><td style='padding:8px 12px;'>{html.escape(tp_txt)}</td></tr>"
            "</table>"
            f"{acct_html}"
            "</div>"
        )
        return subject, text_body, html_body

    def notify_trade_opened(
        self,
        trade: dict[str, Any],
        account: dict[str, Any] | None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send email notification when a LIVE position opens."""
        subject, text_body, html_body = self.format_trade_opened_email(trade, account)
        return self._dispatch(subject, text_body, html_body, "TRADE_OPENED", async_send=async_send)

    def notify_trade_closed(
        self,
        trade: dict[str, Any],
        account: dict[str, Any] | None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send email notification when a LIVE position closes."""
        subject, text_body, html_body = self.format_trade_closed_email(trade, account)
        return self._dispatch(subject, text_body, html_body, "TRADE_CLOSED", async_send=async_send)

    def notify_system_alert(
        self,
        alert_key: str,
        severity: str,
        title: str,
        detail: str,
        account: dict[str, Any] | None = None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send deduplicated system alert email with per-key cooldown."""
        self.reload_if_env_changed()
        now_ts = time.time()
        cooldown = max(int(self.cfg.email_error_cooldown_sec), 10)
        with self._lock:
            self._active_alerts.add(alert_key)
            # Refresh even while the alert is inside its cooldown: the condition is still true,
            # so the recovery detector must keep seeing this key as "still firing".
            self._alert_last_seen[alert_key] = now_ts
            last_ts = self._alert_last_sent.get(alert_key, 0.0)
            if now_ts - last_ts < cooldown:
                return False, f"告警冷却中 ({alert_key})"
            self._alert_last_sent[alert_key] = now_ts

        sev_up = str(severity or "WARNING").upper()
        sev_cn = "严重告警" if sev_up == "CRITICAL" else "运行警告"
        color = "#dc2626" if sev_up == "CRITICAL" else "#d97706"
        time_bjt = _fmt_bjt()
        subject = f"【系统{sev_cn}】{title}"
        acct_lines, acct_html = _build_account_lines(account)

        text_body = "\n".join([
            subject,
            f"告警级别: {sev_cn} ({sev_up})",
            f"发生时间: {time_bjt}",
            f"告警标识: {alert_key}",
            f"异常详情: {detail}",
            "建议动作: 请打开本地看板 http://127.0.0.1:8765/ 检查实盘状态与币安持仓保护单；若需要可先在币安 App 手动接管。",
            "-" * 48,
            *acct_lines,
        ])
        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            f"<div style='border-left:4px solid {color};padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:{color};'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>时间：{html.escape(time_bjt)} &nbsp;|&nbsp; 级别：{html.escape(sev_cn)}</div>"
            "</div>"
            "<div style='padding:12px 14px;background:#fef2f2;border:1px solid #fecaca;border-radius:8px;font-size:13px;color:#7f1d1d;white-space:pre-wrap;'>"
            f"{html.escape(detail)}"
            "</div>"
            "<p style='font-size:13px;color:#334155;margin-top:12px;'>建议排查：打开本地监控看板 <code>http://127.0.0.1:8765/</code> 查看实盘引擎与币安持仓/保护单状态；同一异常在冷却期内不会重复刷屏。</p>"
            f"{acct_html}"
            "</div>"
        )
        return self._dispatch(subject, text_body, html_body, f"ALERT:{alert_key}", async_send=async_send)

    def notify_system_recovered(
        self,
        account: dict[str, Any] | None = None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Force-send exactly one recovery notice for the currently active alerts."""
        with self._lock:
            if not self._active_alerts:
                return False, "当前无活跃告警"
            cleared = sorted(self._active_alerts)
            for key in cleared:
                self._active_alerts.discard(key)
                self._alert_last_seen.pop(key, None)
            self._last_recovered_ts = time.time()
            self._save_recovery_state_locked()
        return self._send_recovery_email(cleared, account, async_send=async_send)

    def maybe_send_recovery(
        self,
        account: dict[str, Any] | None = None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send at most ONE recovery mail, and only after every alert stayed silent long enough.

        A still-broken subsystem keeps re-raising its alert key on every poll tick, which keeps
        refreshing ``_alert_last_seen``; the quiet window therefore expires only for faults that
        are genuinely gone. The persisted cooldown additionally prevents a flapping fault from
        producing a recovery mail on every flap, and survives process restarts.
        """
        now_ts = time.time()
        with self._lock:
            if not self._active_alerts and not self._alert_last_seen:
                return False, "当前无活跃告警"
            still_firing = [
                key for key, seen_ts in self._alert_last_seen.items()
                if now_ts - seen_ts < self._recovery_quiet_sec
            ]
            if still_firing:
                return False, f"{len(still_firing)} 项告警仍在持续触发，尚未满足恢复条件"
            cleared = sorted(self._active_alerts)
            self._active_alerts.clear()
            self._alert_last_seen.clear()
            if not cleared:
                return False, "当前无活跃告警"
            elapsed = now_ts - self._last_recovered_ts
            if elapsed < self._recovery_cooldown_sec:
                return False, f"恢复通知冷却中 (剩余 {int(self._recovery_cooldown_sec - elapsed)} 秒)"
            self._last_recovered_ts = now_ts
            self._save_recovery_state_locked()
        return self._send_recovery_email(cleared, account, async_send=async_send)

    def _send_recovery_email(
        self,
        cleared: list[str],
        account: dict[str, Any] | None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        time_bjt = _fmt_bjt()
        subject = "【系统恢复正常】AI 量化实盘引擎已恢复平稳运行"
        acct_lines, acct_html = _build_account_lines(account)
        text_body = "\n".join([
            subject,
            f"恢复时间: {time_bjt}",
            f"已解除告警项: {', '.join(cleared)}",
            "-" * 48,
            *acct_lines,
        ])
        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            "<div style='border-left:4px solid #10b981;padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:#059669;'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>恢复时间：{html.escape(time_bjt)}</div>"
            "</div>"
            f"<p style='font-size:13px;color:#334155;'>已恢复正常告警项：{html.escape(', '.join(cleared))}</p>"
            f"{acct_html}"
            "</div>"
        )
        return self._dispatch(subject, text_body, html_body, "RECOVERED", async_send=async_send)

    def send_test_email(self, account: dict[str, Any] | None = None) -> tuple[bool, str]:
        """Send a synchronous test email to verify QQ SMTP delivery."""
        time_bjt = _fmt_bjt()
        subject = "【测试成功】AI 量化实盘邮件提醒已就绪"
        acct_lines, acct_html = _build_account_lines(account)
        text_body = "\n".join([
            subject,
            f"发送时间: {time_bjt}",
            "说明: 从现在起，您的实盘账户每完成一笔平仓（止盈/止损/趋势反转/手动平仓），或系统出现异常报错时，都会第一时间发送邮件到本邮箱。",
            "-" * 48,
            *acct_lines,
        ])
        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            "<div style='border-left:4px solid #2563eb;padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:#1d4ed8;'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>发送时间：{html.escape(time_bjt)}</div>"
            "</div>"
            "<p style='font-size:14px;color:#1e293b;line-height:1.6;'>您的 QQ 邮箱提醒通道已配置成功！后续只要<b>实盘单子开仓或平仓</b>、或者<b>服务运行状态异常/恢复/每日播报</b>，都会自动发送通知到本邮箱（已过滤币圈快讯与链上新闻）。</p>"
            f"{acct_html}"
            "</div>"
        )
        return self._dispatch(subject, text_body, html_body, "TEST", async_send=False)

    def notify_intel_event(
        self,
        event: dict[str, Any],
        ai_woken: bool,
        account: dict[str, Any] | None = None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send QQ Mail alert when critical whale inflow/outflow or breaking crypto news fires."""
        cat = str(event.get("category", "INTEL"))
        sym = str(event.get("symbol", "MARKET"))
        alert_key = f"intel:{cat}:{sym}"
        self.reload_if_env_changed()
        now_ts = time.time()
        cooldown = 600.0
        with self._lock:
            last_ts = self._alert_last_sent.get(alert_key, 0.0)
            if now_ts - last_ts < cooldown:
                return False, f"异动告警冷却中 ({alert_key})"
            self._alert_last_sent[alert_key] = now_ts

        cat_cn = {
            "WHALE_INFLOW": "交易所大额充入",
            "WHALE_OUTFLOW": "交易所大额提出",
            "ONCHAIN_WHALE": "链上巨鲸大额转账",
            "BREAKING_NEWS": "币圈突发重要快讯",
            "MARKET_WHALE_FLOW": "合约巨鲸资金异动",
            "MACRO_CALENDAR": "美国高危宏观数据预警",
        }.get(cat, cat)
        bias = str(event.get("bias", "VOLATILE"))
        bias_cn = {"BEARISH": "偏空（潜在抛压/风险）", "BULLISH": "偏多（潜在吸筹/买盘）", "VOLATILE": "高波动预警"}.get(bias, "中性观察")
        title = str(event.get("title", ""))
        detail = str(event.get("detail", ""))
        amt_usd = float(event.get("amount_usd", 0.0))
        ref_url = str(event.get("ref_url", ""))
        time_bjt = _fmt_bjt(str(event.get("ts", "")))
        ai_txt = "已立即自动唤起 AI 进行应急研判（若需避险/调仓将在 10 秒内自动执行）" if ai_woken else "已写入实时事件日志（等待/冷却中）"

        subject = f"【链上/快讯预警】{sym} · {cat_cn}"
        acct_lines, acct_html = _build_account_lines(account)
        text_body = "\n".join([
            subject,
            f"触发时间: {time_bjt}",
            f"事件类型: {cat_cn} | 倾向: {bias_cn}",
            f"涉及标的: {sym}" + (f" | 金额约 ${amt_usd:,.0f}" if amt_usd > 0 else ""),
            f"摘要标题: {title}",
            f"详细数据: {detail}",
            f"AI 联动: {ai_txt}",
            *( [f"查证链接: {ref_url}"] if ref_url else [] ),
            "-" * 48,
            *acct_lines,
        ])
        accent = "#dc2626" if bias == "BEARISH" else ("#10b981" if bias == "BULLISH" else "#d97706")
        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            f"<div style='border-left:4px solid {accent};padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:#0f172a;'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>触发时间：{html.escape(time_bjt)} &nbsp;|&nbsp; 倾向：{html.escape(bias_cn)}</div>"
            "</div>"
            f"<p style='font-size:14px;font-weight:700;color:{accent};margin:0 0 8px;'>{html.escape(title)}</p>"
            f"<div style='padding:10px 12px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;color:#334155;'>{html.escape(detail)}</div>"
            f"<p style='font-size:13px;color:#1e293b;margin-top:10px;'><b>AI 联动状态：</b>{html.escape(ai_txt)}</p>"
            + (f"<p style='font-size:12px;'><a href='{html.escape(ref_url)}'>点击查看链上/快讯原文详情</a></p>" if ref_url else "")
            + acct_html
            + "</div>"
        )
        return self._dispatch(subject, text_body, html_body, f"INTEL:{cat}:{sym}", async_send=async_send)

    def format_daily_heartbeat_email(
        self,
        account: dict[str, Any] | None,
        real_wallet: dict[str, Any] | None = None,
        intel_summary: dict[str, Any] | None = None,
        macro_status: dict[str, Any] | None = None,
        stop_audit: dict[str, Any] | None = None,
        daily_pnl: dict[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Build (subject, plain_text, html_body) for the 21:00 BJT LIVE daily heartbeat digest."""
        now_bjt = datetime.now(_BJT)
        date_str = now_bjt.strftime("%Y-%m-%d")
        eq = float((account or {}).get("equity", 0.0))
        audit_ok = bool((stop_audit or {}).get("ok", True))
        health_tag = "保护单全检正常" if audit_ok else "存在保护单异常请立即核查"
        day_txt = ""
        if daily_pnl and daily_pnl.get("pnl_usdt") is not None:
            dp = float(daily_pnl["pnl_usdt"])
            day_txt = f"今日 {dp:+.2f} U"
        else:
            tot_pnl = float((account or {}).get("total_profit_usdt", 0.0))
            day_txt = f"累计 {tot_pnl:+.2f} U"
        subject = f"【实盘心跳日报 · {date_str}】总资产 {eq:.2f} U ({day_txt}) · {health_tag}"

        acct_lines, acct_html = _build_account_lines(account)
        rw = real_wallet or {}
        if rw.get("synced"):
            wallet_line = (
                f"币安真实钱包核对: 现货 {float(rw.get('spot_usdt', 0.0)):.2f} U + "
                f"合约 {float(rw.get('futures_wallet_usdt', 0.0)):.2f} U (含未实现盈亏 {float(rw.get('futures_unr_pnl', 0.0)):+.2f} U) = "
                f"真实总净值 {float(rw.get('real_total_equity', 0.0)):.2f} U (账本偏差 {float(rw.get('drift_usdt', 0.0)):+.2f} U)"
            )
        else:
            wallet_line = "币安真实钱包核对: 暂未同步（等待下一次对账周期）"

        sa = stop_audit or {}
        stop_line = (
            f"防裸奔保护单巡检: {'全部在位正常' if audit_ok else '异常待处理'} "
            f"(检查 {int(sa.get('checked', 0))} 笔持仓, 自动补挂 {len(sa.get('repaired') or [])} 笔)"
        )

        ist = (intel_summary or {}).get("stats") or {}
        intel_line = (
            f"链上与快讯雷达: 已扫 EVM {int(ist.get('evm_blocks', 0))} 块 / XRP {int(ist.get('xrp_ledgers', 0))} 块 · "
            f"追踪快讯 {int(ist.get('news_seen', 0))} 条 · 紧急唤起 AI {int(ist.get('ai_wakeups', 0))} 次"
        )

        next_macro = (macro_status or {}).get("next_event")
        if next_macro:
            macro_line = f"下个高危宏观日历: {next_macro.get('ts_bjt')} · {next_macro.get('name_cn')}（约 {int(round(float(next_macro.get('minutes_until', 0.0)) / 60.0))} 小时后）"
        else:
            macro_line = "下个高危宏观日历: 近期暂无高危事件"

        text_body = "\n".join([
            subject,
            f"报告时间: {_fmt_bjt()}",
            "-" * 48,
            wallet_line,
            stop_line,
            intel_line,
            macro_line,
            "-" * 48,
            *acct_lines,
        ])

        html_body = (
            "<div style='font-family:\"Microsoft YaHei\",Arial,sans-serif;max-width:640px;margin:0 auto;padding:18px;background:#ffffff;color:#0f172a;'>"
            f"<div style='border-left:4px solid #10b981;padding-left:12px;margin-bottom:14px;'>"
            f"<div style='font-size:18px;font-weight:700;color:#0f172a;'>{html.escape(subject)}</div>"
            f"<div style='font-size:12px;color:#64748b;margin-top:4px;'>心跳巡检时间：{html.escape(_fmt_bjt())}</div>"
            "</div>"
            "<div style='padding:12px 14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;font-size:13px;color:#334155;line-height:1.75;'>"
            f"<div><b>真实钱包核对：</b>{html.escape(wallet_line.split(':', 1)[-1].strip())}</div>"
            f"<div><b>防裸奔巡检：</b>{html.escape(stop_line.split(':', 1)[-1].strip())}</div>"
            f"<div><b>链上/快讯雷达：</b>{html.escape(intel_line.split(':', 1)[-1].strip())}</div>"
            f"<div><b>高危宏观日历：</b>{html.escape(macro_line.split(':', 1)[-1].strip())}</div>"
            "</div>"
            f"{acct_html}"
            "</div>"
        )
        return subject, text_body, html_body

    def send_daily_heartbeat_report(
        self,
        account: dict[str, Any] | None,
        real_wallet: dict[str, Any] | None = None,
        intel_summary: dict[str, Any] | None = None,
        macro_status: dict[str, Any] | None = None,
        stop_audit: dict[str, Any] | None = None,
        daily_pnl: dict[str, Any] | None = None,
        async_send: bool = True,
    ) -> tuple[bool, str]:
        """Send 21:00 BJT LIVE daily heartbeat digest email."""
        subject, text_body, html_body = self.format_daily_heartbeat_email(
            account,
            real_wallet=real_wallet,
            intel_summary=intel_summary,
            macro_status=macro_status,
            stop_audit=stop_audit,
            daily_pnl=daily_pnl,
        )
        return self._dispatch(subject, text_body, html_body, "DAILY_HEARTBEAT", async_send=async_send)


def _load_cli_live_account() -> dict[str, Any] | None:
    state_file = STATE_DIR / "live" / "runtime_state.json"
    if not state_file.exists():
        return None
    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
        gc = raw.get("group_c") or {}
        init_cap = float(gc.get("initial_capital", 250.54))
        last_dec = raw.get("last_decision") or {}
        eq = float(last_dec.get("eq_c", init_cap))
        trades_cnt = int(gc.get("trades_count", 0))
        wins_cnt = int(gc.get("wins_count", 0))
        open_positions: list[dict[str, Any]] = []
        for sym, pos in (gc.get("fut_positions") or {}).items():
            open_positions.append({
                "sleeve": "FUTURES_TREND",
                "symbol": sym,
                "side": "LONG" if int(pos.get("side", 1)) == 1 else "SHORT",
                "qty": pos.get("qty", 0.0),
                "entry_price": pos.get("entry_price", 0.0),
                "mark_price": pos.get("entry_price", 0.0),
                "unrealized_pnl": 0.0,
                "unrealized_pct": 0.0,
            })
        return {
            "equity": eq,
            "cny_estimate": round(eq * 7.20, 2),
            "initial_capital": init_cap,
            "total_profit_usdt": round(eq - init_cap, 2),
            "total_profit_pct": round(((eq / init_cap - 1.0) * 100.0) if init_cap > 0 else 0.0, 2),
            "realized_pnl": float(gc.get("realized_pnl", 0.0)),
            "trades_count": trades_cnt,
            "wins_count": wins_cnt,
            "win_rate": round((wins_cnt / trades_cnt * 100.0) if trades_cnt > 0 else 0.0, 1),
            "open_positions": open_positions,
        }
    except Exception:
        return None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="AI Crypto Lab Email Notifier")
    parser.add_argument("--test", action="store_true", help="Send a synchronous test email using .env")
    args = parser.parse_args()
    cfg = load_runtime_config(BASE_DIR / ".env")
    notifier = EmailNotifier(cfg, env_path=BASE_DIR / ".env", logs_dir=LOGS_DIR / "live")
    if args.test:
        ok, msg = notifier.send_test_email(_load_cli_live_account())
        print(("OK: " if ok else "ERROR: ") + msg)
        return 0 if ok else 1
    print(f"EmailConfigured={cfg.is_email_configured} Host={cfg.smtp_host}:{cfg.smtp_port} To={cfg.alert_email_to}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
