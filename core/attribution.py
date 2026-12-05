"""Live AI Alpha Scorecard & Execution Microstructure Attribution Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _parse_iso_ts(val: str) -> float:
    if not val:
        return 0.0
    try:
        return datetime.fromisoformat(str(val).replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def compute_ai_alpha_scorecard(
    decisions: list[dict[str, Any]],
    trades: list[dict[str, Any]],
    *,
    eq_b: float,
    eq_c: float,
    initial_capital: float,
    started_at_iso: str = "",
    ai_cost_usd: float = 0.0,
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    group_b_name: str = "Group-B (Pure Code V2.1)",
    group_c_name: str = "Group-C (V2.1 + Gemini)",
    primary_model: str = "gemini-3.8-flash",
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Quantify Group-C (V2.1 + AI) vs Group-B (Pure Code V2.1) net alpha, cost drag & override impact."""
    alpha_usdt = float(eq_c) - float(eq_b)
    alpha_pct = (alpha_usdt / float(eq_b)) * 100.0 if float(eq_b) > 0 else 0.0

    start_ts = _parse_iso_ts(started_at_iso)
    cur_ts = float(now_ts) if now_ts is not None else datetime.now(timezone.utc).timestamp()
    elapsed_days = max((cur_ts - start_ts) / 86400.0, 1.0 / 24.0) if start_ts > 0 else 1.0
    ann_cost_usd = (float(ai_cost_usd) / elapsed_days) * 365.0
    ann_cost_drag_pct = (ann_cost_usd / max(float(initial_capital), 1.0)) * 100.0

    gemini_calls = 0
    primary_hits = 0
    fallback_hits = 0
    error_fallbacks = 0
    onchain_whale_wakeups = 0
    override_counts = {"NONE": 0, "DEFENSIVE": 0, "RISK_OFF": 0}
    for row in decisions:
        st = str(row.get("ai_status") or "")
        rsn = str(row.get("ai_reason") or "")
        ov = str(row.get("macro_override") or "NONE").upper()
        if ov in override_counts:
            override_counts[ov] += 1
        if "ONCHAIN_WHALE" in rsn:
            onchain_whale_wakeups += 1
        if st in ("OK", "GEMINI_AUTO", "FALLBACK"):
            if st == "FALLBACK":
                error_fallbacks += 1
            else:
                gemini_calls += 1
                if primary_model and primary_model in rsn and "备援模型" not in rsn:
                    primary_hits += 1
                elif "备援模型" in rsn:
                    fallback_hits += 1
                else:
                    primary_hits += 1

    total_ai_attempts = gemini_calls + error_fallbacks
    primary_rate_pct = (primary_hits / total_ai_attempts) * 100.0 if total_ai_attempts > 0 else 100.0
    fallback_rate_pct = ((fallback_hits + error_fallbacks) / total_ai_attempts) * 100.0 if total_ai_attempts > 0 else 0.0

    b_trades = [t for t in trades if str(t.get("group") or "") == group_b_name]
    c_trades = [t for t in trades if str(t.get("group") or "") == group_c_name]
    b_pnl = sum(float(t.get("pnl_usdt", 0.0) or 0.0) for t in b_trades)
    c_pnl = sum(float(t.get("pnl_usdt", 0.0) or 0.0) for t in c_trades)

    risk_off_trades = [t for t in c_trades if str(t.get("reason") or "") == "MACRO_RISK_OFF"]
    risk_off_pnl = sum(float(t.get("pnl_usdt", 0.0) or 0.0) for t in risk_off_trades)

    if alpha_usdt >= 0.5:
        verdict = "POSITIVE_ALPHA"
        verdict_cn = f"AI 正向增厚 +{alpha_usdt:.2f} U ({alpha_pct:+.2f}%)"
    elif alpha_usdt <= -0.5:
        verdict = "NEGATIVE_ALPHA_DRAG"
        verdict_cn = f"AI 暂落后纯代码 {alpha_usdt:.2f} U ({alpha_pct:+.2f}%)，关注风控拦截与成本"
    else:
        verdict = "NEUTRAL"
        verdict_cn = f"AI 与纯代码基本持平 ({alpha_usdt:+.2f} U)"

    return {
        "eq_b": round(float(eq_b), 2),
        "eq_c": round(float(eq_c), 2),
        "alpha_usdt": round(alpha_usdt, 2),
        "alpha_pct": round(alpha_pct, 2),
        "group_b_realized_pnl": round(b_pnl, 2),
        "group_c_realized_pnl": round(c_pnl, 2),
        "group_b_trades": len(b_trades),
        "group_c_trades": len(c_trades),
        "ai_cost_usd": round(float(ai_cost_usd), 4),
        "annualized_cost_drag_pct": round(ann_cost_drag_pct, 2),
        "prompt_tokens": int(prompt_tokens),
        "output_tokens": int(output_tokens),
        "elapsed_days": round(elapsed_days, 2),
        "gemini_calls": gemini_calls,
        "error_fallbacks": error_fallbacks,
        "primary_model_rate_pct": round(primary_rate_pct, 1),
        "fallback_rate_pct": round(fallback_rate_pct, 1),
        "onchain_whale_wakeups": onchain_whale_wakeups,
        "override_counts": override_counts,
        "risk_off_flatten_count": len(risk_off_trades),
        "risk_off_realized_pnl": round(risk_off_pnl, 2),
        "verdict": verdict,
        "verdict_cn": verdict_cn,
    }


def compute_execution_microstructure(
    trades: list[dict[str, Any]],
    *,
    group_b_ledger: Any,
    group_c_ledger: Any,
    live_prices: dict[str, float],
    group_c_name: str = "Group-C (V2.1 + Gemini)",
    ws_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute live execution quality: fees/slippage bps, maker share, pending distance & C/B exposure parity."""
    c_trades = [t for t in trades if str(t.get("group") or "") == group_c_name]
    total_notional = 0.0
    total_fees = 0.0
    maker_count = 0
    taker_count = 0
    for t in c_trades:
        notional = float(t.get("notional", 0.0) or 0.0)
        fees = float(t.get("fees_usdt", 0.0) or 0.0)
        total_notional += notional
        total_fees += fees
        reason = str(t.get("reason") or "")
        # Fee rate <= 0.06% round-trip or limit/TP exits reflect maker execution
        rt_bps = (fees / notional) * 10000.0 if notional > 0 else 0.0
        if rt_bps <= 7.5 or "TAKE_PROFIT" in reason or "TP1" in reason:
            maker_count += 1
        else:
            taker_count += 1

    avg_fee_bps = (total_fees / total_notional) * 10000.0 if total_notional > 0 else 0.0
    n_tr = len(c_trades)
    maker_ratio_pct = (maker_count / n_tr) * 100.0 if n_tr > 0 else 0.0

    # Pending Option-A pullback distance to fill
    pending_details: list[dict[str, Any]] = []
    for sym, po in (getattr(group_c_ledger, "pending_fut_orders", None) or {}).items():
        lp = float(po.get("limit_price", 0.0) or 0.0)
        side = int(po.get("side", 1))
        px = float(live_prices.get(sym, po.get("signal_close", lp)) or lp)
        dist_pct = ((lp - px) / px) * 100.0 if px > 0 else 0.0
        pending_details.append({
            "symbol": sym,
            "side": "LONG" if side == 1 else "SHORT",
            "limit_price": round(lp, 6),
            "mark_price": round(px, 6),
            "dist_to_fill_pct": round(dist_pct, 2),
            "notional": round(float(po.get("notional", 0.0) or 0.0), 2),
        })

    # Compare Group-C vs Group-B total active + pending futures notional to flag AI under-sizing
    def _tot_fut_exposure(ledger: Any) -> float:
        tot = 0.0
        for pdict in (getattr(ledger, "fut_positions", None) or {}, getattr(ledger, "grid_positions", None) or {}):
            for s, p in pdict.items():
                px = float(live_prices.get(s, p.get("entry_price", 0.0)) or 0.0)
                tot += float(p.get("qty", 0.0) or 0.0) * px
        for po in (getattr(ledger, "pending_fut_orders", None) or {}).values():
            tot += float(po.get("notional", 0.0) or 0.0)
        return tot

    exp_b = _tot_fut_exposure(group_b_ledger)
    exp_c = _tot_fut_exposure(group_c_ledger)
    exposure_parity_pct = (exp_c / exp_b) * 100.0 if exp_b > 1e-6 else (100.0 if exp_c <= 1e-6 else 100.0)

    return {
        "trades_analyzed": n_tr,
        "maker_count": maker_count,
        "taker_count": taker_count,
        "maker_ratio_pct": round(maker_ratio_pct, 1),
        "avg_roundtrip_fee_bps": round(avg_fee_bps, 2),
        "total_notional_traded": round(total_notional, 2),
        "net_funding_usdt": round(float(getattr(group_c_ledger, "funding_net", 0.0) or 0.0), 4),
        "pending_fut_count": len(pending_details),
        "pending_fut_details": pending_details,
        "group_b_exposure_usdt": round(exp_b, 2),
        "group_c_exposure_usdt": round(exp_c, 2),
        "exposure_parity_pct": round(exposure_parity_pct, 1),
        "ws_feed": ws_status or {"mode": "REST_FALLBACK", "connected": False, "msgs_received": 0},
    }
