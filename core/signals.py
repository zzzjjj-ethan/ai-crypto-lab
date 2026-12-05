"""Single source of truth for V2.1/T3g & V2.2 strategy signals, sizing, and guards.

Used by both the 3-year historical backtester (`portfolio_v2.py`) and the live/paper
execution engine (`shadow_arena.py`) to eliminate backtest-live drift.
"""

from __future__ import annotations

import math
from typing import Any


def compute_fut_initial_stop(
    side: int,
    entry_price: float,
    cur_atr: float,
    ema60: float | None = None,
    init_atr: float = 3.0,
    ema60_floor_atr: float = 0.5,
    max_pct_stop: float = 0.15,
) -> float:
    """C1_EMA60_Floor initial stop: 3.0*ATR anchored outside EMA60 +/- 0.5*ATR, capped at +/-15%."""
    if side == 1:
        raw_stop = entry_price - init_atr * cur_atr
        if ema60 is not None and ema60 > 0:
            raw_stop = min(raw_stop, ema60 - ema60_floor_atr * cur_atr)
        return max(raw_stop, entry_price * (1.0 - max_pct_stop))
    raw_stop = entry_price + init_atr * cur_atr
    if ema60 is not None and ema60 > 0:
        raw_stop = max(raw_stop, ema60 + ema60_floor_atr * cur_atr)
    return min(raw_stop, entry_price * (1.0 + max_pct_stop))


def compute_fut_pullback_limit(
    side: int,
    ref_close: float,
    cur_atr: float,
    atr_mult: float = 0.70,
) -> float:
    """Option A pullback Maker limit entry price: close -/+ atr_mult * ATR."""
    if cur_atr <= 0 or atr_mult <= 0:
        return ref_close
    if side == 1:
        return max(ref_close - atr_mult * cur_atr, ref_close * 0.50)
    return ref_close + atr_mult * cur_atr


def is_pending_order_drifted(
    side: int,
    limit_price: float,
    cur_price: float,
    cur_atr: float,
    *,
    max_drift_atr: float = 2.0,
) -> bool:
    """Return True when price has already moved favorably >= max_drift_atr*ATR away from an unfilled limit.

    Clears stale runaway pullback orders (e.g. waterfall crashes where market leaves the limit behind)
    so slots are never frozen for 24h on unfillable orders.
    """
    if max_drift_atr <= 0.0 or cur_atr <= 0.0 or cur_price <= 0.0 or limit_price <= 0.0:
        return False
    fav_drift = (cur_price - limit_price) if int(side) == 1 else (limit_price - cur_price)
    return fav_drift >= float(max_drift_atr) * float(cur_atr)


def is_futures_waterfall_breakout(
    side: int,
    snap: dict[str, Any],
    *,
    body_atr_mult: float = 1.2,
    vol_ratio_min: float = 1.5,
) -> bool:
    """Detect trend-aligned Donchian-20 expansion breakouts / waterfall crashes for immediate entry.

    Requires strictly causal prior-20-bar channel (`don_hi20`/`don_lo20`) breakout accompanied by
    either strong candle body expansion (`>= body_atr_mult * ATR`) or volume surge (`>= vol_ratio_min`).
    """
    c = float(snap.get("close", 0.0) or 0.0)
    o = float(snap.get("open", c) or c)
    cur_atr = float(snap.get("atr", 0.0) or 0.0)
    if c <= 0.0 or cur_atr <= 0.0:
        return False
    vr = float(snap.get("vol_ratio20", 1.0) or 1.0)
    expanded = (abs(c - o) >= float(body_atr_mult) * cur_atr) or (vr >= float(vol_ratio_min))
    if not expanded:
        return False
    if int(side) == 1:
        d_hi = snap.get("don_hi20")
        return d_hi is not None and float(d_hi) > 0.0 and c > float(d_hi)
    if int(side) == -1:
        d_lo = snap.get("don_lo20")
        return d_lo is not None and float(d_lo) > 0.0 and c < float(d_lo)
    return False


def is_waterfall_blocked_by_squeeze_guard(
    side: int,
    deriv_factor: dict[str, Any] | None,
) -> bool:
    """Block aggressive immediate waterfall chasing when retail crowding / OI flush warns of a squeeze.

    When blocked, the engine falls back safely to its passive `0.70*ATR` pullback Maker limit
    rather than market-chasing directly into an overcrowded short-squeeze or long-squeeze pocket.
    """
    if not isinstance(deriv_factor, dict):
        return False
    risk = str(deriv_factor.get("squeeze_risk", "NONE") or "NONE").upper().strip()
    if int(side) == -1 and risk == "SHORT_SQUEEZE_RISK":
        return True
    if int(side) == 1 and risk == "LONG_SQUEEZE_RISK":
        return True
    return False


def grid_trend_guard_allows(
    side: int,
    snap: dict[str, Any],
    btc_snap: dict[str, Any],
) -> bool:
    """Block counter-trend grid shorts in strong bull markets and grid longs in steep crashes."""
    btc_c = float(btc_snap["close"])
    btc_e60 = float(btc_snap["ema60"])
    c = float(snap["close"])
    e60 = float(snap["ema60"])
    if side == -1 and btc_c > btc_e60 and c > e60:
        return False
    if side == 1 and btc_c < btc_e60:
        if "ret_14d" in snap and float(snap["ret_14d"]) < -0.15:
            return False
        btc_e300 = float(btc_snap.get("ema300", btc_e60))
        e300 = float(snap.get("ema300", e60))
        if btc_c < btc_e300 and c < e60 and c < e300:
            return False
    return True


def compute_funding_crowding_multiplier(
    side: int,
    funding_7d_ann: float,
    crowd_thresh_ann: float = 0.25,
    strength: float = 0.35,
) -> float:
    """Adjust candidate score based on 7-day annualized funding crowding / carry.

    - Positive funding means longs pay shorts:
      * Going LONG when funding > +crowd_thresh is crowded -> penalize score.
      * Going SHORT when funding > +crowd_thresh earns positive carry -> mild boost.
    - Negative funding means shorts pay longs (symmetric).
    """
    if strength <= 0.0 or crowd_thresh_ann <= 0.0:
        return 1.0
    # Signed crowding: > 0 means our trade direction is paying funding (crowded)
    paying_ann = float(funding_7d_ann) * int(side)
    if paying_ann > crowd_thresh_ann:
        excess = min((paying_ann - crowd_thresh_ann) / max(crowd_thresh_ann, 0.05), 2.0)
        return max(0.35, 1.0 - strength * 0.5 * excess)
    if paying_ann < -crowd_thresh_ann:
        carry = min((-paying_ann - crowd_thresh_ann) / max(crowd_thresh_ann, 0.05), 1.5)
        return min(1.35, 1.0 + strength * 0.25 * carry)
    return 1.0


def score_futures_trend_candidate(
    sym: str,
    snap: dict[str, Any],
    btc_snap: dict[str, Any],
    *,
    adx_min: float = 18.0,
    ret14_min: float = 0.04,
    funding_crowd_strength: float = 0.0,
    funding_crowd_thresh: float = 0.25,
    oi_factor_score: float = 0.0,
    oi_factor_weight: float = 0.0,
) -> tuple[float, int] | None:
    """Evaluate whether `sym` qualifies for FUTURES_TREND and return `(score, side)` or None."""
    if float(snap["adx"]) <= adx_min:
        return None
    c = float(snap["close"])
    e20 = float(snap["ema20"])
    e60 = float(snap["ema60"])
    e300 = float(snap["ema300"])
    r14 = float(snap["ret_14d"])
    vol = max(float(snap["vol"]), 0.10)
    btc_c = float(btc_snap["close"])
    btc_e60 = float(btc_snap["ema60"])

    side = 0
    if c > e20 and e20 > e60 and c > e300 and btc_c > btc_e60 and r14 > ret14_min:
        side = 1
    elif c < e20 and e20 < e60 and c < e300 and btc_c < btc_e60 and r14 < -ret14_min:
        side = -1
    else:
        return None

    base_score = abs(r14) / vol
    if funding_crowd_strength > 0.0:
        f_ann = float(snap.get("funding_7d_ann", 0.0))
        base_score *= compute_funding_crowding_multiplier(
            side,
            f_ann,
            crowd_thresh_ann=funding_crowd_thresh,
            strength=funding_crowd_strength,
        )
    if oi_factor_weight > 0.0 and oi_factor_score != 0.0:
        # oi_factor_score in [-1, 1] aligned with side boosts score modestly
        aligned = max(-1.0, min(1.0, float(oi_factor_score) * side))
        base_score *= max(0.65, min(1.35, 1.0 + oi_factor_weight * aligned))

    return (base_score, side)


def compute_pairwise_corr(rets_a: list[float], rets_b: list[float]) -> float:
    """Compute Pearson correlation between two equal-length return series cleanly."""
    n = min(len(rets_a), len(rets_b))
    if n < 8:
        return 0.0
    xa = rets_a[-n:]
    xb = rets_b[-n:]
    ma = sum(xa) / n
    mb = sum(xb) / n
    cov = 0.0
    va = 0.0
    vb = 0.0
    for a, b in zip(xa, xb):
        da = a - ma
        db = b - mb
        cov += da * db
        va += da * da
        vb += db * db
    denom = math.sqrt(va * vb)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def filter_candidates_by_correlation(
    candidates: list[tuple[float, int, str]],
    active_same_side_syms: list[str],
    returns_by_sym: dict[str, list[float]],
    max_corr: float = 0.85,
    max_picks: int = 3,
) -> list[tuple[float, int, str]]:
    """Select top candidates while avoiding stacking highly correlated same-side positions."""
    if max_corr >= 1.0 or not returns_by_sym:
        return candidates[:max_picks]
    selected: list[tuple[float, int, str]] = []
    chosen_by_side: dict[int, list[str]] = {}
    for s in active_same_side_syms:
        chosen_by_side.setdefault(1, []).append(s)
        chosen_by_side.setdefault(-1, []).append(s)

    for score, side, sym in candidates:
        if len(selected) >= max_picks:
            break
        r_sym = returns_by_sym.get(sym)
        too_corr = False
        if r_sym and len(r_sym) >= 8:
            for existing in chosen_by_side.get(side, []):
                r_ex = returns_by_sym.get(existing)
                if r_ex and len(r_ex) >= 8:
                    if compute_pairwise_corr(r_sym, r_ex) >= max_corr:
                        too_corr = True
                        break
        if too_corr:
            continue
        selected.append((score, side, sym))
        chosen_by_side.setdefault(side, []).append(sym)
    return selected


def compute_vol_scaled_slot_notional(
    base_slot_notional: float,
    realized_vol_ann: float,
    *,
    target_vol_ann: float = 0.65,
    min_mult: float = 0.60,
    max_mult: float = 1.35,
) -> float:
    """Inverse-volatility slot scaler (Risk Parity) bounded to [min_mult, max_mult]."""
    if base_slot_notional <= 0.0:
        return 0.0
    vol = max(float(realized_vol_ann), 0.15)
    raw_mult = target_vol_ann / vol
    clamped = max(min_mult, min(max_mult, raw_mult))
    return base_slot_notional * clamped


def select_cross_sectional_ls_pair(
    snapshots: dict[str, dict[str, Any]],
    universe: tuple[str, ...] | list[str],
    *,
    excluded: set[str] | None = None,
    min_score_spread: float = 0.10,
) -> tuple[str, str, float] | None:
    """Identify market-neutral (long_sym, short_sym, spread) relative-strength pair.

    Ranks coins by volatility-adjusted 14d momentum (`ret_14d / max(vol, 0.15)`).
    Requires `long_sym` to have positive momentum above EMA60 and `short_sym` to have
    negative momentum below EMA60 with sufficient cross-sectional dispersion.
    """
    ex = excluded or set()
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for sym in universe:
        if sym in ex or sym not in snapshots:
            continue
        sn = snapshots[sym]
        vol = max(float(sn.get("vol", 0.5)), 0.15)
        r14 = float(sn.get("ret_14d", 0.0))
        scored.append((r14 / vol, sym, sn))
    if len(scored) < 4:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score, long_sym, long_sn = scored[0]
    bot_score, short_sym, short_sn = scored[-1]
    if long_sym == short_sym:
        return None
    spread = top_score - bot_score
    if spread < min_score_spread:
        return None
    if float(long_sn.get("ret_14d", 0.0)) <= 0.01 or float(long_sn["close"]) <= float(long_sn["ema60"]):
        return None
    if float(short_sn.get("ret_14d", 0.0)) >= -0.01 or float(short_sn["close"]) >= float(short_sn["ema60"]):
        return None
    return (long_sym, short_sym, round(spread, 4))


def select_vol_neutral_xs_ls_pair(
    snapshots: dict[str, dict[str, Any]],
    universe: tuple[str, ...] | list[str],
    *,
    excluded: set[str] | None = None,
    min_score_spread: float = 0.14,
    blend_7d_14d: bool = True,
    vol_neutral: bool = True,
) -> tuple[str, str, float, float, float] | None:
    """Select V2.3 market-neutral (long_sym, short_sym, spread, w_long, w_short) pair.

    Ranks coins by blended 7d/14d volatility-adjusted momentum, enforces EMA60 trend alignment
    on each leg (`long_close > long_ema60`, `short_close < short_ema60`), and returns
    inverse-volatility leg weights clamped to [0.30, 0.70] so both legs carry balanced risk.
    """
    ex = excluded or set()
    scored: list[tuple[float, str, dict[str, Any]]] = []
    for sym in universe:
        if sym in ex or sym not in snapshots:
            continue
        sn = snapshots[sym]
        if sn.get("ema60") is None or sn.get("close") is None:
            continue
        vol = max(float(sn.get("vol", 0.5) or 0.5), 0.15)
        r14 = float(sn.get("ret_14d", 0.0) or 0.0)
        if blend_7d_14d and "ret_7d" in sn:
            r7 = float(sn.get("ret_7d", r14) or 0.0)
            mom = 0.5 * r7 + 0.5 * r14
        else:
            mom = r14
        scored.append((mom / vol, sym, sn))
    if len(scored) < 4:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    top_score, long_sym, long_sn = scored[0]
    bot_score, short_sym, short_sn = scored[-1]
    if long_sym == short_sym:
        return None
    spread = top_score - bot_score
    if spread < min_score_spread:
        return None
    if float(long_sn["close"]) <= float(long_sn["ema60"]):
        return None
    if float(short_sn["close"]) >= float(short_sn["ema60"]):
        return None
    if vol_neutral:
        inv_l = 1.0 / max(float(long_sn.get("vol", 0.5) or 0.5), 0.20)
        inv_s = 1.0 / max(float(short_sn.get("vol", 0.5) or 0.5), 0.20)
        w_long = max(0.30, min(0.70, inv_l / (inv_l + inv_s)))
    else:
        w_long = 0.50
    w_short = 1.0 - w_long
    return (long_sym, short_sym, round(spread, 4), round(w_long, 4), round(w_short, 4))
