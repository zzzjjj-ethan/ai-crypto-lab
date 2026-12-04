"""Pure-Python technical indicators and portfolio performance metrics."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timezone

from config import BARS_PER_YEAR


def sma(values: list[float], period: int) -> list[float | None]:
    """Compute Simple Moving Average with None during warmup."""
    n = len(values)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    window_sum = sum(values[:period])
    out[period - 1] = window_sum / period
    for i in range(period, n):
        window_sum += values[i] - values[i - period]
        out[i] = window_sum / period
    return out


def ema(values: list[float], period: int) -> list[float | None]:
    """Compute Exponential Moving Average seeded by SMA of first `period` bars."""
    n = len(values)
    out: list[float | None] = [None] * n
    if period <= 0 or n < period:
        return out
    seed = sum(values[:period]) / period
    out[period - 1] = seed
    k = 2.0 / (period + 1.0)
    prev = seed
    for i in range(period, n):
        prev = values[i] * k + prev * (1.0 - k)
        out[i] = prev
    return out


def atr(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 14,
) -> list[float | None]:
    """Compute Wilder's Average True Range."""
    n = len(closes)
    out: list[float | None] = [None] * n
    if period <= 0 or n <= period:
        return out

    tr = [0.0] * n
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )

    first_atr = sum(tr[1 : period + 1]) / period
    out[period] = first_atr
    prev = first_atr
    for i in range(period + 1, n):
        prev = (prev * (period - 1) + tr[i]) / period
        out[i] = prev
    return out


def rsi(closes: list[float], period: int = 14) -> list[float | None]:
    """Compute Wilder's Relative Strength Index (0-100)."""
    n = len(closes)
    out: list[float | None] = [None] * n
    if period <= 0 or n <= period:
        return out

    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        diff = closes[i] - closes[i - 1]
        if diff > 0:
            gains[i] = diff
        else:
            losses[i] = -diff

    avg_gain = sum(gains[1 : period + 1]) / period
    avg_loss = sum(losses[1 : period + 1]) / period
    out[period] = 100.0 if avg_loss == 0.0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))

    for i in range(period + 1, n):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0.0:
            out[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def adx(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 14,
) -> list[float | None]:
    """Compute Wilder's Average Directional Index (ADX)."""
    n = len(closes)
    out: list[float | None] = [None] * n
    if period <= 0 or n < 2 * period + 1:
        return out

    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        plus_dm[i] = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm[i] = down_move if (down_move > up_move and down_move > 0) else 0.0
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )

    sm_tr = sum(tr[1 : period + 1])
    sm_plus = sum(plus_dm[1 : period + 1])
    sm_minus = sum(minus_dm[1 : period + 1])

    dx_vals: list[float | None] = [None] * n
    for i in range(period, n):
        if i > period:
            sm_tr = sm_tr - (sm_tr / period) + tr[i]
            sm_plus = sm_plus - (sm_plus / period) + plus_dm[i]
            sm_minus = sm_minus - (sm_minus / period) + minus_dm[i]
        if sm_tr == 0.0:
            dx_vals[i] = 0.0
        else:
            pdi = 100.0 * sm_plus / sm_tr
            mdi = 100.0 * sm_minus / sm_tr
            denom = pdi + mdi
            dx_vals[i] = 0.0 if denom == 0.0 else 100.0 * abs(pdi - mdi) / denom

    start_adx = 2 * period - 1
    seed_dx = [dx_vals[j] for j in range(period, start_adx + 1) if dx_vals[j] is not None]
    if len(seed_dx) == period:
        prev_adx = sum(seed_dx) / period
        out[start_adx] = prev_adx
        for i in range(start_adx + 1, n):
            dx = dx_vals[i]
            if dx is not None:
                prev_adx = (prev_adx * (period - 1) + dx) / period
                out[i] = prev_adx
    return out


def realized_vol(closes: list[float], period: int = 84) -> list[float | None]:
    """Compute rolling annualized log-return volatility on 4H closes."""
    n = len(closes)
    out: list[float | None] = [None] * n
    if period <= 1 or n <= period:
        return out

    log_rets = [0.0] * n
    for i in range(1, n):
        if closes[i - 1] > 0 and closes[i] > 0:
            log_rets[i] = math.log(closes[i] / closes[i - 1])

    scale = math.sqrt(BARS_PER_YEAR)
    for i in range(period, n):
        window = log_rets[i - period + 1 : i + 1]
        stdev = statistics.pstdev(window)
        out[i] = stdev * scale
    return out


def max_drawdown(equity_curve: list[float]) -> float:
    """Return maximum fractional drawdown (negative or 0.0, e.g. -0.15)."""
    if not equity_curve:
        return 0.0
    peak = equity_curve[0]
    mdd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        if peak > 0:
            dd = (eq - peak) / peak
            if dd < mdd:
                mdd = dd
    return mdd


def sharpe_ratio(equity_curve: list[float], bars_per_year: int = BARS_PER_YEAR) -> float:
    """Compute annualized Sharpe ratio (rf=0) from bar equity curve."""
    if len(equity_curve) < 3:
        return 0.0
    rets = [
        (equity_curve[i] / equity_curve[i - 1]) - 1.0
        for i in range(1, len(equity_curve))
        if equity_curve[i - 1] > 0
    ]
    if len(rets) < 2:
        return 0.0
    mean_r = statistics.mean(rets)
    std_r = statistics.stdev(rets)
    if std_r == 0.0:
        return 0.0
    return (mean_r / std_r) * math.sqrt(bars_per_year)


def monthly_returns(timestamps_ms: list[int], equity_curve: list[float]) -> dict[str, float]:
    """Compute YYYY-MM return dictionary using month-end equity transitions."""
    if len(timestamps_ms) != len(equity_curve) or not equity_curve:
        return {}
    month_last_eq: dict[str, float] = {}
    month_order: list[str] = []
    first_eq = equity_curve[0]
    for ts, eq in zip(timestamps_ms, equity_curve):
        ym = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y-%m")
        if ym not in month_last_eq:
            month_order.append(ym)
        month_last_eq[ym] = eq

    out: dict[str, float] = {}
    prev_eq = first_eq
    for ym in month_order:
        end_eq = month_last_eq[ym]
        out[ym] = (end_eq / prev_eq) - 1.0 if prev_eq > 0 else 0.0
        prev_eq = end_eq
    return out
