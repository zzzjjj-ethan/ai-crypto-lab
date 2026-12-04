"""Small-capital (140 USDT) multi-strategy backtest engine without lookahead."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from config import (
    BARS_PER_YEAR,
    FUNDING_PERIODS_PER_YEAR,
    INITIAL_CAPITAL_USDT,
    PERP_FEE_RATE,
    PERP_MIN_NOTIONAL,
    SLIPPAGE_RATE,
    SPOT_FEE_RATE,
    SPOT_MIN_NOTIONAL,
)
from indicators import adx, atr, ema, max_drawdown, monthly_returns, realized_vol, rsi, sharpe_ratio


@dataclass
class Position:
    symbol: str
    qty: float
    entry_price: float
    entry_bar: int
    entry_cost: float  # notional + entry fee
    stop_price: float
    highest_high: float
    kind: str = "TREND"  # "TREND" or "PULLBACK"
    tp_price: float | None = None


@dataclass
class FundingArbPosition:
    symbol: str
    qty: float
    spot_entry_price: float
    perp_entry_price: float
    perp_margin: float
    entry_bar: int
    entry_fee: float
    funding_pnl: float = 0.0


@dataclass
class TradeRecord:
    symbol: str
    sleeve: str  # "TREND", "PULLBACK", "FUNDING_ARB"
    entry_bar: int
    exit_bar: int
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_price: float
    notional: float
    pnl_usdt: float
    fees_usdt: float
    exit_reason: str


@dataclass
class StrategyConfig:
    name: str
    label: str
    max_slots: int = 2
    rebalance_bars: int = 6
    hysteresis_rank: int = 4
    ema_fast: int = 20
    ema_slow: int = 60
    mom_lookback: int = 84        # 14d on 4H
    vol_lookback: int = 84        # 14d on 4H
    init_atr_mult: float = 2.2
    trail_atr_mult: float = 2.5
    risk_on_alloc: float = 0.85
    choppy_alloc: float = 0.45
    risk_off_alloc: float = 0.0
    cb_soft_dd: float = 0.08      # -8% halves directional allocation
    cb_hard_dd: float = 0.12      # -12% flattens directional & enters cooldown
    cb_cooldown_bars: int = 18    # 72h
    enable_funding_arb: bool = True
    arb_entry_ann_rate: float = 0.18
    arb_exit_ann_rate: float = 0.06
    arb_max_cash_frac: float = 0.50
    enable_pullback: bool = False
    pullback_rsi_entry: float = 30.0
    pullback_rsi_exit: float = 55.0
    pullback_tp_pct: float = 0.05
    pullback_sl_pct: float = 0.035


@dataclass
class BacktestResult:
    name: str
    label: str
    initial_capital: float
    final_equity: float
    total_return: float
    cagr: float
    avg_monthly_return: float
    sharpe: float
    max_dd: float
    calmar: float
    total_trades: int
    trades_per_month: float
    win_rate: float
    profit_factor: float
    total_fees: float
    cb_triggers: int
    arb_funding_pnl: float
    arb_net_pnl: float
    arb_trades: int
    timestamps: list[int] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    monthly_rets: dict[str, float] = field(default_factory=dict)
    coin_pnl: dict[str, float] = field(default_factory=dict)
    coin_trades: dict[str, int] = field(default_factory=dict)
    trades: list[TradeRecord] = field(default_factory=list)
    regime_counts: dict[str, int] = field(default_factory=dict)


def _compute_metrics(
    name: str,
    label: str,
    initial_capital: float,
    timestamps: list[int],
    equity_curve: list[float],
    trades: list[TradeRecord],
    total_fees: float,
    cb_triggers: int,
    arb_funding_pnl: float,
    regime_counts: dict[str, int],
) -> BacktestResult:
    final_eq = equity_curve[-1] if equity_curve else initial_capital
    total_ret = (final_eq / initial_capital) - 1.0 if initial_capital > 0 else 0.0
    n_bars = max(len(equity_curve) - 1, 1)
    years = n_bars / BARS_PER_YEAR
    cagr = (final_eq / initial_capital) ** (1.0 / years) - 1.0 if years > 0 and final_eq > 0 else 0.0

    m_rets = monthly_returns(timestamps, equity_curve)
    avg_m_ret = statistics.mean(m_rets.values()) if m_rets else 0.0
    n_months = max(len(m_rets), 1)

    mdd = max_drawdown(equity_curve)
    sr = sharpe_ratio(equity_curve)
    calmar = cagr / abs(mdd) if mdd < -1e-9 else 0.0

    wins = [t.pnl_usdt for t in trades if t.pnl_usdt > 0]
    losses = [t.pnl_usdt for t in trades if t.pnl_usdt <= 0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)

    coin_pnl: dict[str, float] = {}
    coin_trades: dict[str, int] = {}
    arb_net = 0.0
    arb_count = 0
    for tr in trades:
        coin_pnl[tr.symbol] = coin_pnl.get(tr.symbol, 0.0) + tr.pnl_usdt
        coin_trades[tr.symbol] = coin_trades.get(tr.symbol, 0) + 1
        if tr.sleeve == "FUNDING_ARB":
            arb_net += tr.pnl_usdt
            arb_count += 1

    return BacktestResult(
        name=name,
        label=label,
        initial_capital=initial_capital,
        final_equity=final_eq,
        total_return=total_ret,
        cagr=cagr,
        avg_monthly_return=avg_m_ret,
        sharpe=sr,
        max_dd=mdd,
        calmar=calmar,
        total_trades=len(trades),
        trades_per_month=len(trades) / n_months,
        win_rate=win_rate,
        profit_factor=profit_factor,
        total_fees=total_fees,
        cb_triggers=cb_triggers,
        arb_funding_pnl=arb_funding_pnl,
        arb_net_pnl=arb_net,
        arb_trades=arb_count,
        timestamps=timestamps,
        equity_curve=equity_curve,
        monthly_rets=m_rets,
        coin_pnl=coin_pnl,
        coin_trades=coin_trades,
        trades=trades,
        regime_counts=regime_counts,
    )


def run_buy_and_hold(
    timestamps: list[int],
    btc_closes: list[float],
    start_bar: int,
    btc_weight: float,
    name: str,
    label: str,
    initial_capital: float = INITIAL_CAPITAL_USDT,
) -> BacktestResult:
    """Run passive benchmark starting at `start_bar` for fair window alignment."""
    ts_slice = timestamps[start_bar:]
    p0 = btc_closes[start_bar] * (1.0 + SLIPPAGE_RATE)
    invest_budget = initial_capital * btc_weight
    fee = invest_budget * SPOT_FEE_RATE
    net_invest = max(invest_budget - fee, 0.0)
    qty = net_invest / p0 if p0 > 0 else 0.0
    cash = initial_capital - invest_budget

    eq_curve = [cash + qty * btc_closes[i] for i in range(start_bar, len(timestamps))]
    trades: list[TradeRecord] = []
    if qty > 0:
        final_p = btc_closes[-1]
        trades.append(
            TradeRecord(
                symbol="BTCUSDT",
                sleeve="BENCHMARK",
                entry_bar=start_bar,
                exit_bar=len(timestamps) - 1,
                entry_ts=timestamps[start_bar],
                exit_ts=timestamps[-1],
                entry_price=p0,
                exit_price=final_p,
                notional=net_invest,
                pnl_usdt=qty * final_p - invest_budget,
                fees_usdt=fee,
                exit_reason="END_OF_TEST",
            )
        )

    return _compute_metrics(
        name=name,
        label=label,
        initial_capital=initial_capital,
        timestamps=ts_slice,
        equity_curve=eq_curve,
        trades=trades,
        total_fees=fee,
        cb_triggers=0,
        arb_funding_pnl=0.0,
        regime_counts={},
    )


def _close_directional(
    pos: Position,
    fill_price: float,
    bar_idx: int,
    bar_ts: int,
    reason: str,
) -> tuple[float, float, TradeRecord]:
    gross = pos.qty * fill_price
    fee = gross * SPOT_FEE_RATE
    net_proceeds = max(gross - fee, 0.0)
    pnl = net_proceeds - pos.entry_cost
    rec = TradeRecord(
        symbol=pos.symbol,
        sleeve=pos.kind,
        entry_bar=pos.entry_bar,
        exit_bar=bar_idx,
        entry_ts=0,
        exit_ts=bar_ts,
        entry_price=pos.entry_price,
        exit_price=fill_price,
        notional=pos.qty * pos.entry_price,
        pnl_usdt=pnl,
        fees_usdt=(pos.entry_cost - pos.qty * pos.entry_price) + fee,
        exit_reason=reason,
    )
    return net_proceeds, fee, rec


def run_core_satellite(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    cfg: StrategyConfig,
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
) -> BacktestResult:
    """Execute Core-Satellite multi-strategy engine strictly without lookahead."""
    symbols = list(aligned_klines.keys())
    n_bars = len(timestamps)
    if start_bar >= n_bars - 10:
        raise ValueError(f"Insufficient bars ({n_bars}) for start_bar={start_bar}")

    # Precompute indicators per symbol using historical series only (causal)
    ind: dict[str, dict[str, list[float | None]]] = {}
    for sym in symbols:
        d = aligned_klines[sym]
        closes = d["close"]
        highs = d["high"]
        lows = d["low"]
        ind[sym] = {
            "ema_fast": ema(closes, cfg.ema_fast),
            "ema_slow": ema(closes, cfg.ema_slow),
            "ema_macro": ema(closes, 300),  # 50d EMA on 4H
            "ema_mid": ema(closes, 120),    # 20d EMA on 4H
            "atr": atr(highs, lows, closes, 14),
            "rsi": rsi(closes, 14),
            "adx": adx(highs, lows, closes, 14),
            "vol": realized_vol(closes, cfg.vol_lookback),
        }

    # Build causal funding cursor per symbol
    funding_ptr: dict[str, int] = {sym: 0 for sym in symbols}
    for sym in symbols:
        events = funding_by_symbol.get(sym, [])
        ptr = 0
        t0 = timestamps[start_bar]
        while ptr < len(events) and events[ptr][0] <= t0:
            ptr += 1
        funding_ptr[sym] = ptr

    cash = initial_capital
    positions: dict[str, Position] = {}
    arb_pos: FundingArbPosition | None = None
    trades: list[TradeRecord] = []
    total_fees = 0.0
    total_arb_funding = 0.0
    cb_triggers = 0
    cooldown_remaining = 0
    peak_equity = initial_capital
    regime_counts = {"RISK_ON": 0, "CHOPPY": 0, "RISK_OFF": 0}
    equity_curve: list[float] = []
    ts_out: list[int] = []

    pullback_universe = [s for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT") if s in aligned_klines]

    def _arb_mtm(cur_bar: int) -> float:
        if arb_pos is None:
            return 0.0
        px = aligned_klines[arb_pos.symbol]["close"][cur_bar]
        spot_val = arb_pos.qty * px
        perp_val = arb_pos.perp_margin + arb_pos.qty * (arb_pos.perp_entry_price - px)
        return max(spot_val + perp_val, 0.0)

    for i in range(start_bar, n_bars):
        bar_ts = timestamps[i]

        # 1. Intrabar stop-loss & take-profit checks on positions carried into bar i
        if i > start_bar:
            to_close: list[tuple[str, float, str]] = []
            for sym, pos in positions.items():
                o_px = aligned_klines[sym]["open"][i]
                h_px = aligned_klines[sym]["high"][i]
                l_px = aligned_klines[sym]["low"][i]
                c_px = aligned_klines[sym]["close"][i]

                if l_px <= pos.stop_price:
                    fill = min(o_px, pos.stop_price) * (1.0 - SLIPPAGE_RATE)
                    to_close.append((sym, fill, "STOP_LOSS"))
                elif pos.kind == "PULLBACK" and pos.tp_price is not None and h_px >= pos.tp_price:
                    fill = max(o_px, pos.tp_price) * (1.0 - SLIPPAGE_RATE)
                    to_close.append((sym, fill, "TAKE_PROFIT"))
                else:
                    # Update trailing stop using bar i range for bar i+1
                    if pos.kind == "TREND":
                        pos.highest_high = max(pos.highest_high, h_px)
                        cur_atr = ind[sym]["atr"][i]
                        if cur_atr is not None:
                            new_stop = pos.highest_high - cfg.trail_atr_mult * cur_atr
                            if new_stop > pos.stop_price:
                                pos.stop_price = new_stop
                    elif pos.kind == "PULLBACK":
                        cur_rsi = ind[sym]["rsi"][i]
                        if cur_rsi is not None and cur_rsi >= cfg.pullback_rsi_exit:
                            fill = c_px * (1.0 - SLIPPAGE_RATE)
                            to_close.append((sym, fill, "RSI_EXIT"))

            for sym, fill, reason in to_close:
                pos = positions.pop(sym)
                proceeds, fee, rec = _close_directional(pos, fill, i, bar_ts, reason)
                rec.entry_ts = timestamps[pos.entry_bar]
                cash += proceeds
                total_fees += fee
                trades.append(rec)

        # 2. Settle any 8H funding timestamps crossed up to bar_ts
        for sym in symbols:
            events = funding_by_symbol.get(sym, [])
            ptr = funding_ptr[sym]
            while ptr < len(events) and events[ptr][0] <= bar_ts:
                _, rate = events[ptr]
                if arb_pos is not None and arb_pos.symbol == sym:
                    px = aligned_klines[sym]["close"][i]
                    cf = arb_pos.qty * px * rate
                    cash += cf
                    arb_pos.funding_pnl += cf
                    total_arb_funding += cf
                ptr += 1
            funding_ptr[sym] = ptr

        # 3. Mark-to-market equity at bar i close
        dir_val = sum(pos.qty * aligned_klines[sym]["close"][i] for sym, pos in positions.items())
        total_eq = cash + dir_val + _arb_mtm(i)

        # 4. Drawdown circuit breaker check
        dd_scale = 1.0
        if cooldown_remaining > 0:
            cooldown_remaining -= 1
            if cooldown_remaining == 0:
                peak_equity = total_eq
        else:
            if total_eq > peak_equity:
                peak_equity = total_eq
            dd = (total_eq - peak_equity) / peak_equity if peak_equity > 0 else 0.0
            if dd <= -cfg.cb_hard_dd:
                cb_triggers += 1
                for sym in list(positions.keys()):
                    pos = positions.pop(sym)
                    fill = aligned_klines[sym]["close"][i] * (1.0 - SLIPPAGE_RATE)
                    proceeds, fee, rec = _close_directional(pos, fill, i, bar_ts, "CIRCUIT_BREAKER")
                    rec.entry_ts = timestamps[pos.entry_bar]
                    cash += proceeds
                    total_fees += fee
                    trades.append(rec)
                cooldown_remaining = cfg.cb_cooldown_bars
                total_eq = cash + _arb_mtm(i)
            elif dd <= -cfg.cb_soft_dd:
                dd_scale = 0.5

        # 5. Funding Arb exit & opportunistic entry at bar i close
        if cfg.enable_funding_arb:
            if arb_pos is not None:
                sym = arb_pos.symbol
                ptr = funding_ptr[sym]
                events = funding_by_symbol.get(sym, [])
                recent = [events[k][1] for k in range(max(0, ptr - 3), ptr)]
                if recent:
                    last_r = recent[-1]
                    ann3 = statistics.mean(recent) * FUNDING_PERIODS_PER_YEAR
                    if last_r < 0.0 or ann3 < cfg.arb_exit_ann_rate:
                        c_px = aligned_klines[sym]["close"][i]
                        spot_fill = c_px * (1.0 - SLIPPAGE_RATE)
                        perp_fill = c_px * (1.0 + SLIPPAGE_RATE)
                        spot_gross = arb_pos.qty * spot_fill
                        spot_fee = spot_gross * SPOT_FEE_RATE
                        perp_exit_notional = arb_pos.qty * perp_fill
                        perp_fee = perp_exit_notional * PERP_FEE_RATE
                        perp_pnl = arb_pos.qty * (arb_pos.perp_entry_price - perp_fill)
                        returned = max(spot_gross - spot_fee + arb_pos.perp_margin + perp_pnl - perp_fee, 0.0)
                        net_arb_pnl = (
                            returned
                            + arb_pos.funding_pnl
                            - (arb_pos.qty * arb_pos.spot_entry_price + arb_pos.perp_margin + arb_pos.entry_fee)
                        )
                        cash += returned
                        total_fees += spot_fee + perp_fee
                        trades.append(
                            TradeRecord(
                                symbol=sym,
                                sleeve="FUNDING_ARB",
                                entry_bar=arb_pos.entry_bar,
                                exit_bar=i,
                                entry_ts=timestamps[arb_pos.entry_bar],
                                exit_ts=bar_ts,
                                entry_price=arb_pos.spot_entry_price,
                                exit_price=c_px,
                                notional=arb_pos.qty * arb_pos.spot_entry_price,
                                pnl_usdt=net_arb_pnl,
                                fees_usdt=arb_pos.entry_fee + spot_fee + perp_fee,
                                exit_reason="FUNDING_DECAY",
                            )
                        )
                        arb_pos = None

            if arb_pos is None and cash >= 40.0 and i < n_bars - 6:
                best_sym: str | None = None
                best_ann = cfg.arb_entry_ann_rate
                for sym in symbols:
                    if PERP_MIN_NOTIONAL[sym] > 20.0:
                        continue
                    ptr = funding_ptr[sym]
                    events = funding_by_symbol.get(sym, [])
                    if ptr < 21:
                        continue
                    win21 = [events[k][1] for k in range(ptr - 21, ptr)]
                    if any(r <= 0.0 for r in win21[-3:]):
                        continue
                    ann21 = statistics.mean(win21) * FUNDING_PERIODS_PER_YEAR
                    if ann21 > best_ann:
                        best_ann = ann21
                        best_sym = sym

                if best_sym is not None:
                    budget = cash * cfg.arb_max_cash_frac
                    if budget >= 40.0:
                        c_px = aligned_klines[best_sym]["close"][i]
                        spot_fill = c_px * (1.0 + SLIPPAGE_RATE)
                        perp_fill = c_px * (1.0 - SLIPPAGE_RATE)
                        # Total cash consumed = qty * spot_fill * (1 + SPOT_FEE) + qty * perp_fill * (1 + PERP_FEE)
                        unit_cost = spot_fill * (1.0 + SPOT_FEE_RATE) + perp_fill * (1.0 + PERP_FEE_RATE)
                        qty = budget / unit_cost
                        spot_notional = qty * spot_fill
                        perp_notional = qty * perp_fill
                        if (
                            spot_notional >= SPOT_MIN_NOTIONAL[best_sym]
                            and perp_notional >= PERP_MIN_NOTIONAL[best_sym]
                        ):
                            s_fee = spot_notional * SPOT_FEE_RATE
                            p_fee = perp_notional * PERP_FEE_RATE
                            total_cost = spot_notional + s_fee + perp_notional + p_fee
                            if total_cost <= cash + 1e-9:
                                cash = max(cash - total_cost, 0.0)
                                total_fees += s_fee + p_fee
                                arb_pos = FundingArbPosition(
                                    symbol=best_sym,
                                    qty=qty,
                                    spot_entry_price=spot_fill,
                                    perp_entry_price=perp_fill,
                                    perp_margin=perp_notional,
                                    entry_bar=i,
                                    entry_fee=s_fee + p_fee,
                                )

        # 6. Macro regime detection (causal BTC indicators at bar i)
        btc_close = aligned_klines["BTCUSDT"]["close"][i]
        btc_ema50 = ind["BTCUSDT"]["ema_macro"][i]
        btc_ema20 = ind["BTCUSDT"]["ema_mid"][i]
        btc_prev = aligned_klines["BTCUSDT"]["close"][i - cfg.mom_lookback]
        btc_14d_ret = (btc_close / btc_prev) - 1.0 if btc_prev > 0 else 0.0

        if btc_ema50 is not None and btc_ema20 is not None:
            if btc_close > btc_ema50 and btc_ema20 >= btc_ema50 * 0.99:
                regime = "RISK_ON"
            elif btc_close < btc_ema50 * 0.98 and btc_14d_ret < -0.05:
                regime = "RISK_OFF"
            else:
                regime = "CHOPPY"
        else:
            regime = "CHOPPY"
        regime_counts[regime] += 1

        # Refresh MTM after arb/CB actions before directional allocation
        dir_val = sum(pos.qty * aligned_klines[sym]["close"][i] for sym, pos in positions.items())
        total_eq = cash + dir_val + _arb_mtm(i)

        # 7. Directional allocation & rebalance (skip on final bar to avoid 0-bar trades)
        if i < n_bars - 1:
            if regime == "RISK_OFF":
                target_frac = cfg.risk_off_alloc
            elif regime == "RISK_ON":
                target_frac = cfg.risk_on_alloc * dd_scale
            else:
                target_frac = cfg.choppy_alloc * dd_scale

            if regime == "RISK_OFF":
                for sym in list(positions.keys()):
                    pos = positions.pop(sym)
                    fill = aligned_klines[sym]["close"][i] * (1.0 - SLIPPAGE_RATE)
                    proceeds, fee, rec = _close_directional(pos, fill, i, bar_ts, "REGIME_RISK_OFF")
                    rec.entry_ts = timestamps[pos.entry_bar]
                    cash += proceeds
                    total_fees += fee
                    trades.append(rec)
            elif cooldown_remaining == 0 and (i - start_bar) % cfg.rebalance_bars == 0:
                # Score all symbols for momentum trend
                scored: list[tuple[float, str]] = []
                for sym in symbols:
                    c_px = aligned_klines[sym]["close"][i]
                    ef = ind[sym]["ema_fast"][i]
                    es = ind[sym]["ema_slow"][i]
                    vol = ind[sym]["vol"][i]
                    prev_px = aligned_klines[sym]["close"][i - cfg.mom_lookback]
                    if ef is None or es is None or vol is None or prev_px <= 0:
                        continue
                    ret_14d = (c_px / prev_px) - 1.0
                    if c_px > ef and c_px > es and ret_14d > 0:
                        score = ret_14d / max(vol, 0.05)
                        scored.append((score, sym))
                scored.sort(reverse=True)
                ranked_syms = [s for _, s in scored]
                keep_set = set(ranked_syms[: cfg.hysteresis_rank])

                # Exit existing TREND positions that broke trend or fell outside top hysteresis rank
                for sym in list(positions.keys()):
                    pos = positions[sym]
                    if pos.kind != "TREND":
                        continue
                    c_px = aligned_klines[sym]["close"][i]
                    es = ind[sym]["ema_slow"][i]
                    broke_trend = es is None or c_px < es
                    if broke_trend or sym not in keep_set:
                        fill = c_px * (1.0 - SLIPPAGE_RATE)
                        reason = "TREND_EXIT" if broke_trend else "RANK_ROTATE"
                        proceeds, fee, rec = _close_directional(positions.pop(sym), fill, i, bar_ts, reason)
                        rec.entry_ts = timestamps[pos.entry_bar]
                        cash += proceeds
                        total_fees += fee
                        trades.append(rec)

                # Enter top-ranked candidates into open slots
                dir_val = sum(pos.qty * aligned_klines[sym]["close"][i] for sym, pos in positions.items())
                total_eq = cash + dir_val + _arb_mtm(i)
                target_dir_budget = total_eq * target_frac
                slot_target = target_dir_budget / max(cfg.max_slots, 1)

                for sym in ranked_syms:
                    if len(positions) >= cfg.max_slots:
                        break
                    if sym in positions:
                        continue
                    avail_dir = max(target_dir_budget - dir_val, 0.0)
                    alloc = min(slot_target, avail_dir, cash)
                    # Leave enough cash to cover entry fee
                    notional = alloc / (1.0 + SPOT_FEE_RATE)
                    if notional < SPOT_MIN_NOTIONAL[sym]:
                        continue
                    c_px = aligned_klines[sym]["close"][i]
                    cur_atr = ind[sym]["atr"][i]
                    if cur_atr is None or cur_atr <= 0:
                        continue
                    fill = c_px * (1.0 + SLIPPAGE_RATE)
                    fee = notional * SPOT_FEE_RATE
                    cost = notional + fee
                    if cost > cash + 1e-9:
                        continue
                    qty = notional / fill
                    stop_px = max(fill - cfg.init_atr_mult * cur_atr, fill * 0.85)
                    cash = max(cash - cost, 0.0)
                    total_fees += fee
                    dir_val += qty * c_px
                    positions[sym] = Position(
                        symbol=sym,
                        qty=qty,
                        entry_price=fill,
                        entry_bar=i,
                        entry_cost=cost,
                        stop_price=stop_px,
                        highest_high=fill,
                        kind="TREND",
                    )

            # Optional Choppy-Regime RSI Pullback entries (checked every bar when enabled)
            if cfg.enable_pullback and regime == "CHOPPY" and cooldown_remaining == 0:
                dir_val = sum(pos.qty * aligned_klines[sym]["close"][i] for sym, pos in positions.items())
                total_eq = cash + dir_val + _arb_mtm(i)
                target_dir_budget = total_eq * target_frac
                slot_target = target_dir_budget / max(cfg.max_slots, 1)

                for sym in pullback_universe:
                    if len(positions) >= cfg.max_slots:
                        break
                    if sym in positions:
                        continue
                    c_px = aligned_klines[sym]["close"][i]
                    cur_rsi = ind[sym]["rsi"][i]
                    ema_m = ind[sym]["ema_macro"][i]
                    if cur_rsi is None or ema_m is None:
                        continue
                    if cur_rsi < cfg.pullback_rsi_entry and c_px > ema_m * 0.96:
                        avail_dir = max(target_dir_budget - dir_val, 0.0)
                        alloc = min(slot_target, avail_dir, cash)
                        notional = alloc / (1.0 + SPOT_FEE_RATE)
                        if notional < SPOT_MIN_NOTIONAL[sym]:
                            continue
                        fill = c_px * (1.0 + SLIPPAGE_RATE)
                        fee = notional * SPOT_FEE_RATE
                        cost = notional + fee
                        if cost > cash + 1e-9:
                            continue
                        qty = notional / fill
                        cash = max(cash - cost, 0.0)
                        total_fees += fee
                        dir_val += qty * c_px
                        positions[sym] = Position(
                            symbol=sym,
                            qty=qty,
                            entry_price=fill,
                            entry_bar=i,
                            entry_cost=cost,
                            stop_price=fill * (1.0 - cfg.pullback_sl_pct),
                            highest_high=fill,
                            kind="PULLBACK",
                            tp_price=fill * (1.0 + cfg.pullback_tp_pct),
                        )

        # Final equity snapshot for bar i
        dir_val = sum(pos.qty * aligned_klines[sym]["close"][i] for sym, pos in positions.items())
        final_bar_eq = cash + dir_val + _arb_mtm(i)
        if cash < -1e-9:
            raise AssertionError(f"Cash went negative: {cash}")
        equity_curve.append(final_bar_eq)
        ts_out.append(bar_ts)

    # Liquidate any open positions cleanly at final bar close for accounting completeness
    last_bar = n_bars - 1
    last_ts = timestamps[last_bar]
    for sym in list(positions.keys()):
        pos = positions.pop(sym)
        fill = aligned_klines[sym]["close"][last_bar] * (1.0 - SLIPPAGE_RATE)
        proceeds, fee, rec = _close_directional(pos, fill, last_bar, last_ts, "END_OF_TEST")
        rec.entry_ts = timestamps[pos.entry_bar]
        cash += proceeds
        total_fees += fee
        trades.append(rec)

    if arb_pos is not None:
        sym = arb_pos.symbol
        c_px = aligned_klines[sym]["close"][last_bar]
        spot_fill = c_px * (1.0 - SLIPPAGE_RATE)
        perp_fill = c_px * (1.0 + SLIPPAGE_RATE)
        spot_gross = arb_pos.qty * spot_fill
        spot_fee = spot_gross * SPOT_FEE_RATE
        perp_fee = arb_pos.qty * perp_fill * PERP_FEE_RATE
        perp_pnl = arb_pos.qty * (arb_pos.perp_entry_price - perp_fill)
        returned = max(spot_gross - spot_fee + arb_pos.perp_margin + perp_pnl - perp_fee, 0.0)
        net_arb_pnl = (
            returned
            + arb_pos.funding_pnl
            - (arb_pos.qty * arb_pos.spot_entry_price + arb_pos.perp_margin + arb_pos.entry_fee)
        )
        cash += returned
        total_fees += spot_fee + perp_fee
        trades.append(
            TradeRecord(
                symbol=sym,
                sleeve="FUNDING_ARB",
                entry_bar=arb_pos.entry_bar,
                exit_bar=last_bar,
                entry_ts=timestamps[arb_pos.entry_bar],
                exit_ts=last_ts,
                entry_price=arb_pos.spot_entry_price,
                exit_price=c_px,
                notional=arb_pos.qty * arb_pos.spot_entry_price,
                pnl_usdt=net_arb_pnl,
                fees_usdt=arb_pos.entry_fee + spot_fee + perp_fee,
                exit_reason="END_OF_TEST",
            )
        )
        arb_pos = None

    if equity_curve:
        equity_curve[-1] = cash

    return _compute_metrics(
        name=cfg.name,
        label=cfg.label,
        initial_capital=initial_capital,
        timestamps=ts_out,
        equity_curve=equity_curve,
        trades=trades,
        total_fees=total_fees,
        cb_triggers=cb_triggers,
        arb_funding_pnl=total_arb_funding,
        regime_counts=regime_counts,
    )
