"""V2 goal-decomposed 4-sleeve multi-instrument portfolio engine (zero lookahead)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from config import (
    BARS_PER_YEAR,
    FUNDING_PERIODS_PER_YEAR,
    INITIAL_CAPITAL_USDT,
    PERP_FEE_RATE,
    PERP_MAKER_FEE_RATE,
    PERP_MIN_NOTIONAL,
    SLIPPAGE_RATE,
    SPOT_FEE_RATE,
    SPOT_MIN_NOTIONAL,
    SYMBOLS,
)
from indicators import adx, atr, ema, max_drawdown, monthly_returns, realized_vol, rsi, sharpe_ratio

SLEEVE_NAMES = ("SPOT_CORE", "FUTURES_TREND", "RANGE_GRID", "FUNDING_ARB")
DEFAULT_SLEEVE_WEIGHTS = {
    "SPOT_CORE": 0.20,
    "FUTURES_TREND": 0.45,
    "RANGE_GRID": 0.25,
    "FUNDING_ARB": 0.10,
}

SPOT_CORE_UNIVERSE = ("BNBUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT")
FUTURES_TREND_UNIVERSE = tuple(s for s in SYMBOLS if s != "BTCUSDT")
RANGE_GRID_UNIVERSE = (
    "ETHUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "BNBUSDT",
    "ZECUSDT",
    "PAXGUSDT",
    "XLMUSDT",
    "FILUSDT",
)
FUNDING_ARB_UNIVERSE = tuple(s for s in SYMBOLS if PERP_MIN_NOTIONAL.get(s, 10.0) <= 20.0)


@dataclass
class V2Params:
    """Parameterized hyperparameters and universe overrides for sensitivity & OOS audits."""

    spot_atr_mult: float = 3.8
    fut_adx_min: float = 18.0
    fut_ret14_min: float = 0.04
    fut_init_atr: float = 3.0
    fut_trail_atr: float = 3.2
    fut_trail_delay_atr: float = 2.0
    fut_ema60_floor_atr: float = 0.5
    fut_rebal_bars: int = 6
    grid_btc_adx_max: float = 26.0
    grid_coin_adx_max: float = 22.0
    grid_rsi_low: float = 30.0
    grid_rsi_high: float = 70.0
    grid_atr_entry: float = 1.5
    grid_atr_stop: float = 2.0
    arb_entry_ann: float = 0.14
    arb_exit_ann: float = 0.04
    fee_multiplier: float = 1.0
    slip_multiplier: float = 1.0
    spot_universe: tuple[str, ...] | None = None
    fut_universe: tuple[str, ...] | None = None
    grid_universe: tuple[str, ...] | None = None
    arb_universe: tuple[str, ...] | None = None


@dataclass
class V2TradeRecord:
    symbol: str
    sleeve: str       # "SPOT_CORE", "FUTURES_TREND", "RANGE_GRID", "FUNDING_ARB"
    side: str         # "LONG", "SHORT", "DELTA_NEUTRAL"
    entry_bar: int
    exit_bar: int
    entry_ts: int
    exit_ts: int
    entry_price: float
    exit_price: float
    notional: float
    pnl_usdt: float   # Net of entry+exit fees; funding tracked separately on perpetual sleeves
    fees_usdt: float
    exit_reason: str


@dataclass
class SleeveSummary:
    name: str
    weight: float
    instrument: str
    initial_capital: float
    ending_equity: float
    net_pnl_usdt: float
    return_on_allocated: float
    trades: int
    win_rate: float
    fees_usdt: float
    funding_net_usdt: float
    long_trades: int = 0
    short_trades: int = 0
    long_pnl_usdt: float = 0.0
    short_pnl_usdt: float = 0.0


@dataclass
class V2BacktestResult:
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
    net_funding_usdt: float
    cb_triggers: int
    timestamps: list[int] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    monthly_rets: dict[str, float] = field(default_factory=dict)
    sleeve_summaries: dict[str, SleeveSummary] = field(default_factory=dict)
    sleeve_curves: dict[str, list[float]] = field(default_factory=dict)
    coin_pnl: dict[str, float] = field(default_factory=dict)
    coin_trades: dict[str, int] = field(default_factory=dict)
    coin_long_short: dict[str, dict[str, float]] = field(default_factory=dict)
    trades: list[V2TradeRecord] = field(default_factory=list)


@dataclass
class _SpotPos:
    symbol: str
    qty: float
    entry_price: float
    entry_bar: int
    entry_cost: float
    entry_fee: float
    stop_price: float
    highest_high: float


@dataclass
class _FutPos:
    symbol: str
    side: int  # +1 long, -1 short
    qty: float
    entry_price: float
    entry_bar: int
    entry_fee: float
    stop_price: float
    highest_high: float
    lowest_low: float


@dataclass
class _RangePos:
    symbol: str
    side: int  # +1 long, -1 short
    qty: float
    entry_price: float
    entry_bar: int
    entry_fee: float
    stop_price: float
    tp_price: float


@dataclass
class _ArbPos:
    symbol: str
    qty: float
    spot_entry_price: float
    perp_entry_price: float
    perp_margin: float
    entry_bar: int
    entry_fee: float
    funding_pnl: float = 0.0


def precompute_indicators(
    aligned_klines: dict[str, dict[str, list[float]]],
) -> dict[str, dict[str, list[float | None]]]:
    """Precompute causal technical indicators across all symbols."""
    ind: dict[str, dict[str, list[float | None]]] = {}
    for sym, d in aligned_klines.items():
        closes = d["close"]
        highs = d["high"]
        lows = d["low"]
        ind[sym] = {
            "ema20": ema(closes, 20),
            "ema60": ema(closes, 60),
            "ema120": ema(closes, 120),
            "ema300": ema(closes, 300),
            "atr": atr(highs, lows, closes, 14),
            "adx": adx(highs, lows, closes, 14),
            "rsi": rsi(closes, 14),
            "vol": realized_vol(closes, 84),
        }
    return ind


class _SpotCoreSleeve:
    """Sleeve 1: Resilient large-cap spot swing defense."""

    name = "SPOT_CORE"
    instrument = "Spot (Core)"

    def __init__(self, initial_cash: float, params: V2Params) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.p = params
        self.spot_fee = SPOT_FEE_RATE * params.fee_multiplier
        self.slip = SLIPPAGE_RATE * params.slip_multiplier
        self.universe = params.spot_universe if params.spot_universe is not None else SPOT_CORE_UNIVERSE
        self.rebalance_net = 0.0
        self.positions: dict[str, _SpotPos] = {}
        self.trades: list[V2TradeRecord] = []
        self.fees_paid = 0.0
        self.funding_net = 0.0

    def open_notional(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(p.qty * klines[s]["close"][bar] for s, p in self.positions.items())

    def equity(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return self.cash + self.open_notional(bar, klines)

    def min_cash_reserve(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return 0.0

    def _close_pos(
        self, sym: str, fill_px: float, bar: int, ts: int, timestamps: list[int], reason: str
    ) -> None:
        pos = self.positions.pop(sym)
        gross = pos.qty * fill_px
        fee = gross * self.spot_fee
        proceeds = max(gross - fee, 0.0)
        self.cash += proceeds
        self.fees_paid += fee
        pnl = proceeds - pos.entry_cost
        self.trades.append(
            V2TradeRecord(
                symbol=sym,
                sleeve=self.name,
                side="LONG",
                entry_bar=pos.entry_bar,
                exit_bar=bar,
                entry_ts=timestamps[pos.entry_bar],
                exit_ts=ts,
                entry_price=pos.entry_price,
                exit_price=fill_px,
                notional=pos.qty * pos.entry_price,
                pnl_usdt=pnl,
                fees_usdt=pos.entry_fee + fee,
                exit_reason=reason,
            )
        )

    def step_intrabar(
        self,
        bar: int,
        timestamps: list[int],
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            o = klines[sym]["open"][bar]
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            c = klines[sym]["close"][bar]
            e120 = ind[sym]["ema120"][bar]
            cur_atr = ind[sym]["atr"][bar]

            if l <= pos.stop_price:
                self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS")
            elif e120 is not None and c < e120:
                self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "TREND_EXIT")
            else:
                pos.highest_high = max(pos.highest_high, h)
                if cur_atr is not None:
                    pos.stop_price = max(pos.stop_price, pos.highest_high - self.p.spot_atr_mult * cur_atr)

    def step_signals(
        self,
        bar: int,
        start_bar: int,
        n_bars: int,
        scale_factor: float,
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        if bar >= n_bars - 1 or (bar - start_bar) % 6 != 0 or len(self.positions) >= 2:
            return
        btc_c = klines["BTCUSDT"]["close"][bar]
        btc_e300 = ind["BTCUSDT"]["ema300"][bar]
        if btc_e300 is None or btc_c <= btc_e300:
            return

        sl_eq = self.equity(bar, klines)
        for sym in self.universe:
            if sym not in klines or sym in self.positions or len(self.positions) >= 2:
                continue
            c = klines[sym]["close"][bar]
            e60 = ind[sym]["ema60"][bar]
            e120 = ind[sym]["ema120"][bar]
            e300 = ind[sym]["ema300"][bar]
            cur_atr = ind[sym]["atr"][bar]
            if None in (e60, e120, e300, cur_atr):
                continue
            if c > e60 and e60 > e120 and c > e300:
                alloc = min(sl_eq * 0.48 * scale_factor, self.cash)
                notional = alloc / (1.0 + self.spot_fee)
                if notional < SPOT_MIN_NOTIONAL.get(sym, 10.0):
                    continue
                fill = c * (1.0 + self.slip)
                fee = notional * self.spot_fee
                cost = notional + fee
                if cost > self.cash + 1e-9:
                    continue
                qty = notional / fill
                self.cash = max(self.cash - cost, 0.0)
                self.fees_paid += fee
                self.positions[sym] = _SpotPos(
                    symbol=sym,
                    qty=qty,
                    entry_price=fill,
                    entry_bar=bar,
                    entry_cost=cost,
                    entry_fee=fee,
                    stop_price=max(fill - self.p.spot_atr_mult * cur_atr, fill * 0.85),
                    highest_high=fill,
                )

    def liquidate_all(
        self, bar: int, timestamps: list[int], klines: dict[str, dict[str, list[float]]], reason: str
    ) -> None:
        for sym in list(self.positions.keys()):
            fill = klines[sym]["close"][bar] * (1.0 - self.slip)
            self._close_pos(sym, fill, bar, timestamps[bar], timestamps, reason)


class _FuturesTrendSleeve:
    """Sleeve 2: Bidirectional USDT-M perpetual trend following with vol scaling."""

    name = "FUTURES_TREND"
    instrument = "USDT-M Perp (Bidir)"

    def __init__(self, initial_cash: float, params: V2Params) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.p = params
        self.perp_fee = PERP_FEE_RATE * params.fee_multiplier
        self.slip = SLIPPAGE_RATE * params.slip_multiplier
        self.universe = params.fut_universe if params.fut_universe is not None else FUTURES_TREND_UNIVERSE
        self.rebalance_net = 0.0
        self.positions: dict[str, _FutPos] = {}
        self.trades: list[V2TradeRecord] = []
        self.fees_paid = 0.0
        self.funding_net = 0.0

    def open_notional(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(p.qty * klines[s]["close"][bar] for s, p in self.positions.items())

    def unrealized(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(
            p.side * p.qty * (klines[s]["close"][bar] - p.entry_price)
            for s, p in self.positions.items()
        )

    def equity(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return max(self.cash + self.unrealized(bar, klines), 0.0)

    def min_cash_reserve(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return 0.55 * self.open_notional(bar, klines) - self.unrealized(bar, klines)

    def settle_funding(self, sym: str, rate: float, bar: int, klines: dict[str, dict[str, list[float]]]) -> None:
        pos = self.positions.get(sym)
        if pos is None:
            return
        cf = -pos.side * pos.qty * klines[sym]["close"][bar] * rate
        self.cash += cf
        self.funding_net += cf

    def _close_pos(
        self, sym: str, fill_px: float, bar: int, ts: int, timestamps: list[int], reason: str
    ) -> None:
        pos = self.positions.pop(sym)
        raw_pnl = pos.side * pos.qty * (fill_px - pos.entry_price)
        fee = pos.qty * fill_px * self.perp_fee
        self.cash += raw_pnl - fee
        self.fees_paid += fee
        self.trades.append(
            V2TradeRecord(
                symbol=sym,
                sleeve=self.name,
                side="LONG" if pos.side == 1 else "SHORT",
                entry_bar=pos.entry_bar,
                exit_bar=bar,
                entry_ts=timestamps[pos.entry_bar],
                exit_ts=ts,
                entry_price=pos.entry_price,
                exit_price=fill_px,
                notional=pos.qty * pos.entry_price,
                pnl_usdt=raw_pnl - pos.entry_fee - fee,
                fees_usdt=pos.entry_fee + fee,
                exit_reason=reason,
            )
        )

    def step_intrabar(
        self,
        bar: int,
        timestamps: list[int],
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            o = klines[sym]["open"][bar]
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            c = klines[sym]["close"][bar]
            e20 = ind[sym]["ema20"][bar]
            e60 = ind[sym]["ema60"][bar]
            cur_atr = ind[sym]["atr"][bar]

            if pos.side == 1:
                if l <= pos.stop_price:
                    self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS")
                elif e20 is not None and e60 is not None and c < e60 and e20 < e60:
                    self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "TREND_FLIP")
                else:
                    pos.highest_high = max(pos.highest_high, h)
                    if cur_atr is not None:
                        fav_move = pos.highest_high - pos.entry_price
                        if fav_move >= self.p.fut_trail_delay_atr * cur_atr:
                            pos.stop_price = max(pos.stop_price, pos.highest_high - self.p.fut_trail_atr * cur_atr)
            else:
                if h >= pos.stop_price:
                    self._close_pos(sym, max(o, pos.stop_price) * (1.0 + self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS")
                elif e20 is not None and e60 is not None and c > e60 and e20 > e60:
                    self._close_pos(sym, c * (1.0 + self.slip), bar, timestamps[bar], timestamps, "TREND_FLIP")
                else:
                    pos.lowest_low = min(pos.lowest_low, l)
                    if cur_atr is not None:
                        fav_move = pos.entry_price - pos.lowest_low
                        if fav_move >= self.p.fut_trail_delay_atr * cur_atr:
                            pos.stop_price = min(pos.stop_price, pos.lowest_low + self.p.fut_trail_atr * cur_atr)

    def step_signals(
        self,
        bar: int,
        start_bar: int,
        n_bars: int,
        scale_factor: float,
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        if bar >= n_bars - 1 or (bar - start_bar) % self.p.fut_rebal_bars != 0 or len(self.positions) >= 2:
            return
        btc_c = klines["BTCUSDT"]["close"][bar]
        btc_e60 = ind["BTCUSDT"]["ema60"][bar]
        if btc_e60 is None:
            return

        cands: list[tuple[float, int, str]] = []
        for sym in self.universe:
            if sym not in klines or sym in self.positions:
                continue
            c = klines[sym]["close"][bar]
            e20 = ind[sym]["ema20"][bar]
            e60 = ind[sym]["ema60"][bar]
            e300 = ind[sym]["ema300"][bar]
            cur_atr = ind[sym]["atr"][bar]
            dx = ind[sym]["adx"][bar]
            vol = ind[sym]["vol"][bar]
            prev_c = klines[sym]["close"][bar - 84]
            if None in (e20, e60, e300, cur_atr, dx, vol) or prev_c <= 0:
                continue
            ret14 = (c / prev_c) - 1.0
            if dx > self.p.fut_adx_min:
                if c > e20 and e20 > e60 and c > e300 and btc_c > btc_e60 and ret14 > self.p.fut_ret14_min:
                    cands.append((ret14 / max(vol, 0.10), 1, sym))
                elif c < e20 and e20 < e60 and c < e300 and btc_c < btc_e60 and ret14 < -self.p.fut_ret14_min:
                    cands.append((abs(ret14) / max(vol, 0.10), -1, sym))

        cands.sort(reverse=True)
        for _, side, sym in cands:
            if len(self.positions) >= 2:
                break
            sl_eq = self.equity(bar, klines)
            if sl_eq <= 10.0:
                break
            c = klines[sym]["close"][bar]
            cur_atr = ind[sym]["atr"][bar]
            vol = ind[sym]["vol"][bar]
            assert cur_atr is not None and vol is not None
            raw_frac = min(0.70, max(0.35, 0.55 * (0.60 / max(vol, 0.30))))
            notional = sl_eq * raw_frac * scale_factor
            max_add_notional = max(sl_eq * 1.80 - self.open_notional(bar, klines), 0.0)
            notional = min(notional, max_add_notional)
            if notional < PERP_MIN_NOTIONAL.get(sym, 10.0):
                continue

            ep = c * (1.0 + self.slip * side)
            qty = notional / ep
            fee = notional * self.perp_fee
            if fee >= self.cash:
                continue
            self.cash -= fee
            self.fees_paid += fee
            e60 = ind[sym]["ema60"][bar]
            if side == 1:
                base = ep - self.p.fut_init_atr * cur_atr
                if e60 is not None and self.p.fut_ema60_floor_atr > 0:
                    base = min(base, e60 - self.p.fut_ema60_floor_atr * cur_atr)
                stop_px = max(base, ep * 0.85)
            else:
                base = ep + self.p.fut_init_atr * cur_atr
                if e60 is not None and self.p.fut_ema60_floor_atr > 0:
                    base = max(base, e60 + self.p.fut_ema60_floor_atr * cur_atr)
                stop_px = min(base, ep * 1.15)
            self.positions[sym] = _FutPos(
                symbol=sym,
                side=side,
                qty=qty,
                entry_price=ep,
                entry_bar=bar,
                entry_fee=fee,
                stop_price=stop_px,
                highest_high=ep,
                lowest_low=ep,
            )

    def liquidate_all(
        self, bar: int, timestamps: list[int], klines: dict[str, dict[str, list[float]]], reason: str
    ) -> None:
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            fill = klines[sym]["close"][bar] * (1.0 - self.slip * pos.side)
            self._close_pos(sym, fill, bar, timestamps[bar], timestamps, reason)


class _RangeGridSleeve:
    """Sleeve 3: Regime-gated range mean-reversion / adaptive grid (USDT-M Perp)."""

    name = "RANGE_GRID"
    instrument = "USDT-M Perp (Range/Grid)"

    def __init__(self, initial_cash: float, params: V2Params) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.p = params
        self.perp_fee = PERP_FEE_RATE * params.fee_multiplier
        self.maker_fee = PERP_MAKER_FEE_RATE * params.fee_multiplier
        self.slip = SLIPPAGE_RATE * params.slip_multiplier
        self.universe = params.grid_universe if params.grid_universe is not None else RANGE_GRID_UNIVERSE
        self.rebalance_net = 0.0
        self.positions: dict[str, _RangePos] = {}
        self.trades: list[V2TradeRecord] = []
        self.fees_paid = 0.0
        self.funding_net = 0.0

    def open_notional(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(p.qty * klines[s]["close"][bar] for s, p in self.positions.items())

    def unrealized(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(
            p.side * p.qty * (klines[s]["close"][bar] - p.entry_price)
            for s, p in self.positions.items()
        )

    def equity(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return max(self.cash + self.unrealized(bar, klines), 0.0)

    def min_cash_reserve(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return 0.55 * self.open_notional(bar, klines) - self.unrealized(bar, klines)

    def settle_funding(self, sym: str, rate: float, bar: int, klines: dict[str, dict[str, list[float]]]) -> None:
        pos = self.positions.get(sym)
        if pos is None:
            return
        cf = -pos.side * pos.qty * klines[sym]["close"][bar] * rate
        self.cash += cf
        self.funding_net += cf

    def _close_pos(
        self,
        sym: str,
        fill_px: float,
        bar: int,
        ts: int,
        timestamps: list[int],
        reason: str,
        is_maker: bool,
    ) -> None:
        pos = self.positions.pop(sym)
        raw_pnl = pos.side * pos.qty * (fill_px - pos.entry_price)
        fee_rate = self.maker_fee if is_maker else self.perp_fee
        fee = pos.qty * fill_px * fee_rate
        self.cash += raw_pnl - fee
        self.fees_paid += fee
        self.trades.append(
            V2TradeRecord(
                symbol=sym,
                sleeve=self.name,
                side="LONG" if pos.side == 1 else "SHORT",
                entry_bar=pos.entry_bar,
                exit_bar=bar,
                entry_ts=timestamps[pos.entry_bar],
                exit_ts=ts,
                entry_price=pos.entry_price,
                exit_price=fill_px,
                notional=pos.qty * pos.entry_price,
                pnl_usdt=raw_pnl - pos.entry_fee - fee,
                fees_usdt=pos.entry_fee + fee,
                exit_reason=reason,
            )
        )

    def step_intrabar(
        self,
        bar: int,
        timestamps: list[int],
        klines: dict[str, dict[str, list[float]]],
    ) -> None:
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            o = klines[sym]["open"][bar]
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            c = klines[sym]["close"][bar]

            # Strict conservative order: STOP_LOSS checked BEFORE TAKE_PROFIT!
            if pos.side == 1:
                if l <= pos.stop_price:
                    self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS", False)
                elif h >= pos.tp_price:
                    self._close_pos(sym, max(o, pos.tp_price), bar, timestamps[bar], timestamps, "TAKE_PROFIT", True)
                elif bar - pos.entry_bar >= 36:
                    self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "TIME_STOP", False)
            else:
                if h >= pos.stop_price:
                    self._close_pos(sym, max(o, pos.stop_price) * (1.0 + self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS", False)
                elif l <= pos.tp_price:
                    self._close_pos(sym, min(o, pos.tp_price), bar, timestamps[bar], timestamps, "TAKE_PROFIT", True)
                elif bar - pos.entry_bar >= 36:
                    self._close_pos(sym, c * (1.0 + self.slip), bar, timestamps[bar], timestamps, "TIME_STOP", False)

    def step_signals(
        self,
        bar: int,
        n_bars: int,
        scale_factor: float,
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        if bar >= n_bars - 6 or len(self.positions) >= 2:
            return
        btc_dx = ind["BTCUSDT"]["adx"][bar]
        if btc_dx is None or btc_dx >= self.p.grid_btc_adx_max:
            return

        sl_eq = self.equity(bar, klines)
        if sl_eq <= 10.0:
            return

        for sym in self.universe:
            if sym not in klines or sym in self.positions or len(self.positions) >= 2:
                continue
            dx = ind[sym]["adx"][bar]
            cur_rsi = ind[sym]["rsi"][bar]
            e20 = ind[sym]["ema20"][bar]
            e300 = ind[sym]["ema300"][bar]
            cur_atr = ind[sym]["atr"][bar]
            c = klines[sym]["close"][bar]
            if None in (dx, cur_rsi, e20, e300, cur_atr):
                continue
            if dx >= self.p.grid_coin_adx_max:
                continue

            side = 0
            if cur_rsi < self.p.grid_rsi_low and c < e20 - self.p.grid_atr_entry * cur_atr and c > e300 * 0.92:
                side = 1
            elif cur_rsi > self.p.grid_rsi_high and c > e20 + self.p.grid_atr_entry * cur_atr and c < e300 * 1.08:
                side = -1
            if side == 0:
                continue

            notional = sl_eq * 0.50 * scale_factor
            min_not = PERP_MIN_NOTIONAL.get(sym, 10.0)
            if notional < min_not:
                if sym == "ETHUSDT" and sl_eq >= 30.0 and self.open_notional(bar, klines) + 20.5 <= sl_eq * 1.30:
                    notional = 20.5
                else:
                    continue

            ep = c * (1.0 + self.slip * side)
            qty = notional / ep
            fee = notional * self.perp_fee
            if fee >= self.cash:
                continue
            stop_px = max(ep - self.p.grid_atr_stop * cur_atr, ep * 0.85) if side == 1 else ep + self.p.grid_atr_stop * cur_atr
            if (side == 1 and e20 <= ep * 1.003) or (side == -1 and e20 >= ep * 0.997):
                continue

            self.cash -= fee
            self.fees_paid += fee
            self.positions[sym] = _RangePos(
                symbol=sym,
                side=side,
                qty=qty,
                entry_price=ep,
                entry_bar=bar,
                entry_fee=fee,
                stop_price=stop_px,
                tp_price=e20,
            )

    def liquidate_all(
        self, bar: int, timestamps: list[int], klines: dict[str, dict[str, list[float]]], reason: str
    ) -> None:
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            fill = klines[sym]["close"][bar] * (1.0 - self.slip * pos.side)
            self._close_pos(sym, fill, bar, timestamps[bar], timestamps, reason, False)


class _FundingArbSleeve:
    """Sleeve 4: 1x Delta-Neutral Funding Arb + Cross-Margin Cash Buffer."""

    name = "FUNDING_ARB"
    instrument = "Spot+1xPerp (Delta-Neutral)"

    def __init__(self, initial_cash: float, params: V2Params) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.p = params
        self.spot_fee = SPOT_FEE_RATE * params.fee_multiplier
        self.perp_fee = PERP_FEE_RATE * params.fee_multiplier
        self.slip = SLIPPAGE_RATE * params.slip_multiplier
        self.universe = params.arb_universe if params.arb_universe is not None else FUNDING_ARB_UNIVERSE
        self.rebalance_net = 0.0
        self.arb_pos: _ArbPos | None = None
        self.trades: list[V2TradeRecord] = []
        self.fees_paid = 0.0
        self.funding_net = 0.0

    def equity(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        if self.arb_pos is None:
            return self.cash
        px = klines[self.arb_pos.symbol]["close"][bar]
        spot_val = self.arb_pos.qty * px
        perp_val = self.arb_pos.perp_margin + self.arb_pos.qty * (self.arb_pos.perp_entry_price - px)
        return self.cash + max(spot_val + perp_val, 0.0)

    def min_cash_reserve(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return 0.0

    def settle_funding(self, sym: str, rate: float, bar: int, klines: dict[str, dict[str, list[float]]]) -> None:
        if self.arb_pos is None or self.arb_pos.symbol != sym:
            return
        cf = self.arb_pos.qty * klines[sym]["close"][bar] * rate
        self.cash += cf
        self.arb_pos.funding_pnl += cf
        self.funding_net += cf

    def _close_arb(self, bar: int, timestamps: list[int], klines: dict[str, dict[str, list[float]]], reason: str) -> None:
        if self.arb_pos is None:
            return
        arb = self.arb_pos
        self.arb_pos = None
        c_px = klines[arb.symbol]["close"][bar]
        spot_fill = c_px * (1.0 - self.slip)
        perp_fill = c_px * (1.0 + self.slip)
        spot_gross = arb.qty * spot_fill
        spot_fee = spot_gross * self.spot_fee
        perp_fee = arb.qty * perp_fill * self.perp_fee
        perp_pnl = arb.qty * (arb.perp_entry_price - perp_fill)
        returned = max(spot_gross - spot_fee + arb.perp_margin + perp_pnl - perp_fee, 0.0)
        self.cash += returned
        self.fees_paid += spot_fee + perp_fee
        net_ex_funding = returned - (arb.qty * arb.spot_entry_price + arb.perp_margin + arb.entry_fee)
        self.trades.append(
            V2TradeRecord(
                symbol=arb.symbol,
                sleeve=self.name,
                side="DELTA_NEUTRAL",
                entry_bar=arb.entry_bar,
                exit_bar=bar,
                entry_ts=timestamps[arb.entry_bar],
                exit_ts=timestamps[bar],
                entry_price=arb.spot_entry_price,
                exit_price=c_px,
                notional=arb.qty * arb.spot_entry_price,
                pnl_usdt=net_ex_funding,
                fees_usdt=arb.entry_fee + spot_fee + perp_fee,
                exit_reason=reason,
            )
        )

    def step_signals(
        self,
        bar: int,
        n_bars: int,
        timestamps: list[int],
        klines: dict[str, dict[str, list[float]]],
        funding_by_symbol: dict[str, list[tuple[int, float]]],
        funding_ptr: dict[str, int],
    ) -> None:
        if self.arb_pos is not None:
            sym = self.arb_pos.symbol
            events = funding_by_symbol.get(sym, [])
            ptr = funding_ptr[sym]
            recent = [events[k][1] for k in range(max(0, ptr - 6), ptr)]
            if recent:
                ann6 = statistics.mean(recent) * FUNDING_PERIODS_PER_YEAR
                if recent[-1] < 0.0 or ann6 < self.p.arb_exit_ann:
                    self._close_arb(bar, timestamps, klines, "FUNDING_DECAY")

        if self.arb_pos is None and self.cash >= 40.0 and bar < n_bars - 18:
            best_sym: str | None = None
            best_ann = self.p.arb_entry_ann
            for sym in self.universe:
                if sym not in klines or PERP_MIN_NOTIONAL.get(sym, 10.0) > 20.0:
                    continue
                events = funding_by_symbol.get(sym, [])
                ptr = funding_ptr[sym]
                if ptr < 21:
                    continue
                win21 = [events[k][1] for k in range(ptr - 21, ptr)]
                if any(r <= 0.0 for r in win21[-6:]):
                    continue
                ann21 = statistics.mean(win21) * FUNDING_PERIODS_PER_YEAR
                if ann21 > best_ann:
                    best_ann = ann21
                    best_sym = sym

            if best_sym is not None:
                budget = self.cash * 0.80
                if budget >= 40.0:
                    c_px = klines[best_sym]["close"][bar]
                    spot_fill = c_px * (1.0 + self.slip)
                    perp_fill = c_px * (1.0 - self.slip)
                    unit_cost = spot_fill * (1.0 + self.spot_fee) + perp_fill * (1.0 + self.perp_fee)
                    qty = budget / unit_cost
                    spot_notional = qty * spot_fill
                    perp_notional = qty * perp_fill
                    if (
                        spot_notional >= SPOT_MIN_NOTIONAL.get(best_sym, 10.0)
                        and perp_notional >= PERP_MIN_NOTIONAL.get(best_sym, 10.0)
                    ):
                        s_fee = spot_notional * self.spot_fee
                        p_fee = perp_notional * self.perp_fee
                        total_cost = spot_notional + s_fee + perp_notional + p_fee
                        if total_cost <= self.cash + 1e-9:
                            self.cash = max(self.cash - total_cost, 0.0)
                            self.fees_paid += s_fee + p_fee
                            self.arb_pos = _ArbPos(
                                symbol=best_sym,
                                qty=qty,
                                spot_entry_price=spot_fill,
                                perp_entry_price=perp_fill,
                                perp_margin=perp_notional,
                                entry_bar=bar,
                                entry_fee=s_fee + p_fee,
                            )

    def liquidate_all(
        self, bar: int, timestamps: list[int], klines: dict[str, dict[str, list[float]]], reason: str
    ) -> None:
        self._close_arb(bar, timestamps, klines, reason)


def _summarize_v2(
    name: str,
    label: str,
    initial_capital: float,
    timestamps: list[int],
    equity_curve: list[float],
    sleeves: list[Any],
    weights: dict[str, float],
    sleeve_curves: dict[str, list[float]],
    cb_triggers: int,
) -> V2BacktestResult:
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

    all_trades: list[V2TradeRecord] = []
    total_fees = 0.0
    total_funding = 0.0
    sleeve_summaries: dict[str, SleeveSummary] = {}

    for sl in sleeves:
        all_trades.extend(sl.trades)
        total_fees += sl.fees_paid
        total_funding += sl.funding_net
        end_eq = sleeve_curves[sl.name][-1] if sleeve_curves[sl.name] else sl.initial_cash
        pure_pnl = end_eq - sl.initial_cash - sl.rebalance_net
        s_wins = [t for t in sl.trades if t.pnl_usdt > 0]
        long_trs = [t for t in sl.trades if t.side == "LONG"]
        short_trs = [t for t in sl.trades if t.side == "SHORT"]
        sleeve_summaries[sl.name] = SleeveSummary(
            name=sl.name,
            weight=weights[sl.name],
            instrument=sl.instrument,
            initial_capital=sl.initial_cash,
            ending_equity=end_eq,
            net_pnl_usdt=pure_pnl,
            return_on_allocated=(pure_pnl / sl.initial_cash) if sl.initial_cash > 0 else 0.0,
            trades=len(sl.trades),
            win_rate=(len(s_wins) / len(sl.trades)) if sl.trades else 0.0,
            fees_usdt=sl.fees_paid,
            funding_net_usdt=sl.funding_net,
            long_trades=len(long_trs),
            short_trades=len(short_trs),
            long_pnl_usdt=sum(t.pnl_usdt for t in long_trs),
            short_pnl_usdt=sum(t.pnl_usdt for t in short_trs),
        )

    wins = [t.pnl_usdt for t in all_trades if t.pnl_usdt > 0]
    losses = [t.pnl_usdt for t in all_trades if t.pnl_usdt <= 0]
    win_rate = len(wins) / len(all_trades) if all_trades else 0.0
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    pf = gross_win / gross_loss if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)

    coin_pnl: dict[str, float] = {}
    coin_trades: dict[str, int] = {}
    coin_ls: dict[str, dict[str, float]] = {}
    for tr in all_trades:
        coin_pnl[tr.symbol] = coin_pnl.get(tr.symbol, 0.0) + tr.pnl_usdt
        coin_trades[tr.symbol] = coin_trades.get(tr.symbol, 0) + 1
        ls = coin_ls.setdefault(tr.symbol, {"long_n": 0, "long_pnl": 0.0, "short_n": 0, "short_pnl": 0.0, "other_n": 0, "other_pnl": 0.0})
        if tr.side == "LONG":
            ls["long_n"] += 1
            ls["long_pnl"] += tr.pnl_usdt
        elif tr.side == "SHORT":
            ls["short_n"] += 1
            ls["short_pnl"] += tr.pnl_usdt
        else:
            ls["other_n"] += 1
            ls["other_pnl"] += tr.pnl_usdt

    return V2BacktestResult(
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
        total_trades=len(all_trades),
        trades_per_month=len(all_trades) / n_months,
        win_rate=win_rate,
        profit_factor=pf,
        total_fees=total_fees,
        net_funding_usdt=total_funding,
        cb_triggers=cb_triggers,
        timestamps=timestamps,
        equity_curve=equity_curve,
        monthly_rets=m_rets,
        sleeve_summaries=sleeve_summaries,
        sleeve_curves=sleeve_curves,
        coin_pnl=coin_pnl,
        coin_trades=coin_trades,
        coin_long_short=coin_ls,
        trades=all_trades,
    )


def _run_v2_engine(
    name: str,
    label: str,
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    weights: dict[str, float],
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    enable_rebalance: bool = True,
    enable_cb: bool = True,
    params: V2Params | None = None,
) -> V2BacktestResult:
    """Internal unified runner supporting both full 4-sleeve portfolio and single-sleeve runs."""
    n_bars = len(timestamps)
    if start_bar >= n_bars - 10:
        raise ValueError(f"Insufficient bars ({n_bars}) for start_bar={start_bar}")

    p = params or V2Params()
    ind = precompute_indicators(aligned_klines)
    funding_ptr: dict[str, int] = {}
    t0 = timestamps[start_bar]
    for sym in aligned_klines:
        events = funding_by_symbol.get(sym, [])
        ptr = 0
        while ptr < len(events) and events[ptr][0] <= t0:
            ptr += 1
        funding_ptr[sym] = ptr

    spot_sl = _SpotCoreSleeve(initial_capital * weights["SPOT_CORE"], p)
    fut_sl = _FuturesTrendSleeve(initial_capital * weights["FUTURES_TREND"], p)
    rng_sl = _RangeGridSleeve(initial_capital * weights["RANGE_GRID"], p)
    arb_sl = _FundingArbSleeve(initial_capital * weights["FUNDING_ARB"], p)
    sleeves: list[Any] = [spot_sl, fut_sl, rng_sl, arb_sl]

    sleeve_curves: dict[str, list[float]] = {sl.name: [] for sl in sleeves}
    equity_curve: list[float] = []
    ts_out: list[int] = []

    peak_eq = initial_capital
    cooldown = 0
    cb_triggers = 0
    prev_ym = datetime.fromtimestamp(timestamps[start_bar] / 1000, tz=timezone.utc).strftime("%Y-%m")

    for i in range(start_bar, n_bars):
        bar_ts = timestamps[i]

        if i > start_bar:
            if weights["SPOT_CORE"] > 0:
                spot_sl.step_intrabar(i, timestamps, aligned_klines, ind)
            if weights["FUTURES_TREND"] > 0:
                fut_sl.step_intrabar(i, timestamps, aligned_klines, ind)
            if weights["RANGE_GRID"] > 0:
                rng_sl.step_intrabar(i, timestamps, aligned_klines)

        for sym in aligned_klines:
            events = funding_by_symbol.get(sym, [])
            ptr = funding_ptr[sym]
            while ptr < len(events) and events[ptr][0] <= bar_ts:
                _, rate = events[ptr]
                if weights["FUTURES_TREND"] > 0:
                    fut_sl.settle_funding(sym, rate, i, aligned_klines)
                if weights["RANGE_GRID"] > 0:
                    rng_sl.settle_funding(sym, rate, i, aligned_klines)
                if weights["FUNDING_ARB"] > 0:
                    arb_sl.settle_funding(sym, rate, i, aligned_klines)
                ptr += 1
            funding_ptr[sym] = ptr

        cur_ym = datetime.fromtimestamp(bar_ts / 1000, tz=timezone.utc).strftime("%Y-%m")
        if enable_rebalance and cur_ym != prev_ym and i < n_bars - 1:
            eqs = {sl.name: sl.equity(i, aligned_klines) for sl in sleeves}
            tot = sum(eqs.values())
            surpluses: dict[str, float] = {}
            deficits: dict[str, float] = {}
            for sl in sleeves:
                target = tot * weights[sl.name]
                diff = eqs[sl.name] - target
                if diff > 0.01:
                    avail_cash = max(sl.cash - sl.min_cash_reserve(i, aligned_klines), 0.0)
                    give = min(diff, avail_cash)
                    if give > 0:
                        surpluses[sl.name] = give
                elif diff < -0.01:
                    deficits[sl.name] = -diff
            total_give = sum(surpluses.values())
            total_need = sum(deficits.values())
            transfer = min(total_give, total_need)
            if transfer > 0.01:
                for sl in sleeves:
                    if sl.name in surpluses:
                        amt = transfer * (surpluses[sl.name] / total_give)
                        sl.cash -= amt
                        sl.rebalance_net -= amt
                    elif sl.name in deficits:
                        amt = transfer * (deficits[sl.name] / total_need)
                        sl.cash += amt
                        sl.rebalance_net += amt
            prev_ym = cur_ym

        total_eq = sum(sl.equity(i, aligned_klines) for sl in sleeves)

        scale_factor = 1.0
        if enable_cb:
            if cooldown > 0:
                cooldown -= 1
                if cooldown == 0:
                    peak_eq = total_eq
            else:
                if total_eq > peak_eq:
                    peak_eq = total_eq
                dd = (total_eq - peak_eq) / peak_eq if peak_eq > 0 else 0.0
                if dd <= -0.18:
                    cb_triggers += 1
                    spot_sl.liquidate_all(i, timestamps, aligned_klines, "CIRCUIT_BREAKER")
                    fut_sl.liquidate_all(i, timestamps, aligned_klines, "CIRCUIT_BREAKER")
                    rng_sl.liquidate_all(i, timestamps, aligned_klines, "CIRCUIT_BREAKER")
                    cooldown = 12
                elif dd <= -0.12:
                    scale_factor = 0.60

        if cooldown == 0 and i < n_bars - 1:
            if weights["SPOT_CORE"] > 0:
                spot_sl.step_signals(i, start_bar, n_bars, scale_factor, aligned_klines, ind)
            if weights["FUTURES_TREND"] > 0:
                fut_sl.step_signals(i, start_bar, n_bars, scale_factor, aligned_klines, ind)
            if weights["RANGE_GRID"] > 0:
                rng_sl.step_signals(i, n_bars, scale_factor, aligned_klines, ind)
            if weights["FUNDING_ARB"] > 0:
                arb_sl.step_signals(i, n_bars, timestamps, aligned_klines, funding_by_symbol, funding_ptr)

        bar_tot = 0.0
        for sl in sleeves:
            eq_val = sl.equity(i, aligned_klines)
            sleeve_curves[sl.name].append(eq_val)
            bar_tot += eq_val
        equity_curve.append(bar_tot)
        ts_out.append(bar_ts)

    last_bar = n_bars - 1
    for sl in sleeves:
        sl.liquidate_all(last_bar, timestamps, aligned_klines, "END_OF_TEST")
        sleeve_curves[sl.name][-1] = sl.equity(last_bar, aligned_klines)
    equity_curve[-1] = sum(sl.equity(last_bar, aligned_klines) for sl in sleeves)

    return _summarize_v2(
        name=name,
        label=label,
        initial_capital=initial_capital,
        timestamps=ts_out,
        equity_curve=equity_curve,
        sleeves=sleeves,
        weights=weights,
        sleeve_curves=sleeve_curves,
        cb_triggers=cb_triggers,
    )


def run_sleeve_spot_core(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    params: V2Params | None = None,
) -> V2BacktestResult:
    w = {"SPOT_CORE": 1.0, "FUTURES_TREND": 0.0, "RANGE_GRID": 0.0, "FUNDING_ARB": 0.0}
    return _run_v2_engine("V2-S1", "Spot Core Standalone", timestamps, aligned_klines, funding_by_symbol, w, start_bar, initial_capital, False, False, params)


def run_sleeve_futures_trend(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    params: V2Params | None = None,
) -> V2BacktestResult:
    w = {"SPOT_CORE": 0.0, "FUTURES_TREND": 1.0, "RANGE_GRID": 0.0, "FUNDING_ARB": 0.0}
    return _run_v2_engine("V2-S2", "Bidir Futures Trend Standalone", timestamps, aligned_klines, funding_by_symbol, w, start_bar, initial_capital, False, False, params)


def run_sleeve_range_grid(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    params: V2Params | None = None,
) -> V2BacktestResult:
    w = {"SPOT_CORE": 0.0, "FUTURES_TREND": 0.0, "RANGE_GRID": 1.0, "FUNDING_ARB": 0.0}
    return _run_v2_engine("V2-S3", "Regime Range Grid Standalone", timestamps, aligned_klines, funding_by_symbol, w, start_bar, initial_capital, False, False, params)


def run_sleeve_funding_arb(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    params: V2Params | None = None,
) -> V2BacktestResult:
    w = {"SPOT_CORE": 0.0, "FUTURES_TREND": 0.0, "RANGE_GRID": 0.0, "FUNDING_ARB": 1.0}
    return _run_v2_engine("V2-S4", "Funding Arb + Cash Standalone", timestamps, aligned_klines, funding_by_symbol, w, start_bar, initial_capital, False, False, params)


def run_v2_portfolio(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    weights: dict[str, float] | None = None,
    start_bar: int = 300,
    initial_capital: float = INITIAL_CAPITAL_USDT,
    name: str = "V2-PORT-140",
    label: str = "4-Sleeve Goal-Decomposed Portfolio",
    params: V2Params | None = None,
) -> V2BacktestResult:
    w = dict(weights or DEFAULT_SLEEVE_WEIGHTS)
    if abs(sum(w.values()) - 1.0) > 1e-6:
        raise ValueError(f"Sleeve weights must sum to 1.0, got {sum(w.values())}")
    return _run_v2_engine(name, label, timestamps, aligned_klines, funding_by_symbol, w, start_bar, initial_capital, True, True, params)
