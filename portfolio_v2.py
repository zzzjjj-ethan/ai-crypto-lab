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
from core.signals import (
    compute_fut_initial_stop,
    compute_fut_pullback_limit,
    compute_vol_scaled_slot_notional,
    filter_candidates_by_correlation,
    grid_trend_guard_allows,
    is_futures_waterfall_breakout,
    is_pending_order_drifted,
    score_futures_trend_candidate,
    select_cross_sectional_ls_pair,
    select_vol_neutral_xs_ls_pair,
)

SLEEVE_NAMES = ("SPOT_CORE", "FUTURES_TREND", "RANGE_GRID", "FUNDING_ARB")
DEFAULT_SLEEVE_WEIGHTS = {
    "SPOT_CORE": 0.20,
    "FUTURES_TREND": 0.45,
    "RANGE_GRID": 0.25,
    "FUNDING_ARB": 0.10,
}
T3G_SLEEVE_WEIGHTS = {
    "SPOT_CORE": 0.10,
    "FUTURES_TREND": 0.75,
    "RANGE_GRID": 0.15,
    "FUNDING_ARB": 0.00,
}
V23_SLEEVE_WEIGHTS = {
    "SPOT_CORE": 0.15,
    "FUTURES_TREND": 0.65,
    "RANGE_GRID": 0.20,
    "FUNDING_ARB": 0.00,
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
    # T3g live-parity parameters (default off to preserve legacy V2.0 tests)
    spot_slow_e300: bool = False
    fut_max_positions: int = 2
    fut_max_gross_mult: float = 1.80
    fut_pullback_atr: float = 0.0
    fut_pullback_ttl_bars: int = 6
    fut_tp1_atr: float = 0.0
    fut_stag_bars: int = 0
    fut_stag_min_atr: float = 1.2
    grid_maker_entry: bool = False
    grid_maker_ttl_bars: int = 3
    grid_trend_guard: bool = False
    # V2.2 / V2.3 Alpha & causal execution upgrades
    fut_corr_dedup_max: float = 1.0
    fut_corr_lookback: int = 42
    fut_vol_parity: bool = False
    fut_funding_crowd_strength: float = 0.0
    fut_funding_crowd_thresh: float = 0.25
    fut_drift_cancel_atr: float = 0.0
    fut_waterfall_imm: bool = False
    fut_waterfall_body_atr: float = 1.2
    fut_waterfall_vol_mult: float = 1.5
    grid_classic_enabled: bool = True
    xs_ls_enabled: bool = False
    xs_ls_vol_neutral: bool = False
    xs_ls_blend_7d14d: bool = False
    xs_ls_notional_frac: float = 0.20
    xs_ls_min_spread: float = 0.12
    xs_ls_hold_bars: int = 18
    xs_ls_stop_atr: float = 2.5

    @classmethod
    def t3g(cls, **overrides: Any) -> V2Params:
        """Return legacy T3g V2.1/V2.2 parameter preset."""
        base: dict[str, Any] = {
            "spot_atr_mult": 5.0,
            "spot_slow_e300": True,
            "fut_max_positions": 3,
            "fut_max_gross_mult": 2.00,
            "fut_pullback_atr": 1.0,
            "fut_pullback_ttl_bars": 6,
            "fut_tp1_atr": 6.0,
            "fut_stag_bars": 36,
            "fut_stag_min_atr": 1.2,
            "grid_maker_entry": True,
            "grid_maker_ttl_bars": 3,
            "grid_trend_guard": True,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def v23(cls, **overrides: Any) -> V2Params:
        """Return strict-causal 6-phase validated V2.3 live-parity preset.

        Upgrades over T3g:
        - 4H live-parity scanning (`fut_rebal_bars=1`), `0.70*ATR` pullback + `2.0*ATR` drift-cancel
        - Trend-aligned Donchian-20 expansion immediate breakout (`fut_waterfall_imm=True`)
        - Inverse-vol slot sizing (`fut_vol_parity=True`, `fut_max_gross_mult=1.65`)
        - Disables bleeding classic RSI grid (`grid_classic_enabled=False`) in favor of
          vol-neutral 7d/14d blended market-neutral `XS_LS_V2` pair (`20%` sleeve).
        """
        base: dict[str, Any] = {
            "spot_atr_mult": 5.0,
            "spot_slow_e300": True,
            "fut_rebal_bars": 1,
            "fut_max_positions": 3,
            "fut_max_gross_mult": 1.65,
            "fut_pullback_atr": 0.70,
            "fut_pullback_ttl_bars": 6,
            "fut_drift_cancel_atr": 2.0,
            "fut_waterfall_imm": True,
            "fut_waterfall_body_atr": 1.2,
            "fut_waterfall_vol_mult": 1.5,
            "fut_vol_parity": True,
            "fut_funding_crowd_strength": 0.35,
            "fut_funding_crowd_thresh": 0.25,
            "fut_tp1_atr": 6.0,
            "fut_stag_bars": 36,
            "fut_stag_min_atr": 1.2,
            "grid_classic_enabled": False,
            "grid_maker_entry": True,
            "grid_maker_ttl_bars": 3,
            "grid_trend_guard": True,
            "xs_ls_enabled": True,
            "xs_ls_vol_neutral": True,
            "xs_ls_blend_7d14d": True,
            "xs_ls_notional_frac": 0.55,
            "xs_ls_min_spread": 0.14,
            "xs_ls_hold_bars": 18,
            "xs_ls_stop_atr": 3.0,
        }
        base.update(overrides)
        return cls(**base)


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
    entry_atr: float = 0.0
    tp1_done: bool = False


@dataclass
class _PendingFutOrder:
    symbol: str
    side: int
    notional: float
    limit_price: float
    created_bar: int
    expires_bar: int
    signal_atr: float
    signal_ema60: float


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
class _PendingGridOrder:
    symbol: str
    side: int
    notional: float
    limit_price: float
    created_bar: int
    expires_bar: int
    signal_atr: float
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
    """Precompute strictly causal technical indicators across all symbols."""
    ind: dict[str, dict[str, list[float | None]]] = {}
    for sym, d in aligned_klines.items():
        closes = d["close"]
        highs = d["high"]
        lows = d["low"]
        vols = d.get("volume") or [0.0] * len(closes)
        n = len(closes)
        don_hi20: list[float | None] = [None] * n
        don_lo20: list[float | None] = [None] * n
        vol_ratio20: list[float | None] = [None] * n
        for i in range(20, n):
            # Strictly prior 20 bars [i-20 .. i-1] so breakout test at bar i is zero-lookahead
            don_hi20[i] = max(highs[i - 20 : i])
            don_lo20[i] = min(lows[i - 20 : i])
            avg_v = sum(vols[i - 20 : i]) / 20.0
            vol_ratio20[i] = (vols[i] / avg_v) if avg_v > 0 else 1.0
        ind[sym] = {
            "ema20": ema(closes, 20),
            "ema60": ema(closes, 60),
            "ema120": ema(closes, 120),
            "ema300": ema(closes, 300),
            "atr": atr(highs, lows, closes, 14),
            "adx": adx(highs, lows, closes, 14),
            "rsi": rsi(closes, 14),
            "vol": realized_vol(closes, 84),
            "don_hi20": don_hi20,
            "don_lo20": don_lo20,
            "vol_ratio20": vol_ratio20,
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
            e300 = ind[sym]["ema300"][bar]
            cur_atr = ind[sym]["atr"][bar]
            exit_ma = e300 if self.p.spot_slow_e300 else e120

            if l <= pos.stop_price:
                self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS")
            elif exit_ma is not None and c < exit_ma:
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
            if (c > e60 and e60 > e300 and c > e300) if self.p.spot_slow_e300 else (c > e60 and e60 > e120 and c > e300):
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
        self.maker_fee = PERP_MAKER_FEE_RATE * params.fee_multiplier
        self.slip = SLIPPAGE_RATE * params.slip_multiplier
        self.universe = params.fut_universe if params.fut_universe is not None else FUTURES_TREND_UNIVERSE
        self.rebalance_net = 0.0
        self.positions: dict[str, _FutPos] = {}
        self.pending_orders: dict[str, _PendingFutOrder] = {}
        self.trades: list[V2TradeRecord] = []
        self.fees_paid = 0.0
        self.funding_net = 0.0
        self.funding_7d_ann_by_sym: dict[str, float] = {}
        self.pending_created_count: int = 0
        self.pending_filled_count: int = 0
        self.pending_expired_count: int = 0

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
        cf = -pos.side * pos.qty * klines[sym]["open"][bar] * rate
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

    def _partial_close_tp1(
        self, sym: str, fill_px: float, bar: int, ts: int, timestamps: list[int]
    ) -> None:
        pos = self.positions[sym]
        close_qty = pos.qty * 0.5
        if close_qty <= 0:
            return
        raw_pnl = pos.side * close_qty * (fill_px - pos.entry_price)
        fee = close_qty * fill_px * self.maker_fee
        self.cash += raw_pnl - fee
        self.fees_paid += fee
        half_entry_fee = pos.entry_fee * 0.5
        pos.qty -= close_qty
        pos.entry_fee -= half_entry_fee
        pos.tp1_done = True
        # Move stop to breakeven (+ tiny fee buffer)
        if pos.side == 1:
            pos.stop_price = max(pos.stop_price, pos.entry_price * 1.001)
        else:
            pos.stop_price = min(pos.stop_price, pos.entry_price * 0.999)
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
                notional=close_qty * pos.entry_price,
                pnl_usdt=raw_pnl - half_entry_fee - fee,
                fees_usdt=half_entry_fee + fee,
                exit_reason="TP1_PARTIAL",
            )
        )

    def _fill_pending_orders_intrabar(
        self,
        bar: int,
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> set[str]:
        """Strictly causal intrabar fill of resting pullback limits; returns symbols filled on `bar`."""
        if not self.pending_orders:
            return set()
        filled_now: set[str] = set()
        for sym in list(self.pending_orders.keys()):
            po = self.pending_orders[sym]
            if bar <= po.created_bar:
                continue
            if bar > po.expires_bar or sym in self.positions:
                self.pending_orders.pop(sym, None)
                self.pending_expired_count += 1
                continue
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            o = klines[sym]["open"][bar]
            c = klines[sym]["close"][bar]
            e20 = ind[sym]["ema20"][bar]
            e60 = ind[sym]["ema60"][bar]

            # CAUSAL ORDER: a resting limit order sits on the exchange orderbook during bar `bar`.
            # Check intrabar touch FIRST; never use bar-end close/EMA to retroactively cancel a touched order!
            touched = (l <= po.limit_price) if po.side == 1 else (h >= po.limit_price)
            if not touched:
                # Only if untouched during the entire bar, cancel at bar close if trend flipped or market drifted away.
                if e20 is not None and e60 is not None:
                    if (po.side == 1 and c < e60 and e20 < e60) or (po.side == -1 and c > e60 and e20 > e60):
                        self.pending_orders.pop(sym, None)
                        self.pending_expired_count += 1
                        continue
                if self.p.fut_drift_cancel_atr > 0.0:
                    bar_atr = ind[sym]["atr"][bar] or po.signal_atr
                    if bar_atr and is_pending_order_drifted(
                        po.side, po.limit_price, c, float(bar_atr), max_drift_atr=self.p.fut_drift_cancel_atr
                    ):
                        self.pending_orders.pop(sym, None)
                        self.pending_expired_count += 1
                continue

            self.pending_orders.pop(sym, None)
            if len(self.positions) >= self.p.fut_max_positions:
                self.pending_expired_count += 1
                continue
            fill_px = min(o, po.limit_price) if po.side == 1 else max(o, po.limit_price)
            fee = po.notional * self.maker_fee
            if fee >= self.cash:
                continue
            qty = po.notional / fill_px
            self.cash -= fee
            self.fees_paid += fee
            self.pending_filled_count += 1
            # CAUSAL INDICATORS: at intrabar fill time, only bar-1 (or signal-time) ATR/EMA60 are known!
            prev_atr = ind[sym]["atr"][bar - 1] if bar > 0 else None
            prev_e60 = ind[sym]["ema60"][bar - 1] if bar > 0 else None
            cur_atr = prev_atr or po.signal_atr
            cur_e60 = prev_e60 if prev_e60 is not None else po.signal_ema60
            stop_px = compute_fut_initial_stop(
                po.side,
                fill_px,
                float(cur_atr),
                ema60=float(cur_e60) if cur_e60 else None,
                init_atr=self.p.fut_init_atr,
                ema60_floor_atr=self.p.fut_ema60_floor_atr,
            )
            if po.side == 1:
                stop_px = max(stop_px, fill_px * 0.85)
            else:
                stop_px = min(stop_px, fill_px * 1.15)
            # CAUSAL MFE INIT: never assume bar's favorable extreme (h for long, l for short) occurred after fill.
            self.positions[sym] = _FutPos(
                symbol=sym,
                side=po.side,
                qty=qty,
                entry_price=fill_px,
                entry_bar=bar,
                entry_fee=fee,
                stop_price=stop_px,
                highest_high=max(fill_px, c),
                lowest_low=min(fill_px, c),
                entry_atr=float(cur_atr),
                tp1_done=False,
            )
            filled_now.add(sym)
        return filled_now

    def step_intrabar(
        self,
        bar: int,
        timestamps: list[int],
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        filled_now = self._fill_pending_orders_intrabar(bar, klines, ind)
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            o = klines[sym]["open"][bar]
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            c = klines[sym]["close"][bar]
            e20 = ind[sym]["ema20"][bar]
            e60 = ind[sym]["ema60"][bar]
            cur_atr = ind[sym]["atr"][bar]
            just_filled = sym in filled_now

            if pos.side == 1:
                if l <= pos.stop_price:
                    self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS")
                elif e20 is not None and e60 is not None and c < e60 and e20 < e60:
                    self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "TREND_FLIP")
                elif not just_filled:
                    pos.highest_high = max(pos.highest_high, h)
                    ref_atr = pos.entry_atr if pos.entry_atr > 0 else (float(cur_atr) if cur_atr is not None else 0.0)
                    # TP1 50% lock + BE stop
                    if self.p.fut_tp1_atr > 0 and (not pos.tp1_done) and ref_atr > 0:
                        tp1_px = pos.entry_price + self.p.fut_tp1_atr * ref_atr
                        if h >= tp1_px:
                            self._partial_close_tp1(sym, max(o, tp1_px), bar, timestamps[bar], timestamps)
                    # Stag36 stagnation time-stop
                    if self.p.fut_stag_bars > 0 and (bar - pos.entry_bar) >= self.p.fut_stag_bars and ref_atr > 0:
                        mfe = pos.highest_high - pos.entry_price
                        if mfe < self.p.fut_stag_min_atr * ref_atr:
                            self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STAGNATION_EXIT")
                            continue
                    if cur_atr is not None:
                        fav_move = pos.highest_high - pos.entry_price
                        if fav_move >= self.p.fut_trail_delay_atr * cur_atr:
                            pos.stop_price = max(pos.stop_price, pos.highest_high - self.p.fut_trail_atr * cur_atr)
            else:
                if h >= pos.stop_price:
                    self._close_pos(sym, max(o, pos.stop_price) * (1.0 + self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS")
                elif e20 is not None and e60 is not None and c > e60 and e20 > e60:
                    self._close_pos(sym, c * (1.0 + self.slip), bar, timestamps[bar], timestamps, "TREND_FLIP")
                elif not just_filled:
                    pos.lowest_low = min(pos.lowest_low, l)
                    ref_atr = pos.entry_atr if pos.entry_atr > 0 else (float(cur_atr) if cur_atr is not None else 0.0)
                    if self.p.fut_tp1_atr > 0 and (not pos.tp1_done) and ref_atr > 0:
                        tp1_px = pos.entry_price - self.p.fut_tp1_atr * ref_atr
                        if l <= tp1_px:
                            self._partial_close_tp1(sym, min(o, tp1_px), bar, timestamps[bar], timestamps)
                    if self.p.fut_stag_bars > 0 and (bar - pos.entry_bar) >= self.p.fut_stag_bars and ref_atr > 0:
                        mfe = pos.entry_price - pos.lowest_low
                        if mfe < self.p.fut_stag_min_atr * ref_atr:
                            self._close_pos(sym, c * (1.0 + self.slip), bar, timestamps[bar], timestamps, "STAGNATION_EXIT")
                            continue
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
        max_slots = self.p.fut_max_positions
        active_slots = len(self.positions) + len(self.pending_orders)
        if bar >= n_bars - 1 or (bar - start_bar) % self.p.fut_rebal_bars != 0 or active_slots >= max_slots:
            return
        btc_c = klines["BTCUSDT"]["close"][bar]
        btc_e60 = ind["BTCUSDT"]["ema60"][bar]
        if btc_e60 is None:
            return
        btc_snap = {"close": btc_c, "ema60": btc_e60}

        cands: list[tuple[float, int, str]] = []
        for sym in self.universe:
            if sym not in klines or sym in self.positions or sym in self.pending_orders:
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
            snap = {
                "close": c,
                "ema20": e20,
                "ema60": e60,
                "ema300": e300,
                "adx": dx,
                "vol": vol,
                "ret_14d": ret14,
                "funding_7d_ann": self.funding_7d_ann_by_sym.get(sym, 0.0),
            }
            scored = score_futures_trend_candidate(
                sym,
                snap,
                btc_snap,
                adx_min=self.p.fut_adx_min,
                ret14_min=self.p.fut_ret14_min,
                funding_crowd_strength=self.p.fut_funding_crowd_strength,
                funding_crowd_thresh=self.p.fut_funding_crowd_thresh,
            )
            if scored is not None:
                cands.append((scored[0], scored[1], sym))

        cands.sort(reverse=True)
        if self.p.fut_corr_dedup_max < 1.0 and cands:
            lb = max(self.p.fut_corr_lookback, 12)
            rets_map: dict[str, list[float]] = {}
            all_syms = set(self.positions.keys()) | set(self.pending_orders.keys()) | {s for _, _, s in cands}
            for s in all_syms:
                cs = klines[s]["close"]
                lo = max(1, bar - lb)
                rets_map[s] = [(cs[k] / cs[k - 1]) - 1.0 for k in range(lo, bar + 1) if cs[k - 1] > 0]
            active_syms = list(self.positions.keys()) + list(self.pending_orders.keys())
            cands = filter_candidates_by_correlation(
                cands,
                active_syms,
                rets_map,
                max_corr=self.p.fut_corr_dedup_max,
                max_picks=max_slots - active_slots,
            )

        for _, side, sym in cands:
            if len(self.positions) + len(self.pending_orders) >= max_slots:
                break
            sl_eq = self.equity(bar, klines)
            if sl_eq <= 10.0:
                break
            c = klines[sym]["close"][bar]
            cur_atr = ind[sym]["atr"][bar]
            vol = ind[sym]["vol"][bar]
            e60 = ind[sym]["ema60"][bar]
            assert cur_atr is not None and vol is not None
            if self.p.fut_vol_parity:
                base_notional = sl_eq * (self.p.fut_max_gross_mult / max(max_slots, 1)) * 0.85 * scale_factor
                notional = compute_vol_scaled_slot_notional(base_notional, vol, target_vol_ann=0.65)
            else:
                raw_frac = min(0.70, max(0.35, 0.55 * (0.60 / max(vol, 0.30))))
                notional = sl_eq * raw_frac * scale_factor
            pend_notional = sum(po.notional for po in self.pending_orders.values())
            max_add_notional = max(sl_eq * self.p.fut_max_gross_mult - self.open_notional(bar, klines) - pend_notional, 0.0)
            notional = min(notional, max_add_notional)
            if notional < PERP_MIN_NOTIONAL.get(sym, 10.0):
                continue

            if self.p.fut_pullback_atr > 0.0:
                bypass_waterfall = False
                if self.p.fut_waterfall_imm:
                    wf_snap = {
                        "open": klines[sym]["open"][bar],
                        "close": c,
                        "atr": cur_atr,
                        "don_hi20": (ind[sym].get("don_hi20") or [None] * n_bars)[bar],
                        "don_lo20": (ind[sym].get("don_lo20") or [None] * n_bars)[bar],
                        "vol_ratio20": (ind[sym].get("vol_ratio20") or [1.0] * n_bars)[bar],
                    }
                    bypass_waterfall = is_futures_waterfall_breakout(
                        side,
                        wf_snap,
                        body_atr_mult=self.p.fut_waterfall_body_atr,
                        vol_ratio_min=self.p.fut_waterfall_vol_mult,
                    )
                if not bypass_waterfall:
                    limit_px = compute_fut_pullback_limit(side, c, cur_atr, atr_mult=self.p.fut_pullback_atr)
                    self.pending_orders[sym] = _PendingFutOrder(
                        symbol=sym,
                        side=side,
                        notional=notional,
                        limit_price=limit_px,
                        created_bar=bar,
                        expires_bar=bar + self.p.fut_pullback_ttl_bars,
                        signal_atr=cur_atr,
                        signal_ema60=float(e60) if e60 is not None else c,
                    )
                    self.pending_created_count += 1
                    continue

            ep = c * (1.0 + self.slip * side)
            qty = notional / ep
            fee = notional * self.perp_fee
            if fee >= self.cash:
                continue
            self.cash -= fee
            self.fees_paid += fee
            stop_px = compute_fut_initial_stop(
                side,
                ep,
                cur_atr,
                ema60=e60 if (e60 is not None and self.p.fut_ema60_floor_atr > 0) else None,
                init_atr=self.p.fut_init_atr,
                ema60_floor_atr=self.p.fut_ema60_floor_atr,
            )
            if side == 1:
                stop_px = max(stop_px, ep * 0.85)
            else:
                stop_px = min(stop_px, ep * 1.15)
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
                entry_atr=cur_atr,
                tp1_done=False,
            )

    def liquidate_all(
        self, bar: int, timestamps: list[int], klines: dict[str, dict[str, list[float]]], reason: str
    ) -> None:
        self.pending_orders.clear()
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
        self.pending_orders: dict[str, _PendingGridOrder] = {}
        self.xs_positions: dict[str, _RangePos] = {}
        self.trades: list[V2TradeRecord] = []
        self.fees_paid = 0.0
        self.funding_net = 0.0

    def open_notional(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(p.qty * klines[s]["close"][bar] for s, p in self.positions.items()) + sum(
            p.qty * klines[s]["close"][bar] for s, p in self.xs_positions.items()
        )

    def unrealized(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return sum(
            p.side * p.qty * (klines[s]["close"][bar] - p.entry_price)
            for s, p in self.positions.items()
        ) + sum(
            p.side * p.qty * (klines[s]["close"][bar] - p.entry_price)
            for s, p in self.xs_positions.items()
        )

    def equity(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return max(self.cash + self.unrealized(bar, klines), 0.0)

    def min_cash_reserve(self, bar: int, klines: dict[str, dict[str, list[float]]]) -> float:
        return 0.55 * self.open_notional(bar, klines) - self.unrealized(bar, klines)

    def settle_funding(self, sym: str, rate: float, bar: int, klines: dict[str, dict[str, list[float]]]) -> None:
        for pdict in (self.positions, self.xs_positions):
            pos = pdict.get(sym)
            if pos is None:
                continue
            cf = -pos.side * pos.qty * klines[sym]["open"][bar] * rate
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
        pdict: dict[str, _RangePos] | None = None,
    ) -> None:
        target_dict = self.positions if pdict is None else pdict
        pos = target_dict.pop(sym)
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

    def _fill_pending_grid_intrabar(
        self,
        bar: int,
        klines: dict[str, dict[str, list[float]]],
    ) -> set[str]:
        """Fill resting grid limit orders and return symbols filled on `bar`."""
        if not self.pending_orders:
            return set()
        filled_now: set[str] = set()
        for sym in list(self.pending_orders.keys()):
            po = self.pending_orders[sym]
            if bar <= po.created_bar:
                continue
            if bar > po.expires_bar or sym in self.positions:
                self.pending_orders.pop(sym, None)
                continue
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            o = klines[sym]["open"][bar]
            touched = (l <= po.limit_price) if po.side == 1 else (h >= po.limit_price)
            if not touched:
                continue
            self.pending_orders.pop(sym, None)
            if len(self.positions) >= 2:
                continue
            ep = min(o, po.limit_price) if po.side == 1 else max(o, po.limit_price)
            fee = po.notional * self.maker_fee
            if fee >= self.cash:
                continue
            qty = po.notional / ep
            stop_px = max(ep - self.p.grid_atr_stop * po.signal_atr, ep * 0.85) if po.side == 1 else ep + self.p.grid_atr_stop * po.signal_atr
            self.cash -= fee
            self.fees_paid += fee
            self.positions[sym] = _RangePos(
                symbol=sym,
                side=po.side,
                qty=qty,
                entry_price=ep,
                entry_bar=bar,
                entry_fee=fee,
                stop_price=stop_px,
                tp_price=po.tp_price,
            )
            filled_now.add(sym)
        return filled_now

    def step_intrabar(
        self,
        bar: int,
        timestamps: list[int],
        klines: dict[str, dict[str, list[float]]],
    ) -> None:
        filled_now = self._fill_pending_grid_intrabar(bar, klines)
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            o = klines[sym]["open"][bar]
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            c = klines[sym]["close"][bar]
            just_filled = sym in filled_now

            # Strict conservative order: STOP_LOSS checked BEFORE TAKE_PROFIT,
            # and never allow same-bar TAKE_PROFIT on the limit-fill bar (unknown H/L sequence).
            if pos.side == 1:
                if l <= pos.stop_price:
                    self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS", False)
                elif (not just_filled) and h >= pos.tp_price:
                    self._close_pos(sym, max(o, pos.tp_price), bar, timestamps[bar], timestamps, "TAKE_PROFIT", True)
                elif bar - pos.entry_bar >= 36:
                    self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "TIME_STOP", False)
            else:
                if h >= pos.stop_price:
                    self._close_pos(sym, max(o, pos.stop_price) * (1.0 + self.slip), bar, timestamps[bar], timestamps, "STOP_LOSS", False)
                elif (not just_filled) and l <= pos.tp_price:
                    self._close_pos(sym, min(o, pos.tp_price), bar, timestamps[bar], timestamps, "TAKE_PROFIT", True)
                elif bar - pos.entry_bar >= 36:
                    self._close_pos(sym, c * (1.0 + self.slip), bar, timestamps[bar], timestamps, "TIME_STOP", False)

        # Manage Cross-Sectional L/S positions (stop loss or scheduled rebalance hold horizon)
        for sym in list(self.xs_positions.keys()):
            pos = self.xs_positions[sym]
            o = klines[sym]["open"][bar]
            h = klines[sym]["high"][bar]
            l = klines[sym]["low"][bar]
            c = klines[sym]["close"][bar]
            if pos.side == 1:
                if l <= pos.stop_price:
                    self._close_pos(sym, min(o, pos.stop_price) * (1.0 - self.slip), bar, timestamps[bar], timestamps, "XS_STOP", False, self.xs_positions)
                elif bar - pos.entry_bar >= self.p.xs_ls_hold_bars:
                    self._close_pos(sym, c * (1.0 - self.slip), bar, timestamps[bar], timestamps, "XS_REBAL", False, self.xs_positions)
            else:
                if h >= pos.stop_price:
                    self._close_pos(sym, max(o, pos.stop_price) * (1.0 + self.slip), bar, timestamps[bar], timestamps, "XS_STOP", False, self.xs_positions)
                elif bar - pos.entry_bar >= self.p.xs_ls_hold_bars:
                    self._close_pos(sym, c * (1.0 + self.slip), bar, timestamps[bar], timestamps, "XS_REBAL", False, self.xs_positions)

    def step_signals(
        self,
        bar: int,
        n_bars: int,
        scale_factor: float,
        klines: dict[str, dict[str, list[float]]],
        ind: dict[str, dict[str, list[float | None]]],
    ) -> None:
        if bar >= n_bars - 6:
            return
        sl_eq = self.equity(bar, klines)
        if sl_eq <= 10.0:
            return

        # Cross-Sectional Long/Short relative-strength engine when idle (V2.2 equal-weight or V2.3 vol-neutral)
        if self.p.xs_ls_enabled and not self.xs_positions and (bar % 6 == 0):
            snaps_xs: dict[str, dict[str, Any]] = {}
            for sym in self.universe:
                if sym not in klines or sym in self.positions or sym in self.pending_orders:
                    continue
                c = klines[sym]["close"][bar]
                e60 = ind[sym]["ema60"][bar]
                vol = ind[sym]["vol"][bar]
                cur_atr = ind[sym]["atr"][bar]
                prev_c14 = klines[sym]["close"][bar - 84]
                prev_c7 = klines[sym]["close"][bar - 42] if bar >= 42 else prev_c14
                if None in (e60, vol, cur_atr) or prev_c14 <= 0 or prev_c7 <= 0:
                    continue
                snaps_xs[sym] = {
                    "close": c,
                    "ema60": e60,
                    "vol": vol,
                    "atr": cur_atr,
                    "ret_14d": (c / prev_c14) - 1.0,
                    "ret_7d": (c / prev_c7) - 1.0,
                }
            if self.p.xs_ls_vol_neutral or self.p.xs_ls_blend_7d14d:
                pair_v23 = select_vol_neutral_xs_ls_pair(
                    snaps_xs,
                    list(snaps_xs.keys()),
                    min_score_spread=self.p.xs_ls_min_spread,
                    blend_7d_14d=self.p.xs_ls_blend_7d14d,
                    vol_neutral=self.p.xs_ls_vol_neutral,
                )
                if pair_v23 is not None:
                    l_sym, s_sym, _, w_l, w_s = pair_v23
                    tot_pair_not = sl_eq * (2.0 * self.p.xs_ls_notional_frac) * scale_factor
                    n_l = tot_pair_not * w_l
                    n_s = tot_pair_not * w_s
                    if (
                        n_l >= PERP_MIN_NOTIONAL.get(l_sym, 10.0)
                        and n_s >= PERP_MIN_NOTIONAL.get(s_sym, 10.0)
                        and (self.open_notional(bar, klines) + n_l + n_s) <= sl_eq * 1.60
                    ):
                        for sym_leg, side_leg, leg_n in ((l_sym, 1, n_l), (s_sym, -1, n_s)):
                            c_leg = klines[sym_leg]["close"][bar]
                            atr_leg = float(ind[sym_leg]["atr"][bar] or c_leg * 0.03)
                            ep = c_leg * (1.0 + self.slip * side_leg)
                            fee = leg_n * self.perp_fee
                            if fee >= self.cash:
                                continue
                            self.cash -= fee
                            self.fees_paid += fee
                            stop_px = (
                                max(ep - self.p.xs_ls_stop_atr * atr_leg, ep * 0.88)
                                if side_leg == 1
                                else ep + self.p.xs_ls_stop_atr * atr_leg
                            )
                            self.xs_positions[sym_leg] = _RangePos(
                                symbol=sym_leg,
                                side=side_leg,
                                qty=leg_n / ep,
                                entry_price=ep,
                                entry_bar=bar,
                                entry_fee=fee,
                                stop_price=stop_px,
                                tp_price=ep,
                            )
            else:
                pair = select_cross_sectional_ls_pair(
                    snaps_xs,
                    list(snaps_xs.keys()),
                    min_score_spread=self.p.xs_ls_min_spread,
                )
                if pair is not None:
                    l_sym, s_sym, _ = pair
                    leg_notional = sl_eq * self.p.xs_ls_notional_frac * scale_factor
                    if (
                        leg_notional >= PERP_MIN_NOTIONAL.get(l_sym, 10.0)
                        and leg_notional >= PERP_MIN_NOTIONAL.get(s_sym, 10.0)
                        and (self.open_notional(bar, klines) + 2.0 * leg_notional) <= sl_eq * 1.60
                    ):
                        for sym_leg, side_leg in ((l_sym, 1), (s_sym, -1)):
                            c_leg = klines[sym_leg]["close"][bar]
                            atr_leg = float(ind[sym_leg]["atr"][bar] or c_leg * 0.03)
                            ep = c_leg * (1.0 + self.slip * side_leg)
                            fee = leg_notional * self.perp_fee
                            if fee >= self.cash:
                                continue
                            self.cash -= fee
                            self.fees_paid += fee
                            stop_px = (
                                max(ep - self.p.xs_ls_stop_atr * atr_leg, ep * 0.88)
                                if side_leg == 1
                                else ep + self.p.xs_ls_stop_atr * atr_leg
                            )
                            self.xs_positions[sym_leg] = _RangePos(
                                symbol=sym_leg,
                                side=side_leg,
                                qty=leg_notional / ep,
                                entry_price=ep,
                                entry_bar=bar,
                                entry_fee=fee,
                                stop_price=stop_px,
                                tp_price=ep,
                            )

        if not self.p.grid_classic_enabled:
            return
        if len(self.positions) + len(self.pending_orders) >= 2:
            return
        btc_dx = ind["BTCUSDT"]["adx"][bar]
        if btc_dx is None or btc_dx >= self.p.grid_btc_adx_max:
            return
        btc_e60 = ind["BTCUSDT"]["ema60"][bar]
        btc_e300 = ind["BTCUSDT"]["ema300"][bar]
        btc_snap = {
            "close": klines["BTCUSDT"]["close"][bar],
            "ema60": btc_e60 if btc_e60 is not None else klines["BTCUSDT"]["close"][bar],
            "ema300": btc_e300 if btc_e300 is not None else klines["BTCUSDT"]["close"][bar],
        }

        for sym in self.universe:
            if sym not in klines or sym in self.positions or sym in self.pending_orders or sym in self.xs_positions or (len(self.positions) + len(self.pending_orders)) >= 2:
                continue
            dx = ind[sym]["adx"][bar]
            cur_rsi = ind[sym]["rsi"][bar]
            e20 = ind[sym]["ema20"][bar]
            e60 = ind[sym]["ema60"][bar]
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
            if self.p.grid_trend_guard:
                coin_snap = {"close": c, "ema60": e60 if e60 is not None else c, "ema300": e300}
                if not grid_trend_guard_allows(side, coin_snap, btc_snap):
                    continue

            notional = sl_eq * 0.50 * scale_factor
            min_not = PERP_MIN_NOTIONAL.get(sym, 10.0)
            if notional < min_not:
                if sym == "ETHUSDT" and sl_eq >= 30.0 and self.open_notional(bar, klines) + 20.5 <= sl_eq * 1.30:
                    notional = 20.5
                else:
                    continue

            if self.p.grid_maker_entry:
                limit_px = c * (1.0 - 0.0015) if side == 1 else c * (1.0 + 0.0015)
                if (side == 1 and e20 <= limit_px * 1.003) or (side == -1 and e20 >= limit_px * 0.997):
                    continue
                self.pending_orders[sym] = _PendingGridOrder(
                    symbol=sym,
                    side=side,
                    notional=notional,
                    limit_price=limit_px,
                    created_bar=bar,
                    expires_bar=bar + self.p.grid_maker_ttl_bars,
                    signal_atr=cur_atr,
                    tp_price=e20,
                )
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
        self.pending_orders.clear()
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            fill = klines[sym]["close"][bar] * (1.0 - self.slip * pos.side)
            self._close_pos(sym, fill, bar, timestamps[bar], timestamps, reason, False)
        for sym in list(self.xs_positions.keys()):
            pos = self.xs_positions[sym]
            fill = klines[sym]["close"][bar] * (1.0 - self.slip * pos.side)
            self._close_pos(sym, fill, bar, timestamps[bar], timestamps, reason, False, self.xs_positions)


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
        cf = self.arb_pos.qty * klines[sym]["open"][bar] * rate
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
    precomputed_ind: dict[str, dict[str, list[float | None]]] | None = None,
) -> V2BacktestResult:
    """Internal unified runner supporting both full 4-sleeve portfolio and single-sleeve runs."""
    n_bars = len(timestamps)
    if start_bar >= n_bars - 10:
        raise ValueError(f"Insufficient bars ({n_bars}) for start_bar={start_bar}")

    p = params or V2Params()
    ind = precomputed_ind if precomputed_ind is not None else precompute_indicators(aligned_klines)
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

        # 1. Chronological order: funding timestamps <= bar open_time occur at bar open,
        #    BEFORE intrabar price action [open_time, open_time + 4h).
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
            if p.fut_funding_crowd_strength > 0.0 and ptr > 0:
                recent_f = [r for _, r in events[max(0, ptr - 21) : ptr]]
                if recent_f:
                    fut_sl.funding_7d_ann_by_sym[sym] = (sum(recent_f) / len(recent_f)) * FUNDING_PERIODS_PER_YEAR

        if i > start_bar:
            if weights["SPOT_CORE"] > 0:
                spot_sl.step_intrabar(i, timestamps, aligned_klines, ind)
            if weights["FUTURES_TREND"] > 0:
                fut_sl.step_intrabar(i, timestamps, aligned_klines, ind)
            if weights["RANGE_GRID"] > 0:
                rng_sl.step_intrabar(i, timestamps, aligned_klines)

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
    precomputed_ind: dict[str, dict[str, list[float | None]]] | None = None,
) -> V2BacktestResult:
    w = dict(weights or DEFAULT_SLEEVE_WEIGHTS)
    if abs(sum(w.values()) - 1.0) > 1e-6:
        raise ValueError(f"Sleeve weights must sum to 1.0, got {sum(w.values())}")
    return _run_v2_engine(name, label, timestamps, aligned_klines, funding_by_symbol, w, start_bar, initial_capital, True, True, params, precomputed_ind=precomputed_ind)


def run_t3g_portfolio(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    weights: dict[str, float] | None = None,
    start_bar: int = 300,
    initial_capital: float = 250.54,
    name: str = "T3G-PORT",
    label: str = "T3g Live-Parity Portfolio (10/75/15)",
    params: V2Params | None = None,
    precomputed_ind: dict[str, dict[str, list[float | None]]] | None = None,
) -> V2BacktestResult:
    w = dict(weights or T3G_SLEEVE_WEIGHTS)
    p = params if params is not None else V2Params.t3g()
    return run_v2_portfolio(
        timestamps=timestamps,
        aligned_klines=aligned_klines,
        funding_by_symbol=funding_by_symbol,
        weights=w,
        start_bar=start_bar,
        initial_capital=initial_capital,
        name=name,
        label=label,
        params=p,
        precomputed_ind=precomputed_ind,
    )


def run_v23_portfolio(
    timestamps: list[int],
    aligned_klines: dict[str, dict[str, list[float]]],
    funding_by_symbol: dict[str, list[tuple[int, float]]],
    weights: dict[str, float] | None = None,
    start_bar: int = 300,
    initial_capital: float = 250.54,
    name: str = "V23-PORT",
    label: str = "V2.3 Strict-Causal Portfolio (15/65/20 XS_LS_V2)",
    params: V2Params | None = None,
    precomputed_ind: dict[str, dict[str, list[float | None]]] | None = None,
) -> V2BacktestResult:
    w = dict(weights or V23_SLEEVE_WEIGHTS)
    p = params if params is not None else V2Params.v23()
    return run_v2_portfolio(
        timestamps=timestamps,
        aligned_klines=aligned_klines,
        funding_by_symbol=funding_by_symbol,
        weights=w,
        start_bar=start_bar,
        initial_capital=initial_capital,
        name=name,
        label=label,
        params=p,
        precomputed_ind=precomputed_ind,
    )
