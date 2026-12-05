"""Unit tests for V1 & V2 indicators, MIN_NOTIONAL guards, intrabar stops, and 4-sleeve accounting."""

from __future__ import annotations

import math
import sys
import unittest

from config import SYMBOLS
from indicators import adx, atr, ema, max_drawdown, rsi
from portfolio_v2 import (
    DEFAULT_SLEEVE_WEIGHTS,
    V2Params,
    run_sleeve_futures_trend,
    run_sleeve_range_grid,
    run_v2_portfolio,
)
from strategies import StrategyConfig, run_core_satellite


def _make_synthetic_universe(
    n_bars: int = 420,
    crash_at: int | None = None,
    funding_pattern: str = "positive_then_flip",
    trend_dir: str = "up",
) -> tuple[list[int], dict[str, dict[str, list[float]]], dict[str, list[tuple[int, float]]]]:
    base_ts = 1_700_000_000_000
    step_ms = 4 * 3600 * 1000
    timestamps = [base_ts + i * step_ms for i in range(n_bars)]

    aligned: dict[str, dict[str, list[float]]] = {}
    funding: dict[str, list[tuple[int, float]]] = {}

    for idx, sym in enumerate(SYMBOLS):
        opens, highs, lows, closes, vols = [], [], [], [], []
        px = 100.0 + idx * 10.0
        for i in range(n_bars):
            if crash_at is not None and i >= crash_at:
                drift = -0.04 if i == crash_at else -0.002
            elif trend_dir == "down":
                drift = -0.0030 if i >= 220 else 0.0005
            elif trend_dir == "mixed":
                # First up, then chop, then down
                if i < 340:
                    drift = 0.0025
                elif i < 390:
                    drift = 0.012 if i % 2 == 0 else -0.012
                else:
                    drift = -0.004
            else:
                drift = 0.0022 + (0.0003 if sym in ("SOLUSDT", "ETHUSDT") else 0.0)
            o = px
            c = max(o * (1.0 + drift), 1.0)
            h = max(o, c) * 1.006
            l = min(o, c) * (0.88 if crash_at is not None and i == crash_at else 0.994)
            opens.append(o)
            highs.append(h)
            lows.append(l)
            closes.append(c)
            vols.append(1_000_000.0)
            px = c

        aligned[sym] = {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }

        f_list: list[tuple[int, float]] = []
        for i in range(0, n_bars, 2):
            if funding_pattern == "positive_then_flip":
                rate = 0.0004 if (sym == "SOLUSDT" and i < 360) else (-0.0002 if i >= 360 else 0.00005)
            elif funding_pattern == "steady_pos":
                rate = 0.0002
            else:
                rate = 0.00005
            f_list.append((timestamps[i], rate))
        funding[sym] = f_list

    return timestamps, aligned, funding


class BacktestEngineTests(unittest.TestCase):
    def test_indicators_basic_properties(self) -> None:
        vals = [float(i) for i in range(1, 51)]
        e = ema(vals, 10)
        self.assertIsNone(e[8])
        self.assertAlmostEqual(e[9], 5.5, places=6)
        self.assertGreater(e[-1], e[9])

        highs = [v + 2.0 for v in vals]
        lows = [v - 1.0 for v in vals]
        a = atr(highs, lows, vals, 14)
        self.assertIsNotNone(a[-1])
        self.assertGreater(a[-1], 0.0)

        r = rsi(vals, 14)
        self.assertIsNotNone(r[-1])
        self.assertGreater(r[-1], 95.0)

        dx = adx(highs, lows, vals, 14)
        self.assertIsNotNone(dx[-1])
        self.assertGreater(dx[-1], 50.0)

        self.assertAlmostEqual(max_drawdown([100.0, 120.0, 90.0, 110.0]), -0.25, places=6)

    def test_min_notional_prevents_tiny_orders(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(n_bars=380, funding_pattern="flat")
        cfg = StrategyConfig(name="TINY", label="Tiny Capital", max_slots=3, enable_funding_arb=True)
        res = run_core_satellite(
            timestamps, aligned, funding, cfg, start_bar=300, initial_capital=12.0
        )
        self.assertEqual(res.total_trades, 0)
        self.assertAlmostEqual(res.final_equity, 12.0, places=6)

    def test_intrabar_stop_and_circuit_breaker_on_crash(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(n_bars=400, crash_at=330, funding_pattern="flat")
        cfg = StrategyConfig(name="CRASH", label="Crash Guard", max_slots=2, enable_funding_arb=False)
        res = run_core_satellite(
            timestamps, aligned, funding, cfg, start_bar=300, initial_capital=140.0
        )
        self.assertGreater(res.total_trades, 0)
        stop_exits = [t for t in res.trades if t.exit_reason in ("STOP_LOSS", "CIRCUIT_BREAKER", "REGIME_RISK_OFF")]
        self.assertGreater(len(stop_exits), 0)
        self.assertTrue(all(not math.isnan(x) and x > 0 for x in res.equity_curve))

    def test_funding_arb_collects_and_exits_on_flip(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(
            n_bars=400, crash_at=None, funding_pattern="positive_then_flip"
        )
        cfg = StrategyConfig(
            name="ARB",
            label="Arb Only",
            max_slots=1,
            risk_on_alloc=0.0,
            choppy_alloc=0.0,
            risk_off_alloc=0.0,
            enable_funding_arb=True,
            arb_entry_ann_rate=0.18,
            arb_exit_ann_rate=0.06,
        )
        res = run_core_satellite(
            timestamps, aligned, funding, cfg, start_bar=300, initial_capital=140.0
        )
        self.assertGreater(res.arb_trades, 0)
        self.assertGreater(res.arb_funding_pnl, 0.0)
        arb_exits = [t.exit_reason for t in res.trades if t.sleeve == "FUNDING_ARB"]
        self.assertIn("FUNDING_DECAY", arb_exits)

    def test_v2_short_futures_profits_in_downtrend_and_settles_funding(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(
            n_bars=430, crash_at=None, funding_pattern="steady_pos", trend_dir="down"
        )
        res = run_sleeve_futures_trend(
            timestamps, aligned, funding, start_bar=300, initial_capital=140.0
        )
        short_trades = [t for t in res.trades if t.side == "SHORT"]
        self.assertGreater(len(short_trades), 0)
        self.assertGreater(res.final_equity, 140.0)
        self.assertGreater(res.net_funding_usdt, 0.0)

    def test_v2_range_grid_stop_before_tp_priority(self) -> None:
        # Build a range-bound universe that triggers oversold RSI (<30) at bar 320 then has an ambiguous bar
        # hitting BOTH stop_price and tp_price on bar 321 -> must record STOP_LOSS, never TAKE_PROFIT.
        n_bars = 350
        base_ts = 1_700_000_000_000
        step_ms = 4 * 3600 * 1000
        timestamps = [base_ts + i * step_ms for i in range(n_bars)]
        aligned: dict[str, dict[str, list[float]]] = {}
        funding: dict[str, list[tuple[int, float]]] = {}
        for sym in SYMBOLS:
            opens, highs, lows, closes, vols = [], [], [], [], []
            for i in range(n_bars):
                # Flat at 100 up to 313, then sharp oversold dip to 90 at 320 while keeping ADX < 22
                if i < 314:
                    c = 100.0 + (0.2 if i % 2 == 0 else -0.2)
                    o, h, l = c, c + 0.4, c - 0.4
                elif i <= 320:
                    c = 100.0 - (i - 313) * 1.5
                    o, h, l = c + 0.5, c + 0.6, c - 0.3
                elif i == 321 and sym == "ETHUSDT":
                    # Ambiguous bar breaching both SL (low=60) and TP (high=120)
                    o, h, l, c = 90.0, 120.0, 60.0, 95.0
                else:
                    c = 98.0
                    o, h, l = 98.0, 98.5, 97.5
                opens.append(o); highs.append(h); lows.append(l); closes.append(c); vols.append(1e6)
            aligned[sym] = {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}
            funding[sym] = [(timestamps[i], 0.0) for i in range(0, n_bars, 2)]

        res = run_sleeve_range_grid(timestamps, aligned, funding, start_bar=300, initial_capital=140.0)
        eth_trades = [t for t in res.trades if t.symbol == "ETHUSDT"]
        if eth_trades:
            self.assertEqual(eth_trades[0].exit_reason, "STOP_LOSS")

    def test_v2_min_notional_guard_on_tiny_capital(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(
            n_bars=400, crash_at=None, funding_pattern="flat", trend_dir="up"
        )
        res = run_v2_portfolio(
            timestamps, aligned, funding, DEFAULT_SLEEVE_WEIGHTS, start_bar=300, initial_capital=15.0
        )
        self.assertEqual(res.total_trades, 0)
        self.assertAlmostEqual(res.final_equity, 15.0, places=6)
        self.assertTrue(all(x >= 0.0 and not math.isnan(x) for x in res.equity_curve))

    def test_v2_portfolio_accounting_invariants(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(
            n_bars=440, crash_at=None, funding_pattern="positive_then_flip", trend_dir="mixed"
        )
        res = run_v2_portfolio(
            timestamps, aligned, funding, DEFAULT_SLEEVE_WEIGHTS, start_bar=300, initial_capital=140.0
        )
        self.assertTrue(all(not math.isnan(x) and x > 0 for x in res.equity_curve))
        # Exact bar-by-bar invariant: total_equity == sum(sleeve_equities)
        for idx, tot in enumerate(res.equity_curve):
            s_sum = sum(curve[idx] for curve in res.sleeve_curves.values())
            self.assertAlmostEqual(tot, s_sum, places=6)
        # Exact PnL identity: sum(sleeve net_pnl) == final_equity - initial_capital
        sleeve_pnl_sum = sum(ss.net_pnl_usdt for ss in res.sleeve_summaries.values())
        self.assertAlmostEqual(sleeve_pnl_sum, res.final_equity - res.initial_capital, places=5)
        # Trade PnL + funding net must match final equity - initial capital
        trade_pnl_sum = sum(t.pnl_usdt for t in res.trades)
        self.assertAlmostEqual(trade_pnl_sum + res.net_funding_usdt, res.final_equity - res.initial_capital, places=4)

    def test_v2_params_friction_and_custom_universe(self) -> None:
        timestamps, aligned, funding = _make_synthetic_universe(
            n_bars=430, crash_at=None, funding_pattern="steady_pos", trend_dir="down"
        )
        base = run_v2_portfolio(
            timestamps, aligned, funding, DEFAULT_SLEEVE_WEIGHTS, start_bar=300, initial_capital=140.0
        )
        double_fee = run_v2_portfolio(
            timestamps, aligned, funding, DEFAULT_SLEEVE_WEIGHTS, start_bar=300, initial_capital=140.0,
            params=V2Params(fee_multiplier=2.0, slip_multiplier=2.0),
        )
        self.assertGreater(double_fee.total_fees, base.total_fees)
        self.assertLess(double_fee.final_equity, base.final_equity)

        only_ada = run_v2_portfolio(
            timestamps, aligned, funding, DEFAULT_SLEEVE_WEIGHTS, start_bar=300, initial_capital=140.0,
            params=V2Params(spot_universe=(), fut_universe=("ADAUSDT",), grid_universe=(), arb_universe=()),
        )
        self.assertGreater(only_ada.total_trades, 0)
        self.assertTrue(all(t.symbol == "ADAUSDT" for t in only_ada.trades))

    def test_v2_causal_no_crystal_ball_limit_cancel_or_same_bar_phantom_tp(self) -> None:
        """Adversarial zero-lookahead tests for Futures Option-A and Grid Maker limit fills."""
        from portfolio_v2 import (
            _FuturesTrendSleeve,
            _PendingFutOrder,
            _PendingGridOrder,
            _RangeGridSleeve,
        )

        # 1) Futures crystal-ball test: resting BUY limit at 98.0; bar 2 crashes open=100 -> low=90 -> close=91
        #    causing bar-end ema20[2] < ema60[2] and close[2] < ema60[2]. Must FILL first (never magically cancel!),
        #    use causal bar-1 ATR/EMA60 (not bar 2's spiked ATR=20), and exit at a loss on TREND_FLIP/STOP_LOSS.
        ts = [1_700_000_000_000 + i * 14_400_000 for i in range(4)]
        klines = {
            "ETHUSDT": {
                "open": [100.0, 100.0, 100.0, 91.0],
                "high": [101.0, 101.0, 125.0, 92.0],
                "low": [99.0, 99.0, 90.0, 90.0],
                "close": [100.0, 100.0, 91.0, 91.0],
                "volume": [1000.0] * 4,
            }
        }
        ind = {
            "ETHUSDT": {
                "ema20": [100.0, 100.0, 93.0, 92.0],
                "ema60": [98.0, 98.0, 95.0, 94.0],
                "atr": [2.0, 2.0, 20.0, 15.0],
            }
        }
        p = V2Params.t3g()
        fut_sl = _FuturesTrendSleeve(initial_cash=200.0, params=p)
        fut_sl.pending_orders["ETHUSDT"] = _PendingFutOrder(
            symbol="ETHUSDT", side=1, notional=100.0, limit_price=98.0,
            created_bar=1, expires_bar=7, signal_atr=2.0, signal_ema60=98.0,
        )
        fut_sl.step_intrabar(2, ts, klines, ind)
        self.assertEqual(fut_sl.pending_filled_count, 1)
        self.assertEqual(len(fut_sl.trades), 1)
        self.assertIn(fut_sl.trades[0].exit_reason, ("STOP_LOSS", "TREND_FLIP"))
        self.assertLess(fut_sl.trades[0].pnl_usdt, 0.0)

        # 2) Futures same-bar TP1 & bar-end ATR test: resting BUY limit at 98.0; bar 2 has high=130 (> TP1=110)
        #    and low=97 (fills limit), close=99 (still uptrend). Must NOT trigger same-bar TP1_PARTIAL,
        #    and entry_atr must be causal bar-1 ATR=2.0 (not bar 2's future ATR=12.0).
        klines2 = {
            "ETHUSDT": {
                "open": [100.0, 100.0, 100.0, 99.0],
                "high": [101.0, 101.0, 130.0, 100.0],
                "low": [99.0, 99.0, 97.0, 98.0],
                "close": [100.0, 100.0, 99.0, 99.0],
                "volume": [1000.0] * 4,
            }
        }
        ind2 = {
            "ETHUSDT": {
                "ema20": [100.0, 100.0, 100.0, 100.0],
                "ema60": [97.0, 97.0, 97.0, 97.0],
                "atr": [2.0, 2.0, 12.0, 10.0],
            }
        }
        fut_sl2 = _FuturesTrendSleeve(initial_cash=200.0, params=p)
        fut_sl2.pending_orders["ETHUSDT"] = _PendingFutOrder(
            symbol="ETHUSDT", side=1, notional=100.0, limit_price=98.0,
            created_bar=1, expires_bar=7, signal_atr=2.0, signal_ema60=97.0,
        )
        fut_sl2.step_intrabar(2, ts, klines2, ind2)
        self.assertEqual(fut_sl2.pending_filled_count, 1)
        self.assertEqual(len(fut_sl2.trades), 0)  # No phantom same-bar TP1!
        pos = fut_sl2.positions["ETHUSDT"]
        self.assertAlmostEqual(pos.entry_atr, 2.0, places=6)  # Causal bar-1 ATR
        self.assertAlmostEqual(pos.highest_high, 99.0, places=6)  # Uses close=99, not ambiguous high=130
        self.assertFalse(pos.tp1_done)

        # 3) Grid same-bar TP test: resting BUY limit at 95.0, TP at 100.0; bar 2 has high=102 and low=94.
        #    Must fill and stay open (never book instant same-bar TAKE_PROFIT).
        klines3 = {
            "ETHUSDT": {
                "open": [100.0, 100.0, 99.0, 98.0],
                "high": [101.0, 101.0, 102.0, 101.0],
                "low": [99.0, 99.0, 94.0, 97.0],
                "close": [100.0, 100.0, 96.0, 100.5],
                "volume": [1000.0] * 4,
            }
        }
        grid_sl = _RangeGridSleeve(initial_cash=100.0, params=p)
        grid_sl.pending_orders["ETHUSDT"] = _PendingGridOrder(
            symbol="ETHUSDT", side=1, notional=30.0, limit_price=95.0,
            created_bar=1, expires_bar=4, signal_atr=2.0, tp_price=100.0,
        )
        grid_sl.step_intrabar(2, ts, klines3)
        self.assertIn("ETHUSDT", grid_sl.positions)
        self.assertEqual(len(grid_sl.trades), 0)  # No phantom same-bar TP!
        # Next bar (bar 3) reaching high=101 >= tp_price=100 DOES take profit cleanly
        grid_sl.step_intrabar(3, ts, klines3)
        self.assertEqual(len(grid_sl.trades), 1)
        self.assertEqual(grid_sl.trades[0].exit_reason, "TAKE_PROFIT")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    unittest.main(verbosity=2)
