"""Comprehensive offline unit & integration tests for V2.3 strict-causal & strategy upgrades.

Covers:
1. Shared core.signals V2.3 primitives:
   - `is_pending_order_drifted` (runaway market drift-cancel)
   - `is_futures_waterfall_breakout` (Donchian-20 + body/volume expansion)
   - `select_vol_neutral_xs_ls_pair` (7d/14d blend + inverse-volatility leg weights)
2. Live/paper shadow_arena.py V2.3 parity:
   - `DRIFT_EXPIRED` clears stale >=4h runaway orders while preserving fresh <4h orders
   - `WATERFALL_BREAKOUT` bypasses pullback limit for immediate execution on crash/breakout bars
   - `REBALANCE_UPSIZE` clears tiny DEFENSIVE-era pending orders when FUTURES_TREND weight recovers
   - `XS_LS_V2` market-neutral vol-parity pair lifecycle (`_open_xs_ls_pair`, atomic pre-check,
     no TP limit order on exchange, `XS_REBAL` exit after 18 bars)
3. `portfolio_v2.run_v23_portfolio` strict accounting invariants & zero-lookahead execution.
"""

from __future__ import annotations

import unittest

from config import SYMBOLS
from core.signals import (
    is_futures_waterfall_breakout,
    is_pending_order_drifted,
    select_vol_neutral_xs_ls_pair,
)
from portfolio_v2 import V23_SLEEVE_WEIGHTS, V2Params, run_v23_portfolio
from risk_guardian import CommitteeDecision, DEFAULT_WEIGHTS_V21, validate_committee_decision
from shadow_arena import V21PortfolioLedger, compute_market_snapshots


def _base_snapshots() -> dict[str, dict]:
    return {
        s: {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "don_hi20": 105.0,
            "don_lo20": 95.0,
            "vol_ratio20": 1.0,
            "ema20": 100.0,
            "ema60": 100.0,
            "ema120": 100.0,
            "ema300": 100.0,
            "vs_ema60": 0.0,
            "vs_ema300": 0.0,
            "atr": 2.0,
            "atr_pct": 0.02,
            "adx": 20.0,
            "rsi": 50.0,
            "vol": 0.50,
            "ret_24h": 0.0,
            "ret_7d": 0.0,
            "ret_14d": 0.0,
            "funding_events": [],
            "funding_last_6": [],
            "funding_last_ts": 0,
            "funding_7d_ann": 0.0,
            "bar_open_ts": 1_796_000_000_000,
        }
        for s in SYMBOLS
    }


class V23UpgradeTests(unittest.TestCase):
    def test_v23_shared_signal_primitives(self) -> None:
        # 1) Drift detection: SHORT limit at 520, ATR=15 -> drifted when price <= 490 (2.0*ATR below limit)
        self.assertFalse(is_pending_order_drifted(-1, 520.0, 500.0, 15.0, max_drift_atr=2.0))
        self.assertTrue(is_pending_order_drifted(-1, 520.0, 489.0, 15.0, max_drift_atr=2.0))
        # LONG limit at 100, ATR=3 -> drifted when price >= 106
        self.assertFalse(is_pending_order_drifted(1, 100.0, 105.0, 3.0, max_drift_atr=2.0))
        self.assertTrue(is_pending_order_drifted(1, 100.0, 106.5, 3.0, max_drift_atr=2.0))

        # 2) Waterfall Donchian-20 breakout requires BOTH channel break AND body/volume expansion
        calm_break = {"open": 95.5, "close": 94.5, "atr": 2.0, "don_lo20": 95.0, "vol_ratio20": 1.1}
        self.assertFalse(is_futures_waterfall_breakout(-1, calm_break))
        body_crash = {"open": 98.0, "close": 94.0, "atr": 2.0, "don_lo20": 95.0, "vol_ratio20": 1.0}
        self.assertTrue(is_futures_waterfall_breakout(-1, body_crash))
        vol_crash = {"open": 95.5, "close": 94.5, "atr": 2.0, "don_lo20": 95.0, "vol_ratio20": 1.8}
        self.assertTrue(is_futures_waterfall_breakout(-1, vol_crash))
        # No channel break -> False even with big body
        no_break = {"open": 100.0, "close": 96.0, "atr": 2.0, "don_lo20": 95.0, "vol_ratio20": 2.5}
        self.assertFalse(is_futures_waterfall_breakout(-1, no_break))

        # 3) Vol-neutral XS_LS_V2 pair allocates higher weight to lower-vol leg (e.g. PAXG vs FIL)
        snaps = {
            "PAXGUSDT": {"close": 3760.0, "ema60": 3660.0, "vol": 0.20, "ret_7d": 0.04, "ret_14d": 0.07},
            "ETHUSDT": {"close": 1400.0, "ema60": 1600.0, "vol": 0.55, "ret_7d": -0.08, "ret_14d": -0.10},
            "SOLUSDT": {"close": 60.0, "ema60": 70.0, "vol": 0.70, "ret_7d": -0.10, "ret_14d": -0.12},
            "FILUSDT": {"close": 0.40, "ema60": 0.52, "vol": 0.90, "ret_7d": -0.24, "ret_14d": -0.20},
        }
        pair = select_vol_neutral_xs_ls_pair(snaps, list(snaps.keys()), min_score_spread=0.14)
        self.assertIsNotNone(pair)
        assert pair is not None
        l_sym, s_sym, spread, w_l, w_s = pair
        self.assertEqual(l_sym, "PAXGUSDT")
        self.assertEqual(s_sym, "FILUSDT")
        self.assertGreater(spread, 0.40)
        self.assertAlmostEqual(w_l + w_s, 1.0, places=4)
        self.assertGreater(w_l, w_s)  # Low-vol PAXG gets higher notional weight than high-vol FIL
        self.assertLessEqual(w_l, 0.70)

    def test_drift_cancel_respects_min_age_and_clears_stale_runaway_order(self) -> None:
        ledger = V21PortfolioLedger(name="Drift", initial_capital=250.54, defense_cash=37.5, fut_cash=163.0, grid_cash=50.0)
        t0 = 1_796_300_000.0
        ledger.pending_fut_orders["BNBUSDT"] = {
            "symbol": "BNBUSDT",
            "side": -1,
            "qty": 0.10,
            "notional": 52.0,
            "limit_price": 520.0,
            "signal_close": 506.0,
            "signal_atr": 14.0,
            "signal_ema60": 548.0,
            "created_at": t0,
            "expires_at": t0 + 86400.0,
            "ttl_sec": 86400.0,
            "bar_open_ts": 1_796_299_200_000,
            "order_id": None,
        }
        # Crash down to 430 (> 6 ATR below limit=520)
        crash_snaps = _base_snapshots()
        crash_snaps["BNBUSDT"].update({"open": 435.0, "high": 438.0, "low": 428.0, "close": 430.0, "ema20": 480.0, "ema60": 538.0, "atr": 14.0, "bar_open_ts": 1_796_313_600_000})

        # Before 4h min-age (at +1h): still held (prevents intrabar churn)
        ev_early = ledger.process_pending_fut_orders(crash_snaps, False, None, None, live_snapshots=crash_snaps, now_ts=t0 + 3600.0)
        self.assertEqual(ev_early, [])
        self.assertIn("BNBUSDT", ledger.pending_fut_orders)

        # At >=4h (at +4.5h): cleared immediately with DRIFT_EXPIRED, freeing the slot!
        ev_drift = ledger.process_pending_fut_orders(crash_snaps, False, None, None, live_snapshots=crash_snaps, now_ts=t0 + 16200.0)
        self.assertEqual(ev_drift, ["RT_LIMIT_CANCEL:DRIFT_EXPIRED:BNBUSDT"])
        self.assertNotIn("BNBUSDT", ledger.pending_fut_orders)

    def test_waterfall_breakout_bypasses_pullback_limit_for_immediate_entry(self) -> None:
        ledger = V21PortfolioLedger(name="WF", initial_capital=250.54, defense_cash=37.5, fut_cash=163.0, grid_cash=50.0)
        snaps = _base_snapshots()
        # Crash bar: broke below don_lo20=500 with body=30 >= 1.2*14=16.8
        snaps["BNBUSDT"].update({
            "open": 510.0, "high": 511.0, "low": 478.0, "close": 480.0,
            "don_lo20": 500.0, "don_hi20": 560.0, "vol_ratio20": 2.1,
            "ema20": 515.0, "ema60": 540.0, "ema300": 600.0, "atr": 14.0, "vol": 0.65,
        })
        ok = ledger._open_fut(
            "BNBUSDT", -1, snaps, ledger.fut_equity(snaps), 1.0, ledger.total_equity(snaps),
            False, None, None, 250.54, entry_mode="atr_pullback", pullback_atr_mult=0.70,
        )
        self.assertTrue(ok)
        # Entered IMMEDIATELY into fut_positions (NOT stuck in pending_fut_orders!)
        self.assertIn("BNBUSDT", ledger.fut_positions)
        self.assertNotIn("BNBUSDT", ledger.pending_fut_orders)
        self.assertEqual(ledger.fut_positions["BNBUSDT"]["entry_mode"], "WATERFALL_BREAKOUT")

    def test_enforce_pending_budget_upsizes_stale_defensive_orders(self) -> None:
        ledger = V21PortfolioLedger(name="Upsize", initial_capital=250.54, defense_cash=150.0, fut_cash=63.0, grid_cash=37.54)
        # Tiny $26 DEFENSIVE-era pending orders
        ledger.pending_fut_orders = {
            "XLMUSDT": {"symbol": "XLMUSDT", "side": -1, "qty": 223.0, "notional": 26.0, "limit_price": 0.1167, "signal_atr": 0.003},
            "XRPUSDT": {"symbol": "XRPUSDT", "side": -1, "qty": 32.0, "notional": 27.0, "limit_price": 0.8492, "signal_atr": 0.024},
        }
        snaps = _base_snapshots()
        # Macro window ends -> weight recovers to V2.3 15/65/20 (target fut_eq = 162.85 U)
        evs = ledger.enforce_pending_budget(DEFAULT_WEIGHTS_V21, snaps, False, None, None)
        self.assertEqual(set(evs), {"RT_LIMIT_CANCEL:REBALANCE_UPSIZE:XLMUSDT", "RT_LIMIT_CANCEL:REBALANCE_UPSIZE:XRPUSDT"})
        self.assertEqual(ledger.pending_fut_orders, {})

    def test_xs_ls_v2_pair_lifecycle_in_shadow_arena(self) -> None:
        ledger = V21PortfolioLedger(name="XS", initial_capital=250.54, defense_cash=37.58, fut_cash=162.85, grid_cash=50.11)
        snaps = _base_snapshots()
        # Create strong cross-sectional dispersion: PAXG strong uptrend, FIL strong downtrend
        snaps["PAXGUSDT"].update({"close": 3760.0, "open": 3750.0, "high": 3770.0, "low": 3740.0, "ema60": 3650.0, "ema300": 3600.0, "atr": 45.0, "vol": 0.22, "ret_7d": 0.05, "ret_14d": 0.08})
        snaps["FILUSDT"].update({"close": 0.42, "open": 0.43, "high": 0.44, "low": 0.41, "ema60": 0.52, "ema300": 0.65, "atr": 0.025, "vol": 0.85, "ret_7d": -0.22, "ret_14d": -0.25})
        snaps["ETHUSDT"].update({"close": 1400.0, "ema60": 1600.0, "vol": 0.55, "ret_7d": -0.08, "ret_14d": -0.10})
        snaps["SOLUSDT"].update({"close": 60.0, "ema60": 70.0, "vol": 0.70, "ret_7d": -0.10, "ret_14d": -0.12})
        dec = validate_committee_decision(CommitteeDecision(target_weights=DEFAULT_WEIGHTS_V21))
        trades: list[dict] = []

        ledger.step_cycle(snaps, dec, False, None, None, trades, capital_cap_usdt=250.54)
        self.assertIn("PAXGUSDT", ledger.grid_positions)
        self.assertIn("FILUSDT", ledger.grid_positions)
        self.assertEqual(ledger.grid_positions["PAXGUSDT"]["side"], 1)
        self.assertEqual(ledger.grid_positions["FILUSDT"]["side"], -1)
        self.assertEqual(ledger.grid_positions["PAXGUSDT"]["entry_mode"], "XS_LS_V2")
        self.assertEqual(ledger.grid_positions["PAXGUSDT"]["tp_price"], 0.0)
        # Vol-neutral sizing: low-vol PAXG notional > high-vol FIL notional
        paxg_not = ledger.grid_positions["PAXGUSDT"]["qty"] * ledger.grid_positions["PAXGUSDT"]["entry_price"]
        fil_not = ledger.grid_positions["FILUSDT"]["qty"] * ledger.grid_positions["FILUSDT"]["entry_price"]
        self.assertGreater(paxg_not, fil_not)

        # Advance 18 bars -> triggers XS_REBAL cleanly
        ledger.grid_positions["PAXGUSDT"]["bars_held"] = 17
        ledger.grid_positions["FILUSDT"]["bars_held"] = 17
        # Remove dispersion so it doesn't immediately re-enter on the same cycle
        snaps["PAXGUSDT"].update({"ret_7d": 0.0, "ret_14d": 0.0})
        snaps["FILUSDT"].update({"ret_7d": 0.0, "ret_14d": 0.0})
        ledger.step_cycle(snaps, dec, False, None, None, trades, capital_cap_usdt=250.54)
        self.assertEqual(ledger.grid_positions, {})
        self.assertEqual(sum(1 for t in trades if t["reason"] == "XS_REBAL"), 2)

    def test_compute_market_snapshots_includes_causal_donchian_and_vol_ratio(self) -> None:
        n = 320
        klines_by_sym = {}
        funding_by_sym = {}
        for sym in SYMBOLS:
            rows = []
            for i in range(n):
                px = 100.0 + i * 0.1
                rows.append({
                    "open_time": 1_700_000_000_000 + i * 14_400_000,
                    "open": px,
                    "high": px + 1.0,
                    "low": px - 1.0,
                    "close": px + 0.05,
                    "volume": 2000.0 if i == n - 1 else 1000.0,
                })
            klines_by_sym[sym] = rows
            funding_by_sym[sym] = [(rows[i]["open_time"], 0.0001) for i in range(0, n, 2)]
        snaps = compute_market_snapshots(klines_by_sym, funding_by_sym)
        btc = snaps["BTCUSDT"]
        # Prior 20 bars are indices [n-21 .. n-2], excluding bar n-1!
        expected_hi = max(r["high"] for r in klines_by_sym["BTCUSDT"][-21:-1])
        expected_lo = min(r["low"] for r in klines_by_sym["BTCUSDT"][-21:-1])
        self.assertAlmostEqual(btc["don_hi20"], expected_hi, places=6)
        self.assertAlmostEqual(btc["don_lo20"], expected_lo, places=6)
        self.assertAlmostEqual(btc["vol_ratio20"], 2.0, places=6)

    def test_run_v23_portfolio_accounting_invariants(self) -> None:
        n = 380
        ts = [1_700_000_000_000 + i * 14_400_000 for i in range(n)]
        klines = {}
        funding = {}
        for idx, sym in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "PAXGUSDT"]):
            base = 1000.0 if sym == "BTCUSDT" else 100.0 + idx * 10.0
            drift = 0.0010 if sym == "PAXGUSDT" else -0.0015
            closes = [base * ((1.0 + drift) ** i) for i in range(n)]
            klines[sym] = {
                "open": closes,
                "high": [c * 1.02 for c in closes],
                "low": [c * 0.98 for c in closes],
                "close": closes,
                "volume": [1000.0] * n,
            }
            funding[sym] = [(ts[i], 0.0001) for i in range(0, n, 2)]
        p = V2Params.v23(
            spot_universe=("BTCUSDT", "ETHUSDT"),
            fut_universe=("ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT"),
            grid_universe=("ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "PAXGUSDT"),
        )
        res = run_v23_portfolio(ts, klines, funding, weights=V23_SLEEVE_WEIGHTS, start_bar=300, initial_capital=250.54, params=p)
        self.assertEqual(len(res.equity_curve), n - 300)
        self.assertGreater(res.final_equity, 0.0)
        trade_pnl = sum(t.pnl_usdt for t in res.trades)
        self.assertAlmostEqual(trade_pnl + res.net_funding_usdt, res.final_equity - res.initial_capital, places=4)

    def test_exact_10pct_weight_migration_not_blocked_by_float_hysteresis(self) -> None:
        from risk_guardian import guard_committee_decision

        v23_dec = validate_committee_decision(
            CommitteeDecision(macro_override="NONE", target_weights=DEFAULT_WEIGHTS_V21, confidence=0.85)
        )
        prev_v22 = {"macro_override": "NONE", "weights": {"DEFENSE_POOL": 0.10, "FUTURES_TREND": 0.75, "RANGE_GRID": 0.15}}
        out = guard_committee_decision(v23_dec, prev_decision=prev_v22, weight_hysteresis_threshold=0.10)
        self.assertAlmostEqual(out.target_weights["FUTURES_TREND"], 0.65, places=4)
        self.assertAlmostEqual(out.target_weights["RANGE_GRID"], 0.20, places=4)

    def test_derivatives_global_top_ls_ratios_squeeze_guard_and_hourly_archive(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from ai_committee import build_market_digest
        from binance_client import BinanceClient
        from core.alpha_factors import DerivativesFactorCache
        from core.signals import is_waterfall_blocked_by_squeeze_guard
        from env_loader import RuntimeConfig

        # 1) Whale-bearish + Retail-heavy-long divergence -> strong negative (bearish) score, no short-squeeze risk
        cache_calc = DerivativesFactorCache(ttl_sec=60.0)
        bear_div = cache_calc.compute_factor_score(
            oi_chg_pct=0.05,
            taker_buy_sell_ratio=0.82,
            funding_7d_ann=0.10,
            global_ls_account_ratio=2.40,
            top_ls_position_ratio=0.85,
        )
        self.assertLess(bear_div["deriv_score"], -0.60)
        self.assertLess(bear_div["whale_retail_div"], -0.80)
        self.assertEqual(bear_div["retail_sentiment"], "RETAIL_HEAVY_LONG")
        self.assertEqual(bear_div["squeeze_risk"], "NONE")
        self.assertFalse(is_waterfall_blocked_by_squeeze_guard(-1, bear_div))

        # 2) Retail overcrowded short (0.68) + OI flush (-6%) -> SHORT_SQUEEZE_RISK blocks immediate waterfall short!
        short_sq = cache_calc.compute_factor_score(
            oi_chg_pct=-0.06,
            taker_buy_sell_ratio=0.90,
            funding_7d_ann=-0.30,
            global_ls_account_ratio=0.68,
            top_ls_position_ratio=1.20,
        )
        self.assertTrue(short_sq["oi_flush"])
        self.assertEqual(short_sq["squeeze_risk"], "SHORT_SQUEEZE_RISK")
        self.assertTrue(is_waterfall_blocked_by_squeeze_guard(-1, short_sq))
        self.assertFalse(is_waterfall_blocked_by_squeeze_guard(1, short_sq))

        # Verify shadow_arena._open_fut falls back to pullback limit instead of immediate WATERFALL_BREAKOUT!
        ledger = V21PortfolioLedger(name="SqGuard", initial_capital=250.54, defense_cash=37.5, fut_cash=163.0, grid_cash=50.0)
        snaps = _base_snapshots()
        snaps["BNBUSDT"].update({
            "open": 510.0, "high": 511.0, "low": 478.0, "close": 480.0,
            "don_lo20": 500.0, "don_hi20": 560.0, "vol_ratio20": 2.2,
            "ema20": 515.0, "ema60": 540.0, "ema300": 600.0, "atr": 14.0, "vol": 0.65,
            "deriv_factor": short_sq,
        })
        ok = ledger._open_fut(
            "BNBUSDT", -1, snaps, ledger.fut_equity(snaps), 1.0, ledger.total_equity(snaps),
            False, None, None, 250.54, entry_mode="atr_pullback", pullback_atr_mult=0.70,
        )
        self.assertTrue(ok)
        self.assertNotIn("BNBUSDT", ledger.fut_positions)
        self.assertIn("BNBUSDT", ledger.pending_fut_orders)  # Safely fell back to pullback limit!

        # 3) BinanceClient new endpoints + DerivativesFactorCache hourly JSONL archive deduplication + AI digest
        seen_urls: list[str] = []

        def mock_http(method: str, url: str, headers: dict, body: bytes | None) -> object:
            seen_urls.append(url)
            if "openInterestHist" in url:
                return [{"sumOpenInterestValue": "100000000"}, {"sumOpenInterestValue": "94000000"}]
            if "takerlongshortRatio" in url:
                return [{"buySellRatio": "0.88"}]
            if "globalLongShortAccountRatio" in url:
                return [{"longShortRatio": "0.70"}]
            if "topLongShortPositionRatio" in url:
                return [{"longShortRatio": "1.35"}]
            return []

        cli = BinanceClient(RuntimeConfig(), transport=mock_http)
        with tempfile.TemporaryDirectory() as tmp:
            hdir = Path(tmp) / "derivatives"
            cache = DerivativesFactorCache(ttl_sec=60.0, history_dir=hdir)
            t1 = 1_796_448_000.0  # Fixed UTC hour
            fac = cache.refresh_universe(cli, ["ETHUSDT"], snapshots={"ETHUSDT": {"funding_7d_ann": -0.30}}, force=True, now_ts=t1)
            self.assertIn("ETHUSDT", fac)
            self.assertAlmostEqual(fac["ETHUSDT"]["global_ls_ratio"], 0.70, places=3)
            self.assertAlmostEqual(fac["ETHUSDT"]["top_pos_ls_ratio"], 1.35, places=3)
            self.assertEqual(fac["ETHUSDT"]["squeeze_risk"], "SHORT_SQUEEZE_RISK")
            self.assertTrue(any("globalLongShortAccountRatio" in u for u in seen_urls))
            self.assertTrue(any("topLongShortPositionRatio" in u for u in seen_urls))

            # Second refresh inside the same UTC hour must NOT duplicate the JSONL archive line
            cache.refresh_universe(cli, ["ETHUSDT"], snapshots={"ETHUSDT": {"funding_7d_ann": -0.30}}, force=True, now_ts=t1 + 600.0)
            arch_file = hdir / "deriv_ETHUSDT.jsonl"
            self.assertTrue(arch_file.exists())
            lines = arch_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            row = json.loads(lines[0])
            self.assertEqual(row["global_ls_ratio"], 0.7)
            self.assertEqual(row["top_pos_ls_ratio"], 1.35)

            # Next UTC hour appends a second archive line
            cache.refresh_universe(cli, ["ETHUSDT"], snapshots={"ETHUSDT": {"funding_7d_ann": -0.30}}, force=True, now_ts=t1 + 3600.0)
            self.assertEqual(len(arch_file.read_text(encoding="utf-8").splitlines()), 2)

            # AI digest includes new global_ls, top_pos_ls, oi_flush & squeeze_risk fields
            snaps["ETHUSDT"]["deriv_factor"] = fac["ETHUSDT"]
            dig = build_market_digest(snaps, {})
            eth_c = dig["coins"]["ETHUSDT"]
            self.assertEqual(eth_c["global_ls"], 0.7)
            self.assertEqual(eth_c["top_pos_ls"], 1.35)
            self.assertTrue(eth_c["oi_flush"])
            self.assertEqual(eth_c["squeeze_risk"], "SHORT_SQUEEZE_RISK")

    def test_position_and_pending_entry_logic_payload(self) -> None:
        from dashboard_server import _extract_open_positions, _extract_pending_orders

        ledger = V21PortfolioLedger(name="LogicTest", initial_capital=250.54, defense_cash=37.5, fut_cash=163.0, grid_cash=50.0)
        ledger.grid_positions["PAXGUSDT"] = {
            "side": 1, "qty": 0.01, "entry_price": 3750.6, "entry_fee": 0.0075,
            "stop_price": 3616.65, "tp_price": 0.0, "bars_held": 1,
            "entry_mode": "XS_LS_V2", "xs_hold_bars": 18, "xs_spread": 0.309,
        }
        ledger.grid_positions["SOLUSDT"] = {
            "side": -1, "qty": 0.28, "entry_price": 57.77, "entry_fee": 0.008,
            "stop_price": 66.48, "tp_price": 0.0, "bars_held": 1,
            "entry_mode": "XS_LS_V2", "xs_hold_bars": 18, "xs_spread": 0.309,
        }
        ledger.pending_fut_orders["BNBUSDT"] = {
            "symbol": "BNBUSDT", "side": -1, "qty": 0.14, "notional": 63.9,
            "limit_price": 456.6, "signal_close": 443.29, "signal_ema60": 535.6,
            "signal_score": 0.176, "stop_price_est": 525.09, "atr_mult": 0.7,
            "expires_at": 1999999999.0, "entry_mode": "ATR_PULLBACK",
        }
        snaps = _base_snapshots()
        snaps["PAXGUSDT"] = {"close": 3756.5, "ema60": 3666.7, "atr": 41.5, "ret_7d": 0.029, "ret_14d": 0.064, "deriv_factor": {"global_ls_ratio": 2.03, "top_pos_ls_ratio": 3.54, "oi_chg_pct": -0.5}}
        snaps["SOLUSDT"] = {"close": 57.5, "ema60": 68.7, "atr": 2.7, "ret_7d": -0.19, "ret_14d": -0.166, "deriv_factor": {"global_ls_ratio": 3.48, "top_pos_ls_ratio": 1.30, "squeeze_risk": "LONG_SQUEEZE_RISK"}}
        prices = {"PAXGUSDT": 3756.5, "SOLUSDT": 57.5, "BNBUSDT": 445.0}

        # Default (used by Gemini prompt) omits entry_logic to keep prompt concise
        open_compact = _extract_open_positions(ledger, prices, live_snapshots=snaps)
        self.assertNotIn("entry_logic", open_compact[0])

        # Dashboard API includes rich entry_logic for both open & pending
        open_ui = _extract_open_positions(ledger, prices, live_snapshots=snaps, include_entry_logic=True)
        by_sym = {x["symbol"]: x for x in open_ui}
        self.assertIn("XS_LS_V2", by_sym["PAXGUSDT"]["entry_logic"]["strategy_name"])
        self.assertIn("SOL", by_sym["PAXGUSDT"]["entry_logic"]["summary"])
        self.assertGreaterEqual(len(by_sym["PAXGUSDT"]["entry_logic"]["bullets"]), 3)
        self.assertIn("PAXG", by_sym["SOLUSDT"]["entry_logic"]["summary"])

        pend_ui = _extract_pending_orders(ledger, prices, live_snapshots=snaps, include_entry_logic=True)
        self.assertEqual(len(pend_ui), 1)
        self.assertIn("0.70×ATR", pend_ui[0]["entry_logic"]["strategy_name"])
        self.assertGreaterEqual(len(pend_ui[0]["entry_logic"]["bullets"]), 3)

    def test_auto_compounding_scales_order_guard_and_positions_with_profit(self) -> None:
        from env_loader import RuntimeConfig
        from risk_guardian import check_order_guard

        # Default config enables compounding
        self.assertTrue(RuntimeConfig().allow_compounding)

        # When bot equity compounds from 250.54 U to 600.0 U:
        # 1) allow_compounding=True allows 220 U single order (<= 50% of 600) and 900 U gross (<= 1.6x of 600)
        self.assertTrue(check_order_guard(220.0, "ETHUSDT", "futures", 650.0, 600.0, 250.54, allow_compounding=True).allowed)
        # Still blocks > 1.60x gross leverage on compounded equity (650 + 320 = 970 > 960)
        self.assertFalse(check_order_guard(220.0, "ETHUSDT", "futures", 750.0, 600.0, 250.54, allow_compounding=True).allowed)
        # 2) allow_compounding=False clamps back to 250.54 U cap
        self.assertFalse(check_order_guard(220.0, "ETHUSDT", "futures", 0.0, 600.0, 250.54, allow_compounding=False).allowed)

        # Ledger step_cycle at 600 U compounded equity sizes futures orders above the old 250.54*0.50=125.27 cap
        ledger = V21PortfolioLedger(name="CompTest", initial_capital=250.54, defense_cash=90.0, fut_cash=390.0, grid_cash=120.0)
        snaps = _base_snapshots()
        snaps["BTCUSDT"].update({"close": 45000.0, "ema60": 52000.0, "ema300": 60000.0})
        snaps["BNBUSDT"].update({"close": 500.0, "ema60": 560.0, "ema20": 510.0, "ema300": 600.0, "adx": 30.0, "ret_14d": -0.18, "vol": 0.65, "atr": 15.0})
        dec = validate_committee_decision(CommitteeDecision(macro_override="NONE", target_weights=DEFAULT_WEIGHTS_V21, confidence=0.85))
        trades: list[dict] = []
        ledger.step_cycle(snaps, dec, False, None, None, trades, capital_cap_usdt=250.54, fut_entry_mode="atr_pullback", fut_pullback_atr_mult=0.70, allow_compounding=True)
        self.assertIn("BNBUSDT", ledger.pending_fut_orders)
        self.assertGreater(ledger.pending_fut_orders["BNBUSDT"]["notional"], 150.0)


if __name__ == "__main__":
    unittest.main()
