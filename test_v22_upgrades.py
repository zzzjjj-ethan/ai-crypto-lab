"""Comprehensive offline tests for V2.2 upgrades:
- P0: AI noise suppression (ONCHAIN_WHALE), directional RISK_OFF anti-false-flatten guard,
      weight hysteresis, 429 model backoff, wallet transfer cooldown/deadband.
- Track 1: Shared core.signals (C1_EMA60_Floor, Option-A pullback, correlation dedup,
           inverse-vol sizing, funding crowding multiplier, XS_LS pair selection) &
           core.alpha_factors (OI + Taker Buy/Sell scoring) & Binance derivatives APIs.
- Track 2: Unified T3g parity in portfolio_v2.py & core.attribution (AI Alpha Scorecard +
           Execution Microstructure Attribution).
- Track 3: Pure-stdlib RFC 6455 WebSocket framing & BinanceRealtimeFeed dispatch + REST fallback.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
import urllib.error
from io import BytesIO
from pathlib import Path

from ai_committee import (
    consult_gemini_committee,
    get_model_rate_limit_status,
    reset_model_rate_limit_cache,
)
from binance_client import BinanceClient
from config import SYMBOLS
from core.alpha_factors import DerivativesFactorCache
from core.attribution import compute_ai_alpha_scorecard, compute_execution_microstructure
from core.signals import (
    compute_funding_crowding_multiplier,
    compute_fut_initial_stop,
    compute_fut_pullback_limit,
    compute_pairwise_corr,
    compute_vol_scaled_slot_notional,
    filter_candidates_by_correlation,
    grid_trend_guard_allows,
    score_futures_trend_candidate,
    select_cross_sectional_ls_pair,
)
from core.ws_feed import (
    BinanceRealtimeFeed,
    OPCODE_PING,
    OPCODE_TEXT,
    build_ws_accept_key,
    decode_ws_frame_from_reader,
    encode_ws_frame,
)
from dashboard_server import DashboardRuntime
from env_loader import RuntimeConfig
from intel_monitor import IntelMonitor
from portfolio_v2 import V2Params, run_t3g_portfolio
from risk_guardian import (
    CommitteeDecision,
    DEFAULT_WEIGHTS_V21,
    guard_committee_decision,
    validate_committee_decision,
)
from shadow_arena import V21PortfolioLedger


class V22UpgradeTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_model_rate_limit_cache()

    def tearDown(self) -> None:
        reset_model_rate_limit_cache()

    # --- P0: AI Noise Suppression & Hard Directional Anti-False-Flatten ---

    def test_p0_onchain_whale_never_wakes_ai(self) -> None:
        wakeups: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            mon = IntelMonitor(
                logs_dir=Path(tmp) / "logs",
                get_prices=lambda: {},
                wakeup_transport=lambda u, h, b: wakeups.append(json.loads(b.decode("utf-8"))),
                ai_cooldown_sec=30.0,
                global_ai_cooldown_sec=0.0,
            )
            ok_noise, reason_noise = mon.trigger_ai_wakeup({
                "category": "ONCHAIN_WHALE",
                "severity": "CRITICAL",
                "symbol": "MARKET",
                "title": "USDC 链上大额转移 $50.0M",
            })
            self.assertFalse(ok_noise)
            self.assertIn("ONCHAIN_WHALE", reason_noise)
            self.assertEqual(len(wakeups), 0)

            # High-signal breaking news still wakes AI cleanly
            ok_news, _ = mon.trigger_ai_wakeup({
                "category": "BREAKING_NEWS",
                "severity": "CRITICAL",
                "symbol": "BTCUSDT",
                "title": "SEC emergency action",
            })
            self.assertTrue(ok_news)
            self.assertEqual(len(wakeups), 1)

    def test_p0_hard_guard_blocks_trend_aligned_risk_off_and_applies_hysteresis(self) -> None:
        # 1) Bearish news while holding SHORT positions -> block RISK_OFF flatten!
        raw_ro = validate_committee_decision(
            CommitteeDecision(
                regime_assessment="RISK_OFF",
                macro_override="RISK_OFF",
                confidence=0.90,
                reasoning_summary="Panic bearish headline",
            )
        )
        guarded = guard_committee_decision(
            raw_ro,
            open_position_sides=[-1, -1],
            prev_decision={"macro_override": "NONE", "weights": DEFAULT_WEIGHTS_V21},
            trigger_bias="BEARISH",
            is_exchange_outage=False,
        )
        self.assertEqual(guarded.macro_override, "NONE")
        self.assertAlmostEqual(guarded.target_weights["FUTURES_TREND"], 0.65, places=4)
        self.assertTrue(any("HardGuard" in n for n in guarded.clamped_notes))

        # 2) Bullish shock while holding SHORT positions (counter-trend!) -> allow RISK_OFF!
        guarded_counter = guard_committee_decision(
            raw_ro,
            open_position_sides=[-1, -1],
            prev_decision={"macro_override": "NONE", "weights": DEFAULT_WEIGHTS_V21},
            trigger_bias="BULLISH",
            is_exchange_outage=False,
        )
        self.assertEqual(guarded_counter.macro_override, "RISK_OFF")

        # 3) Low-confidence RISK_OFF (<0.75) without outage -> downgrade to DEFENSIVE (no flatten)
        low_conf_ro = validate_committee_decision(
            CommitteeDecision(regime_assessment="RISK_OFF", macro_override="RISK_OFF", confidence=0.55)
        )
        guarded_low = guard_committee_decision(
            low_conf_ro,
            open_position_sides=[1],
            trigger_bias="BEARISH",
            is_exchange_outage=False,
        )
        self.assertEqual(guarded_low.macro_override, "DEFENSIVE")

        # 4) Low-confidence DEFENSIVE noise outside macro danger window -> keep NONE
        low_def = validate_committee_decision(
            CommitteeDecision(regime_assessment="CHOPPY", macro_override="DEFENSIVE", confidence=0.50)
        )
        guarded_def = guard_committee_decision(
            low_def,
            prev_decision={"macro_override": "NONE", "weights": DEFAULT_WEIGHTS_V21},
            in_macro_danger_window=False,
        )
        self.assertEqual(guarded_def.macro_override, "NONE")
        self.assertAlmostEqual(guarded_def.target_weights["FUTURES_TREND"], 0.65, places=4)

        # 5) Weight hysteresis (<10% delta retains previous weights)
        minor_tweak = validate_committee_decision(
            CommitteeDecision(
                macro_override="NONE",
                target_weights={"DEFENSE_POOL": 0.20, "FUTURES_TREND": 0.60, "RANGE_GRID": 0.20},
                confidence=0.80,
            )
        )
        guarded_hyst = guard_committee_decision(
            minor_tweak,
            prev_decision={"macro_override": "NONE", "weights": DEFAULT_WEIGHTS_V21},
            weight_hysteresis_threshold=0.10,
        )
        self.assertAlmostEqual(guarded_hyst.target_weights["FUTURES_TREND"], 0.65, places=4)
        self.assertTrue(any("Hysteresis" in n for n in guarded_hyst.clamped_notes))

    def test_p0_gemini_429_rate_limit_cooldown_skips_throttled_model(self) -> None:
        cfg = RuntimeConfig(gemini_api_key="test_key", gemini_model="gemini-3.8-flash")
        calls: list[str] = []

        def mock_429(url: str, payload: dict) -> dict:
            calls.append(url)
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)

        _, meta = consult_gemini_committee({"coins": {}}, cfg, transport=mock_429)
        self.assertEqual(meta["status"], "FALLBACK")
        cd_map = get_model_rate_limit_status()
        self.assertIn("gemini-3.8-flash", cd_map)
        self.assertGreater(cd_map["gemini-3.8-flash"], 100)

    def test_p0_wallet_transfer_cooldown_and_deadband_prevent_ping_pong(self) -> None:
        class MockClient:
            def __init__(self) -> None:
                self.spot = 25.0
                self.fut = 225.0
                self.transfers: list[tuple[str, float]] = []

            def get_spot_balances(self) -> dict[str, float]:
                return {"USDT": self.spot}

            def get_futures_usdt_balance(self) -> dict[str, float]:
                return {"total_wallet_usdt": self.fut, "available_usdt": self.fut}

            def transfer_usdt_between_spot_and_futures(self, direction: str, amount: float) -> dict:
                self.transfers.append((direction, amount))
                if direction == "FUTURES_TO_SPOT":
                    self.fut -= amount
                    self.spot += amount
                else:
                    self.spot -= amount
                    self.fut += amount
                return {"direction": direction, "type": "TEST", "amount": amount, "tranId": 1}

        ledger = V21PortfolioLedger(name="Group-C", initial_capital=250.0)
        snaps = {s: {"close": 100.0} for s in SYMBOLS}
        cli = MockClient()

        # Small 4% diff (< 6% deadband = 15 U) is skipped
        r_small = ledger.sync_live_wallet_split(
            {"DEFENSE_POOL": 0.14, "FUTURES_TREND": 0.71, "RANGE_GRID": 0.15},
            snaps,
            cli,
            min_interval_sec=1800.0,
            deadband_pct=0.06,
        )
        self.assertIsNone(r_small)
        self.assertEqual(len(cli.transfers), 0)

        # Large diff (> 6% deadband) executes once
        r_big = ledger.sync_live_wallet_split(
            {"DEFENSE_POOL": 0.40, "FUTURES_TREND": 0.45, "RANGE_GRID": 0.15},
            snaps,
            cli,
            min_interval_sec=1800.0,
            deadband_pct=0.06,
        )
        self.assertIsNotNone(r_big)
        self.assertEqual(len(cli.transfers), 1)

        # Immediate reverse transfer within 30min cooldown is blocked unless force=True
        r_pingpong = ledger.sync_live_wallet_split(
            {"DEFENSE_POOL": 0.10, "FUTURES_TREND": 0.75, "RANGE_GRID": 0.15},
            snaps,
            cli,
            min_interval_sec=1800.0,
            deadband_pct=0.06,
            force=False,
        )
        self.assertIsNone(r_pingpong)
        self.assertEqual(len(cli.transfers), 1)

        # Emergency force=True bypasses cooldown
        r_force = ledger.sync_live_wallet_split(
            {"DEFENSE_POOL": 0.10, "FUTURES_TREND": 0.75, "RANGE_GRID": 0.15},
            snaps,
            cli,
            min_interval_sec=1800.0,
            deadband_pct=0.06,
            force=True,
        )
        self.assertIsNotNone(r_force)
        self.assertEqual(len(cli.transfers), 2)

    # --- Track 1: Shared Signals, Alpha Factors & Binance Derivatives APIs ---

    def test_track1_shared_signals_corr_dedup_vol_parity_funding_and_xs_ls(self) -> None:
        # C1_EMA60_Floor & Option-A pullback
        st_l = compute_fut_initial_stop(1, 100.0, 2.0, ema60=92.0)
        self.assertAlmostEqual(st_l, 91.0, places=4)
        self.assertAlmostEqual(compute_fut_pullback_limit(-1, 100.0, 3.0, 1.0), 103.0, places=4)

        # Grid trend guard blocks counter-trend shorts in bull
        self.assertFalse(
            grid_trend_guard_allows(
                -1,
                {"close": 110.0, "ema60": 100.0, "ema300": 90.0},
                {"close": 65000.0, "ema60": 60000.0, "ema300": 55000.0},
            )
        )

        # Funding crowding multiplier penalizes crowded longs and boosts favorable carry shorts
        self.assertLess(compute_funding_crowding_multiplier(1, 0.50, crowd_thresh_ann=0.25, strength=0.40), 1.0)
        self.assertGreater(compute_funding_crowding_multiplier(-1, 0.50, crowd_thresh_ann=0.25, strength=0.40), 1.0)

        # Correlation dedup drops near-identical 0.99 correlated alt
        r_base = [0.01, -0.02, 0.03, -0.01, 0.02, -0.03, 0.015, -0.005, 0.025, -0.015]
        r_clone = [x * 1.02 for x in r_base]
        r_ortho = [0.02, 0.01, -0.01, -0.02, 0.03, 0.01, -0.02, 0.02, -0.01, 0.015]
        self.assertGreater(compute_pairwise_corr(r_base, r_clone), 0.99)
        picked = filter_candidates_by_correlation(
            [(0.9, -1, "ETHUSDT"), (0.85, -1, "AVAXUSDT"), (0.70, -1, "PAXGUSDT")],
            active_same_side_syms=[],
            returns_by_sym={"ETHUSDT": r_base, "AVAXUSDT": r_clone, "PAXGUSDT": r_ortho},
            max_corr=0.85,
            max_picks=2,
        )
        self.assertEqual([s for _, _, s in picked], ["ETHUSDT", "PAXGUSDT"])

        # Inverse-vol slot scaler gives smaller notional to high-vol coins
        n_low_vol = compute_vol_scaled_slot_notional(100.0, 0.40, target_vol_ann=0.65)
        n_high_vol = compute_vol_scaled_slot_notional(100.0, 1.20, target_vol_ann=0.65)
        self.assertGreater(n_low_vol, n_high_vol)

        # Cross-sectional L/S pair selector picks strongest positive vs weakest negative
        snaps = {
            "ZECUSDT": {"close": 900.0, "ema60": 800.0, "vol": 0.60, "ret_14d": 0.25},
            "PAXGUSDT": {"close": 3700.0, "ema60": 3600.0, "vol": 0.20, "ret_14d": 0.05},
            "ETHUSDT": {"close": 1500.0, "ema60": 1650.0, "vol": 0.55, "ret_14d": -0.08},
            "XRPUSDT": {"close": 0.80, "ema60": 0.92, "vol": 0.60, "ret_14d": -0.22},
        }
        pair = select_cross_sectional_ls_pair(snaps, list(snaps.keys()), min_score_spread=0.10)
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual(pair[0], "ZECUSDT")
        self.assertEqual(pair[1], "XRPUSDT")

        # Derivatives factor scoring + BinanceClient public endpoints & listenKey
        calls: list[tuple[str, str]] = []

        def mock_http(method: str, url: str, headers: dict, body: bytes | None) -> object:
            calls.append((method, url))
            if "openInterestHist" in url:
                return [
                    {"sumOpenInterestValue": "100000000"},
                    {"sumOpenInterestValue": "104000000"},
                ]
            if "takerlongshortRatio" in url:
                return [{"buySellRatio": "1.20"}]
            if "listenKey" in url:
                return {"listenKey": "lk_test_123"}
            return {}

        cli = BinanceClient(RuntimeConfig(binance_api_key="k", binance_api_secret="s"), transport=mock_http)
        cache = DerivativesFactorCache(ttl_sec=60.0)
        fac = cache.refresh_universe(cli, ["ETHUSDT"], snapshots={"ETHUSDT": {"funding_7d_ann": 0.10}}, force=True)
        self.assertIn("ETHUSDT", fac)
        self.assertGreater(fac["ETHUSDT"]["deriv_score"], 0.5)
        self.assertEqual(cli.create_futures_listen_key(), "lk_test_123")
        cli.keepalive_futures_listen_key("lk_test_123")
        self.assertTrue(any(m == "PUT" and "listenKey" in u for m, u in calls))

    # --- Track 2: Unified T3g Backtest Parity & Attribution Scorecard ---

    def test_track2_portfolio_v2_t3g_mode_runs_and_attribution_computes_metrics(self) -> None:
        # Synthetic 360-bar downtrend to verify T3g pullback + TP1 + Stag36 runs cleanly with zero lookahead
        n = 360
        ts = [1_700_000_000_000 + i * 14_400_000 for i in range(n)]
        klines = {}
        funding = {}
        for idx, sym in enumerate(["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT"]):
            base = 1000.0 if sym == "BTCUSDT" else 100.0 + idx * 10.0
            closes = [base * (1.0 - 0.0012 * i) for i in range(n)]
            klines[sym] = {
                "open": closes,
                "high": [c * 1.025 for c in closes],
                "low": [c * 0.975 for c in closes],
                "close": closes,
                "volume": [1000.0] * n,
            }
            funding[sym] = [(ts[i], 0.0001) for i in range(0, n, 2)]

        p = V2Params.t3g(
            spot_universe=("BTCUSDT", "ETHUSDT"),
            fut_universe=("ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT"),
            grid_universe=("ETHUSDT", "SOLUSDT"),
            fut_corr_dedup_max=0.95,
            fut_funding_crowd_strength=0.35,
        )
        res = run_t3g_portfolio(ts, klines, funding, start_bar=300, initial_capital=250.54, params=p)
        self.assertGreater(res.final_equity, 0.0)
        self.assertEqual(len(res.equity_curve), n - 300)

        # Attribution scorecard & execution microstructure
        decisions = [
            {"ai_status": "GEMINI_AUTO", "ai_reason": "INTEL:ONCHAIN_WHALE (备援模型: gemini-3.5-flash-lite)", "macro_override": "NONE"},
            {"ai_status": "OK", "ai_reason": "模型: gemini-3.8-flash", "macro_override": "DEFENSIVE"},
            {"ai_status": "FALLBACK", "ai_reason": "429", "macro_override": "NONE"},
        ]
        trades = [
            {"group": "Group-B (Pure Code V2.1)", "notional": 60.0, "fees_usdt": 0.04, "pnl_usdt": 2.50, "reason": "RT_STOP_LOSS"},
            {"group": "Group-C (V2.1 + Gemini)", "notional": 40.0, "fees_usdt": 0.038, "pnl_usdt": -1.20, "reason": "MACRO_RISK_OFF"},
            {"group": "Group-C (V2.1 + Gemini)", "notional": 20.0, "fees_usdt": 0.008, "pnl_usdt": 0.50, "reason": "RT_TAKE_PROFIT"},
        ]
        sc = compute_ai_alpha_scorecard(
            decisions,
            trades,
            eq_b=257.21,
            eq_c=249.78,
            initial_capital=250.54,
            started_at_iso="2026-11-29T00:00:00+00:00",
            ai_cost_usd=0.40,
            prompt_tokens=2_100_000,
            output_tokens=130_000,
            now_ts=1796400000.0,
        )
        self.assertEqual(sc["verdict"], "NEGATIVE_ALPHA_DRAG")
        self.assertAlmostEqual(sc["alpha_usdt"], -7.43, places=2)
        self.assertEqual(sc["onchain_whale_wakeups"], 1)
        self.assertEqual(sc["risk_off_flatten_count"], 1)
        self.assertAlmostEqual(sc["risk_off_realized_pnl"], -1.20, places=2)

        gb = V21PortfolioLedger(name="Group-B (Pure Code V2.1)", initial_capital=250.54)
        gb.pending_fut_orders["ETHUSDT"] = {"side": -1, "limit_price": 1635.0, "notional": 80.0, "signal_close": 1585.0}
        gc = V21PortfolioLedger(name="Group-C (V2.1 + Gemini)", initial_capital=250.54)
        gc.pending_fut_orders["XRPUSDT"] = {"side": -1, "limit_price": 0.85, "notional": 27.0, "signal_close": 0.80}
        em = compute_execution_microstructure(
            trades,
            group_b_ledger=gb,
            group_c_ledger=gc,
            live_prices={"ETHUSDT": 1557.0, "XRPUSDT": 0.80},
        )
        self.assertEqual(em["trades_analyzed"], 2)
        self.assertEqual(em["maker_count"], 1)
        self.assertAlmostEqual(em["exposure_parity_pct"], 33.8, places=1)
        self.assertEqual(em["pending_fut_count"], 1)

    # --- Track 3: Pure-stdlib RFC 6455 WebSocket & BinanceRealtimeFeed ---

    def test_track3_stdlib_websocket_framing_and_binance_realtime_feed(self) -> None:
        # RFC 6455 Section 1.3 official test vector
        self.assertEqual(
            build_ws_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        )

        # Round-trip small (<126), medium (16-bit), and ping frames (both masked & unmasked)
        for msg in (b'{"s":"BTCUSDT"}', b"A" * 512):
            for masked in (True, False):
                raw = encode_ws_frame(msg, opcode=OPCODE_TEXT, masked=masked)
                bio = BytesIO(raw)
                fin, op, payload = decode_ws_frame_from_reader(bio.read)
                self.assertTrue(fin)
                self.assertEqual(op, OPCODE_TEXT)
                self.assertEqual(payload, msg)

        ping_raw = encode_ws_frame(b"hb", opcode=OPCODE_PING, masked=False)
        fin_p, op_p, pay_p = decode_ws_frame_from_reader(BytesIO(ping_raw).read)
        self.assertTrue(fin_p)
        self.assertEqual(op_p, OPCODE_PING)
        self.assertEqual(pay_p, b"hb")

        # BinanceRealtimeFeed bookTicker & ORDER_TRADE_UPDATE dispatch
        ticks: list[tuple[str, float]] = []
        user_evts: list[dict] = []
        feed = BinanceRealtimeFeed(
            ["BTCUSDT", "ETHUSDT"],
            on_price_tick=lambda s, m, b, a: ticks.append((s, m)),
            on_user_event=lambda e: user_evts.append(e),
            enabled=False,
        )
        self.assertIn("btcusdt@bookTicker/ethusdt@bookTicker", feed.build_market_stream_url())
        parsed_t = feed.handle_market_message(json.dumps({
            "stream": "ethusdt@bookTicker",
            "data": {"s": "ETHUSDT", "b": "1599.5", "a": "1600.5"},
        }))
        self.assertIsNotNone(parsed_t)
        self.assertAlmostEqual(feed.latest_prices["ETHUSDT"], 1600.0, places=4)
        self.assertEqual(ticks[-1], ("ETHUSDT", 1600.0))

        parsed_u = feed.handle_user_message(json.dumps({
            "e": "ORDER_TRADE_UPDATE",
            "o": {"s": "ETHUSDT", "i": 999, "S": "BUY", "o": "LIMIT", "X": "FILLED", "x": "TRADE", "ap": "1600.2", "z": "0.05", "rp": "1.25", "n": "0.016"},
        }))
        self.assertIsNotNone(parsed_u)
        self.assertEqual(user_evts[-1]["status"], "FILLED")
        self.assertEqual(feed.get_status()["mode"], "REST_FALLBACK")

    def test_dashboard_payload_exposes_v22_scorecard_microstructure_and_ws(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(run_mode="paper", bot_capital_cap_usdt=250.54)
            rt = DashboardRuntime(
                cfg,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
            )
            rt.poll_once()
            payload = rt.get_state_payload("paper")
            self.assertIn("ai_alpha_scorecard", payload)
            self.assertIn("execution_microstructure", payload)
            self.assertIn("ws_feed", payload)
            self.assertIn("derivatives_factors", payload)
            self.assertEqual(payload["ws_feed"]["mode"], "REST_FALLBACK")


if __name__ == "__main__":
    unittest.main()
