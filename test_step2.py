"""Step 2 offline unit & integration tests (Risk Guardian, Binance Adapter, Gemini Committee, Shadow Arena)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

from ai_committee import (
    build_market_digest,
    compute_gemini_cost_usd,
    consult_gemini_committee,
    parse_committee_json,
)
from binance_client import BinanceClient, round_step, round_tick, sign_params
from config import DATA_3YR_DIR, SYMBOLS
from dashboard_server import DashboardRuntime, build_dashboard_payload
from env_loader import RuntimeConfig
from notifier import EmailNotifier
from risk_guardian import (
    CommitteeDecision,
    RiskState,
    check_drawdown_guard,
    check_order_guard,
    validate_committee_decision,
)
from shadow_arena import ShadowArena, V21PortfolioLedger, compute_market_snapshots


class Step2Tests(unittest.TestCase):
    def test_risk_guardian_clamps_weights_and_enforces_risk_off(self) -> None:
        raw = CommitteeDecision(
            regime_assessment="INVALID_REGIME",
            macro_override="NONE",
            target_weights={"DEFENSE_POOL": 0.02, "FUTURES_TREND": 0.90, "RANGE_GRID": 0.80},
            blacklist=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "FAKECOIN"],
            confidence=1.8,
            reasoning_summary="Test clamping",
        )
        val = validate_committee_decision(raw)
        self.assertEqual(val.regime_assessment, "CHOPPY")
        self.assertAlmostEqual(sum(val.target_weights.values()), 1.0, places=5)
        self.assertGreaterEqual(val.target_weights["DEFENSE_POOL"], 0.10)
        self.assertLessEqual(val.target_weights["FUTURES_TREND"], 0.80)
        self.assertLessEqual(val.target_weights["RANGE_GRID"], 0.35)
        self.assertEqual(len(val.blacklist), 4)
        self.assertNotIn("FAKECOIN", val.blacklist)
        self.assertEqual(val.confidence, 1.0)

        risk_off = validate_committee_decision(CommitteeDecision(macro_override="RISK_OFF"))
        self.assertEqual(risk_off.target_weights, {"DEFENSE_POOL": 1.0, "FUTURES_TREND": 0.0, "RANGE_GRID": 0.0})

    def test_risk_guardian_drawdown_soft_and_hard_cb(self) -> None:
        rs = RiskState(peak_equity=140.0)
        ok = check_drawdown_guard(135.0, rs)
        self.assertEqual(ok.scale_factor, 1.0)
        self.assertFalse(ok.trigger_flatten)

        soft = check_drawdown_guard(122.0, rs)  # -12.8%
        self.assertEqual(soft.scale_factor, 0.60)
        self.assertFalse(soft.trigger_flatten)

        hard = check_drawdown_guard(112.0, rs)  # -20%
        self.assertTrue(hard.trigger_flatten)
        self.assertTrue(hard.in_cooldown)
        self.assertEqual(rs.cb_triggers, 1)
        self.assertEqual(rs.cooldown_bars, 12)

        guard_too_big = check_order_guard(85.0, "ETHUSDT", "futures", 0.0, 140.0, 140.0)
        self.assertFalse(guard_too_big.allowed)
        guard_lev = check_order_guard(50.0, "ETHUSDT", "futures", 180.0, 140.0, 140.0)
        self.assertFalse(guard_lev.allowed)
        guard_ok = check_order_guard(45.0, "SOLUSDT", "futures", 50.0, 140.0, 140.0)
        self.assertTrue(guard_ok.allowed)

    def test_binance_signing_and_decimal_precision_rounding(self) -> None:
        self.assertEqual(round_step(1.23987, "0.01"), "1.23")
        self.assertEqual(round_step(0.000199, "1e-5"), "0.00019")
        self.assertEqual(round_tick(3456.789, "0.10"), "3456.7")
        qs = sign_params({"symbol": "ETHUSDT", "side": "BUY", "timestamp": 1700000000000}, "secret123")
        self.assertIn("symbol=ETHUSDT", qs)
        self.assertIn("&signature=", qs)
        self.assertEqual(len(qs.split("signature=")[1]), 64)

    def test_live_mode_safety_gate_blocks_unarmed_orders(self) -> None:
        cfg_paper = RuntimeConfig(run_mode="paper", live_confirm="YES_I_ACCEPT_140U_RISK", binance_api_key="k", binance_api_secret="s")
        self.assertFalse(cfg_paper.is_live_armed)
        cfg_unconfirmed = RuntimeConfig(run_mode="live", live_confirm="NO", binance_api_key="k", binance_api_secret="s")
        self.assertFalse(cfg_unconfirmed.is_live_armed)

        client = BinanceClient(cfg_unconfirmed)
        with self.assertRaises(PermissionError):
            client.place_futures_market_order("ETHUSDT", "BUY", "0.01")
        with self.assertRaises(PermissionError):
            client.place_spot_market_order("BTCUSDT", "BUY", quantity="0.001")

    def test_gemini_json_parsing_cost_and_fallback(self) -> None:
        fenced = """```json
        {"regime_assessment":"RISK_ON","macro_override":"NONE","target_weights":{"DEFENSE_POOL":0.25,"FUTURES_TREND":0.50,"RANGE_GRID":0.25},"blacklist":["DOGEUSDT"],"confidence":0.82,"reasoning_summary":"Momentum healthy."}
        ```"""
        dec = parse_committee_json(fenced)
        self.assertEqual(dec.regime_assessment, "RISK_ON")
        self.assertEqual(dec.blacklist, ["DOGEUSDT"])
        self.assertAlmostEqual(dec.confidence, 0.82)

        cfg = RuntimeConfig(gemini_api_key="test_key", gemini_input_price_per_1m=0.15, gemini_output_price_per_1m=0.60)
        self.assertAlmostEqual(compute_gemini_cost_usd(1_000_000, 500_000, cfg), 0.45, places=6)

        def mock_ok(url: str, payload: dict) -> dict:
            return {
                "candidates": [{"content": {"parts": [{"text": fenced}]}}],
                "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 180},
            }

        d_ok, meta_ok = consult_gemini_committee({"coins": {}}, cfg, transport=mock_ok)
        self.assertEqual(meta_ok["status"], "OK")
        self.assertEqual(meta_ok["prompt_tokens"], 1200)
        self.assertGreater(meta_ok["cost_usd"], 0.0)

        def mock_bad(url: str, payload: dict) -> dict:
            return {"candidates": [{"content": {"parts": [{"text": "not json at all"}]}}]}

        d_fb, meta_fb = consult_gemini_committee({"coins": {}}, cfg, transport=mock_bad)
        self.assertEqual(meta_fb["status"], "FALLBACK")
        self.assertEqual(d_fb.macro_override, "NONE")

    def test_shadow_arena_multi_cycle_persistence_and_dashboard(self) -> None:
        # Load cached 3yr data locally (pure offline)
        klines_full = {
            s: json.loads((DATA_3YR_DIR / f"klines_{s}_4h.json").read_text(encoding="utf-8"))
            for s in SYMBOLS
        }
        funding_full = {
            s: [(int(x["funding_time"]), float(x["funding_rate"])) for x in json.loads((DATA_3YR_DIR / f"funding_{s}.json").read_text(encoding="utf-8"))]
            for s in SYMBOLS
        }

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            state_path = tdir / "state" / "runtime_state.json"
            logs_dir = tdir / "logs"
            reports_dir = tdir / "reports"

            cfg = RuntimeConfig(run_mode="paper", gemini_api_key="mock", enable_news_feed=False, enable_group_d=True)

            def mock_gemini(url: str, payload: dict) -> dict:
                if "autonomous crypto perp trader" in payload["contents"][0]["parts"][0]["text"]:
                    txt = '{"actions":[{"symbol":"ETHUSDT","action":"OPEN_SHORT","notional_usdt":35}]}'
                else:
                    txt = '{"regime_assessment":"CHOPPY","macro_override":"NONE","target_weights":{"DEFENSE_POOL":0.30,"FUTURES_TREND":0.45,"RANGE_GRID":0.25},"blacklist":[],"confidence":0.7,"reasoning_summary":"Mock cycle OK."}'
                return {"candidates": [{"content": {"parts": [{"text": txt}]}}], "usageMetadata": {"promptTokenCount": 800, "candidatesTokenCount": 90}}

            # Run 5 sequential 4H cycles reloading ShadowArena from disk every cycle!
            last_snaps = None
            for step in range(5):
                offset = 5 - step
                k_slice = {s: klines_full[s][-320 - offset : len(klines_full[s]) - offset] for s in SYMBOLS}
                last_bar_ts = k_slice["BTCUSDT"][-1]["open_time"]
                f_slice = {s: [x for x in funding_full[s] if x[0] <= last_bar_ts][-30:] for s in SYMBOLS}
                snaps = compute_market_snapshots(k_slice, f_slice)
                last_snaps = snaps

                arena = ShadowArena(state_path=state_path, logs_dir=logs_dir, reports_dir=reports_dir)
                res = arena.run_cycle(snaps, cfg, gemini_transport=mock_gemini)
                self.assertEqual(res["cycle"], step + 1)

            self.assertTrue(state_path.exists())
            self.assertTrue((logs_dir / "decisions.jsonl").exists())
            self.assertTrue((reports_dir / "live_dashboard.md").exists())
            dash = (reports_dir / "live_dashboard.md").read_text(encoding="utf-8")
            self.assertIn("Group C", dash)
            self.assertIn("Group D", dash)

            # Test kill switch flattens cleanly
            (state_path.parent / "KILL_SWITCH").write_text("STOP", encoding="utf-8")
            arena2 = ShadowArena(state_path=state_path, logs_dir=logs_dir, reports_dir=reports_dir)
            ks_res = arena2.run_cycle(last_snaps, cfg, gemini_transport=mock_gemini)
            self.assertEqual(ks_res["status"], "KILL_SWITCH_ACTIVE")
            gc = arena2.state["group_c"]
            self.assertEqual(len(gc.spot_positions), 0)
            self.assertEqual(len(gc.fut_positions), 0)
            self.assertEqual(len(gc.grid_positions), 0)
            self.assertIsNone(gc.arb_pos)

    def test_external_agent_decision_workflow(self) -> None:
        klines_full = {
            s: json.loads((DATA_3YR_DIR / f"klines_{s}_4h.json").read_text(encoding="utf-8"))
            for s in SYMBOLS
        }
        funding_full = {
            s: [(int(x["funding_time"]), float(x["funding_rate"])) for x in json.loads((DATA_3YR_DIR / f"funding_{s}.json").read_text(encoding="utf-8"))]
            for s in SYMBOLS
        }
        k_slice = {s: klines_full[s][-320:] for s in SYMBOLS}
        f_slice = {s: funding_full[s][-30:] for s in SYMBOLS}
        snaps = compute_market_snapshots(k_slice, f_slice)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            state_path = tdir / "state" / "runtime_state.json"
            arena = ShadowArena(state_path=state_path, logs_dir=tdir / "logs", reports_dir=tdir / "reports")
            cfg = RuntimeConfig(run_mode="paper", enable_news_feed=False, fut_entry_mode="immediate")

            snaps_path, digest_path = arena.prepare_digest(snaps, cfg, fetch_fng=False)
            self.assertTrue(snaps_path.exists())
            self.assertTrue(digest_path.exists())

            ext_path = tdir / "state" / "external_decision.json"
            ext_path.write_text(
                json.dumps({
                    "regime_assessment": "RISK_ON",
                    "macro_override": "NONE",
                    "target_weights": {"DEFENSE_POOL": 0.05, "FUTURES_TREND": 0.90, "RANGE_GRID": 0.40},
                    "blacklist": ["DOGEUSDT"],
                    "confidence": 0.85,
                    "reasoning_summary": "Antigravity Chair test.",
                }),
                encoding="utf-8",
            )
            res = arena.run_cycle(snaps, cfg, external_decision_path=ext_path)
            self.assertEqual(res["ai_status"], "AGENT_CHAIR")
            self.assertEqual(res["cost_usd"], 0.0)
            self.assertLessEqual(res["weights"]["FUTURES_TREND"], 0.80)
            self.assertGreaterEqual(res["weights"]["DEFENSE_POOL"], 0.10)
            self.assertAlmostEqual(sum(res["weights"].values()), 1.0, places=5)

    def test_live_reconciliation_syncs_exchange_closed_position_without_duplicate_order(self) -> None:
        calls: list[tuple[str, str]] = []

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            calls.append((method, url))
            if "/fapi/v2/positionRisk" in url:
                return []  # Exchange already closed ETHUSDT via STOP_MARKET
            if "/fapi/v1/allOpenOrders" in url:
                return {"code": 200}
            return {}

        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_140U_RISK", binance_api_key="k", binance_api_secret="s")
        client = BinanceClient(cfg, transport=mock_transport)
        ledger = V21PortfolioLedger(name="TestLive")
        ledger.fut_positions["ETHUSDT"] = {
            "side": 1, "qty": 0.02, "entry_price": 2500.0, "entry_fee": 0.025,
            "stop_price": 2400.0, "highest_high": 2520.0, "lowest_low": 2480.0,
        }
        snaps = {
            "ETHUSDT": {"open": 2410.0, "high": 2420.0, "low": 2390.0, "close": 2405.0, "atr": 30.0},
        }
        trades_log: list[dict] = []
        rec = ledger.reconcile_live_positions(snaps, client, trades_log)
        self.assertEqual(rec, ["FUTURES_TREND:ETHUSDT"])
        self.assertEqual(len(ledger.fut_positions), 0)
        self.assertEqual(trades_log[0]["reason"], "EXCHANGE_AUTO_CLOSED")
        # Ensure zero POST order calls were emitted!
        self.assertFalse(any(m == "POST" and "/order" in u for m, u in calls))

    def test_live_trailing_stop_replaces_exchange_stop_order(self) -> None:
        calls: list[tuple[str, str, str]] = []

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            body_s = body.decode("utf-8") if body else ""
            calls.append((method, url, body_s))
            if "/fapi/v2/positionRisk" in url:
                return [{"symbol": "ETHUSDT", "positionAmt": "0.02", "entryPrice": "2500", "unRealizedProfit": "6"}]
            if "/api/v3/account" in url:
                return {"balances": []}
            return {"orderId": 123}

        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_140U_RISK", binance_api_key="k", binance_api_secret="s")
        client = BinanceClient(cfg, transport=mock_transport)
        ledger = V21PortfolioLedger(name="TestTrail")
        ledger.fut_positions["ETHUSDT"] = {
            "side": 1, "qty": 0.02, "entry_price": 2500.0, "entry_fee": 0.025,
            "stop_price": 2400.0, "highest_high": 2520.0, "lowest_low": 2480.0,
        }
        # Minimal 10-coin snapshot dict with ETHUSDT rallying to 2800 so trailing stop tightens (>0.3%)
        snaps = {}
        for s in SYMBOLS:
            snaps[s] = {
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                "ema20": 100.0, "ema60": 105.0, "ema120": 105.0, "ema300": 110.0,
                "atr": 2.0, "adx": 15.0, "rsi": 50.0, "vol": 0.5, "ret_14d": 0.0,
                "funding_events": [], "funding_last_6": [], "funding_7d_ann": 0.0,
            }
        snaps["ETHUSDT"].update({"open": 2750.0, "high": 2800.0, "low": 2740.0, "close": 2790.0, "ema20": 2650.0, "ema60": 2550.0, "atr": 30.0})

        dec = validate_committee_decision(CommitteeDecision(macro_override="NONE", target_weights={"DEFENSE_POOL": 0.3, "FUTURES_TREND": 0.45, "RANGE_GRID": 0.25}))
        filters = {"spot": {s: {"stepSize": "0.0001", "tickSize": "0.01"} for s in SYMBOLS}, "futures": {s: {"stepSize": "0.001", "tickSize": "0.01"} for s in SYMBOLS}}
        ledger.step_cycle(snaps, dec, is_live=True, client=client, filters=filters, trades_log=[])

        self.assertGreater(ledger.fut_positions["ETHUSDT"]["stop_price"], 2400.0)
        self.assertTrue(any(m == "DELETE" and "allOpenOrders" in u for m, u, _ in calls))
        self.assertTrue(any(m == "DELETE" and "algoOpenOrders" in u for m, u, _ in calls))
        self.assertTrue(any(m == "POST" and "/fapi/v1/algoOrder" in u and "STOP_MARKET" in b and "triggerPrice=" in b for m, u, b in calls))

    def test_binance_4xx_error_is_not_retried_and_includes_body(self) -> None:
        import io
        import urllib.error
        from unittest.mock import patch

        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s")
        client = BinanceClient(cfg)
        attempts = 0

        def fake_open(req, timeout=15):
            nonlocal attempts
            attempts += 1
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"code":-4120,"msg":"Order type not supported"}'),
            )

        with patch.object(client._opener, "open", side_effect=fake_open):
            with self.assertRaises(RuntimeError) as ctx:
                client._request("POST", "https://fapi.binance.com/fapi/v1/order", retries=3)
        self.assertEqual(attempts, 1)
        self.assertIn("-4120", str(ctx.exception))

    def test_watch_tick_realtime_stop_loss_and_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            state_path = tdir / "state" / "runtime_state.json"
            logs_dir = tdir / "logs"
            reports_dir = tdir / "reports"
            cfg = RuntimeConfig(run_mode="paper", enable_news_feed=False, fut_entry_mode="immediate")

            arena1 = ShadowArena(state_path=state_path, logs_dir=logs_dir, reports_dir=reports_dir)
            # Simulate an open SHORT on AVAXUSDT written by another process (--apply-decision)
            arena_writer = ShadowArena(state_path=state_path, logs_dir=logs_dir, reports_dir=reports_dir)
            arena_writer.state["group_c"].fut_positions["AVAXUSDT"] = {
                "side": -1, "qty": 3.0, "entry_price": 6.50, "entry_fee": 0.01,
                "stop_price": 6.90, "highest_high": 6.50, "lowest_low": 6.50,
            }
            arena_writer.save()
            # Ensure mtime advances deterministically
            arena1._last_mtime = 0.0

            base_prices = {s: 100.0 for s in SYMBOLS}
            base_prices["BTCUSDT"] = 59000.0
            base_prices["AVAXUSDT"] = 6.40  # profitable, inside stop (< 6.90)

            res1 = arena1.watch_tick(base_prices, cfg, write_dashboard=True)
            self.assertIn("FUT:AVAXUSDT", res1["open_c"])
            self.assertEqual(res1["events"], [])
            self.assertGreater(res1["eq_c"], 140.0)
            self.assertTrue((reports_dir / "live_dashboard.md").exists())

            # Price spikes above 6.90 stop -> immediate real-time stop loss!
            spike_prices = dict(base_prices)
            spike_prices["AVAXUSDT"] = 6.95
            res2 = arena1.watch_tick(spike_prices, cfg, write_dashboard=True)
            self.assertIn("C:RT_SL:FUT:AVAXUSDT", res2["events"])
            self.assertEqual(res2["open_c"], {})
            self.assertTrue((logs_dir / "trades.jsonl").exists())

    def test_dashboard_payload_per_coin_unrealized_pnl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            arena.state["group_c"].fut_positions["AVAXUSDT"] = {
                "side": -1, "qty": 3.0, "entry_price": 6.50, "entry_fee": 0.01,
                "stop_price": 6.90, "highest_high": 6.50, "lowest_low": 6.50,
            }
            arena.save()
            prices = {s: 100.0 for s in SYMBOLS}
            prices["BTCUSDT"] = 59000.0
            prices["AVAXUSDT"] = 6.20  # 3.0 * (6.50 - 6.20) = +0.90 USDT unrealized

            cfg = RuntimeConfig(run_mode="paper")
            payload = build_dashboard_payload(arena, cfg, prices)
            self.assertEqual(len(payload["coins"]), len(SYMBOLS))
            self.assertEqual(len(SYMBOLS), 14)
            for new_sym in ("ZECUSDT", "PAXGUSDT", "XLMUSDT", "FILUSDT"):
                self.assertIn(new_sym, SYMBOLS)
            self.assertEqual(len(payload["open_positions_c"]), 1)
            op = payload["open_positions_c"][0]
            self.assertEqual(op["symbol"], "AVAXUSDT")
            self.assertAlmostEqual(op["unrealized_pnl"], 0.90, places=3)
            self.assertGreater(op["dist_to_stop_pct"], 0.0)
            avax_row = next(c for c in payload["coins"] if c["symbol"] == "AVAXUSDT")
            self.assertAlmostEqual(avax_row["unrealized_pnl_c"], 0.90, places=3)
            self.assertEqual(avax_row["pos_side_c"], "SHORT")

    def test_dual_mode_dashboard_isolation_and_live_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(run_mode="paper", binance_api_key="", binance_api_secret="")
            rt = DashboardRuntime(
                cfg,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            rt.arenas["paper"].state["group_c"].fut_positions["AVAXUSDT"] = {
                "side": -1, "qty": 3.0, "entry_price": 6.50, "entry_fee": 0.01,
                "stop_price": 6.90, "highest_high": 6.50, "lowest_low": 6.50,
            }
            rt.arenas["paper"].save()

            paper_view = rt.get_state_payload(view="paper")
            live_view = rt.get_state_payload(view="live")
            self.assertEqual(len(paper_view["open_positions_c"]), 1)
            self.assertEqual(len(live_view["open_positions_c"]), 0)
            self.assertTrue(paper_view["engine_status"]["paper_running"])
            self.assertFalse(paper_view["engine_status"]["live_running"])

            ok_pause, _ = rt.control_engine("paper", "pause")
            self.assertTrue(ok_pause)
            self.assertFalse(rt.running["paper"])
            ok_start, _ = rt.control_engine("paper", "start")
            self.assertTrue(ok_start)
            self.assertTrue(rt.running["paper"])

            # Live cannot start without Binance keys in .env
            ok_live, err_live = rt.control_engine("live", "start", confirm="YES_I_ACCEPT_140U_RISK")
            self.assertFalse(ok_live)
            self.assertIn("error", err_live)

            # With keys present, wrong confirmation fails; right confirmation arms live
            (tdir / ".env").write_text("BINANCE_API_KEY=testk\nBINANCE_API_SECRET=tests\n", encoding="utf-8")
            ok_bad_c, _ = rt.control_engine("live", "start", confirm="WRONG")
            self.assertFalse(ok_bad_c)
            ok_good, _ = rt.control_engine("live", "start", confirm="YES_I_ACCEPT_140U_RISK")
            self.assertTrue(ok_good)
            self.assertTrue(rt.running["live"])
            self.assertTrue(rt.live_cfg.is_live_armed)

    def test_dashboard_monthly_progress_and_risk_assessment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            prices = {s: 100.0 for s in SYMBOLS}
            prices["BTCUSDT"] = 59000.0
            cfg = RuntimeConfig(run_mode="paper")
            p_low = build_dashboard_payload(arena, cfg, prices)
            self.assertEqual(p_low["risk_assessment"]["level"], "LOW")
            self.assertGreater(p_low["monthly_progress"]["time_progress_pct"], 0.0)
            self.assertAlmostEqual(p_low["monthly_progress"]["cny_estimate"], p_low["groups"]["C"]["equity"] * 7.20, places=1)
            self.assertTrue(all(len(c["strategy_tags"]) >= 1 for c in p_low["coins"]))

            # Simulate deep drawdown -> HIGH risk
            arena.state["group_c"].fut_cash = 40.0
            p_high = build_dashboard_payload(arena, cfg, prices)
            self.assertEqual(p_high["risk_assessment"]["level"], "HIGH")

    @staticmethod
    def _build_synthetic_snapshots(avax_short_signal: bool = True) -> dict[str, dict]:
        snaps: dict[str, dict] = {}
        for s in SYMBOLS:
            snaps[s] = {
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                "ret_24h": -0.02, "ret_7d": -0.02, "ret_14d": -0.02,
                "ema20": 101.0, "ema60": 104.0, "ema120": 108.0, "ema300": 120.0,
                "vs_ema60": -0.038, "vs_ema300": -0.166,
                "atr": 2.0, "atr_pct": 0.02, "adx": 14.0, "rsi": 45.0, "vol": 0.50,
                "funding_events": [], "funding_last_6": [0.0001] * 6, "funding_7d_ann": 0.02,
            }
        snaps["BTCUSDT"].update({
            "close": 59000.0, "open": 59200.0, "high": 59500.0, "low": 58800.0,
            "ema20": 60000.0, "ema60": 61500.0, "ema120": 64000.0, "ema300": 72000.0,
            "atr": 1000.0, "adx": 17.1, "rsi": 40.0,
        })
        if avax_short_signal:
            snaps["AVAXUSDT"].update({
                "open": 6.50, "high": 6.55, "low": 6.45, "close": 6.48,
                "ema20": 6.60, "ema60": 6.80, "ema120": 7.10, "ema300": 8.40,
                "ret_14d": -0.19, "atr": 0.14, "adx": 19.5, "rsi": 41.0, "vol": 0.55,
            })
        return snaps

    def test_realtime_10s_signal_confirmation_and_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            cfg = RuntimeConfig(run_mode="paper", enable_news_feed=False, fut_entry_mode="immediate")
            live_snaps = self._build_synthetic_snapshots(avax_short_signal=True)
            prices = {s: float(live_snaps[s]["close"]) for s in SYMBOLS}
            tracker: dict = {"streaks": {}, "cooldowns": {}}

            # Tick 1 & 2: signal confirmed 1/3, 2/3 -> must NOT open yet
            r1 = arena.watch_tick(prices, cfg, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, reentry_cooldown_sec=1800.0)
            self.assertEqual(r1["open_c"], {})
            self.assertEqual(r1["scan_summary"]["per_coin"]["AVAXUSDT"]["status"], "CONFIRMING")

            r2 = arena.watch_tick(prices, cfg, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, reentry_cooldown_sec=1800.0)
            self.assertEqual(r2["open_c"], {})

            # Tick 3: confirmed 3/3 -> opens FUTURES_TREND SHORT on AVAXUSDT
            r3 = arena.watch_tick(prices, cfg, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, reentry_cooldown_sec=1800.0)
            self.assertIn("FUT:AVAXUSDT", r3["open_c"])
            self.assertEqual(r3["open_c"]["FUT:AVAXUSDT"], "SHORT")
            self.assertTrue(any("C:RT_OPEN:FUTURES_TREND:AVAXUSDT:SHORT" in e for e in r3["events"]))

            # Trigger real-time stop-loss -> closes and starts 30-min re-entry cooldown
            stop_px = arena.state["group_c"].fut_positions["AVAXUSDT"]["stop_price"]
            spike_prices = dict(prices)
            spike_prices["AVAXUSDT"] = stop_px + 0.05
            live_snaps["AVAXUSDT"]["close"] = stop_px + 0.05
            r4 = arena.watch_tick(spike_prices, cfg, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, reentry_cooldown_sec=1800.0)
            self.assertEqual(r4["open_c"], {})
            self.assertIn("C:RT_SL:FUT:AVAXUSDT", r4["events"])

            # Subsequent 3 ticks with signal still active remain blocked by cooldown
            live_snaps["AVAXUSDT"]["close"] = 6.48
            for _ in range(3):
                rcd = arena.watch_tick(prices, cfg, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, reentry_cooldown_sec=1800.0)
            self.assertEqual(rcd["open_c"], {})
            self.assertEqual(rcd["scan_summary"]["per_coin"]["AVAXUSDT"]["status"], "COOLDOWN")

    def test_realtime_trailing_stop_tightening(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            cfg = RuntimeConfig(run_mode="paper", enable_news_feed=False, fut_entry_mode="immediate")
            live_snaps = self._build_synthetic_snapshots(avax_short_signal=True)
            arena.state["group_c"].fut_positions["AVAXUSDT"] = {
                "side": -1, "qty": 3.0, "entry_price": 6.50, "entry_fee": 0.01,
                "stop_price": 6.95, "highest_high": 6.50, "lowest_low": 6.50,
            }
            arena.save()

            # Price drops sharply -> lowest_low drops and trailing stop tightens downward (< 6.95)
            live_snaps["AVAXUSDT"]["close"] = 6.10
            live_snaps["AVAXUSDT"]["atr"] = 0.14
            prices = {s: float(live_snaps[s]["close"]) for s in SYMBOLS}
            res = arena.watch_tick(prices, cfg, write_dashboard=False, live_snapshots=live_snaps, confirm_ticks=3)
            new_stop = arena.state["group_c"].fut_positions["AVAXUSDT"]["stop_price"]
            self.assertLess(new_stop, 6.95)
            self.assertIn("C:RT_TRAIL:FUT:AVAXUSDT", res["events"])

    def test_dashboard_live_strategy_monitor_and_auto_4h(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(run_mode="paper", binance_api_key="", binance_api_secret="")
            rt = DashboardRuntime(
                cfg,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            rt.poll_once()
            payload = rt.get_state_payload(view="paper")
            sm = payload["strategy_monitor"]
            self.assertGreaterEqual(sm["scan_count"], 1)
            self.assertGreaterEqual(sm["next_4h_countdown_sec"], 0)
            self.assertTrue(all(bool(c.get("scan_detail")) for c in payload["coins"]))
            self.assertTrue(all(float(c.get("adx", 0.0)) > 0.0 for c in payload["coins"]))

            # Explicit check_and_run_auto_4h advances cycles once per 4H slot
            ran = rt.check_and_run_auto_4h(cur_slot=rt._current_4h_slot())
            self.assertEqual(ran, ["paper"])
            self.assertEqual(rt.arenas["paper"].state["cycles"], 1)
            ran_again = rt.check_and_run_auto_4h(cur_slot=rt._current_4h_slot())
            self.assertEqual(ran_again, [])

    def test_dashboard_hot_reloads_external_decision_and_rebalances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(run_mode="paper", binance_api_key="", binance_api_secret="")
            rt = DashboardRuntime(
                cfg,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            ext_p = tdir / "state" / "paper" / "external_decision.json"
            ext_p.parent.mkdir(parents=True, exist_ok=True)
            ext_p.write_text(
                json.dumps(
                    {
                        "regime_assessment": "RISK_ON",
                        "macro_override": "NONE",
                        "target_weights": {"DEFENSE_POOL": 0.20, "FUTURES_TREND": 0.55, "RANGE_GRID": 0.25},
                        "blacklist": [],
                        "confidence": 0.88,
                        "reasoning_summary": "测试热更新：趋势转强，提高双向趋势池至 55%。",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            price_snaps = {s: {"close": 100.0} for s in SYMBOLS}
            price_snaps["BTCUSDT"] = {"close": 60000.0}

            self.assertTrue(rt.sync_external_decision_if_changed("paper", price_snaps))
            self.assertFalse(rt.sync_external_decision_if_changed("paper", price_snaps))

            gc = rt.arenas["paper"].state["group_c"]
            self.assertAlmostEqual(gc.defense_cash, 28.0, delta=0.5)
            self.assertAlmostEqual(gc.fut_cash, 77.0, delta=0.5)
            self.assertAlmostEqual(gc.grid_cash, 35.0, delta=0.5)

            payload = rt.get_state_payload(view="paper")
            self.assertAlmostEqual(payload["latest_decision"]["weights"]["FUTURES_TREND"], 0.55, places=4)
            self.assertIn("测试热更新", payload["latest_decision"]["reasoning"])
            pct_by_bucket = {b["name"]: b["target_pct"] for b in payload["buckets_c"]}
            self.assertEqual(pct_by_bucket, {"DEFENSE_POOL": 20.0, "FUTURES_TREND": 55.0, "RANGE_GRID": 25.0})

    def test_live_custom_capital_251_5_scaling_and_order_guard(self) -> None:
        self.assertTrue(check_order_guard(95.0, "ETHUSDT", "futures", 0.0, 251.5, 251.5).allowed)
        self.assertFalse(check_order_guard(130.0, "ETHUSDT", "futures", 0.0, 251.5, 251.5).allowed)
        self.assertTrue(
            RuntimeConfig(
                run_mode="live",
                live_confirm="YES_I_ACCEPT_LIVE_RISK",
                binance_api_key="k",
                binance_api_secret="s",
            ).is_live_armed
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(run_mode="paper", bot_capital_cap_usdt=251.5, binance_api_key="", binance_api_secret="")
            rt = DashboardRuntime(
                cfg,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            live_payload = rt.get_state_payload(view="live")
            self.assertAlmostEqual(live_payload["meta"]["initial_capital"], 251.5, places=2)
            self.assertAlmostEqual(live_payload["meta"]["target_monthly_usdt"], round(251.5 * 0.03, 2), places=2)
            self.assertAlmostEqual(live_payload["groups"]["C"]["equity"], 251.5, places=2)
            self.assertAlmostEqual(live_payload["groups"]["A"]["equity"], 251.5, places=2)
            self.assertAlmostEqual(sum(b["equity"] for b in live_payload["buckets_c"]), 251.5, delta=0.05)

    def test_fetch_live_market_tickers_uses_futures_and_spot_btc_24h(self) -> None:
        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            if "/fapi/v1/ticker/24hr" in url:
                return [
                    {"symbol": "BTCUSDT", "lastPrice": "59310.0", "priceChangePercent": "-1.25"},
                    {"symbol": "ETHUSDT", "lastPrice": "1645.32", "priceChangePercent": "-1.48"},
                    {"symbol": "AVAXUSDT", "lastPrice": "6.434", "priceChangePercent": "-2.55"},
                ]
            if "/api/v3/ticker/24hr" in url and "BTCUSDT" in url:
                return {"symbol": "BTCUSDT", "lastPrice": "59368.01", "priceChangePercent": "-1.15"}
            if "/api/v3/ticker/price" in url:
                return [{"symbol": s, "price": "100.0"} for s in SYMBOLS]
            return {}

        cfg = RuntimeConfig(run_mode="paper")
        cli = BinanceClient(cfg, transport=mock_transport)
        prices, r24h = cli.fetch_live_market_tickers(SYMBOLS)
        self.assertAlmostEqual(prices["ETHUSDT"], 1645.32, places=2)
        self.assertAlmostEqual(prices["AVAXUSDT"], 6.434, places=3)
        self.assertAlmostEqual(prices["BTCUSDT"], 59368.01, places=2)
        self.assertAlmostEqual(r24h["AVAXUSDT"], -2.55, places=2)
        self.assertAlmostEqual(r24h["BTCUSDT"], -1.15, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(state_path=tdir / "state" / "runtime_state.json", logs_dir=tdir / "logs", reports_dir=tdir / "reports")
            payload = build_dashboard_payload(arena, cfg, prices, live_r24h=r24h)
            avax_row = next(c for c in payload["coins"] if c["symbol"] == "AVAXUSDT")
            btc_row = next(c for c in payload["coins"] if c["symbol"] == "BTCUSDT")
            self.assertAlmostEqual(avax_row["r24h"], -2.55, places=2)
            self.assertAlmostEqual(btc_row["r24h"], -1.15, places=2)

    def test_email_notifier_trade_closed_formatting_and_cooldown_and_hot_reload(self) -> None:
        sent_msgs: list[tuple[str, str]] = []

        def mock_transport(msg, cfg_arg) -> None:
            sent_msgs.append((str(msg["Subject"]), msg.get_body(preferencelist=("plain",)).get_content()))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            env_file = tdir / ".env"
            env_file.write_text(
                "SMTP_HOST=smtp.qq.com\nSMTP_PORT=465\nSMTP_USER=trader@example.com\nSMTP_PASSWORD=\nALERT_EMAIL_TO=trader@example.com\nEMAIL_NOTIFY_ENABLED=true\nEMAIL_ERROR_COOLDOWN_SEC=900\n",
                encoding="utf-8",
            )
            cfg = RuntimeConfig(
                smtp_host="smtp.qq.com",
                smtp_port=465,
                smtp_user="trader@example.com",
                smtp_password="auth_code_16chars",
                alert_email_to="trader@example.com",
                email_notify_enabled=True,
                email_error_cooldown_sec=900,
            )
            notifier = EmailNotifier(cfg, logs_dir=tdir / "logs", transport=mock_transport)

            account = {
                "equity": 252.40,
                "cny_estimate": 1817.28,
                "initial_capital": 250.54,
                "total_profit_usdt": 1.86,
                "total_profit_pct": 0.74,
                "realized_pnl": 1.86,
                "trades_count": 2,
                "win_rate": 100.0,
                "open_positions": [
                    {
                        "sleeve": "FUTURES_TREND",
                        "symbol": "ETHUSDT",
                        "side": "SHORT",
                        "qty": 0.023,
                        "entry_price": 1641.19,
                        "mark_price": 1630.0,
                        "unrealized_pnl": 0.257,
                        "unrealized_pct": 0.68,
                    }
                ],
            }
            fut_win_trade = {
                "ts": "2026-11-29T04:00:00+00:00",
                "group": "Group-C (V2.1 + Gemini)",
                "sleeve": "FUTURES_TREND",
                "market_type": "U本位永续合约",
                "symbol": "AVAXUSDT",
                "side": "SHORT",
                "qty": 6.0,
                "entry_price": 6.4338,
                "exit_price": 5.90,
                "notional": 38.6028,
                "pnl_usdt": 3.16,
                "return_pct": 8.19,
                "fees_usdt": 0.04,
                "reason": "RT_STOP_LOSS",
            }
            ok, _ = notifier.notify_trade_closed(fut_win_trade, account, async_send=False)
            self.assertTrue(ok)
            self.assertEqual(len(sent_msgs), 1)
            subj1, body1 = sent_msgs[-1]
            self.assertIn("盈利 +3.16 U", subj1)
            self.assertIn("AVAXUSDT", body1)
            self.assertIn("U本位永续合约", body1)
            self.assertIn("动态移动止盈触发", body1)
            self.assertIn("6.4338", body1)
            self.assertIn("5.9000", body1)
            self.assertIn("252.40 USDT", body1)
            self.assertIn("ETHUSDT", body1)

            spot_loss_trade = {
                "ts": "2026-11-29T05:00:00+00:00",
                "group": "Group-C (V2.1 + Gemini)",
                "sleeve": "SPOT_CORE",
                "market_type": "现货",
                "symbol": "BTCUSDT",
                "side": "LONG",
                "qty": 0.001,
                "entry_price": 60000.0,
                "exit_price": 58500.0,
                "notional": 60.0,
                "pnl_usdt": -1.62,
                "return_pct": -2.70,
                "fees_usdt": 0.12,
                "reason": "STOP_LOSS",
            }
            ok_spot, _ = notifier.notify_trade_closed(spot_loss_trade, account, async_send=False)
            self.assertTrue(ok_spot)
            self.assertIn("亏损 -1.62 U", sent_msgs[-1][0])
            self.assertIn("现货", sent_msgs[-1][1])
            self.assertIn("止损保护触发", sent_msgs[-1][1])

            # Cooldown deduplication + recovery
            a1, _ = notifier.notify_system_alert("live_poll_error", "CRITICAL", "扫盘异常", "timeout", account, async_send=False)
            a2, _ = notifier.notify_system_alert("live_poll_error", "CRITICAL", "扫盘异常", "timeout 2", account, async_send=False)
            a3, _ = notifier.notify_system_alert("protective_order:AVAXUSDT", "CRITICAL", "止损单失败", "err", account, async_send=False)
            self.assertTrue(a1)
            self.assertFalse(a2)
            self.assertTrue(a3)
            r1, _ = notifier.notify_system_recovered(account, async_send=False)
            r2, _ = notifier.notify_system_recovered(account, async_send=False)
            self.assertTrue(r1)
            self.assertFalse(r2)

            # Hot reload .env when SMTP_PASSWORD is later filled in
            cfg_unready = RuntimeConfig(smtp_host="smtp.qq.com", smtp_port=465, smtp_user="trader@example.com", smtp_password="", alert_email_to="trader@example.com")
            hot_notifier = EmailNotifier(cfg_unready, env_path=env_file, logs_dir=tdir / "logs", transport=mock_transport)
            ok_before, _ = hot_notifier.send_test_email(account)
            self.assertFalse(ok_before)

            import os as _os
            import time as _time
            env_file.write_text(
                "SMTP_HOST=smtp.qq.com\nSMTP_PORT=465\nSMTP_USER=trader@example.com\nSMTP_PASSWORD=reloaded_code\nALERT_EMAIL_TO=trader@example.com\nEMAIL_NOTIFY_ENABLED=true\nEMAIL_ERROR_COOLDOWN_SEC=900\n",
                encoding="utf-8",
            )
            now_m = _time.time() + 5.0
            _os.utime(env_file, (now_m, now_m))
            ok_after, _ = hot_notifier.send_test_email(account)
            self.assertTrue(ok_after)
            self.assertIn("测试成功", sent_msgs[-1][0])

    def test_live_open_and_close_trigger_email_but_paper_and_shadow_do_not(self) -> None:
        sent_msgs: list[tuple[str, str]] = []

        def mock_transport(msg, cfg_arg) -> None:
            sent_msgs.append((str(msg["Subject"]), msg.get_body(preferencelist=("plain",)).get_content()))

        class DummyLiveClient:
            def fetch_exchange_filters(self, symbols):
                return {"spot": {s: {"stepSize": "0.0001", "tickSize": "0.01"} for s in symbols}, "futures": {s: {"stepSize": "0.001", "tickSize": "0.001"} for s in symbols}}

            def get_futures_positions(self):
                return {}

            def set_futures_leverage(self, symbol, leverage=2):
                return {"leverage": leverage}

            def place_futures_market_order(self, symbol, side, quantity, reduce_only=False):
                return {"symbol": symbol, "side": side, "avgPrice": "6.00"}

            def place_futures_stop_market(self, symbol, side, stop_price):
                return {"algoId": 123}

            def cancel_all_open_orders(self, symbol, market="futures"):
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(
                run_mode="live",
                live_confirm="YES_I_ACCEPT_LIVE_RISK",
                bot_capital_cap_usdt=250.54,
                binance_api_key="k",
                binance_api_secret="s",
                smtp_host="smtp.qq.com",
                smtp_port=465,
                smtp_user="trader@example.com",
                smtp_password="auth_code",
                alert_email_to="trader@example.com",
            )
            rt = DashboardRuntime(
                cfg,
                client=DummyLiveClient(),
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=mock_transport,
            )
            rt.live_prices = {s: 100.0 for s in SYMBOLS}
            rt.live_prices["AVAXUSDT"] = 6.00
            snaps = {s: {"close": rt.live_prices[s], "atr": 0.15, "vol": 0.4} for s in SYMBOLS}
            snaps["AVAXUSDT"] = {"close": 6.50, "atr": 0.15, "vol": 0.4}

            # 1) Opening LIVE Group C position MUST send exactly 1 open email (pending limits must not)
            gc_live = rt.arenas["live"].state["group_c"]
            opened = gc_live._open_fut("AVAXUSDT", -1, snaps, 100.0, 1.0, 250.54, True, rt.live_client, rt.live_client.fetch_exchange_filters(SYMBOLS), 250.54)
            self.assertTrue(opened)
            for th in list(rt.notifier._threads):
                th.join(timeout=2.0)
            self.assertEqual(len(sent_msgs), 1)
            open_subj, open_body = sent_msgs[0]
            self.assertIn("实盘开仓", open_subj)
            self.assertIn("AVAXUSDT", open_subj)
            self.assertIn("保护止损价:", open_body)

            # 2) Opening/Closing Paper Group C and Live Shadow Group B must NOT send email
            paper_trades: list[dict] = []
            gc_paper = rt.arenas["paper"].state["group_c"]
            gc_paper._open_fut("ETHUSDT", -1, {s: {"close": 1600.0, "atr": 20.0, "vol": 0.4} for s in SYMBOLS}, 60.0, 1.0, 140.0, False, None, None, 140.0)
            gc_paper._close_fut("FUTURES_TREND", gc_paper.fut_positions, "ETHUSDT", 1550.0, "TREND_FLIP", False, False, None, None, paper_trades)
            rt.arenas["paper"]._append_jsonl("trades.jsonl", paper_trades)

            gb_live = rt.arenas["live"].state["group_b"]
            gb_trades: list[dict] = []
            gb_live._open_fut("ETHUSDT", -1, {s: {"close": 1600.0, "atr": 20.0, "vol": 0.4} for s in SYMBOLS}, 60.0, 1.0, 250.54, False, None, None, 250.54)
            gb_live._close_fut("FUTURES_TREND", gb_live.fut_positions, "ETHUSDT", 1550.0, "TREND_FLIP", False, False, None, None, gb_trades)
            rt.arenas["live"]._append_jsonl("trades.jsonl", gb_trades)
            self.assertEqual(len(sent_msgs), 1)

            # 3) Closing LIVE Group C MUST send close email
            ok_close, res_close = rt.close_position("live", "FUTURES_TREND", "AVAXUSDT")
            self.assertTrue(ok_close, res_close)
            for th in list(rt.notifier._threads):
                th.join(timeout=2.0)
            self.assertEqual(len(sent_msgs), 2)
            subj, body = sent_msgs[1]
            self.assertIn("AVAXUSDT", subj)
            self.assertIn("U本位永续合约", body)
            self.assertIn("6.0000 USDT", body)
            self.assertIn("当前账户总资产:", body)

    def test_binance_time_offset_resync_on_1021(self) -> None:
        calls: list[str] = []
        state = {"signed_attempts": 0}

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            calls.append(url)
            if "/fapi/v1/time" in url:
                import time as _t
                return {"serverTime": int(_t.time() * 1000) - 8000}
            if "/fapi/v2/account" in url:
                state["signed_attempts"] += 1
                if state["signed_attempts"] == 1:
                    raise RuntimeError('Binance GET https://fapi.binance.com/fapi/v2/account failed: HTTP 400: {"code":-1021,"msg":"Timestamp for this request is outside of the recvWindow."}')
                return {"totalWalletBalance": "176.45", "availableBalance": "138.36"}
            return {}

        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s")
        cli = BinanceClient(cfg, transport=mock_transport)
        bal = cli.get_futures_usdt_balance()
        self.assertAlmostEqual(bal["total_wallet_usdt"], 176.45, places=2)
        self.assertEqual(state["signed_attempts"], 2)
        self.assertLess(cli._time_offset_ms, -5000)
        self.assertTrue(any("/fapi/v1/time" in u for u in calls))

        # Verify _request strips query parameters / signature from raised error strings
        import io
        import urllib.error
        class _FailOpener:
            def open(self, req, timeout=15):
                raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"code":-1021,"msg":"ts"}'))
        cli_real = BinanceClient(cfg)
        cli_real._opener = _FailOpener()
        with self.assertRaises(RuntimeError) as ctx:
            cli_real._request("GET", "https://api.binance.com/api/v3/account?timestamp=123&signature=secret_sig_abc", retries=1)
        self.assertNotIn("signature=", str(ctx.exception))
        self.assertIn("-1021", str(ctx.exception))

    def test_open_positions_expected_take_profit_fields(self) -> None:
        from dashboard_server import _extract_open_positions

        ledger = V21PortfolioLedger(name="Group-C (V2.1 + Gemini)", initial_capital=250.0)
        ledger.fut_positions["AVAXUSDT"] = {
            "side": -1,
            "qty": 6.0,
            "entry_price": 6.40,
            "entry_fee": 0.02,
            "stop_price": 6.80,
            "highest_high": 6.40,
            "lowest_low": 6.40,
        }
        ledger.fut_positions["ETHUSDT"] = {
            "side": -1,
            "qty": 0.02,
            "entry_price": 1700.0,
            "entry_fee": 0.02,
            "stop_price": 1620.0,  # Already crossed below entry -> locked profit
            "highest_high": 1700.0,
            "lowest_low": 1540.0,
        }
        ledger.grid_positions["SOLUSDT"] = {
            "side": 1,
            "qty": 0.5,
            "entry_price": 68.0,
            "entry_fee": 0.01,
            "stop_price": 64.0,
            "tp_price": 72.5,
        }
        ledger.spot_positions["BTCUSDT"] = {
            "qty": 0.001,
            "entry_price": 60000.0,
            "entry_cost": 60.06,
            "entry_fee": 0.06,
            "stop_price": 56200.0,
            "highest_high": 60000.0,
        }
        prices = {"AVAXUSDT": 6.35, "ETHUSDT": 1580.0, "SOLUSDT": 70.0, "BTCUSDT": 61000.0}
        snaps = {
            "AVAXUSDT": {"atr": 0.12, "ema60": 6.75},
            "ETHUSDT": {"atr": 25.0, "ema60": 1690.0},
            "SOLUSDT": {"atr": 1.4, "ema60": 71.0},
            "BTCUSDT": {"atr": 1000.0, "ema60": 59500.0},
        }
        items = { (x["sleeve"], x["symbol"]): x for x in _extract_open_positions(ledger, prices, live_snapshots=snaps) }

        avax = items[("FUTURES_TREND", "AVAXUSDT")]
        self.assertEqual(avax["est_tp_mode"], "TRAIL_START")
        self.assertAlmostEqual(avax["est_tp_price"], 6.40 - 3.2 * 0.12, places=4)
        self.assertGreater(avax["est_tp_dist_pct"], 0.0)

        eth = items[("FUTURES_TREND", "ETHUSDT")]
        self.assertEqual(eth["est_tp_mode"], "LOCKED_TRAIL")
        self.assertAlmostEqual(eth["est_tp_price"], 1620.0, places=2)
        self.assertAlmostEqual(eth["est_tp_dist_pct"], (1700.0 - 1620.0) / 1700.0 * 100.0, places=2)

        sol = items[("RANGE_GRID", "SOLUSDT")]
        self.assertEqual(sol["est_tp_mode"], "FIXED_TP")
        self.assertAlmostEqual(sol["est_tp_price"], 72.5, places=2)

        btc = items[("SPOT_CORE", "BTCUSDT")]
        self.assertEqual(btc["est_tp_mode"], "TRAIL_START")
        self.assertAlmostEqual(btc["est_tp_price"], 60000.0 + 5.0 * 1000.0, places=2)

    def test_live_wallet_auto_transfer_and_spot_balance_cap(self) -> None:
        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s")
        cli = BinanceClient(cfg)
        with self.assertRaises(ValueError):
            cli.transfer_usdt_between_spot_and_futures("MAIN_TO_EARN", 10.0)
        with self.assertRaises(ValueError):
            cli.transfer_usdt_between_spot_and_futures("FUTURES_TO_SPOT", 0.5)

        transfers: list[dict] = []

        class MockWalletClient:
            def __init__(self, spot_usdt: float, fut_wallet: float, fut_avail: float) -> None:
                self.spot_usdt = spot_usdt
                self.fut_wallet = fut_wallet
                self.fut_avail = fut_avail
                self.spot_orders: list[tuple[str, str, str]] = []

            def get_spot_balances(self) -> dict[str, float]:
                return {"USDT": self.spot_usdt}

            def get_futures_usdt_balance(self) -> dict[str, float]:
                return {"total_wallet_usdt": self.fut_wallet, "available_usdt": self.fut_avail}

            def transfer_usdt_between_spot_and_futures(self, direction: str, amount_usdt: float) -> dict:
                amt = round(amount_usdt, 2)
                t_type = "UMFUTURE_MAIN" if direction == "FUTURES_TO_SPOT" else "MAIN_UMFUTURE"
                rec = {"tranId": 9991, "direction": direction, "type": t_type, "asset": "USDT", "amount": amt}
                transfers.append(rec)
                if direction == "FUTURES_TO_SPOT":
                    self.fut_wallet -= amt
                    self.fut_avail -= amt
                    self.spot_usdt += amt
                else:
                    self.spot_usdt -= amt
                    self.fut_wallet += amt
                    self.fut_avail += amt
                return rec

            def place_spot_market_order(self, symbol: str, side: str, quantity: str | None = None, quote_qty: str | None = None) -> dict:
                self.spot_orders.append((symbol, side, str(quantity)))
                return {"orderId": 1, "status": "FILLED"}

            def place_spot_stop_limit(self, symbol: str, qty: str, stop_price: str, limit_price: str) -> dict:
                return {"orderId": 2}

        snaps = {s: {"close": 100.0, "atr": 2.0, "vol": 0.4} for s in SYMBOLS}
        snaps["BTCUSDT"] = {"close": 60000.0, "atr": 900.0, "vol": 0.35}
        snaps["AVAXUSDT"] = {"close": 6.40, "atr": 0.12, "vol": 0.45}
        snaps["ETHUSDT"] = {"close": 1640.0, "atr": 25.0, "vol": 0.40}

        ledger = V21PortfolioLedger(name="Group-C (V2.1 + Gemini)", initial_capital=250.54, defense_cash=100.0)
        ledger.fut_positions["AVAXUSDT"] = {"side": -1, "qty": 6.0, "entry_price": 6.43, "entry_fee": 0.02, "stop_price": 6.70, "highest_high": 6.43, "lowest_low": 6.35}
        ledger.fut_positions["ETHUSDT"] = {"side": -1, "qty": 0.023, "entry_price": 1641.0, "entry_fee": 0.02, "stop_price": 1710.0, "highest_high": 1641.0, "lowest_low": 1620.0}

        # 1) Spot 74.40 / Futures 176.45 (avail 140.02) at 35% -> transfer ~13.47 U from Futures -> Spot
        wcli = MockWalletClient(spot_usdt=74.40, fut_wallet=176.45, fut_avail=140.02)
        rec = ledger.sync_live_wallet_split({"DEFENSE_POOL": 0.35, "FUTURES_TREND": 0.35, "RANGE_GRID": 0.30}, snaps, wcli)
        self.assertIsNotNone(rec)
        self.assertEqual(rec["direction"], "FUTURES_TO_SPOT")
        self.assertGreater(rec["amount"], 13.0)
        self.assertLess(rec["amount"], 14.5)

        # 2) Second sync right after is < 5 U diff -> no redundant transfer
        rec2 = ledger.sync_live_wallet_split({"DEFENSE_POOL": 0.35, "FUTURES_TREND": 0.35, "RANGE_GRID": 0.30}, snaps, wcli)
        self.assertIsNone(rec2)

        # 3) Excess Spot -> transfers back SPOT_TO_FUTURES
        wcli.spot_usdt = 120.0
        wcli.fut_wallet = 130.0
        wcli.fut_avail = 90.0
        rec3 = ledger.sync_live_wallet_split({"DEFENSE_POOL": 0.25, "FUTURES_TREND": 0.45, "RANGE_GRID": 0.30}, snaps, wcli)
        self.assertIsNotNone(rec3)
        self.assertEqual(rec3["direction"], "SPOT_TO_FUTURES")
        self.assertGreater(rec3["amount"], 50.0)

        # 4) _open_spot real Spot USDT balance cap prevents insufficient-balance order error
        tight_cli = MockWalletClient(spot_usdt=30.0, fut_wallet=200.0, fut_avail=180.0)
        filters = {"spot": {"BTCUSDT": {"stepSize": "0.00001", "tickSize": "0.01"}}}
        ok_spot = ledger._open_spot("BTCUSDT", snaps, 100.0, 1.0, 250.54, True, tight_cli, filters, 250.54)
        self.assertTrue(ok_spot)
        self.assertEqual(len(tight_cli.spot_orders), 1)
        ordered_qty = float(tight_cli.spot_orders[0][2])
        self.assertLessEqual(ordered_qty * 60000.0, 30.0)

    def test_adaptive_fast_1s_vs_idle_10s_refresh(self) -> None:
        calls: list[str] = []

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            calls.append(url)
            if "/fapi/v1/ticker/price" in url:
                return [{"symbol": s, "price": "101.5"} for s in SYMBOLS]
            if "/api/v3/ticker/price" in url and "BTCUSDT" in url:
                return {"symbol": "BTCUSDT", "price": "60123.45"}
            return {}

        cfg = RuntimeConfig(run_mode="paper", binance_api_key="", binance_api_secret="")
        cli = BinanceClient(cfg, transport=mock_transport)
        fast_px = cli.fetch_fast_market_prices(SYMBOLS)
        self.assertAlmostEqual(fast_px["ETHUSDT"], 101.5, places=2)
        self.assertAlmostEqual(fast_px["BTCUSDT"], 60123.45, places=2)
        self.assertTrue(any("/fapi/v1/ticker/price" in u for u in calls))
        self.assertFalse(any("/ticker/24hr" in u for u in calls))

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # Production defaults: 30s poll interval and 1s UI turbo poll disabled
            rt_def = DashboardRuntime(
                cfg,
                client=cli,
                offline_smoke=False,
                base_state_dir=tdir / "state_def",
                base_logs_dir=tdir / "logs_def",
                base_reports_dir=tdir / "reports_def",
                env_path=tdir / ".env",
            )
            self.assertEqual(rt_def.poll_interval, 30)
            self.assertFalse(rt_def.enable_fast_ui_poll)
            def_active = rt_def.get_state_payload(view="live", mark_active=True)
            self.assertFalse(rt_def.is_ui_active())
            self.assertFalse(def_active["meta"]["ui_turbo_active"])
            self.assertEqual(def_active["meta"]["active_refresh_sec"], 30)

            rt = DashboardRuntime(
                cfg,
                client=cli,
                offline_smoke=False,
                poll_interval=10,
                enable_fast_ui_poll=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            self.assertFalse(rt.is_ui_active())
            idle_p = rt.get_state_payload(view="live", mark_active=False)
            self.assertFalse(idle_p["meta"]["ui_turbo_active"])
            self.assertEqual(idle_p["meta"]["active_refresh_sec"], 10)

            active_p = rt.get_state_payload(view="live", mark_active=True)
            self.assertTrue(rt.is_ui_active())
            self.assertTrue(active_p["meta"]["ui_turbo_active"])
            self.assertEqual(active_p["meta"]["active_refresh_sec"], 1)

            ok_fast = rt.poll_prices_fast()
            self.assertTrue(ok_fast)
            self.assertAlmostEqual(rt.live_prices["BTCUSDT"], 60123.45, places=2)
            self.assertEqual(rt.scan_meta["live"]["scan_count"], 0)

            # After UI idle timeout expires, drops back to 10s mode
            rt._last_ui_seen_ts -= 20.0
            self.assertFalse(rt.is_ui_active())
            after_p = rt.get_state_payload(view="live", mark_active=False)
            self.assertFalse(after_p["meta"]["ui_turbo_active"])
            self.assertEqual(after_p["meta"]["active_refresh_sec"], 10)

    def test_intel_monitor_news_onchain_whales_and_ai_wakeup(self) -> None:
        from intel_monitor import IntelMonitor, TRANSFER_TOPIC

        eth_bin_addr = "0x28c6c06298d514db089934071355e5743bf21d60"
        usdt_addr = "0xdac17f958d2ee523a2206206994597c13d831ec7"
        whale_addr = "0x1111111111111111111111111111111111111111"
        state = {"step": 0}
        wakeups: list[dict] = []

        def mock_http(method: str, url: str, headers: dict, body: bytes | None) -> bytes:
            st = state["step"]
            if "cointelegraph.com" in url or "coindesk.com" in url or "decrypt.co" in url:
                if "cointelegraph" in url and st >= 1:
                    xml = """<rss><channel>
                    <item><title>Old news</title><link>https://x/1</link><guid>g1</guid></item>
                    <item><title>SEC launches emergency lawsuit against major crypto exchange; Bitcoin plunges</title><link>https://x/2</link><guid>g2</guid></item>
                    </channel></rss>"""
                else:
                    xml = """<rss><channel><item><title>Old news</title><link>https://x/1</link><guid>g1</guid></item></channel></rss>"""
                return xml.encode("utf-8")
            if "ethereum-rpc.publicnode.com" in url:
                req_obj = json.loads(body.decode("utf-8"))
                m = req_obj["method"]
                if m == "eth_blockNumber":
                    return json.dumps({"result": hex(100 if st == 0 else 101)}).encode()
                if m == "eth_getBlockByNumber":
                    txs = [
                        {"hash": "0xtxinflow", "from": whale_addr, "to": eth_bin_addr, "value": hex(int(1500 * 1e18))},
                        {"hash": "0xtxoutflow", "from": eth_bin_addr, "to": whale_addr, "value": hex(int(1200 * 1e18))},
                    ]
                    return json.dumps({"result": {"transactions": txs}}).encode()
                if m == "eth_getLogs":
                    # 12,000,000 USDT into Binance (6 decimals)
                    amt_hex = hex(12_000_000 * 10**6)
                    logs = [{
                        "address": usdt_addr,
                        "topics": [TRANSFER_TOPIC, "0x" + "0" * 24 + whale_addr[2:], "0x" + "0" * 24 + eth_bin_addr[2:]],
                        "data": amt_hex,
                        "transactionHash": "0xusdtinflow",
                    }]
                    return json.dumps({"result": logs}).encode()
            if "publicnode.com" in url:
                req_obj = json.loads(body.decode("utf-8"))
                if req_obj["method"] == "eth_blockNumber":
                    return json.dumps({"result": hex(10 if st == 0 else 11)}).encode()
                return json.dumps({"result": {"transactions": []}}).encode()
            if "xrplcluster.com" in url:
                return json.dumps({"result": {"ledger_index": 500 if st == 0 else 501, "ledger": {"transactions": []}}}).encode()
            if "blockstream.info" in url:
                return b"[]"
            if "openInterestHist" in url:
                if "ETHUSDT" in url and st >= 1:
                    return json.dumps([
                        {"symbol": "ETHUSDT", "sumOpenInterestValue": "100000000", "timestamp": 1000},
                        {"symbol": "ETHUSDT", "sumOpenInterestValue": "106000000", "timestamp": 2000},
                    ]).encode()
                return b"[]"
            if "takerlongshortRatio" in url:
                return json.dumps([{"buySellRatio": "0.55"}]).encode()
            return b"{}"

        def mock_wakeup(url: str, headers: dict, body: bytes) -> dict:
            wakeups.append(json.loads(body.decode("utf-8")))
            return {"conversation": {"id": "conv-emergency-1"}}

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            prices = {s: 100.0 for s in SYMBOLS}
            prices.update({"BTCUSDT": 60000.0, "ETHUSDT": 1650.0, "BNBUSDT": 550.0, "AVAXUSDT": 6.4, "XRPUSDT": 0.93})
            mon = IntelMonitor(
                logs_dir=tdir / "logs",
                get_prices=lambda: prices,
                http_transport=mock_http,
                wakeup_transport=mock_wakeup,
                ai_cooldown_sec=600.0,
                global_ai_cooldown_sec=0.0,
            )
            # Step 0: initial seed -> 0 events, 0 wakeups
            evs0 = mon.poll_once()
            self.assertEqual(evs0, [])
            self.assertEqual(len(wakeups), 0)

            # Step 1: breaking news + ETH inflow/outflow + USDT inflow + ETH OI spike
            state["step"] = 1
            evs1 = mon.poll_once()
            cats = {(e["category"], e["symbol"], e["bias"]) for e in evs1}
            self.assertIn(("BREAKING_NEWS", "BTCUSDT", "BEARISH"), cats)
            self.assertIn(("WHALE_INFLOW", "ETHUSDT", "BEARISH"), cats)
            self.assertIn(("WHALE_OUTFLOW", "ETHUSDT", "BULLISH"), cats)
            self.assertIn(("WHALE_INFLOW", "MARKET", "BULLISH"), cats)
            self.assertIn(("MARKET_WHALE_FLOW", "ETHUSDT", "BEARISH"), cats)
            self.assertEqual(len(wakeups), 5)
            self.assertTrue((tdir / "logs" / "intel_events.jsonl").exists())

            # Cooldown suppresses repeated AI wakeup for the exact same bucket
            ok_cd, _ = mon.trigger_ai_wakeup({"category": "WHALE_INFLOW", "symbol": "ETHUSDT"})
            self.assertFalse(ok_cd)

            # Test QQ Mail alert formatter for intel events
            sent_emails: list[str] = []
            cfg_mail = RuntimeConfig(smtp_user="trader@example.com", smtp_password="pw", alert_email_to="trader@example.com")
            n = EmailNotifier(cfg_mail, logs_dir=tdir / "logs", transport=lambda m, c: sent_emails.append(str(m["Subject"])))
            ok_mail, _ = n.notify_intel_event(evs1[0], True, {"equity": 251.5, "initial_capital": 250.54}, async_send=False)
            self.assertTrue(ok_mail)
            self.assertIn("链上/快讯预警", sent_emails[0])

    def test_p0_1_stop_audit_detects_missing_and_repairs_stops(self) -> None:
        repaired_calls: list[tuple[str, str, str]] = []

        class AuditClient:
            def get_futures_open_algo_orders(self, symbol=None):
                return []  # Both AVAXUSDT & ETHUSDT missing protective STOP_MARKET

            def get_futures_open_orders(self, symbol=None):
                return []

            def get_spot_open_orders(self, symbol=None):
                return []  # BTCUSDT spot missing STOP_LOSS_LIMIT

            def place_futures_stop_market(self, symbol, close_side, stop_price):
                repaired_calls.append(("FUT_STOP", symbol, f"{close_side}@{stop_price}"))
                return {"algoId": 777}

            def place_futures_limit_tp(self, symbol, close_side, quantity, tp_price):
                repaired_calls.append(("FUT_TP", symbol, f"{close_side}@{tp_price}"))
                return {"orderId": 778}

            def place_spot_stop_limit(self, symbol, qty, stop_price, limit_price):
                repaired_calls.append(("SPOT_STOP", symbol, f"{qty}@{stop_price}"))
                return {"orderId": 779}

        ledger = V21PortfolioLedger(name="Group-C (V2.1 + Gemini)", initial_capital=250.0)
        ledger.fut_positions["AVAXUSDT"] = {
            "side": -1, "qty": 6.0, "entry_price": 6.40, "entry_fee": 0.02, "stop_price": 6.61,
            "stop_order_error": "previous timeout",
        }
        ledger.spot_positions["BTCUSDT"] = {
            "qty": 0.001, "entry_price": 60000.0, "entry_cost": 60.05, "entry_fee": 0.05,
            "stop_price": 57000.0, "highest_high": 60000.0,
        }
        filters = {
            "futures": {"AVAXUSDT": {"stepSize": "1", "tickSize": "0.001"}},
            "spot": {"BTCUSDT": {"stepSize": "0.00001", "tickSize": "0.01"}},
        }
        res = ledger.audit_and_repair_live_stops(AuditClient(), filters)
        self.assertTrue(res["ok"])
        self.assertEqual(res["checked"], 2)
        self.assertEqual(len(res["repaired"]), 2)
        self.assertNotIn("stop_order_error", ledger.fut_positions["AVAXUSDT"])
        self.assertEqual({x[0] for x in repaired_calls}, {"FUT_STOP", "SPOT_STOP"})

    def test_p0_2_real_fill_reconciliation_and_wallet_drift(self) -> None:
        sent_alerts: list[str] = []

        class ReconClient:
            def get_futures_positions(self):
                return {}

            def get_spot_balances(self):
                return {"USDT": 95.0}

            def get_futures_usdt_balance(self):
                return {"total_wallet_usdt": 168.0, "available_usdt": 150.0, "unrealized_pnl": 0.0}

            def cancel_all_open_orders(self, symbol, market="futures"):
                return {"ok": True}

            def get_futures_user_trades(self, symbol, limit=20):
                return [
                    {"symbol": symbol, "side": "BUY", "qty": "6.0", "price": "6.1200", "commission": "0.01836", "commissionAsset": "USDT", "maker": False, "time": 9999999999999}
                ]

        ledger = V21PortfolioLedger(name="Group-C (V2.1 + Gemini)", initial_capital=250.54, fut_cash=100.0)
        ledger.fut_positions["AVAXUSDT"] = {
            "side": -1, "qty": 6.0, "entry_price": 6.43, "entry_fee": 0.02,
            "stop_price": 6.61, "highest_high": 6.43, "lowest_low": 6.10,
        }
        snaps = {"AVAXUSDT": {"open": 6.20, "high": 6.25, "low": 6.08, "close": 6.15, "atr": 0.12}}
        tlog: list[dict] = []
        rec = ledger.reconcile_live_positions(snaps, ReconClient(), tlog)
        self.assertEqual(rec, ["FUTURES_TREND:AVAXUSDT"])
        self.assertAlmostEqual(tlog[0]["exit_price"], 6.12, places=4)
        self.assertAlmostEqual(tlog[0]["fees_usdt"], 0.0384, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(
                run_mode="live",
                live_confirm="YES_I_ACCEPT_LIVE_RISK",
                binance_api_key="k",
                binance_api_secret="s",
                smtp_user="trader@example.com",
                smtp_password="pw",
                alert_email_to="trader@example.com",
            )
            rt = DashboardRuntime(
                cfg,
                client=ReconClient(),
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: sent_alerts.append(str(m["Subject"])),
            )
            rt.arenas["live"].state["group_c"].defense_cash = 90.0
            rt.arenas["live"].state["group_c"].fut_cash = 90.0
            rt.arenas["live"].state["group_c"].grid_cash = 60.0  # total ledger 240.0 vs real 263.0 -> +23U drift
            w = rt.reconcile_real_wallet_now()
            self.assertTrue(w["synced"])
            self.assertAlmostEqual(w["real_total_equity"], 263.0, places=2)
            self.assertAlmostEqual(w["drift_usdt"], 23.0, places=2)
            for th in list(rt.notifier._threads):
                th.join(timeout=2.0)
            self.assertEqual(len(sent_alerts), 1)
            self.assertIn("净值偏差", sent_alerts[0])

    def test_p0_3_daily_21h_heartbeat_report_deduplicated(self) -> None:
        from datetime import datetime, timedelta, timezone

        bjt = timezone(timedelta(hours=8))
        sent: list[tuple[str, str]] = []
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(
                run_mode="live",
                live_confirm="YES_I_ACCEPT_LIVE_RISK",
                binance_api_key="k",
                binance_api_secret="s",
                smtp_user="trader@example.com",
                smtp_password="pw",
                alert_email_to="trader@example.com",
            )
            rt = DashboardRuntime(
                cfg,
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: sent.append((str(m["Subject"]), m.get_body(preferencelist=("plain",)).get_content())),
            )
            rt.binance_real_wallet = {"synced": True, "spot_usdt": 88.0, "futures_wallet_usdt": 163.0, "futures_unr_pnl": 0.5, "real_total_equity": 251.5, "drift_usdt": 0.0}
            rt.last_stop_audit = {"ts": "2026-11-29T12:00:00+00:00", "checked": 2, "repaired": [], "errors": [], "ok": True}

            ok_early, _ = rt.check_and_send_daily_heartbeat(now_bjt=datetime(2026, 11, 29, 20, 59, tzinfo=bjt), async_send=False)
            self.assertFalse(ok_early)

            ok_21, _ = rt.check_and_send_daily_heartbeat(now_bjt=datetime(2026, 11, 29, 21, 5, tzinfo=bjt), async_send=False)
            self.assertTrue(ok_21)
            self.assertEqual(len(sent), 1)
            self.assertIn("实盘心跳日报", sent[0][0])
            self.assertIn("防裸奔保护单巡检", sent[0][1])

            ok_dup, _ = rt.check_and_send_daily_heartbeat(now_bjt=datetime(2026, 11, 29, 21, 30, tzinfo=bjt), async_send=False)
            self.assertFalse(ok_dup)
            self.assertEqual(len(sent), 1)

    def test_p1_1_macro_calendar_danger_window_and_intel_wakeup(self) -> None:
        from datetime import datetime, timezone
        from intel_monitor import IntelMonitor
        from macro_calendar import MacroCalendar

        now = datetime(2026, 12, 9, 18, 30, tzinfo=timezone.utc)  # 30 mins before FOMC 19:00 UTC (inside 60m window)
        cal = MacroCalendar(enable_live_fetch=False)
        status = cal.get_status_payload(now_utc=now)
        self.assertTrue(status["danger_active"])
        self.assertEqual(status["danger_event"]["kind"], "FOMC")

        # Point check_pre_event_alerts at an event 45m away from current UTC time
        soon_iso = (datetime.now(timezone.utc) + __import__("datetime").timedelta(minutes=45)).isoformat()
        cal_soon = MacroCalendar(
            enable_live_fetch=False,
            custom_events=[{"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI", "ts_utc": soon_iso}],
        )
        wakeups: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            mon = IntelMonitor(
                logs_dir=Path(tmp) / "logs",
                get_prices=lambda: {},
                http_transport=lambda m, u, h, b: b"[]" if "blockstream" in u or "openInterest" in u else b"{}",
                wakeup_transport=lambda u, h, b: wakeups.append(json.loads(b.decode("utf-8"))) or {"ok": True},
                macro_calendar=cal_soon,
            )
            evs = mon.poll_macro_calendar()
            self.assertEqual(len(evs), 1)
            self.assertEqual(evs[0].category, "MACRO_CALENDAR")
            emitted = mon._emit_events(evs)
            self.assertTrue(emitted[0]["ai_triggered"])
            self.assertEqual(len(wakeups), 1)
            self.assertEqual(mon.poll_macro_calendar(), [])  # Deduplicated per event ID

    def test_p1_2_evm_multiblock_erc20_zero_missed_blocks(self) -> None:
        from intel_monitor import IntelMonitor, TRANSFER_TOPIC

        get_logs_ranges: list[tuple[str, str]] = []
        get_block_nums: list[int] = []
        step = {"blk": 100}
        eth_bin_addr = "0x28c6c06298d514db089934071355e5743bf21d60"
        usdt_addr = "0xdac17f958d2ee523a2206206994597c13d831ec7"
        whale_addr = "0x2222222222222222222222222222222222222222"

        def mock_http(method: str, url: str, headers: dict, body: bytes | None) -> bytes:
            if "ethereum-rpc.publicnode.com" in url:
                req = json.loads(body.decode("utf-8"))
                m = req["method"]
                if m == "eth_blockNumber":
                    return json.dumps({"result": hex(step["blk"])}).encode()
                if m == "eth_getBlockByNumber":
                    get_block_nums.append(int(req["params"][0], 16))
                    return json.dumps({"result": {"transactions": []}}).encode()
                if m == "eth_getLogs":
                    p = req["params"][0]
                    get_logs_ranges.append((p["fromBlock"], p["toBlock"]))
                    # Return a USDT inflow event in missed intermediate block 102 (0x66)
                    logs = [{
                        "address": usdt_addr,
                        "blockNumber": hex(102),
                        "topics": [TRANSFER_TOPIC, "0x" + "0" * 24 + whale_addr[2:], "0x" + "0" * 24 + eth_bin_addr[2:]],
                        "data": hex(15_000_000 * 10**6),
                        "transactionHash": "0xmissedblk102",
                    }]
                    return json.dumps({"result": logs}).encode()
            return b"{}"

        with tempfile.TemporaryDirectory() as tmp:
            mon = IntelMonitor(
                logs_dir=Path(tmp) / "logs",
                get_prices=lambda: {"ETHUSDT": 1650.0},
                http_transport=mock_http,
            )
            self.assertEqual(mon._scan_evm_chain("ETH", "ETHUSDT", 1650.0, 1000.0, 2500.0, "https://etherscan.io/tx/"), [])
            step["blk"] = 105
            evs = mon._scan_evm_chain("ETH", "ETHUSDT", 1650.0, 1000.0, 2500.0, "https://etherscan.io/tx/")
            self.assertEqual(get_logs_ranges, [(hex(101), hex(105))])
            self.assertEqual(get_block_nums, [102, 103, 104, 105])
            self.assertEqual(len(evs), 1)
            self.assertIn("Block #102", evs[0].detail)
            self.assertEqual(mon.stats["erc20_blocks_scanned"], 5)

    def test_p2_1_maker_first_post_only_fill_and_partial_market_fallback(self) -> None:
        order_bodies: list[str] = []
        poll_state = {"calls": 0}

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            btxt = body.decode("utf-8") if body else ""
            order_bodies.append(f"{method} {url} {btxt}")
            if "/fapi/v1/time" in url:
                import time as _t
                return {"serverTime": int(_t.time() * 1000)}
            if "/fapi/v1/ticker/bookTicker" in url:
                return {"symbol": "AVAXUSDT", "bidPrice": "6.400", "askPrice": "6.410"}
            if method == "POST" and "/fapi/v1/order" in url:
                if "timeInForce=GTX" in btxt:
                    return {"orderId": 501, "status": "NEW", "executedQty": "0", "avgPrice": "0"}
                return {"orderId": 502, "status": "FILLED", "executedQty": "4.0", "avgPrice": "6.420"}
            if method == "GET" and "/fapi/v1/order" in url:
                poll_state["calls"] += 1
                if poll_state.get("canceled"):
                    return {"orderId": 501, "status": "CANCELED", "executedQty": "6.0", "avgPrice": "6.400"}
                return {"orderId": 501, "status": "PARTIALLY_FILLED", "executedQty": "6.0", "avgPrice": "6.400"}
            if method == "DELETE" and "/fapi/v1/order" in url:
                poll_state["canceled"] = True
                return {"orderId": 501, "status": "CANCELED"}
            if "/fapi/v2/positionRisk" in url:
                return []
            if "/fapi/v1/leverage" in url or "/fapi/v1/algoOrder" in url or "/fapi/v1/allOpenOrders" in url or "/fapi/v1/algoOpenOrders" in url:
                return {"ok": True}
            return {}

        cfg = RuntimeConfig(
            run_mode="live",
            live_confirm="YES_I_ACCEPT_LIVE_RISK",
            binance_api_key="k",
            binance_api_secret="s",
            enable_maker_first=True,
            maker_timeout_sec=0.05,
        )
        cli = BinanceClient(cfg, transport=mock_transport)
        mres = cli.execute_maker_first_order("AVAXUSDT", "futures", "BUY", "10", "0.001", "1", timeout_sec=0.01, poll_sec=0.0)
        self.assertTrue(mres["fallback_used"])
        self.assertFalse(mres["is_maker"])
        self.assertAlmostEqual(mres["maker_qty"], 6.0, places=3)
        self.assertAlmostEqual(mres["taker_qty"], 4.0, places=3)
        self.assertAlmostEqual(mres["avg_price"], 6.408, places=4)
        self.assertTrue(any("timeInForce=GTX" in x for x in order_bodies))
        self.assertTrue(any("DELETE https://fapi.binance.com/fapi/v1/order" in x for x in order_bodies))

        # Verify STOP_LOSS never calls GTX (emergency exits must use MARKET immediately)
        ledger = V21PortfolioLedger(name="Group-C (V2.1 + Gemini)", initial_capital=250.0)
        ledger.fut_positions["AVAXUSDT"] = {"side": -1, "qty": 4.0, "entry_price": 6.40, "entry_fee": 0.01, "stop_price": 6.60}
        order_bodies.clear()
        filters = {"futures": {"AVAXUSDT": {"stepSize": "1", "tickSize": "0.001"}}}
        tlog: list[dict] = []
        ledger._close_fut("FUTURES_TREND", ledger.fut_positions, "AVAXUSDT", 6.61, "STOP_LOSS", False, True, cli, filters, tlog)
        self.assertFalse(any("GTX" in x for x in order_bodies))
        self.assertTrue(any("type=MARKET" in x for x in order_bodies))

        # Verify non-emergency TREND_FLIP uses Maker-first and saves 60% fee when GTX fills 100%
        class FullMakerClient:
            cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s", enable_maker_first=True)
            def cancel_all_open_orders(self, sym, market): return {"ok": True}
            def execute_maker_first_order(self, symbol, market, side, quantity, tick_size, step_size, reduce_only=False):
                return {"avg_price": 6.20, "executed_qty": float(quantity), "is_maker": True, "maker_qty": float(quantity), "taker_qty": 0.0}

        ledger.fut_positions["AVAXUSDT"] = {"side": -1, "qty": 10.0, "entry_price": 6.50, "entry_fee": 0.013, "stop_price": 6.80}
        tlog2: list[dict] = []
        ledger._close_fut("FUTURES_TREND", ledger.fut_positions, "AVAXUSDT", 6.20, "TREND_FLIP", False, True, FullMakerClient(), filters, tlog2)
        self.assertAlmostEqual(tlog2[0]["fees_usdt"], 0.013 + 10.0 * 6.20 * 0.0002, places=5)

    def test_p3_daily_pnl_calendar_and_chart_events_payload(self) -> None:
        # The daily-PnL calendar aggregates the ACTIVE month only, so assert it against an
        # explicit now_bjt instead of the wall clock (a hard-coded month breaks on rollover).
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz

        from dashboard_server import _build_daily_pnl_calendar

        _bjt = _tz(_td(hours=8))
        _history = [
            {"ts": "2026-11-28T04:00:00+00:00", "eq_a": 250.0, "eq_b": 250.0, "eq_c": 250.0},
            {"ts": "2026-11-28T15:00:00+00:00", "eq_a": 250.2, "eq_b": 250.5, "eq_c": 252.0},
            {"ts": "2026-11-29T02:00:00+00:00", "eq_a": 250.1, "eq_b": 251.0, "eq_c": 252.5},
        ]
        _trades = [
            {"ts": "2026-11-28T10:00:00+00:00", "group": "Group-C (V2.1 + Gemini)", "sleeve": "FUTURES_TREND", "symbol": "AVAXUSDT", "side": "SHORT", "pnl_usdt": 2.0, "reason": "TREND_FLIP"},
        ]
        cal = _build_daily_pnl_calendar(
            _history, _trades, 250.0, 252.5, "Group-C (V2.1 + Gemini)", _dt(2026, 11, 29, 23, 0, tzinfo=_bjt),
        )
        self.assertIn("days", cal)
        self.assertIn("2026-11-28", cal["days"])
        self.assertAlmostEqual(cal["days"]["2026-11-28"]["pnl_usdt"], 2.0, places=2)
        self.assertEqual(cal["days"]["2026-11-28"]["trades"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
                initial_capital=250.0,
            )
            arena._append_jsonl("equity_history.jsonl", _history)
            arena._append_jsonl("trades.jsonl", _trades)
            arena._append_jsonl("decisions.jsonl", [
                {"ts": "2026-11-29T04:00:00+00:00", "cycle": 1, "ai_status": "AGENT_CHAIR", "regime": "RISK_OFF", "weights": {"DEFENSE_POOL": 0.35, "FUTURES_TREND": 0.40, "RANGE_GRID": 0.25}, "reasoning": "维持空头权重", "eq_a": 250.0, "eq_b": 251.0, "eq_c": 253.0},
            ])
            prices = {s: 100.0 for s in SYMBOLS}
            payload = build_dashboard_payload(
                arena,
                RuntimeConfig(run_mode="paper"),
                prices,
                intel_feed={"running": True, "recent_events": [{"ts": "2026-11-29T05:00:00+00:00", "severity": "CRITICAL", "title": "ETH 巨鲸充入", "detail": "2000 ETH"}]},
            )
            kinds = {e["kind"] for e in payload["chart_events"]}
            self.assertIn("TRADE_WIN", kinds)
            self.assertIn("AI_DECISION", kinds)
            self.assertIn("INTEL_ALERT", kinds)
            kinds = {e["kind"] for e in payload["chart_events"]}
            self.assertIn("TRADE_WIN", kinds)
            self.assertIn("AI_DECISION", kinds)
            self.assertIn("INTEL_ALERT", kinds)

    def test_onchain_real_timestamps_and_xrp_partial_payment_filter(self) -> None:
        from datetime import datetime, timezone
        from intel_monitor import IntelMonitor, TRANSFER_TOPIC

        blk_105_ts = 1795950000
        blk_102_ts = 1795949964
        xrp_close_time = 849300000  # Ripple epoch seconds
        expected_xrp_iso = datetime.fromtimestamp(xrp_close_time + 946684800, tz=timezone.utc).isoformat()
        expected_105_iso = datetime.fromtimestamp(blk_105_ts, tz=timezone.utc).isoformat()
        expected_102_iso = datetime.fromtimestamp(blk_102_ts, tz=timezone.utc).isoformat()

        eth_bin_addr = "0x28c6c06298d514db089934071355e5743bf21d60"
        usdt_addr = "0xdac17f958d2ee523a2206206994597c13d831ec7"
        whale_addr = "0x3333333333333333333333333333333333333333"
        step = {"blk": 100, "xrp": 500}

        def mock_http(method: str, url: str, headers: dict, body: bytes | None) -> bytes:
            if "ethereum-rpc.publicnode.com" in url:
                req = json.loads(body.decode("utf-8"))
                m = req["method"]
                if m == "eth_blockNumber":
                    return json.dumps({"result": hex(step["blk"])}).encode()
                if m == "eth_getBlockByNumber":
                    bnum = int(req["params"][0], 16)
                    if bnum == 105:
                        return json.dumps({
                            "result": {
                                "timestamp": hex(blk_105_ts),
                                "transactions": [{"hash": "0xnat105", "from": whale_addr, "to": eth_bin_addr, "value": hex(int(1200 * 1e18))}],
                            }
                        }).encode()
                    if bnum == 102:
                        return json.dumps({"result": {"timestamp": hex(blk_102_ts), "transactions": []}}).encode()
                    return json.dumps({"result": {"timestamp": hex(blk_105_ts), "transactions": []}}).encode()
                if m == "eth_getLogs":
                    logs = [{
                        "address": usdt_addr,
                        "blockNumber": hex(102),
                        "topics": [TRANSFER_TOPIC, "0x" + "0" * 24 + whale_addr[2:], "0x" + "0" * 24 + eth_bin_addr[2:]],
                        "data": hex(12_000_000 * 10**6),
                        "transactionHash": "0xerc102",
                    }]
                    return json.dumps({"result": logs}).encode()
            if "xrplcluster.com" in url:
                txs = [] if step["xrp"] == 500 else [
                    {
                        "TransactionType": "Payment",
                        "hash": "0xfailed",
                        "Account": "r1",
                        "Destination": "r2",
                        "Amount": "100000000000000000",
                        "metaData": {"TransactionResult": "tecPATH_PARTIAL", "delivered_amount": "unavailable"},
                    },
                    {
                        "TransactionType": "Payment",
                        "hash": "0xpartialspam",
                        "Account": "r1",
                        "Destination": "r2",
                        "Flags": 0x00020000,
                        "Amount": "100000000000000000",
                        "metaData": {"TransactionResult": "tesSUCCESS", "delivered_amount": "100"},
                    },
                    {
                        "TransactionType": "Payment",
                        "hash": "0xrealxrp",
                        "Account": "r1",
                        "Destination": "rEb8TK3gBgk5auZkwc6sHnwrGVJH8DuaLh",
                        "Amount": "100000000000000000",
                        "metaData": {"TransactionResult": "tesSUCCESS", "delivered_amount": "8000000000000"},
                    },
                ]
                return json.dumps({"result": {"ledger_index": step["xrp"], "ledger": {"close_time": xrp_close_time, "transactions": txs}}}).encode()
            return b"{}"

        with tempfile.TemporaryDirectory() as tmp:
            mon = IntelMonitor(
                logs_dir=Path(tmp) / "logs",
                get_prices=lambda: {"ETHUSDT": 1650.0, "XRPUSDT": 0.92},
                http_transport=mock_http,
            )
            self.assertEqual(mon._scan_evm_chain("ETH", "ETHUSDT", 1650.0, 1000.0, 2500.0, "https://etherscan.io/tx/"), [])
            self.assertEqual(mon.poll_xrp_whales(0.92), [])

            step["blk"] = 105
            step["xrp"] = 501
            evm_evs = mon._scan_evm_chain("ETH", "ETHUSDT", 1650.0, 1000.0, 2500.0, "https://etherscan.io/tx/")
            xrp_evs = mon.poll_xrp_whales(0.92)

            by_src = {e.source: e for e in evm_evs}
            self.assertEqual(by_src["ETH Mainnet"].ts, expected_105_iso)
            self.assertEqual(by_src["Ethereum ERC-20"].ts, expected_102_iso)
            self.assertEqual(len(xrp_evs), 1)
            self.assertEqual(xrp_evs[0].ts, expected_xrp_iso)
            self.assertEqual(xrp_evs[0].category, "WHALE_INFLOW")
            self.assertIn("8.00M", xrp_evs[0].title)

            # Verify reverse chronological ordering across disk reload and status payload
            log_file = Path(tmp) / "logs" / "intel_events.jsonl"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            log_file.write_text(
                "\n".join([
                    json.dumps({"ts": "2026-11-29T10:00:00+00:00", "title": "oldest"}),
                    json.dumps({"ts": "2026-11-29T12:00:00+00:00", "title": "middle"}),
                    json.dumps({"ts": "2026-11-29T14:00:00+00:00", "title": "newest"}),
                ]) + "\n",
                encoding="utf-8",
            )
            reloaded = IntelMonitor(logs_dir=Path(tmp) / "logs", get_prices=lambda: {})
            recent_titles = [e["title"] for e in reloaded.get_status_payload()["recent_events"]]
            self.assertEqual(recent_titles, ["newest", "middle", "oldest"])

    def test_intel_and_news_events_do_not_send_email(self) -> None:
        sent_subjects: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(
                run_mode="live",
                live_confirm="YES_I_ACCEPT_LIVE_RISK",
                binance_api_key="k",
                binance_api_secret="s",
                smtp_user="trader@example.com",
                smtp_password="pw",
                alert_email_to="trader@example.com",
            )
            rt = DashboardRuntime(
                cfg,
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: sent_subjects.append(str(m["Subject"])),
            )
            for cat in ("WHALE_INFLOW", "WHALE_OUTFLOW", "ONCHAIN_WHALE", "MARKET_WHALE_FLOW", "BREAKING_NEWS", "MACRO_CALENDAR"):
                rt._on_critical_intel_event(
                    {"category": cat, "symbol": "ETHUSDT", "title": f"test {cat}", "detail": "d"},
                    True,
                )
            for th in list(rt.notifier._threads):
                th.join(timeout=2.0)
            self.assertEqual(sent_subjects, [])

    def test_c1_ema60_floor_initial_stop_and_delayed_trail(self) -> None:
        from shadow_arena import _compute_fut_initial_stop

        # 1. Short entry anchored outside EMA60 + 0.5*ATR when wider than ep + 3*ATR
        s_stop = _compute_fut_initial_stop(-1, ep=100.0, cur_atr=2.0, ema60=108.0)
        self.assertAlmostEqual(s_stop, 109.0, places=6)
        # Capped at +15%
        s_cap = _compute_fut_initial_stop(-1, ep=100.0, cur_atr=2.0, ema60=125.0)
        self.assertAlmostEqual(s_cap, 115.0, places=6)
        # Fallback when ema60 is None
        self.assertAlmostEqual(_compute_fut_initial_stop(-1, ep=100.0, cur_atr=2.0, ema60=None), 106.0, places=6)

        # 2. Long entry anchored outside EMA60 - 0.5*ATR and floored at -15%
        l_stop = _compute_fut_initial_stop(1, ep=100.0, cur_atr=2.0, ema60=92.0)
        self.assertAlmostEqual(l_stop, 91.0, places=6)
        l_cap = _compute_fut_initial_stop(1, ep=100.0, cur_atr=2.0, ema60=75.0)
        self.assertAlmostEqual(l_cap, 85.0, places=6)

        # 3. Delayed trail: < 2.0*ATR does not tighten; >= 2.0*ATR tightens normally
        ledger = V21PortfolioLedger(name="TestC1Delay")
        ledger.fut_positions["ETHUSDT"] = {
            "side": -1,
            "qty": 0.02,
            "entry_price": 100.0,
            "entry_fee": 0.02,
            "stop_price": 109.0,
            "highest_high": 100.0,
            "lowest_low": 100.0,
        }
        snaps = {"ETHUSDT": {"close": 97.2, "high": 98.0, "low": 97.2, "atr": 2.0, "ema60": 108.0}}
        # Favorable excursion = 2.8 < 2.0 * 2.0 (=4.0) -> lowest_low updates, stop stays 109.0
        moved1 = ledger._tighten_trailing_stops(snaps, is_live=False, client=None, filters=None, use_high_low=True)
        self.assertEqual(moved1, [])
        self.assertAlmostEqual(ledger.fut_positions["ETHUSDT"]["lowest_low"], 97.2, places=6)
        self.assertAlmostEqual(ledger.fut_positions["ETHUSDT"]["stop_price"], 109.0, places=6)

        # Favorable excursion = 5.0 >= 4.0 -> stop tightens to 95.0 + 3.2*2.0 = 101.4
        snaps["ETHUSDT"]["low"] = 95.0
        snaps["ETHUSDT"]["close"] = 95.0
        moved2 = ledger._tighten_trailing_stops(snaps, is_live=False, client=None, filters=None, use_high_low=True)
        self.assertEqual(moved2, ["RT_TRAIL:FUT:ETHUSDT"])
        self.assertAlmostEqual(ledger.fut_positions["ETHUSDT"]["stop_price"], 101.4, places=6)

    def test_ai_wakeup_global_30min_cooldown_and_decision_ts_gate(self) -> None:
        from intel_monitor import IntelMonitor

        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            wakeups: list[dict] = []
            mon = IntelMonitor(
                logs_dir=logs_dir,
                get_prices=lambda: {},
                wakeup_transport=lambda u, h, b: wakeups.append(json.loads(b.decode("utf-8"))) or {"ok": True},
            )
            self.assertEqual(mon.ai_cooldown_sec, 600.0)
            self.assertEqual(mon.global_ai_cooldown_sec, 600.0)

            ok1, _ = mon.trigger_ai_wakeup({"category": "WHALE_INFLOW", "symbol": "ETHUSDT", "title": "t1"})
            self.assertTrue(ok1)
            self.assertEqual(len(wakeups), 1)

            # Different category & symbol must still be suppressed by global 10m cooldown
            ok2, msg2 = mon.trigger_ai_wakeup({"category": "WHALE_OUTFLOW", "symbol": "BTCUSDT", "title": "t2"})
            self.assertFalse(ok2)
            self.assertIn("全局 AI 研判冷却中", msg2)
            self.assertEqual(len(wakeups), 1)

            # Decision timestamp 5m ago (< 10m) also suppresses fresh monitor wakeup
            mon_recent = IntelMonitor(
                logs_dir=logs_dir,
                get_prices=lambda: {},
                wakeup_transport=lambda u, h, b: wakeups.append(json.loads(b.decode("utf-8"))) or {"ok": True},
                get_last_decision_ts=lambda: time.time() - 300.0,
            )
            ok3, msg3 = mon_recent.trigger_ai_wakeup({"category": "BREAKING_NEWS", "symbol": "MARKET", "title": "t3"})
            self.assertFalse(ok3)
            self.assertIn("不足 10 分钟", msg3)
            self.assertEqual(len(wakeups), 1)

            # Decision timestamp 12m ago (>= 10m) allows wakeup
            mon_old = IntelMonitor(
                logs_dir=logs_dir,
                get_prices=lambda: {},
                wakeup_transport=lambda u, h, b: wakeups.append(json.loads(b.decode("utf-8"))) or {"ok": True},
                get_last_decision_ts=lambda: time.time() - 720.0,
            )
            ok4, _ = mon_old.trigger_ai_wakeup({"category": "BREAKING_NEWS", "symbol": "MARKET", "title": "t4"})
            self.assertTrue(ok4)
            self.assertEqual(len(wakeups), 2)

    def test_gemini_autonomous_failover_and_direct_intel_wakeup(self) -> None:
        import urllib.error
        from unittest.mock import patch
        import ai_committee
        from intel_monitor import IntelMonitor

        cfg = RuntimeConfig(run_mode="paper", gemini_api_key="test-key", gemini_model="gemini-3.8-flash")
        called_models: list[str] = []

        def fake_call(prompt: str, c: RuntimeConfig, transport=None, model_override=None):
            called_models.append(str(model_override))
            if model_override in ("gemini-3.8-flash", "gemini-3.7-flash"):
                raise urllib.error.HTTPError("https://example.com", 503, "UNAVAILABLE", None, None)
            self.assertIn("Trigger & Recent Intel Context JSON", prompt)
            return (
                json.dumps({
                    "regime_assessment": "RISK_OFF",
                    "macro_override": "NONE",
                    "target_weights": {"DEFENSE_POOL": 0.40, "FUTURES_TREND": 0.40, "RANGE_GRID": 0.20},
                    "blacklist": [],
                    "confidence": 0.81,
                    "reasoning_summary": "测试备援模型研判成功。",
                }),
                1200,
                180,
            )

        with patch.object(ai_committee, "_call_gemini_raw", side_effect=fake_call):
            dec, meta = ai_committee.consult_gemini_committee(
                {"portfolio": {"equity": 250.0}, "coins": {}},
                cfg,
                intel_context={"btc_5m_chg_pct": -0.2},
                trigger_reason="HOURLY_SCHEDULE",
            )
        self.assertEqual(meta["status"], "OK")
        self.assertEqual(meta["model_used"], "gemini-3.5-flash-lite")
        self.assertEqual(called_models, ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.5-flash-lite"])
        self.assertEqual(dec.regime_assessment, "RISK_OFF")

        # Thinking part filtering check in _call_gemini_raw
        resp_with_thought = {
            "candidates": [{
                "content": {
                    "parts": [
                        {"thought": True, "text": "internal chain of thought"},
                        {"text": "{\"regime_assessment\":\"CHOPPY\",\"target_weights\":{\"DEFENSE_POOL\":0.4,\"FUTURES_TREND\":0.35,\"RANGE_GRID\":0.25},\"reasoning_summary\":\"ok\"}"},
                    ]
                }
            }],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 50},
        }
        raw_txt, in_t, out_t = ai_committee._call_gemini_raw(
            "hi",
            cfg,
            transport=lambda u, p: resp_with_thought,
        )
        self.assertEqual((in_t, out_t), (100, 50))
        self.assertNotIn("internal chain of thought", raw_txt)
        parsed = ai_committee.parse_committee_json(raw_txt)
        self.assertEqual(parsed.regime_assessment, "CHOPPY")

        # Direct Gemini intel wakeup + DashboardRuntime.run_gemini_committee_now
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_rt = RuntimeConfig(run_mode="paper", gemini_api_key="test-key", gemini_model="gemini-3.8-flash", enable_news_feed=False)
            rt = DashboardRuntime(
                cfg_rt,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            rt.live_snapshots = {
                s: {
                    "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                    "ema20": 100.0, "ema60": 102.0, "ema120": 103.0, "ema300": 105.0,
                    "atr": 2.0, "adx": 20.0, "rsi": 45.0, "vol": 0.5,
                    "ret_24h": -0.01, "ret_7d": -0.02, "ret_14d": -0.05,
                    "vs_ema60": -0.02, "vs_ema300": -0.05, "atr_pct": 0.02,
                    "funding_7d_ann": 0.03, "funding_last_6": [], "funding_events": [],
                }
                for s in SYMBOLS
            }
            mock_gemini_resp = {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "regime_assessment": "RISK_OFF",
                                "macro_override": "NONE",
                                "target_weights": {"DEFENSE_POOL": 0.45, "FUTURES_TREND": 0.35, "RANGE_GRID": 0.20},
                                "blacklist": [],
                                "confidence": 0.85,
                                "reasoning_summary": "直接通过 Gemini API 完成自治研判并调仓。",
                            })
                        }]
                    }
                }],
                "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 140},
            }
            ok, out = rt.run_gemini_committee_now(
                trigger_reason="MANUAL_TEST",
                gemini_transport=lambda u, p: mock_gemini_resp,
            )
            self.assertTrue(ok)
            self.assertEqual(out["decision"]["ai_status"], "GEMINI_AUTO")
            self.assertEqual(out["decision"]["prompt_tokens"], 900)
            self.assertEqual(out["decision"]["weights"]["DEFENSE_POOL"], 0.45)

            called_direct: list[dict] = []
            mon = IntelMonitor(
                logs_dir=tdir / "logs_m",
                get_prices=lambda: {},
                on_ai_wakeup=lambda ev: (called_direct.append(ev) or (True, "ok")),
            )
            ok_m1, _ = mon.trigger_ai_wakeup({"category": "WHALE_INFLOW", "symbol": "ETHUSDT"})
            ok_m2, _ = mon.trigger_ai_wakeup({"category": "WHALE_OUTFLOW", "symbol": "BTCUSDT"})
            self.assertTrue(ok_m1)
            self.assertFalse(ok_m2)
            self.assertEqual(len(called_direct), 1)

    def test_rich_gemini_context_noise_detection_and_position_details(self) -> None:
        from datetime import datetime, timezone
        from ai_committee import summarize_intel_events

        now_iso = datetime.now(timezone.utc).isoformat()
        events = [
            {
                "ts": now_iso,
                "category": "ONCHAIN_WHALE",
                "severity": "CRITICAL",
                "symbol": "MARKET",
                "bias": "VOLATILE",
                "amount_usd": 152000000.0,
                "title": "USDC 链上大额转移 $152.0M",
                "detail": "Block #1 | 0xbbbbbbbb -> 0xd1c6aca7",
            },
            {
                "ts": now_iso,
                "category": "ONCHAIN_WHALE",
                "severity": "CRITICAL",
                "symbol": "MARKET",
                "bias": "VOLATILE",
                "amount_usd": 151000000.0,
                "title": "USDC 链上大额转移 $151.0M",
                "detail": "Block #2 | 0xbbbbbbbb -> 0xd1c6aca7",
            },
            {
                "ts": now_iso,
                "category": "WHALE_INFLOW",
                "severity": "CRITICAL",
                "symbol": "ETHUSDT",
                "bias": "BEARISH",
                "amount_usd": 4800000.0,
                "title": "ETH 巨鲸转入 Bybit",
                "detail": "Block #3 | 0xa9cf4aa5 -> 0xf89d7b9c",
            },
            {
                "ts": now_iso,
                "category": "WHALE_OUTFLOW",
                "severity": "CRITICAL",
                "symbol": "ETHUSDT",
                "bias": "BULLISH",
                "amount_usd": 6600000.0,
                "title": "ETH 巨鲸从 Bybit 提币",
                "detail": "Block #4 | 0xf89d7b9c -> 0x260b364f",
            },
        ]
        summary = summarize_intel_events(events, window_hours=2.0)
        self.assertEqual(summary["total_events"], 4)
        self.assertAlmostEqual(summary["cex_inflow_usd_by_sym"]["ETHUSDT"], 4800000.0)
        self.assertAlmostEqual(summary["cex_outflow_usd_by_sym"]["ETHUSDT"], 6600000.0)
        self.assertEqual(len(summary["repeated_routing_noise"]), 1)
        self.assertEqual(summary["repeated_routing_noise"][0]["count"], 2)
        self.assertIn("0xbbbbbbbb -> 0xd1c6aca7", summary["repeated_routing_noise"][0]["pair"])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_rt = RuntimeConfig(run_mode="paper", gemini_api_key="test-key", gemini_model="gemini-3.8-flash", enable_news_feed=False)
            rt = DashboardRuntime(
                cfg_rt,
                offline_smoke=True,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            gc = rt.arenas["paper"].state["group_c"]
            gc.fut_positions["AVAXUSDT"] = {
                "side": -1, "qty": 6.0, "entry_price": 6.43, "entry_fee": 0.02,
                "stop_price": 6.815, "highest_high": 6.43, "lowest_low": 6.25,
            }
            rt.arenas["paper"].state["last_decision"] = {
                "ts": now_iso, "regime": "RISK_OFF", "macro_override": "NONE",
                "weights": {"DEFENSE_POOL": 0.35, "FUTURES_TREND": 0.40, "RANGE_GRID": 0.25},
                "reasoning": "previous reasoning",
            }
            rt.live_prices["AVAXUSDT"] = 6.50
            rt.live_snapshots = {
                s: {
                    "open": 100.0, "high": 101.0, "low": 99.0, "close": (6.50 if s == "AVAXUSDT" else 100.0),
                    "ema20": 100.0, "ema60": (6.72 if s == "AVAXUSDT" else 102.0), "ema120": 103.0, "ema300": 105.0,
                    "atr": (0.12 if s == "AVAXUSDT" else 2.0), "adx": 22.0, "rsi": 38.0, "vol": 0.5,
                    "ret_24h": -0.02, "ret_7d": -0.04, "ret_14d": -0.09,
                    "vs_ema60": -0.03, "vs_ema300": -0.15, "atr_pct": 0.02,
                    "funding_7d_ann": 0.03, "funding_last_6": [], "funding_events": [],
                }
                for s in SYMBOLS
            }
            for ev in events:
                rt.intel_monitor.recent_events.appendleft(ev)

            captured_prompts: list[str] = []

            def fake_transport(url: str, payload: dict) -> dict:
                captured_prompts.append(payload["contents"][0]["parts"][0]["text"])
                return {
                    "candidates": [{
                        "content": {
                            "parts": [{
                                "text": json.dumps({
                                    "regime_assessment": "RISK_OFF",
                                    "macro_override": "NONE",
                                    "target_weights": {"DEFENSE_POOL": 0.35, "FUTURES_TREND": 0.40, "RANGE_GRID": 0.25},
                                    "blacklist": [],
                                    "confidence": 0.80,
                                    "reasoning_summary": "【盘面结构】测试【链上与宏观】测试【多空对抗】测试【持仓与权重】维持原权重。",
                                })
                            }]
                        }
                    }],
                    "usageMetadata": {"promptTokenCount": 1800, "candidatesTokenCount": 160},
                }

            ok, res = rt.run_gemini_committee_now(trigger_reason="TEST_RICH", gemini_transport=fake_transport)
            self.assertTrue(ok)
            self.assertEqual(len(captured_prompts), 1)
            prompt_txt = captured_prompts[0]
            for marker in (
                "open_positions_detail",
                "stop_price",
                "dist_to_stop_pct",
                "ema60_ref",
                "gross_leverage",
                "previous_decision",
                "market_breadth",
                "intel_summary",
                "repeated_routing_noise",
            ):
                self.assertIn(marker, prompt_txt)
            self.assertEqual(res["decision"]["weights"]["FUTURES_TREND"], 0.40)

    def test_option_a_pullback_limit_paper_fill_expiry_and_trend_flip(self) -> None:
        from env_loader import load_runtime_config

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            default_cfg = load_runtime_config(tdir / "nonexistent.env")
            self.assertEqual(default_cfg.fut_entry_mode, "atr_pullback")
            self.assertAlmostEqual(default_cfg.fut_pullback_atr_mult, 0.70, places=5)
            self.assertAlmostEqual(default_cfg.fut_pullback_ttl_sec, 86400.0, places=1)

            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            cfg = RuntimeConfig(
                run_mode="paper",
                enable_news_feed=False,
                fut_entry_mode="atr_pullback",
                fut_pullback_atr_mult=1.0,
                fut_pullback_ttl_sec=86400.0,
            )
            live_snaps = self._build_synthetic_snapshots(avax_short_signal=True)
            prices = {s: float(live_snaps[s]["close"]) for s in SYMBOLS}
            tracker: dict = {"streaks": {}, "cooldowns": {}}
            t0 = 1_700_000_000.0

            # 3 confirmation ticks -> places Option-A limit at 6.48 + 1.0*0.14 = 6.62 without market open
            for i in range(3):
                r = arena.watch_tick(
                    prices, cfg, write_dashboard=False, live_snapshots=live_snaps,
                    rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + i * 10.0,
                )
            gc = arena.state["group_c"]
            self.assertEqual(gc.fut_positions, {})
            self.assertIn("AVAXUSDT", gc.pending_fut_orders)
            self.assertAlmostEqual(gc.pending_fut_orders["AVAXUSDT"]["limit_price"], 6.62, places=4)
            self.assertTrue(any("RT_LIMIT_PLACE:FUTURES_TREND:AVAXUSDT:SHORT@6.6200" in e for e in r["events"]))
            self.assertEqual(r["scan_summary"]["per_coin"]["AVAXUSDT"]["status"], "PENDING_SHORT")

            # Bounce to 6.63 fills pending limit (with gap improvement >= 6.62) and promotes to fut_positions
            bounce_prices = dict(prices)
            bounce_prices["AVAXUSDT"] = 6.63
            live_snaps["AVAXUSDT"]["close"] = 6.63
            rf = arena.watch_tick(
                bounce_prices, cfg, write_dashboard=False, live_snapshots=live_snaps,
                rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 120.0,
            )
            self.assertNotIn("AVAXUSDT", gc.pending_fut_orders)
            self.assertIn("AVAXUSDT", gc.fut_positions)
            self.assertGreaterEqual(gc.fut_positions["AVAXUSDT"]["entry_price"], 6.62)
            self.assertTrue(any("C:RT_LIMIT_FILL:FUTURES_TREND:AVAXUSDT:SHORT" in e for e in rf["events"]))

            # Test 24h TTL expiry cancellation on SOLUSDT
            gc.fut_positions.clear()
            gc.pending_fut_orders.clear()
            live_snaps["AVAXUSDT"]["adx"] = 12.0
            live_snaps["SOLUSDT"].update({
                "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                "ema20": 102.0, "ema60": 105.0, "ema300": 120.0,
                "atr": 2.0, "adx": 22.0, "ret_14d": -0.10, "vol": 0.55,
            })
            prices2 = {s: float(live_snaps[s]["close"]) for s in SYMBOLS}
            for i in range(3):
                arena.watch_tick(
                    prices2, cfg, write_dashboard=False, live_snapshots=live_snaps,
                    rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 200.0 + i * 10.0,
                )
            self.assertIn("SOLUSDT", gc.pending_fut_orders)
            rexp = arena.watch_tick(
                prices2, cfg, write_dashboard=False, live_snapshots=live_snaps,
                rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 220.0 + 86405.0,
            )
            self.assertNotIn("SOLUSDT", gc.pending_fut_orders)
            self.assertTrue(any("C:RT_LIMIT_CANCEL:EXPIRED:SOLUSDT" in e for e in rexp["events"]))

            # Test TREND_FLIP cancellation before fill
            tracker["streaks"].clear()
            for i in range(3):
                arena.watch_tick(
                    prices2, cfg, write_dashboard=False, live_snapshots=live_snaps,
                    rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 90000.0 + i * 10.0,
                )
            self.assertIn("SOLUSDT", gc.pending_fut_orders)
            live_snaps["SOLUSDT"].update({"close": 106.0, "ema20": 105.5, "ema60": 105.0})
            prices2["SOLUSDT"] = 101.0  # Keep price below limit 102.0 so flip triggers before fill
            rflip = arena.watch_tick(
                prices2, cfg, write_dashboard=False, live_snapshots=live_snaps,
                rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 90050.0,
            )
            self.assertNotIn("SOLUSDT", gc.pending_fut_orders)
            self.assertTrue(any("C:RT_LIMIT_CANCEL:TREND_FLIP:SOLUSDT" in e for e in rflip["events"]))

    def test_option_a_pullback_limit_live_order_fill_protection_and_cancel(self) -> None:
        calls: list[tuple[str, str, str]] = []
        order_state = {"status": "NEW", "executedQty": "0", "avgPrice": "0"}

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            body_s = body.decode("utf-8") if body else ""
            calls.append((method, url, body_s))
            if "/api/v3/exchangeInfo" in url:
                return {"symbols": [{"symbol": "BTCUSDT", "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.01"}, {"filterType": "LOT_SIZE", "stepSize": "0.00001"}]}]}
            if "/fapi/v1/exchangeInfo" in url:
                return {"symbols": [{"symbol": s, "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.001" if s == "AVAXUSDT" else "0.01"}, {"filterType": "LOT_SIZE", "stepSize": "0.1" if s == "AVAXUSDT" else "0.001"}]} for s in SYMBOLS]}
            if "/fapi/v2/positionRisk" in url:
                if order_state["status"] == "FILLED":
                    return [{"symbol": "AVAXUSDT", "positionAmt": "-7.7", "entryPrice": "6.62", "unRealizedProfit": "0"}]
                return []
            if "/fapi/v1/openOrders" in url:
                return []
            if "/fapi/v1/leverage" in url:
                return {"leverage": 2}
            if method == "POST" and "/fapi/v1/order" in url:
                return {"orderId": 99001, "status": "NEW", "executedQty": "0", "avgPrice": "0"}
            if method == "GET" and "/fapi/v1/order" in url:
                return {"orderId": 99001, **order_state}
            if method == "DELETE" and "/fapi/v1/order" in url:
                return {"orderId": 99001, "status": "CANCELED", "executedQty": "0"}
            if "/fapi/v1/userTrades" in url:
                return [{"orderId": 99001, "side": "SELL", "qty": "7.7", "price": "6.62", "commission": "0.0101948", "commissionAsset": "USDT", "maker": True, "time": int(time.time() * 1000)}]
            if method == "POST" and "/fapi/v1/algoOrder" in url:
                return {"algoId": 88001}
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(
                run_mode="live",
                live_confirm="YES_I_ACCEPT_LIVE_RISK",
                bot_capital_cap_usdt=250.54,
                binance_api_key="k",
                binance_api_secret="s",
                fut_entry_mode="atr_pullback",
                fut_pullback_atr_mult=1.0,
                fut_pullback_ttl_sec=86400.0,
            )
            cli = BinanceClient(cfg, transport=mock_transport)
            rt = DashboardRuntime(
                cfg,
                client=cli,
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
            )
            live_snaps = self._build_synthetic_snapshots(avax_short_signal=True)
            rt.live_prices = {s: float(live_snaps[s]["close"]) for s in SYMBOLS}
            rt.live_snapshots = live_snaps
            arena = rt.arenas["live"]
            tracker = rt._rt_trackers["live"]
            t0 = 1_700_000_000.0

            # Confirm 3 ticks -> places GTC LIMIT SELL @ 6.620 on Binance
            for i in range(3):
                arena.watch_tick(rt.live_prices, cfg, client=cli, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + i * 10.0)

            gc = arena.state["group_c"]
            self.assertIn("AVAXUSDT", gc.pending_fut_orders)
            self.assertTrue(any(m == "POST" and "/fapi/v1/order" in u and "type=LIMIT" in b and "timeInForce=GTC" in b and "price=6.62" in b for m, u, b in calls))
            payload = build_dashboard_payload(arena, cfg, rt.live_prices, live_snapshots=live_snaps, scan_meta={"per_coin": {}}, view_mode="live")
            self.assertEqual(len(payload["pending_orders_c"]), 1)
            self.assertEqual(payload["pending_orders_c"][0]["symbol"], "AVAXUSDT")

            # Exchange fills limit order -> next watch_tick promotes position & places STOP_MARKET
            order_state.update({"status": "FILLED", "executedQty": "7.7", "avgPrice": "6.62"})
            r_fill = arena.watch_tick(rt.live_prices, cfg, client=cli, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 40.0)
            self.assertNotIn("AVAXUSDT", gc.pending_fut_orders)
            self.assertIn("AVAXUSDT", gc.fut_positions)
            self.assertTrue(any("C:RT_LIMIT_FILL:FUTURES_TREND:AVAXUSDT:SHORT" in e for e in r_fill["events"]))
            self.assertTrue(any(m == "POST" and "/fapi/v1/algoOrder" in u and "STOP_MARKET" in b for m, u, b in calls))

            # Verify manual web cancel dispatches DELETE /fapi/v1/order
            gc.fut_positions.clear()
            order_state.update({"status": "NEW", "executedQty": "0", "avgPrice": "0"})
            for i in range(3):
                arena.watch_tick(rt.live_prices, cfg, client=cli, write_dashboard=False, live_snapshots=live_snaps, rt_tracker=tracker, confirm_ticks=3, now_ts=t0 + 100.0 + i * 10.0)
            self.assertIn("AVAXUSDT", gc.pending_fut_orders)
            ok_cancel, _ = rt.cancel_pending_order("live", "AVAXUSDT")
            self.assertTrue(ok_cancel)
            self.assertNotIn("AVAXUSDT", gc.pending_fut_orders)
            self.assertTrue(any(m == "DELETE" and "/fapi/v1/order" in u for m, u, _ in calls))

    def test_t3g_allocation_3_fut_slots_and_spot_slow_e300(self) -> None:
        from portfolio_v2 import SPOT_CORE_UNIVERSE
        from risk_guardian import DEFAULT_WEIGHTS_V21

        self.assertEqual(DEFAULT_WEIGHTS_V21, {"DEFENSE_POOL": 0.15, "FUTURES_TREND": 0.65, "RANGE_GRID": 0.20})
        self.assertIn("SOLUSDT", SPOT_CORE_UNIVERSE)

        # Verify 3-slot Futures concurrency + SOLUSDT Spot entry when ema60 < ema120 (SLOW_E300 skips ema120 choke)
        ledger = V21PortfolioLedger(
            name="T3g-Slots",
            initial_capital=250.0,
            defense_cash=25.0,
            fut_cash=187.5,
            grid_cash=37.5,
        )
        snaps = {
            s: {
                "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                "ema20": 95.0, "ema60": 90.0, "ema120": 95.0, "ema300": 80.0,
                "vs_ema60": 0.11, "vs_ema300": 0.25, "atr_pct": 0.02,
                "atr": 2.0, "adx": 28.0, "rsi": 55.0, "vol": 0.55,
                "ret_24h": 0.02, "ret_7d": 0.05, "ret_14d": 0.08,
                "funding_7d_ann": 0.05, "funding_last_6": [], "max_bar_ts": 0, "bar_open_ts": 1000,
            }
            for s in SYMBOLS
        }
        # Only SOLUSDT qualifies in SPOT_CORE while ema60(90) < ema120(95) -> SLOW_E300 enters SOLUSDT cleanly
        for s in ("BNBUSDT", "BTCUSDT", "ETHUSDT"):
            snaps[s]["ema60"] = 78.0
            snaps[s]["ema300"] = 80.0
        snaps["BTCUSDT"]["close"] = 100.0
        snaps["BTCUSDT"]["ema300"] = 80.0
        snaps["BTCUSDT"]["ema60"] = 90.0
        # Keep SOLUSDT out of Futures via lower momentum vs ETH/XRP/AVAX/SUI
        snaps["ETHUSDT"]["ret_14d"] = 0.20
        snaps["XRPUSDT"]["ret_14d"] = 0.18
        snaps["AVAXUSDT"]["ret_14d"] = 0.16
        snaps["SUIUSDT"]["ret_14d"] = 0.14

        dec = validate_committee_decision(CommitteeDecision(regime_assessment="RISK_ON", target_weights=DEFAULT_WEIGHTS_V21))
        trades: list[dict] = []
        ledger.step_cycle(snaps, dec, False, None, None, trades, capital_cap_usdt=250.0, fut_entry_mode="atr_pullback")
        self.assertIn("SOLUSDT", ledger.spot_positions)
        self.assertAlmostEqual(ledger.spot_positions["SOLUSDT"]["stop_price"], ledger.spot_positions["SOLUSDT"]["entry_price"] - 5.0 * 2.0, places=4)
        self.assertEqual(len(ledger.pending_fut_orders), 3)

    def test_t3g_tp1_partial_close_and_be_stop_paper_and_live(self) -> None:
        # 1. Paper mode TP1 at entry + side * 6.0 * ATR -> 50% Maker close + BE(+0.2*ATR) SL tightening
        ledger = V21PortfolioLedger(name="T3g-TP1-Paper", initial_capital=250.0, fut_cash=187.5)
        ledger.fut_positions["ETHUSDT"] = {
            "side": -1,
            "qty": 0.10,
            "entry_price": 2000.0,
            "entry_fee": 0.04,
            "stop_price": 2120.0,
            "highest_high": 2000.0,
            "lowest_low": 2000.0,
            "bars_held": 2,
            "tp1_done": False,
        }
        snap = {"open": 1950.0, "high": 1960.0, "low": 1875.0, "close": 1890.0, "atr": 20.0}
        trades: list[dict] = []
        ev = ledger._partial_close_fut_tp1("ETHUSDT", snap, False, None, None, trades, use_high_low=True)
        self.assertEqual(ev, "RT_TP1:FUT:ETHUSDT")
        pos = ledger.fut_positions["ETHUSDT"]
        self.assertTrue(pos["tp1_done"])
        self.assertAlmostEqual(pos["qty"], 0.05, places=6)
        self.assertAlmostEqual(pos["stop_price"], 2000.0 - 0.2 * 20.0, places=4)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["reason"], "TP1_6.0ATR")
        # Second call on next bar must not partial-close twice
        self.assertIsNone(ledger._partial_close_fut_tp1("ETHUSDT", snap, False, None, None, trades, use_high_low=True))

        # 2. Live realtime mode TP1 via mock BinanceClient -> places Maker reduceOnly BUY & tightens STOP_MARKET
        calls: list[tuple[str, str, str]] = []

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            btxt = body.decode("utf-8") if body else ""
            calls.append((method, url, btxt))
            if "/fapi/v1/ticker/bookTicker" in url:
                return {"symbol": "ETHUSDT", "bidPrice": "1878.00", "askPrice": "1880.00"}
            if "/fapi/v1/order" in url and method == "POST":
                return {"orderId": 8801, "status": "FILLED", "executedQty": "0.050", "avgPrice": "1878.50"}
            if "/fapi/v1/allOpenOrders" in url:
                return {"code": 200}
            if "/fapi/v1/algoOrder" in url and method == "POST":
                return {"algoId": 9901, "algoStatus": "NEW"}
            return {}

        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s")
        cli = BinanceClient(cfg, transport=mock_transport)
        live_ledger = V21PortfolioLedger(name="T3g-TP1-Live", initial_capital=250.0, fut_cash=187.5)
        live_ledger.fut_positions["ETHUSDT"] = {
            "side": -1,
            "qty": 0.10,
            "entry_price": 2000.0,
            "entry_fee": 0.04,
            "stop_price": 2120.0,
            "highest_high": 2000.0,
            "lowest_low": 2000.0,
            "bars_held": 3,
            "tp1_done": False,
        }
        filters = {"futures": {"ETHUSDT": {"tickSize": "0.01", "stepSize": "0.001"}}}
        live_snaps = {s: {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "atr": 1.0} for s in SYMBOLS}
        live_snaps["ETHUSDT"] = {"open": 1890.0, "high": 1890.0, "low": 1875.0, "close": 1879.0, "atr": 20.0}
        prices = {s: 100.0 for s in SYMBOLS}
        prices["ETHUSDT"] = 1879.0
        rt_trades: list[dict] = []
        evs = live_ledger.check_realtime_stops(prices, True, cli, filters, rt_trades, live_snapshots=live_snaps)
        self.assertIn("RT_TP1:FUT:ETHUSDT", evs)
        self.assertTrue(live_ledger.fut_positions["ETHUSDT"]["tp1_done"])
        self.assertAlmostEqual(live_ledger.fut_positions["ETHUSDT"]["qty"], 0.05, places=6)
        self.assertTrue(any(m == "POST" and "/fapi/v1/algoOrder" in u and "triggerPrice=1996" in b for m, u, b in calls))

    def test_t3g_stagnation_36_bars_exit(self) -> None:
        ledger = V21PortfolioLedger(name="T3g-Stag", initial_capital=250.0, fut_cash=187.5)
        ledger.fut_positions["SOLUSDT"] = {
            "side": 1,
            "qty": 1.0,
            "entry_price": 100.0,
            "entry_fee": 0.05,
            "stop_price": 85.0,
            "highest_high": 101.0,  # fav_move = 1.0 < 1.2 * 2.0 (2.4)
            "lowest_low": 98.0,
            "bars_held": 35,
            "tp1_done": False,
        }
        ledger.fut_positions["LINKUSDT"] = {
            "side": 1,
            "qty": 2.0,
            "entry_price": 20.0,
            "entry_fee": 0.04,
            "stop_price": 15.0,
            "highest_high": 24.0,  # fav_move = 4.0 >= 1.2 * 1.0 -> stays open
            "lowest_low": 19.5,
            "bars_held": 35,
            "tp1_done": False,
        }
        snaps = {
            s: {
                "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                "ema20": 100.0, "ema60": 95.0, "ema120": 90.0, "ema300": 90.0,
                "vs_ema60": 0.05, "vs_ema300": 0.11, "atr_pct": 0.02,
                "atr": 2.0, "adx": 20.0, "rsi": 50.0, "vol": 0.50,
                "ret_24h": 0.0, "ret_7d": 0.0, "ret_14d": 0.0,
                "funding_7d_ann": 0.0, "funding_last_6": [], "max_bar_ts": 0,
            }
            for s in SYMBOLS
        }
        snaps["LINKUSDT"]["close"] = 22.0
        snaps["LINKUSDT"]["high"] = 22.5
        snaps["LINKUSDT"]["low"] = 21.5
        snaps["LINKUSDT"]["ema20"] = 21.5
        snaps["LINKUSDT"]["ema60"] = 19.0
        snaps["LINKUSDT"]["atr"] = 1.0

        dec = validate_committee_decision(CommitteeDecision(target_weights={"DEFENSE_POOL": 0.10, "FUTURES_TREND": 0.75, "RANGE_GRID": 0.15}))
        trades: list[dict] = []
        ledger.step_cycle(snaps, dec, False, None, None, trades, capital_cap_usdt=250.0)
        self.assertNotIn("SOLUSDT", ledger.fut_positions)
        self.assertIn("LINKUSDT", ledger.fut_positions)
        self.assertTrue(any(t["symbol"] == "SOLUSDT" and t["reason"] == "STAGNATION_EXIT" for t in trades))

    def test_t3g_range_grid_maker_limit_and_trend_guard(self) -> None:
        from shadow_arena import _grid_trend_guard_allows, diagnose_4h_signals

        # TrendGuard blocks counter-trend SHORT in clean bull & counter-trend LONG in crash
        btc_bull = {"close": 90000.0, "ema60": 85000.0}
        coin_bull = {"close": 110.0, "ema60": 100.0, "ret_14d": 0.10}
        self.assertFalse(_grid_trend_guard_allows(-1, coin_bull, btc_bull))
        self.assertTrue(_grid_trend_guard_allows(1, coin_bull, btc_bull))

        btc_crash = {"close": 70000.0, "ema60": 80000.0}
        coin_crash = {"close": 80.0, "ema60": 95.0, "ret_14d": -0.22}
        self.assertFalse(_grid_trend_guard_allows(1, coin_crash, btc_crash))
        self.assertTrue(_grid_trend_guard_allows(-1, coin_crash, btc_crash))

        # Allowed Grid signal hangs passive Maker limit order into pending_grid_orders, then fills at Maker fee
        ledger = V21PortfolioLedger(name="T3g-Grid", initial_capital=250.0, defense_cash=25.0, fut_cash=187.5, grid_cash=37.5)
        snaps = {
            s: {
                "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                "ema20": 100.0, "ema60": 100.0, "ema120": 100.0, "ema300": 100.0,
                "vs_ema60": 0.0, "vs_ema300": 0.0, "atr_pct": 0.02,
                "atr": 2.0, "adx": 16.0, "rsi": 50.0, "vol": 0.45,
                "ret_24h": 0.0, "ret_7d": 0.0, "ret_14d": -0.02,
                "funding_7d_ann": 0.0, "funding_last_6": [], "max_bar_ts": 0, "bar_open_ts": 1000,
            }
            for s in SYMBOLS
        }
        snaps["SOLUSDT"].update({"close": 96.0, "ema20": 100.0, "ema300": 98.0, "rsi": 25.0, "atr": 2.0, "adx": 15.0})
        from unittest.mock import patch
        import shadow_arena as _sa
        dec = validate_committee_decision(CommitteeDecision(target_weights={"DEFENSE_POOL": 0.10, "FUTURES_TREND": 0.75, "RANGE_GRID": 0.15}))
        with patch.object(_sa, "GRID_CLASSIC_ENABLED", True):
            diag = diagnose_4h_signals(snaps, ledger, dec)
        self.assertTrue(any(e[0] == "RANGE_GRID" and e[1] == "SOLUSDT" and e[2] == 1 for e in diag["entries"]))

        t0 = 1_760_000_000.0
        ok = ledger._open_grid("SOLUSDT", 1, snaps, ledger.grid_equity(snaps), 1.0, ledger.total_equity(snaps), False, None, None, 250.0, now_ts=t0)
        self.assertTrue(ok)
        self.assertIn("SOLUSDT", ledger.pending_grid_orders)
        self.assertAlmostEqual(ledger.pending_grid_orders["SOLUSDT"]["limit_price"], 96.0, places=4)

        fill_prices = {s: 100.0 for s in SYMBOLS}
        fill_prices["SOLUSDT"] = 95.8
        trades: list[dict] = []
        evs = ledger.check_realtime_stops(fill_prices, False, None, None, trades, live_snapshots=snaps, now_ts=t0 + 60.0)
        self.assertNotIn("SOLUSDT", ledger.pending_grid_orders)
        self.assertIn("SOLUSDT", ledger.grid_positions)
        self.assertTrue(any("RT_LIMIT_FILL:RANGE_GRID:SOLUSDT:LONG" in e for e in evs))
        self.assertEqual(ledger.grid_positions["SOLUSDT"]["entry_mode"], "GRID_MAKER")

    def test_ai_committee_prompt_requires_directional_news_vs_position_analysis(self) -> None:
        captured: list[str] = []

        def mock_transport(url: str, payload: dict) -> dict:
            captured.append(payload["contents"][0]["parts"][0]["text"])
            return {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": json.dumps({
                                "regime_assessment": "RISK_OFF",
                                "macro_override": "NONE",
                                "target_weights": {"DEFENSE_POOL": 0.10, "FUTURES_TREND": 0.75, "RANGE_GRID": 0.15},
                                "blacklist": [],
                                "confidence": 0.90,
                                "reasoning_summary": "【盘面结构】空头趋势延续。【链上与宏观】利空突发。【多空对抗】利空与持有空单同向共振，保持NONE继续持有空单。【持仓与权重】维持10/75/15。",
                            })
                        }]
                    }
                }],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 50},
            }

        cfg = RuntimeConfig(run_mode="paper", gemini_api_key="test_key")
        dec, meta = consult_gemini_committee({"coins": {}}, cfg, transport=mock_transport, trigger_reason="INTEL:BREAKING_NEWS")
        self.assertEqual(meta["status"], "OK")
        self.assertEqual(dec.macro_override, "NONE")
        self.assertEqual(len(captured), 1)
        prompt_txt = captured[0]
        self.assertIn("TREND-ALIGNED", prompt_txt)
        self.assertIn("COUNTER-TREND VIOLENT SHOCK", prompt_txt)
        self.assertIn("Recovery rule", prompt_txt)

    def test_paper_pending_limit_never_backfills_on_creation_bar_wick(self) -> None:
        ledger = V21PortfolioLedger(name="NoLookback", initial_capital=250.0, defense_cash=25.0, fut_cash=187.5, grid_cash=37.5)
        bar0_ts = 1_796_227_200_000  # e.g. 00:00-04:00 bar
        snaps_open = {
            s: {
                "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                "ema20": 100.0, "ema60": 100.0, "ema120": 100.0, "ema300": 100.0,
                "vs_ema60": 0.0, "vs_ema300": 0.0, "atr_pct": 0.02,
                "atr": 1.0, "adx": 22.0, "rsi": 50.0, "vol": 0.60,
                "ret_24h": 0.0, "ret_7d": 0.0, "ret_14d": -0.06,
                "funding_7d_ann": 0.0, "funding_last_6": [], "max_bar_ts": 0, "bar_open_ts": bar0_ts,
            }
            for s in SYMBOLS
        }
        # Mid-bar signal at 02:46 sets limit_px = 0.5215 + 0.01337 = 0.53487; bar0 had early wick H=0.5350 at 00:15
        snaps_open["FILUSDT"].update({"open": 0.5325, "high": 0.5350, "low": 0.5204, "close": 0.5215, "atr": 0.01336884, "ema60": 0.5357})
        t_midbar = bar0_ts / 1000.0 + 2 * 3600 + 2800
        ok = ledger._open_fut(
            "FILUSDT", -1, snaps_open, ledger.fut_equity(snaps_open), 1.0, ledger.total_equity(snaps_open),
            False, None, None, 250.0, entry_mode="atr_pullback", pullback_atr_mult=1.0, pullback_ttl_sec=86400.0, now_ts=t_midbar,
        )
        self.assertTrue(ok)
        self.assertIn("FILUSDT", ledger.pending_fut_orders)

        # At 04:00 bar0 close, step_cycle evaluates bar0 (H=0.5350) -> MUST NOT back-fill on creation bar's earlier high
        evs0 = ledger.process_pending_fut_orders(snaps_open, False, None, None, live_snapshots=snaps_open, now_ts=bar0_ts / 1000.0 + 14400.0)
        self.assertEqual(evs0, [])
        self.assertIn("FILUSDT", ledger.pending_fut_orders)
        self.assertNotIn("FILUSDT", ledger.fut_positions)

        # On subsequent bar1 (H=0.5287 < 0.53487) -> still unfilled; only if bar2 strictly exceeds limit does it fill
        snaps_bar1 = {s: dict(v, bar_open_ts=bar0_ts + 14_400_000) for s, v in snaps_open.items()}
        snaps_bar1["FILUSDT"].update({"open": 0.5214, "high": 0.5287, "low": 0.5080, "close": 0.5131})
        evs1 = ledger.process_pending_fut_orders(snaps_bar1, False, None, None, live_snapshots=snaps_bar1, now_ts=bar0_ts / 1000.0 + 28800.0)
        self.assertEqual(evs1, [])
        self.assertNotIn("FILUSDT", ledger.fut_positions)

        snaps_bar2 = {s: dict(v, bar_open_ts=bar0_ts + 28_800_000) for s, v in snaps_open.items()}
        snaps_bar2["FILUSDT"].update({"open": 0.5200, "high": 0.5360, "low": 0.5180, "close": 0.5310})
        evs2 = ledger.process_pending_fut_orders(snaps_bar2, False, None, None, live_snapshots=snaps_bar2, now_ts=bar0_ts / 1000.0 + 43200.0)
        self.assertTrue(any("RT_LIMIT_FILL:FUTURES_TREND:FILUSDT:SHORT" in e for e in evs2))
        self.assertIn("FILUSDT", ledger.fut_positions)

    def test_stop_audit_clears_stale_tp_error_and_ignores_fetch_failure(self) -> None:
        ledger = V21PortfolioLedger(name="AuditClean", initial_capital=250.0)
        ledger.grid_positions["PAXGUSDT"] = {
            "side": -1, "qty": 0.004, "entry_price": 3763.94, "entry_fee": 0.007,
            "stop_price": 3840.28, "tp_price": 3654.90, "bars_held": 0,
            "tp_order_error": "HTTP 451 transient error",
            "stop_order_error": "HTTP 451 transient error",
        }
        filters = {"futures": {"PAXGUSDT": {"tickSize": "0.01", "stepSize": "0.001"}}}

        class MockClient:
            def __init__(self, fail_fetch: bool) -> None:
                self.fail_fetch = fail_fetch
                self.placed: list[str] = []

            def get_futures_open_algo_orders(self) -> list[dict]:
                if self.fail_fetch:
                    raise RuntimeError("HTTP 451")
                return [{"symbol": "PAXGUSDT", "side": "BUY", "orderType": "STOP_MARKET"}]

            def get_futures_open_orders(self) -> list[dict]:
                if self.fail_fetch:
                    raise RuntimeError("HTTP 451")
                return [{"symbol": "PAXGUSDT", "side": "BUY", "type": "LIMIT"}]

            def place_futures_stop_market(self, *a, **k) -> None:
                self.placed.append("STOP")

            def place_futures_limit_tp(self, *a, **k) -> None:
                self.placed.append("TP")

        # 1. When query fails (HTTP 451), do NOT blindly re-place duplicate SL/TP orders
        c_fail = MockClient(fail_fetch=True)
        r_fail = ledger.audit_and_repair_live_stops(c_fail, filters)  # type: ignore[arg-type]
        self.assertEqual(c_fail.placed, [])
        self.assertFalse(r_fail["ok"])

        # 2. When query succeeds and exchange already holds SL & TP, clear both stale error flags
        c_ok = MockClient(fail_fetch=False)
        r_ok = ledger.audit_and_repair_live_stops(c_ok, filters)  # type: ignore[arg-type]
        self.assertTrue(r_ok["ok"])
        self.assertTrue(r_ok["cleared"])
        self.assertEqual(c_ok.placed, [])
        self.assertNotIn("tp_order_error", ledger.grid_positions["PAXGUSDT"])
        self.assertNotIn("stop_order_error", ledger.grid_positions["PAXGUSDT"])

    def test_recent_trades_filters_to_primary_group_c_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            arena._append_jsonl("trades.jsonl", [
                {"ts": "2026-12-03T14:00:00+00:00", "group": "Group-B (Pure Code V2.1)", "sleeve": "FUTURES_TREND", "symbol": "FILUSDT", "side": "SHORT", "pnl_usdt": 3.5, "reason": "RT_STOP_LOSS"},
                {"ts": "2026-12-03T15:00:00+00:00", "group": "Group-C (V2.1 + Gemini)", "sleeve": "FUTURES_TREND", "symbol": "ETHUSDT", "side": "SHORT", "pnl_usdt": -1.1, "reason": "MACRO_RISK_OFF"},
            ])
            prices = {s: 100.0 for s in SYMBOLS}
            payload = build_dashboard_payload(arena, RuntimeConfig(run_mode="live"), prices, view_mode="live")
            syms = [t["symbol"] for t in payload["recent_trades"]]
            self.assertEqual(syms, ["ETHUSDT"])

    def test_preemption_disabled_by_default_holds_strict_3_slots_and_opt_in_works(self) -> None:
        from unittest.mock import patch
        import shadow_arena

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            arena = ShadowArena(
                state_path=tdir / "state" / "runtime_state.json",
                logs_dir=tdir / "logs",
                reports_dir=tdir / "reports",
            )
            gc = arena.state["group_c"]
            gc.defense_cash = 25.0
            gc.fut_cash = 187.5
            gc.grid_cash = 37.5
            t_now = 1_796_300_000.0
            # 3 pending orders occupy all 3 slots: XLMUSDT (15h old, 2.6*ATR away), AVAXUSDT (15h old, 1.2*ATR), BNBUSDT (2h old, 2.5*ATR)
            gc.pending_fut_orders = {
                "XLMUSDT": {
                    "symbol": "XLMUSDT", "side": -1, "qty": 400.0, "notional": 48.0,
                    "limit_price": 0.1252, "signal_close": 0.1232, "signal_atr": 0.002,
                    "signal_score": 0.15, "created_at": t_now - 15 * 3600.0,
                    "expires_at": t_now + 9 * 3600.0, "order_id": 1001, "entry_mode": "ATR_PULLBACK",
                },
                "AVAXUSDT": {
                    "symbol": "AVAXUSDT", "side": -1, "qty": 7.0, "notional": 45.5,
                    "limit_price": 6.62, "signal_close": 6.48, "signal_atr": 0.12,
                    "signal_score": 0.18, "created_at": t_now - 15 * 3600.0,
                    "expires_at": t_now + 9 * 3600.0, "order_id": 1002, "entry_mode": "ATR_PULLBACK",
                },
                "BNBUSDT": {
                    "symbol": "BNBUSDT", "side": -1, "qty": 0.1, "notional": 54.0,
                    "limit_price": 545.0, "signal_close": 540.0, "signal_atr": 5.0,
                    "signal_score": 0.12, "created_at": t_now - 2 * 3600.0,  # too young (<12h)
                    "expires_at": t_now + 22 * 3600.0, "order_id": 1003, "entry_mode": "ATR_PULLBACK",
                },
            }
            arena.save()

            snaps = {
                s: {
                    "open": 100.0, "high": 100.5, "low": 99.5, "close": 100.0,
                    "ema20": 100.0, "ema60": 102.0, "ema120": 104.0, "ema300": 110.0,
                    "vs_ema60": -0.02, "vs_ema300": -0.09, "atr_pct": 0.02,
                    "atr": 2.0, "adx": 15.0, "rsi": 50.0, "vol": 0.60,
                    "ret_24h": 0.0, "ret_7d": 0.0, "ret_14d": -0.02,
                    "funding_7d_ann": 0.0, "funding_last_6": [], "max_bar_ts": 0, "bar_open_ts": 1000,
                }
                for s in SYMBOLS
            }
            snaps["BTCUSDT"].update({"close": 59000.0, "ema60": 60500.0, "ema300": 70000.0, "adx": 20.0})
            snaps["XLMUSDT"].update({"close": 0.1200, "atr": 0.002})   # dist = 0.0052/0.002 = 2.6 ATR >= 2.2
            snaps["AVAXUSDT"].update({"close": 6.476, "atr": 0.12})    # dist = 1.2 ATR < 2.2
            snaps["BNBUSDT"].update({"close": 532.5, "atr": 5.0})      # dist = 2.5 ATR, but age=2h < 12h
            # Stronger new short candidate on ZECUSDT (score = 0.18 / 0.60 = 0.30 > 0.15)
            snaps["ZECUSDT"].update({
                "close": 750.0, "ema20": 770.0, "ema60": 790.0, "ema300": 850.0,
                "adx": 26.0, "atr": 12.0, "vol": 0.60, "ret_14d": -0.18,
            })

            # Default production mode: auto-preemption is OFF (strict 3-slot waiting)
            self.assertFalse(shadow_arena.FUTURES_PREEMPT_ENABLED)
            self.assertIsNone(gc._find_preemptable_pending_fut(snaps, "ZECUSDT", 0.30, now_ts=t_now))

            calls: list[tuple[str, str, str]] = []
            canceled_syms: set[str] = set()

            def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
                btxt = body.decode("utf-8") if body else ""
                calls.append((method, url, btxt))
                if "/fapi/v1/exchangeInfo" in url:
                    return {"symbols": [{"symbol": s, "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.01"}, {"filterType": "LOT_SIZE", "stepSize": "0.001"}]} for s in SYMBOLS]}
                if "/api/v3/exchangeInfo" in url:
                    return {"symbols": []}
                if "/fapi/v2/positionRisk" in url:
                    return []
                if "/fapi/v1/openOrders" in url:
                    return []
                if "/fapi/v1/order" in url and method == "GET":
                    st = "CANCELED" if any(s in url for s in canceled_syms) else "NEW"
                    return {"orderId": 1001, "status": st, "executedQty": "0", "avgPrice": "0"}
                if "/fapi/v1/order" in url and method == "DELETE":
                    for s in SYMBOLS:
                        if s in url:
                            canceled_syms.add(s)
                    return {"orderId": 1001, "status": "CANCELED"}
                if "/fapi/v1/order" in url and method == "POST":
                    return {"orderId": 2009, "status": "NEW", "executedQty": "0", "avgPrice": "0"}
                if "/fapi/v1/leverage" in url:
                    return {"leverage": 2}
                return {}

            cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s", bot_capital_cap_usdt=250.54, fut_entry_mode="atr_pullback")
            cli = BinanceClient(cfg, transport=mock_transport)
            prices = {s: float(snaps[s]["close"]) for s in SYMBOLS}
            tracker: dict = {"streaks": {}, "cooldowns": {}}
            with patch.object(shadow_arena, "FUTURES_DRIFT_CANCEL_ATR", 0.0):
                for i in range(3):
                    r = arena.watch_tick(prices, cfg, client=cli, write_dashboard=False, live_snapshots=snaps, rt_tracker=tracker, confirm_ticks=3, now_ts=t_now + i * 10.0)

                self.assertIn("XLMUSDT", gc.pending_fut_orders)
                self.assertNotIn("ZECUSDT", gc.pending_fut_orders)
                self.assertEqual(len(gc.pending_fut_orders), 3)
                self.assertFalse(any(m == "DELETE" and "/fapi/v1/order" in u for m, u, _ in calls))
                self.assertFalse(any(m == "POST" and "/fapi/v1/order" in u and "ZECUSDT" in b for m, u, b in calls))

                # Explicit opt-in still obeys anti-churn guards and replaces stale furthest order
                with patch.object(shadow_arena, "FUTURES_PREEMPT_ENABLED", True):
                    self.assertIsNone(gc._find_preemptable_pending_fut(snaps, "ZECUSDT", 0.10, now_ts=t_now))
                    self.assertEqual(gc._find_preemptable_pending_fut(snaps, "ZECUSDT", 0.30, now_ts=t_now), "XLMUSDT")
                    tracker2: dict = {"streaks": {}, "cooldowns": {}}
                    for i in range(3):
                        r = arena.watch_tick(prices, cfg, client=cli, write_dashboard=False, live_snapshots=snaps, rt_tracker=tracker2, confirm_ticks=3, now_ts=t_now + 60.0 + i * 10.0)

            self.assertNotIn("XLMUSDT", gc.pending_fut_orders)
            self.assertIn("AVAXUSDT", gc.pending_fut_orders)
            self.assertIn("BNBUSDT", gc.pending_fut_orders)
            self.assertIn("ZECUSDT", gc.pending_fut_orders)
            self.assertEqual(len(gc.pending_fut_orders), 3)
            self.assertTrue(any("C:RT_LIMIT_CANCEL:PREEMPT_FOR_ZECUSDT:XLMUSDT" in e for e in r["events"]))
            self.assertTrue(any(m == "DELETE" and "/fapi/v1/order" in u and "XLMUSDT" in u for m, u, _ in calls))
            self.assertTrue(any(m == "POST" and "/fapi/v1/order" in u and "ZECUSDT" in b for m, u, b in calls))

    def test_intel_monitor_bandwidth_optimizations(self) -> None:
        import gzip
        from intel_monitor import IntelMonitor, TRANSFER_TOPIC

        rpc_methods: list[tuple[str, str]] = []
        taker_calls: list[str] = []
        step = {"blk": 100}
        eth_bin_addr = "0x28c6c06298d514db089934071355e5743bf21d60"
        usdt_addr = "0xdac17f958d2ee523a2206206994597c13d831ec7"
        whale_addr = "0x2222222222222222222222222222222222222222"

        def mock_http(method: str, url: str, headers: dict, body: bytes | None) -> bytes:
            self.assertIn("gzip", headers.get("Accept-Encoding", ""))
            if "publicnode.com" in url:
                req = json.loads(body.decode("utf-8"))
                m = req["method"]
                rpc_methods.append((url, m))
                if m == "eth_blockNumber":
                    return json.dumps({"result": hex(step["blk"])}).encode()
                if m == "eth_getLogs":
                    logs = [{
                        "address": usdt_addr,
                        "blockNumber": hex(101),
                        "topics": [TRANSFER_TOPIC, "0x" + "0" * 24 + whale_addr[2:], "0x" + "0" * 24 + eth_bin_addr[2:]],
                        "data": hex(15_000_000 * 10**6),
                        "transactionHash": "0xerc101",
                    }]
                    return json.dumps({"result": logs}).encode()
                if m == "eth_getBlockByNumber":
                    # Header-only timestamp fetch when triggered by an ERC20 event (False, never True)
                    self.assertFalse(req["params"][1])
                    return json.dumps({"result": {"timestamp": hex(1_796_000_000)}}).encode()
            if "openInterestHist" in url:
                # Calm +0.5% OI change (< 1.5% threshold): must NOT trigger takerlongshortRatio request
                return json.dumps([
                    {"symbol": "BTCUSDT", "sumOpenInterestValue": "100000000", "timestamp": 1000},
                    {"symbol": "BTCUSDT", "sumOpenInterestValue": "100500000", "timestamp": 2000},
                ]).encode()
            if "takerlongshortRatio" in url:
                taker_calls.append(url)
                return b"[]"
            return b"{}"

        with tempfile.TemporaryDirectory() as tmp:
            mon = IntelMonitor(
                logs_dir=Path(tmp) / "logs",
                get_prices=lambda: {"ETHUSDT": 1650.0, "BNBUSDT": 550.0, "AVAXUSDT": 6.4},
                http_transport=mock_http,
                poll_interval_sec=180.0,
                scan_native_evm_blocks=False,
            )
            self.assertEqual(mon.poll_evm_whales({"ETHUSDT": 1650.0, "BNBUSDT": 550.0, "AVAXUSDT": 6.4}), [])
            step["blk"] = 102
            evs = mon.poll_evm_whales({"ETHUSDT": 1650.0, "BNBUSDT": 550.0, "AVAXUSDT": 6.4})
            self.assertEqual(len(evs), 1)
            # Only ETH RPC called (BSC/AVAX native scans skipped completely)
            self.assertTrue(all("ethereum-rpc" in u for u, _ in rpc_methods))
            self.assertEqual(mon.poll_binance_whale_flow(), [])
            self.assertEqual(taker_calls, [])
            # Verify gzip decoding helper
            raw_payload = b'{"ok":true}'
            self.assertEqual(IntelMonitor._decode_http_bytes(gzip.compress(raw_payload), "gzip"), raw_payload)

    def test_binance_scoped_tickers_gzip_and_throttled_24hr(self) -> None:
        import gzip
        from unittest.mock import patch

        urls_hit: list[str] = []

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            self.assertIn("gzip", headers.get("Accept-Encoding", ""))
            urls_hit.append(url)
            if "/api/v3/ticker/price?symbols=" in url:
                if "DEADCOINUSDT" in url:
                    raise RuntimeError("HTTP 400: -1121 Invalid symbol")
                return [{"symbol": "BTCUSDT", "price": "60000.0"}, {"symbol": "ETHUSDT", "price": "2000.0"}]
            if url.endswith("/api/v3/ticker/price"):
                return [
                    {"symbol": "BTCUSDT", "price": "60000.0"},
                    {"symbol": "ETHUSDT", "price": "2000.0"},
                    {"symbol": "OTHERCOINUSDT", "price": "1.23"},
                ]
            if "/api/v3/ticker/price?symbol=BTCUSDT" in url:
                return {"symbol": "BTCUSDT", "price": "60000.0"}
            return {}

        cfg = RuntimeConfig(run_mode="paper")
        cli = BinanceClient(cfg, transport=mock_transport)
        px = cli.fetch_ticker_prices(["BTCUSDT", "ETHUSDT"])
        self.assertEqual(px, {"BTCUSDT": 60000.0, "ETHUSDT": 2000.0})
        self.assertTrue(any("/api/v3/ticker/price?symbols=" in u for u in urls_hit))

        # Dead coin triggers one-time full spot catalog discovery, then filters out DEADCOINUSDT on subsequent calls
        urls_hit.clear()
        px2 = cli.fetch_ticker_prices(["BTCUSDT", "DEADCOINUSDT"])
        self.assertEqual(px2, {"BTCUSDT": 60000.0})
        self.assertIsNotNone(cli._spot_valid_symbols)
        urls_hit.clear()
        px3 = cli.fetch_ticker_prices(["BTCUSDT", "DEADCOINUSDT"])
        self.assertEqual(px3, {"BTCUSDT": 60000.0})
        self.assertEqual(len(urls_hit), 1)
        self.assertIn("?symbol=BTCUSDT", urls_hit[0])
        self.assertEqual(BinanceClient._decode_http_bytes(gzip.compress(b"[1,2]"), "gzip"), b"[1,2]")

        # DashboardRuntime sets 180s intel poll + no native EVM block dumps, and throttles 24hr ticker to >=120s
        call_counts = {"24hr": 0, "fast": 0}

        class FakeTickerClient:
            def fetch_live_market_tickers(self, symbols):
                call_counts["24hr"] += 1
                return {s: 100.0 for s in symbols}, {s: 1.5 for s in symbols}

            def fetch_fast_market_prices(self, symbols):
                call_counts["fast"] += 1
                return {s: 101.0 for s in symbols}

            def fetch_recent_klines(self, sym, interval="4h", limit=330):
                return []

            def fetch_recent_funding(self, sym, limit=30):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rt = DashboardRuntime(
                cfg,
                client=FakeTickerClient(),
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: None,
            )
            rt.intel_monitor.enabled = False
            self.assertEqual(rt.intel_monitor.poll_interval_sec, 180.0)
            self.assertFalse(rt.intel_monitor.scan_native_evm_blocks)
            with patch.object(rt, "_fetch_4h_base_data", return_value=({}, {}, {})):
                with patch("dashboard_server.time.time", return_value=1_000_000.0):
                    rt.poll_once()
                with patch("dashboard_server.time.time", return_value=1_000_010.0):
                    rt.poll_once()
                with patch("dashboard_server.time.time", return_value=1_000_130.0):
                    rt.poll_once()
            self.assertEqual(call_counts["24hr"], 2)
            self.assertEqual(call_counts["fast"], 1)

    def test_batched_open_orders_merges_multiple_pending_order_queries(self) -> None:
        from shadow_arena import V21PortfolioLedger

        calls: list[tuple[str, str]] = []
        open_state = {
            "rows": [
                {"orderId": 1001, "symbol": "XLMUSDT", "status": "NEW", "executedQty": "0", "avgPrice": "0"},
                {"orderId": 1002, "symbol": "BNBUSDT", "status": "NEW", "executedQty": "0", "avgPrice": "0"},
                {"orderId": 1003, "symbol": "AVAXUSDT", "status": "NEW", "executedQty": "0", "avgPrice": "0"},
            ]
        }

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            calls.append((method, url))
            if "/fapi/v2/positionRisk" in url:
                return [{"symbol": "XLMUSDT", "positionAmt": "-400", "entryPrice": "0.125", "unRealizedProfit": "0"}] if len(open_state["rows"]) == 2 else []
            if "/fapi/v1/openOrders" in url:
                return list(open_state["rows"])
            if "/fapi/v1/order" in url and method == "GET":
                return {"orderId": 1001, "status": "FILLED", "executedQty": "400", "avgPrice": "0.125"}
            if "/fapi/v1/userTrades" in url:
                return [{"orderId": 1001, "side": "SELL", "qty": "400", "price": "0.125", "commission": "0.01", "commissionAsset": "USDT", "maker": True, "time": int(time.time() * 1000)}]
            if "/fapi/v1/algoOrder" in url and method == "POST":
                return {"algoId": 77701}
            if "/fapi/v1/leverage" in url:
                return {"leverage": 2}
            return {}

        cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", binance_api_key="k", binance_api_secret="s")
        cli = BinanceClient(cfg, transport=mock_transport)
        t_now = 1_796_300_000.0
        ledger = V21PortfolioLedger(name="Batch", initial_capital=250.54, defense_cash=25.0, fut_cash=187.5, grid_cash=37.5)
        ledger.pending_fut_orders = {
            "XLMUSDT": {"symbol": "XLMUSDT", "side": -1, "qty": 400.0, "notional": 50.0, "limit_price": 0.125, "signal_close": 0.123, "signal_atr": 0.002, "created_at": t_now - 60, "expires_at": t_now + 86000, "order_id": 1001},
            "BNBUSDT": {"symbol": "BNBUSDT", "side": -1, "qty": 0.1, "notional": 53.0, "limit_price": 530.0, "signal_close": 525.0, "signal_atr": 5.0, "created_at": t_now - 60, "expires_at": t_now + 86000, "order_id": 1002},
            "AVAXUSDT": {"symbol": "AVAXUSDT", "side": -1, "qty": 8.0, "notional": 52.0, "limit_price": 6.5, "signal_close": 6.3, "signal_atr": 0.15, "created_at": t_now - 60, "expires_at": t_now + 86000, "order_id": 1003},
        }
        snaps = {
            "XLMUSDT": {"open": 0.12, "high": 0.121, "low": 0.119, "close": 0.12, "ema20": 0.121, "ema60": 0.123, "atr": 0.002},
            "BNBUSDT": {"open": 525.0, "high": 526.0, "low": 524.0, "close": 525.0, "ema20": 526.0, "ema60": 532.0, "atr": 5.0},
            "AVAXUSDT": {"open": 6.3, "high": 6.35, "low": 6.25, "close": 6.3, "ema20": 6.35, "ema60": 6.55, "atr": 0.15},
        }
        filters = {"futures": {s: {"tickSize": "0.001", "stepSize": "0.001"} for s in snaps}, "spot": {}}

        evs1 = ledger.process_pending_fut_orders(snaps, True, cli, filters, live_snapshots=snaps, now_ts=t_now)
        self.assertEqual(evs1, [])
        self.assertEqual(sum(1 for _, u in calls if "/fapi/v1/openOrders" in u), 1)
        self.assertEqual(sum(1 for m, u in calls if m == "GET" and "/fapi/v1/order" in u), 0)

        # When XLMUSDT fills (no longer in openOrders), only XLMUSDT queries /fapi/v1/order
        calls.clear()
        open_state["rows"] = [r for r in open_state["rows"] if r["symbol"] != "XLMUSDT"]
        evs2 = ledger.process_pending_fut_orders(snaps, True, cli, filters, live_snapshots=snaps, now_ts=t_now + 30)
        self.assertEqual(evs2, ["RT_LIMIT_FILL:FUTURES_TREND:XLMUSDT:SHORT"])
        self.assertEqual(sum(1 for _, u in calls if "/fapi/v1/openOrders" in u), 1)
        self.assertEqual(sum(1 for m, u in calls if m == "GET" and "/fapi/v1/order" in u and "XLMUSDT" in u), 1)
        self.assertEqual(sum(1 for m, u in calls if m == "GET" and "/fapi/v1/order" in u and ("BNBUSDT" in u or "AVAXUSDT" in u)), 0)

    def test_enforce_pending_budget_on_weight_cut_and_defensive_rebalance(self) -> None:
        from shadow_arena import V21PortfolioLedger

        snaps = {s: {"close": 100.0, "atr": 2.0} for s in SYMBOLS}
        snaps["BNBUSDT"] = {"close": 500.0, "atr": 10.0}
        snaps["AVAXUSDT"] = {"close": 10.0, "atr": 0.2}
        snaps["XLMUSDT"] = {"close": 0.12, "atr": 0.002}

        # Case 1: $100 -> $50 Futures target with a single $70 pending order ($70 > $50 cap) -> canceled
        ledger = V21PortfolioLedger(name="Cut1", initial_capital=200.0, defense_cash=70.0, fut_cash=100.0, grid_cash=30.0)
        ledger.pending_fut_orders = {
            "BNBUSDT": {"symbol": "BNBUSDT", "side": -1, "qty": 0.14, "notional": 70.0, "limit_price": 510.0, "signal_atr": 10.0},
        }
        new_w = {"DEFENSE_POOL": 0.60, "FUTURES_TREND": 0.25, "RANGE_GRID": 0.15}
        evs = ledger.enforce_pending_budget(new_w, snaps, False, None, None)
        ledger._rebalance_cash(new_w, snaps)
        self.assertEqual(evs, ["RT_LIMIT_CANCEL:REBALANCE_TRIM:BNBUSDT"])
        self.assertEqual(ledger.pending_fut_orders, {})
        self.assertAlmostEqual(ledger.fut_cash, 50.0, places=2)

        # Case 2: $100 -> $50 Futures target (1.65x max_open=$82.50) with 3x $40=$120 pending -> trims furthest until <=$82.50
        ledger2 = V21PortfolioLedger(name="Cut2", initial_capital=200.0, defense_cash=70.0, fut_cash=100.0, grid_cash=30.0)
        ledger2.pending_fut_orders = {
            "BNBUSDT": {"symbol": "BNBUSDT", "side": -1, "qty": 0.08, "notional": 40.0, "limit_price": 530.0, "signal_atr": 10.0},  # 3.0 ATR away
            "AVAXUSDT": {"symbol": "AVAXUSDT", "side": -1, "qty": 4.0, "notional": 40.0, "limit_price": 10.2, "signal_atr": 0.2},   # 1.0 ATR away
            "XLMUSDT": {"symbol": "XLMUSDT", "side": -1, "qty": 325.0, "notional": 40.0, "limit_price": 0.123, "signal_atr": 0.002}, # 1.5 ATR away
        }
        evs2 = ledger2.enforce_pending_budget(new_w, snaps, False, None, None)
        ledger2._rebalance_cash(new_w, snaps)
        self.assertEqual(evs2, ["RT_LIMIT_CANCEL:REBALANCE_TRIM:BNBUSDT"])
        self.assertNotIn("BNBUSDT", ledger2.pending_fut_orders)
        self.assertEqual(len(ledger2.pending_fut_orders), 2)
        self.assertAlmostEqual(ledger2.fut_cash, 50.0, places=2)

        # Case 3: Live DEFENSIVE external decision trims oversized pending orders on Binance BEFORE wallet transfer
        calls: list[tuple[str, str]] = []

        def mock_transport(method: str, url: str, headers: dict, body: bytes | None) -> object:
            calls.append((method, url))
            if "/fapi/v1/exchangeInfo" in url:
                return {"symbols": [{"symbol": s, "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.01"}, {"filterType": "LOT_SIZE", "stepSize": "0.001"}]} for s in SYMBOLS]}
            if "/api/v3/exchangeInfo" in url:
                return {"symbols": []}
            if "/fapi/v1/order" in url and method == "DELETE":
                return {"orderId": 1001, "status": "CANCELED"}
            if "/fapi/v1/order" in url and method == "GET":
                return {"orderId": 1001, "status": "CANCELED", "executedQty": "0", "avgPrice": "0"}
            if "/api/v3/account" in url:
                return {"balances": [{"asset": "USDT", "free": "25.0", "locked": "0"}]}
            if "/fapi/v2/account" in url:
                return {"totalWalletBalance": "225.0", "availableBalance": "225.0"}
            if "/sapi/v1/asset/transfer" in url:
                return {"tranId": 99999}
            return {}

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg = RuntimeConfig(run_mode="live", live_confirm="YES_I_ACCEPT_LIVE_RISK", bot_capital_cap_usdt=250.0, binance_api_key="k", binance_api_secret="s")
            cli = BinanceClient(cfg, transport=mock_transport)
            rt = DashboardRuntime(
                cfg,
                client=cli,
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: None,
            )
            t_now = 1_796_300_000.0
            gc_live = rt.arenas["live"].state["group_c"]
            gc_live.pending_fut_orders = {
                "BNBUSDT": {
                    "symbol": "BNBUSDT", "side": -1, "qty": 0.18, "notional": 92.0, "limit_price": 510.0,
                    "signal_atr": 10.0, "order_id": 1001, "created_at": t_now - 68400.0,
                    "expires_at": t_now + 18000.0, "ttl_sec": 86400.0, "bar_open_ts": 1_796_227_200_000,
                },
                "AVAXUSDT": {"symbol": "AVAXUSDT", "side": -1, "qty": 7.0, "notional": 72.0, "limit_price": 10.2, "signal_atr": 0.2, "order_id": 1002},
            }
            rt.arenas["live"].save()
            val_dec = validate_committee_decision(CommitteeDecision(regime_assessment="CHOPPY", macro_override="DEFENSIVE", reasoning_summary="Defensive cut"))
            with rt.lock:
                rt._apply_committee_decision_locked("live", val_dec, snaps, "OK", "test")
            self.assertEqual(gc_live.pending_fut_orders, {})
            self.assertEqual(sum(1 for m, u in calls if m == "DELETE" and "/fapi/v1/order" in u), 2)

            # Verify rebalance_trimmed_orders persists across reload and re-hanging BNBUSDT inherits remaining 18000s (NOT reset to 24h)
            reloaded_gc = V21PortfolioLedger.from_dict(gc_live.to_dict())
            snaps_open = {s: {"close": 100.0, "atr": 2.0, "vol": 0.6, "ema60": 105.0, "bar_open_ts": 1_796_299_200_000} for s in SYMBOLS}
            snaps_open["BNBUSDT"].update({"close": 500.0, "atr": 10.0, "ema60": 520.0})
            ok_re = reloaded_gc._open_fut(
                "BNBUSDT", -1, snaps_open, reloaded_gc.fut_equity(snaps_open), 1.0, 250.0,
                False, None, None, 250.0, entry_mode="atr_pullback", pullback_atr_mult=1.0, pullback_ttl_sec=86400.0, now_ts=t_now + 30.0,
            )
            self.assertTrue(ok_re)
            re_po = reloaded_gc.pending_fut_orders["BNBUSDT"]
            self.assertAlmostEqual(re_po["expires_at"], t_now + 18000.0, places=2)
            self.assertAlmostEqual(re_po["created_at"], t_now - 68400.0, places=2)
            self.assertEqual(re_po["bar_open_ts"], 1_796_227_200_000)

            # Brand-new coin without trim record gets fresh 24h TTL
            snaps_open["XRPUSDT"].update({"close": 0.85, "atr": 0.02, "ema60": 0.90})
            ok_new = reloaded_gc._open_fut(
                "XRPUSDT", -1, snaps_open, reloaded_gc.fut_equity(snaps_open), 1.0, 250.0,
                False, None, None, 250.0, entry_mode="atr_pullback", pullback_atr_mult=1.0, pullback_ttl_sec=86400.0, now_ts=t_now + 30.0,
            )
            self.assertTrue(ok_new)
            self.assertAlmostEqual(reloaded_gc.pending_fut_orders["XRPUSDT"]["expires_at"], t_now + 30.0 + 86400.0, places=2)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    unittest.main(verbosity=2)
