"""Wallet-total tests: the reconciled total must match Binance's "总资产", Earn tokens included."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from binance_client import BinanceClient
from dashboard_server import DashboardRuntime
from env_loader import RuntimeConfig


class SpotAssetPriceTests(unittest.TestCase):
    def test_ld_wrappers_stables_and_dust(self) -> None:
        client = BinanceClient(RuntimeConfig())
        calls: list[list[str]] = []

        def fake_prices(symbols):
            calls.append(list(symbols))
            table = {
                "FDUSDUSDT": 0.995,
                "BNSOLUSDT": 80.65,
                "BTCUSDT": 58810.7,
                "SOLVUSDT": 0.00398,
            }
            return {s: table[s] for s in symbols if s in table}

        client.fetch_ticker_prices = fake_prices  # type: ignore[assignment]
        prices = client.get_spot_asset_prices(["LDFDUSD", "LDBNSOL", "LDBTC", "LDSOLV", "USDC", "BCX"])

        self.assertAlmostEqual(prices["LDFDUSD"], 0.995, places=6)
        self.assertAlmostEqual(prices["LDBNSOL"], 80.65, places=6)
        self.assertAlmostEqual(prices["LDBTC"], 58810.7, places=2)
        self.assertAlmostEqual(prices["LDSOLV"], 0.00398, places=8)
        # A stablecoin with no USDT pair still falls back to its peg.
        self.assertAlmostEqual(prices["USDC"], 1.0, places=6)
        # A dead fork coin is worth 0, not an exception.
        self.assertEqual(prices["BCX"], 0.0)
        self.assertEqual(len(calls), 1)


class WalletReconcileTotalTests(unittest.TestCase):
    def test_real_total_counts_earn_assets(self) -> None:
        class WalletClient:
            def get_spot_balances(self):
                return {"USDT": 88.04, "LDFDUSD": 0.6084, "LDBTC": 0.00000042, "BCX": 0.1124}

            def get_spot_asset_prices(self, assets):
                self.seen = list(assets)
                return {"LDFDUSD": 0.995, "LDBTC": 58810.7, "BCX": 0.0}

            def get_futures_usdt_balance(self):
                return {"total_wallet_usdt": 162.9, "available_usdt": 118.0, "unrealized_pnl": 0.61}

            def get_futures_positions(self):
                return {}

        client = WalletClient()
        cfg = RuntimeConfig(
            run_mode="live",
            live_confirm="YES_I_ACCEPT_LIVE_RISK",
            binance_api_key="k",
            binance_api_secret="s",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rt = DashboardRuntime(
                cfg,
                client=client,
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: None,
            )
            wallet = rt.reconcile_real_wallet_now()

        other = 0.6084 * 0.995 + 0.00000042 * 58810.7
        expected_total = 88.04 + other + 162.9 + 0.61
        self.assertTrue(wallet["synced"])
        self.assertAlmostEqual(wallet["spot_other_eq"], other, places=2)
        self.assertAlmostEqual(wallet["spot_real_eq"], 88.04 + other, places=2)
        self.assertAlmostEqual(wallet["real_total_equity"], expected_total, places=2)
        # The Earn token must actually have been priced, not silently skipped.
        self.assertIn("LDFDUSD", client.seen)

    def test_client_without_asset_pricing_still_works(self) -> None:
        """Older/duck-typed clients without get_spot_asset_prices must not break reconciliation."""

        class LegacyClient:
            def get_spot_balances(self):
                return {"USDT": 95.0}

            def get_futures_usdt_balance(self):
                return {"total_wallet_usdt": 168.0, "available_usdt": 150.0, "unrealized_pnl": 0.0}

            def get_futures_positions(self):
                return {}

        cfg = RuntimeConfig(
            run_mode="live",
            live_confirm="YES_I_ACCEPT_LIVE_RISK",
            binance_api_key="k",
            binance_api_secret="s",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            rt = DashboardRuntime(
                cfg,
                client=LegacyClient(),
                offline_smoke=False,
                base_state_dir=tdir / "state",
                base_logs_dir=tdir / "logs",
                base_reports_dir=tdir / "reports",
                env_path=tdir / ".env",
                email_transport=lambda m, c: None,
            )
            wallet = rt.reconcile_real_wallet_now()

        self.assertTrue(wallet["synced"])
        self.assertAlmostEqual(wallet["spot_other_eq"], 0.0, places=6)
        self.assertAlmostEqual(wallet["real_total_equity"], 263.0, places=2)


if __name__ == "__main__":
    unittest.main()
