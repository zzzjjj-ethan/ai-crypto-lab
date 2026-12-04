"""Regression tests for the "系统恢复正常" email throttle.

Locks the three properties that were broken in production:
1. A fault that keeps firing every tick must NEVER produce a recovery mail.
2. A genuinely cleared fault produces exactly ONE recovery mail.
3. Neither a process restart nor a re-flap can produce a second recovery mail.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from env_loader import RuntimeConfig
from notifier import EmailNotifier

ACCOUNT = {
    "equity": 251.1,
    "cny_estimate": 1807.92,
    "initial_capital": 250.54,
    "total_profit_usdt": 0.56,
    "total_profit_pct": 0.22,
    "realized_pnl": 0.0,
    "trades_count": 0,
    "win_rate": 0.0,
    "open_positions": [],
}


def _make_notifier(logs_dir: Path, sent: list[str]) -> EmailNotifier:
    cfg = RuntimeConfig(
        smtp_host="smtp.qq.com",
        smtp_port=465,
        smtp_user="bot@example.com",
        smtp_password="auth_code",
        alert_email_to="bot@example.com",
        email_notify_enabled=True,
        email_error_cooldown_sec=1,
        email_recovery_quiet_sec=300,
        email_recovery_cooldown_sec=21600,
    )

    def _transport(msg, _cfg) -> None:
        sent.append(str(msg["Subject"]))

    return EmailNotifier(cfg, logs_dir=logs_dir, transport=_transport)


def _recovered_count(sent: list[str]) -> int:
    return sum(1 for s in sent if "恢复平稳运行" in s)


class RecoveryThrottleTests(unittest.TestCase):
    def test_persistent_fault_never_sends_recovery(self) -> None:
        """60 poll ticks of the AVAX protective-order failure: zero recovery mails."""
        clock = [1_000_000.0]
        with tempfile.TemporaryDirectory() as tmp, patch("notifier.time.time", lambda: clock[0]):
            sent: list[str] = []
            notifier = _make_notifier(Path(tmp) / "logs", sent)
            for _ in range(60):
                clock[0] += 10.0
                notifier.notify_system_alert(
                    "protective_order:AVAXUSDT", "CRITICAL", "保护单挂单失败", "-4130 already exists", ACCOUNT,
                    async_send=False,
                )
                ok, reason = notifier.maybe_send_recovery(ACCOUNT, async_send=False)
                self.assertFalse(ok, f"不应在故障持续时判定恢复: {reason}")
            self.assertEqual(_recovered_count(sent), 0)

    def test_genuine_recovery_sends_exactly_once(self) -> None:
        """Alert stops firing -> one quiet window -> exactly one recovery mail."""
        clock = [1_000_000.0]
        with tempfile.TemporaryDirectory() as tmp, patch("notifier.time.time", lambda: clock[0]):
            sent: list[str] = []
            notifier = _make_notifier(Path(tmp) / "logs", sent)
            notifier.notify_system_alert("live_poll_error", "CRITICAL", "扫盘异常", "timeout", ACCOUNT, async_send=False)

            clock[0] += 299.0
            self.assertFalse(notifier.maybe_send_recovery(ACCOUNT, async_send=False)[0])

            clock[0] += 2.0  # crossed the 300s quiet window
            ok, _ = notifier.maybe_send_recovery(ACCOUNT, async_send=False)
            self.assertTrue(ok)
            self.assertEqual(_recovered_count(sent), 1)

            # Same tick sequence again must not duplicate.
            for _ in range(5):
                clock[0] += 10.0
                self.assertFalse(notifier.maybe_send_recovery(ACCOUNT, async_send=False)[0])
            self.assertEqual(_recovered_count(sent), 1)

    def test_restart_does_not_resend_recovery(self) -> None:
        """A fresh notifier (process restart) reuses the persisted cooldown."""
        clock = [1_000_000.0]
        with tempfile.TemporaryDirectory() as tmp, patch("notifier.time.time", lambda: clock[0]):
            logs_dir = Path(tmp) / "logs"
            sent: list[str] = []
            first = _make_notifier(logs_dir, sent)
            first.notify_system_alert("live_poll_error", "CRITICAL", "扫盘异常", "timeout", ACCOUNT, async_send=False)
            clock[0] += 301.0
            self.assertTrue(first.maybe_send_recovery(ACCOUNT, async_send=False)[0])
            self.assertEqual(_recovered_count(sent), 1)

            # Restart: the same state file must suppress a duplicate recovery mail.
            clock[0] += 60.0
            restarted = _make_notifier(logs_dir, sent)
            restarted.notify_system_alert("live_poll_error", "CRITICAL", "扫盘异常", "timeout", ACCOUNT, async_send=False)
            clock[0] += 301.0
            ok, reason = restarted.maybe_send_recovery(ACCOUNT, async_send=False)
            self.assertFalse(ok, f"重启后不应补发恢复邮件: {reason}")
            self.assertEqual(_recovered_count(sent), 1)

    def test_reflap_within_cooldown_sends_only_once(self) -> None:
        """Fault -> recovery -> fault again -> recovery: still a single mail."""
        clock = [1_000_000.0]
        with tempfile.TemporaryDirectory() as tmp, patch("notifier.time.time", lambda: clock[0]):
            sent: list[str] = []
            notifier = _make_notifier(Path(tmp) / "logs", sent)

            notifier.notify_system_alert("protective_order:ETHUSDT", "CRITICAL", "保护单挂单失败", "err", ACCOUNT, async_send=False)
            clock[0] += 301.0
            self.assertTrue(notifier.maybe_send_recovery(ACCOUNT, async_send=False)[0])

            clock[0] += 600.0
            notifier.notify_system_alert("protective_order:ETHUSDT", "CRITICAL", "保护单挂单失败", "err", ACCOUNT, async_send=False)
            clock[0] += 301.0
            ok, reason = notifier.maybe_send_recovery(ACCOUNT, async_send=False)
            self.assertFalse(ok, f"冷却期内不应重复发送恢复邮件: {reason}")
            self.assertEqual(_recovered_count(sent), 1)

    def test_no_alert_no_email(self) -> None:
        clock = [1_000_000.0]
        with tempfile.TemporaryDirectory() as tmp, patch("notifier.time.time", lambda: clock[0]):
            sent: list[str] = []
            notifier = _make_notifier(Path(tmp) / "logs", sent)
            clock[0] += 3600.0
            self.assertFalse(notifier.maybe_send_recovery(ACCOUNT, async_send=False)[0])
            self.assertEqual(sent, [])


if __name__ == "__main__":
    unittest.main()
