"""Pure-stdlib `.env` loader and typed runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from config import BASE_DIR, INITIAL_CAPITAL_USDT


STATE_DIR = BASE_DIR / "state"
LOGS_DIR = BASE_DIR / "logs"
LIVE_CONFIRM_PHRASES = ("YES_I_ACCEPT_140U_RISK", "YES_I_ACCEPT_LIVE_RISK")


@dataclass
class RuntimeConfig:
    run_mode: str = "paper"
    live_confirm: str = "NO"
    bot_capital_cap_usdt: float = INITIAL_CAPITAL_USDT
    allow_compounding: bool = True
    binance_api_key: str = ""
    binance_api_secret: str = ""
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_input_price_per_1m: float = 0.15
    gemini_output_price_per_1m: float = 0.60
    enable_group_d: bool = False
    enable_news_feed: bool = True
    smtp_host: str = "smtp.qq.com"
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""
    alert_email_to: str = ""
    email_notify_enabled: bool = True
    email_error_cooldown_sec: int = 900
    email_recovery_quiet_sec: int = 300
    email_recovery_cooldown_sec: int = 21600
    enable_maker_first: bool = True
    maker_timeout_sec: float = 12.0
    fut_entry_mode: str = "atr_pullback"
    fut_pullback_atr_mult: float = 0.70
    fut_pullback_ttl_sec: float = 86400.0

    @property
    def is_live_armed(self) -> bool:
        """Return True only when explicit double confirmation AND keys are present."""
        return (
            self.run_mode.strip().lower() == "live"
            and self.live_confirm.strip() in LIVE_CONFIRM_PHRASES
            and bool(self.binance_api_key.strip())
            and bool(self.binance_api_secret.strip())
        )

    @property
    def is_email_configured(self) -> bool:
        """Return True when email notifications are enabled and SMTP credentials + recipient are set."""
        return (
            self.email_notify_enabled
            and bool(self.smtp_host.strip())
            and bool(self.smtp_user.strip())
            and bool(self.smtp_password.strip())
            and bool(self.alert_email_to.strip())
        )


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a `.env` file without third-party packages."""
    parsed: dict[str, str] = {}
    if not path.exists():
        return parsed
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def load_runtime_config(env_path: Path | None = None) -> RuntimeConfig:
    """Load runtime config from `.env` (process env vars take precedence)."""
    path = env_path or (BASE_DIR / ".env")
    file_vals = parse_dotenv(path)

    def _get(name: str, default: str = "") -> str:
        if name in os.environ:
            return os.environ[name]
        return file_vals.get(name, default)

    def _get_float(name: str, default: float) -> float:
        raw = _get(name, "").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    def _get_int(name: str, default: int) -> int:
        raw = _get(name, "").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    def _get_bool(name: str, default: bool) -> bool:
        raw = _get(name, "").strip().lower()
        if not raw:
            return default
        return raw in ("1", "true", "yes", "on")

    return RuntimeConfig(
        run_mode=_get("RUN_MODE", "paper").strip().lower(),
        live_confirm=_get("LIVE_CONFIRM", "NO").strip(),
        bot_capital_cap_usdt=max(_get_float("BOT_CAPITAL_CAP_USDT", INITIAL_CAPITAL_USDT), 10.0),
        allow_compounding=_get_bool("BOT_ALLOW_COMPOUNDING", True),
        binance_api_key=_get("BINANCE_API_KEY", "").strip(),
        binance_api_secret=_get("BINANCE_API_SECRET", "").strip(),
        gemini_api_key=_get("GEMINI_API_KEY", "").strip(),
        gemini_model=_get("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash",
        gemini_input_price_per_1m=_get_float("GEMINI_INPUT_PRICE_PER_1M", 0.15),
        gemini_output_price_per_1m=_get_float("GEMINI_OUTPUT_PRICE_PER_1M", 0.60),
        enable_group_d=_get_bool("ENABLE_GROUP_D", False),
        enable_news_feed=_get_bool("ENABLE_NEWS_FEED", True),
        smtp_host=_get("SMTP_HOST", "smtp.qq.com").strip() or "smtp.qq.com",
        smtp_port=_get_int("SMTP_PORT", 465),
        smtp_user=_get("SMTP_USER", "").strip(),
        smtp_password=_get("SMTP_PASSWORD", "").strip(),
        alert_email_to=_get("ALERT_EMAIL_TO", "").strip(),
        email_notify_enabled=_get_bool("EMAIL_NOTIFY_ENABLED", True),
        email_error_cooldown_sec=max(_get_int("EMAIL_ERROR_COOLDOWN_SEC", 900), 10),
        email_recovery_quiet_sec=max(_get_int("EMAIL_RECOVERY_QUIET_SEC", 300), 30),
        email_recovery_cooldown_sec=max(_get_int("EMAIL_RECOVERY_COOLDOWN_SEC", 21600), 300),
        enable_maker_first=_get_bool("ENABLE_MAKER_FIRST", True),
        maker_timeout_sec=max(_get_float("MAKER_TIMEOUT_SEC", 12.0), 1.0),
        fut_entry_mode=(_get("FUT_ENTRY_MODE", "atr_pullback").strip().lower() or "atr_pullback"),
        fut_pullback_atr_mult=max(_get_float("FUT_PULLBACK_ATR_MULT", 0.70), 0.0),
        fut_pullback_ttl_sec=max(_get_float("FUT_PULLBACK_TTL_SEC", 86400.0), 60.0),
    )
