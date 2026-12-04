"""Hard-coded Risk Guardian: bounds AI committee outputs and enforces safety rails."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import PERP_MIN_NOTIONAL, SPOT_MIN_NOTIONAL, SYMBOLS

DEFAULT_WEIGHTS_V21 = {
    "DEFENSE_POOL": 0.10,
    "FUTURES_TREND": 0.75,
    "RANGE_GRID": 0.15,
}
MAX_SINGLE_ORDER_USDT = 70.0
MAX_GROSS_FUTURES_LEVERAGE = 1.60
SOFT_DD_THRESHOLD = 0.12
HARD_DD_THRESHOLD = 0.18
HARD_COOLDOWN_BARS = 12


@dataclass
class CommitteeDecision:
    regime_assessment: str = "CHOPPY"
    macro_override: str = "NONE"  # "NONE" | "DEFENSIVE" | "RISK_OFF"
    target_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS_V21))
    blacklist: list[str] = field(default_factory=list)
    confidence: float = 0.5
    reasoning_summary: str = "Default static allocation."


@dataclass
class ValidatedDecision:
    regime_assessment: str
    macro_override: str
    target_weights: dict[str, float]
    blacklist: list[str]
    confidence: float
    reasoning_summary: str
    clamped_notes: list[str] = field(default_factory=list)


@dataclass
class RiskState:
    peak_equity: float = 140.0
    cooldown_bars: int = 0
    cb_triggers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "peak_equity": self.peak_equity,
            "cooldown_bars": self.cooldown_bars,
            "cb_triggers": self.cb_triggers,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback_equity: float = 140.0) -> RiskState:
        return cls(
            peak_equity=float(data.get("peak_equity", fallback_equity)),
            cooldown_bars=int(data.get("cooldown_bars", 0)),
            cb_triggers=int(data.get("cb_triggers", 0)),
        )


@dataclass
class DrawdownCheckResult:
    scale_factor: float
    trigger_flatten: bool
    drawdown_pct: float
    in_cooldown: bool


@dataclass
class OrderGuardResult:
    allowed: bool
    reason: str


def validate_committee_decision(raw: CommitteeDecision) -> ValidatedDecision:
    """Clamp and sanitize LLM committee outputs to non-overridable portfolio bounds."""
    notes: list[str] = []

    regime = str(raw.regime_assessment).upper().strip()
    if regime not in ("RISK_ON", "CHOPPY", "RISK_OFF"):
        notes.append(f"Invalid regime '{raw.regime_assessment}' -> CHOPPY")
        regime = "CHOPPY"

    override = str(raw.macro_override).upper().strip()
    if override not in ("NONE", "DEFENSIVE", "RISK_OFF"):
        notes.append(f"Invalid override '{raw.macro_override}' -> NONE")
        override = "NONE"

    valid_set = set(SYMBOLS)
    clean_bl: list[str] = []
    for s in raw.blacklist:
        sym = str(s).upper().strip()
        if sym in valid_set and sym not in clean_bl:
            clean_bl.append(sym)
    if len(clean_bl) > 4:
        notes.append(f"Blacklist trimmed from {len(clean_bl)} to 4")
        clean_bl = clean_bl[:4]

    conf = max(0.0, min(1.0, float(raw.confidence)))

    if override == "RISK_OFF":
        weights = {"DEFENSE_POOL": 1.0, "FUTURES_TREND": 0.0, "RANGE_GRID": 0.0}
        notes.append("macro_override=RISK_OFF forced 100% DEFENSE_POOL")
    else:
        w_fut = float(raw.target_weights.get("FUTURES_TREND", DEFAULT_WEIGHTS_V21["FUTURES_TREND"]))
        w_grid = float(raw.target_weights.get("RANGE_GRID", DEFAULT_WEIGHTS_V21["RANGE_GRID"]))
        w_def = float(raw.target_weights.get("DEFENSE_POOL", DEFAULT_WEIGHTS_V21["DEFENSE_POOL"]))

        if override == "DEFENSIVE":
            w_fut = min(w_fut, 0.25)
            w_grid = min(w_grid, 0.20)
            notes.append("macro_override=DEFENSIVE capped risk sleeves")

        # Clamp each bucket within T3g hard bounds while keeping sum == 1.0
        fut_c = max(0.0, min(0.80, w_fut))
        grid_c = max(0.0, min(0.35, w_grid))
        if fut_c + grid_c > 0.90:
            scale = 0.90 / (fut_c + grid_c)
            fut_c *= scale
            grid_c *= scale
        elif fut_c + grid_c < 0.15:
            fut_c = 0.15 - grid_c
        def_c = 1.0 - fut_c - grid_c

        if abs(fut_c - w_fut) > 1e-4 or abs(grid_c - w_grid) > 1e-4 or abs(def_c - w_def) > 1e-4:
            notes.append("Weights clamped/normalized into hard bounds")

        weights = {
            "DEFENSE_POOL": round(def_c, 6),
            "FUTURES_TREND": round(fut_c, 6),
            "RANGE_GRID": round(grid_c, 6),
        }

    return ValidatedDecision(
        regime_assessment=regime,
        macro_override=override,
        target_weights=weights,
        blacklist=clean_bl,
        confidence=conf,
        reasoning_summary=str(raw.reasoning_summary or "").strip()[:650],
        clamped_notes=notes,
    )


def check_drawdown_guard(current_equity: float, risk_state: RiskState) -> DrawdownCheckResult:
    """Update rolling equity peak and check -12% soft / -18% hard circuit breakers."""
    if risk_state.cooldown_bars > 0:
        risk_state.cooldown_bars -= 1
        if risk_state.cooldown_bars == 0:
            risk_state.peak_equity = current_equity
        dd = (current_equity - risk_state.peak_equity) / risk_state.peak_equity if risk_state.peak_equity > 0 else 0.0
        return DrawdownCheckResult(scale_factor=0.0, trigger_flatten=False, drawdown_pct=dd, in_cooldown=True)

    if current_equity > risk_state.peak_equity:
        risk_state.peak_equity = current_equity
    dd = (current_equity - risk_state.peak_equity) / risk_state.peak_equity if risk_state.peak_equity > 0 else 0.0

    if dd <= -HARD_DD_THRESHOLD:
        risk_state.cb_triggers += 1
        risk_state.cooldown_bars = HARD_COOLDOWN_BARS
        return DrawdownCheckResult(scale_factor=0.0, trigger_flatten=True, drawdown_pct=dd, in_cooldown=True)

    if dd <= -SOFT_DD_THRESHOLD:
        return DrawdownCheckResult(scale_factor=0.60, trigger_flatten=False, drawdown_pct=dd, in_cooldown=False)

    return DrawdownCheckResult(scale_factor=1.0, trigger_flatten=False, drawdown_pct=dd, in_cooldown=False)


def check_order_guard(
    notional_usdt: float,
    symbol: str,
    market: str,
    current_gross_fut_notional: float,
    bot_equity: float,
    capital_cap_usdt: float = 140.0,
) -> OrderGuardResult:
    """Verify order notional, Binance MIN_NOTIONAL, and 1.5x gross futures leverage cap."""
    if notional_usdt <= 0:
        return OrderGuardResult(False, "Non-positive notional")
    max_single = max(MAX_SINGLE_ORDER_USDT, capital_cap_usdt * 0.50)
    if notional_usdt > max_single + 1e-6:
        return OrderGuardResult(False, f"Order {notional_usdt:.2f} > max single order {max_single:.2f}")

    if market == "spot":
        min_not = SPOT_MIN_NOTIONAL.get(symbol, 10.0)
        if notional_usdt < min_not:
            return OrderGuardResult(False, f"Spot notional {notional_usdt:.2f} < min {min_not:.2f}")
    elif market == "futures":
        min_not = PERP_MIN_NOTIONAL.get(symbol, 10.0)
        if notional_usdt < min_not:
            return OrderGuardResult(False, f"Futures notional {notional_usdt:.2f} < min {min_not:.2f}")
        effective_eq = min(bot_equity, capital_cap_usdt)
        max_gross = effective_eq * MAX_GROSS_FUTURES_LEVERAGE
        if current_gross_fut_notional + notional_usdt > max_gross + 1e-6:
            return OrderGuardResult(
                False,
                f"Futures gross {current_gross_fut_notional + notional_usdt:.2f} > 1.5x cap {max_gross:.2f}",
            )
    else:
        return OrderGuardResult(False, f"Unknown market '{market}'")

    return OrderGuardResult(True, "OK")


def is_kill_switch_active(state_dir: Path) -> bool:
    """Return True if operator placed `state/KILL_SWITCH` file."""
    return (state_dir / "KILL_SWITCH").exists()
