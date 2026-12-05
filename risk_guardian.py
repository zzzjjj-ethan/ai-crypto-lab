"""Hard-coded Risk Guardian: bounds AI committee outputs and enforces safety rails."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import PERP_MIN_NOTIONAL, SPOT_MIN_NOTIONAL, SYMBOLS

DEFAULT_WEIGHTS_V21 = {
    "DEFENSE_POOL": 0.15,
    "FUTURES_TREND": 0.65,
    "RANGE_GRID": 0.20,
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
    *,
    allow_compounding: bool = True,
) -> OrderGuardResult:
    """Verify order notional, Binance MIN_NOTIONAL, and 1.60x gross futures leverage cap.

    When `allow_compounding=True`, profits automatically scale `effective_eq` so position limits
    compound with bot equity (matching 3-year backtest parity) while still enforcing strict
    leverage (1.60x) and single-order (50%) caps.
    """
    if notional_usdt <= 0:
        return OrderGuardResult(False, "Non-positive notional")
    effective_eq = max(bot_equity, 0.0) if allow_compounding else min(bot_equity, capital_cap_usdt)
    max_single = max(MAX_SINGLE_ORDER_USDT, effective_eq * 0.50)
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
        max_gross = effective_eq * MAX_GROSS_FUTURES_LEVERAGE
        if current_gross_fut_notional + notional_usdt > max_gross + 1e-6:
            return OrderGuardResult(
                False,
                f"Futures gross {current_gross_fut_notional + notional_usdt:.2f} > {MAX_GROSS_FUTURES_LEVERAGE:.2f}x cap {max_gross:.2f}",
            )
    else:
        return OrderGuardResult(False, f"Unknown market '{market}'")

    return OrderGuardResult(True, "OK")


def guard_committee_decision(
    val_dec: ValidatedDecision,
    *,
    open_position_sides: list[int] | None = None,
    prev_decision: dict[str, Any] | None = None,
    trigger_bias: str = "",
    is_exchange_outage: bool = False,
    in_macro_danger_window: bool = False,
    weight_hysteresis_threshold: float = 0.10,
) -> ValidatedDecision:
    """Apply hard directional anti-false-flatten, confidence gate, and weight hysteresis guards.

    Prevents low-confidence/noisy AI decisions from:
      1. Force-flattening trend-aligned SHORTs on BEARISH headlines (or LONGs on BULLISH headlines).
      2. Triggering emergency RISK_OFF flatten below 0.75 confidence when no outage exists.
      3. Causing excessive weight churn / wallet transfer ping-pong on minor (<10%) tweaks.
      4. Over-slashing FUTURES_TREND into DEFENSIVE on low-confidence noise outside macro danger windows.
    """
    notes = list(val_dec.clamped_notes)
    override = val_dec.macro_override
    weights = dict(val_dec.target_weights)
    sides = [int(s) for s in (open_position_sides or []) if int(s) != 0]
    bias_u = str(trigger_bias or "").upper().strip()
    prev_override = str((prev_decision or {}).get("macro_override") or "NONE").upper().strip()
    prev_weights_raw = (prev_decision or {}).get("weights")
    prev_weights = (
        {
            "DEFENSE_POOL": float(prev_weights_raw.get("DEFENSE_POOL", DEFAULT_WEIGHTS_V21["DEFENSE_POOL"])),
            "FUTURES_TREND": float(prev_weights_raw.get("FUTURES_TREND", DEFAULT_WEIGHTS_V21["FUTURES_TREND"])),
            "RANGE_GRID": float(prev_weights_raw.get("RANGE_GRID", DEFAULT_WEIGHTS_V21["RANGE_GRID"])),
        }
        if isinstance(prev_weights_raw, dict) and prev_weights_raw
        else None
    )
    restore_weights = (
        dict(prev_weights)
        if (prev_weights is not None and prev_override == "NONE" and prev_weights.get("FUTURES_TREND", 0.0) >= 0.40)
        else dict(DEFAULT_WEIGHTS_V21)
    )

    # 1. Hard directional anti-false-flatten guard for RISK_OFF
    if override == "RISK_OFF" and not is_exchange_outage:
        all_short = bool(sides) and all(s < 0 for s in sides)
        all_long = bool(sides) and all(s > 0 for s in sides)
        if bias_u == "BEARISH" and all_short:
            override = "NONE"
            weights = dict(restore_weights)
            notes.append("HardGuard: BEARISH 利空与当前空头持仓顺势，拦截 RISK_OFF 误平仓")
        elif bias_u == "BULLISH" and all_long:
            override = "NONE"
            weights = dict(restore_weights)
            notes.append("HardGuard: BULLISH 利多与当前多头持仓顺势，拦截 RISK_OFF 误平仓")
        elif sides and val_dec.confidence < 0.75:
            override = "DEFENSIVE"
            weights = {"DEFENSE_POOL": 0.55, "FUTURES_TREND": 0.25, "RANGE_GRID": 0.20}
            notes.append(f"HardGuard: RISK_OFF 置信度过低 ({val_dec.confidence:.2f} < 0.75)，降级为 DEFENSIVE 不强平持仓")

    # 2. Anti-over-defensive guard on low-confidence noise outside macro danger window
    elif (
        override == "DEFENSIVE"
        and prev_override == "NONE"
        and not in_macro_danger_window
        and not is_exchange_outage
        and val_dec.confidence < 0.65
    ):
        override = "NONE"
        weights = dict(restore_weights)
        notes.append(f"HardGuard: 低置信度 ({val_dec.confidence:.2f} < 0.65) 非宏观窗口 DEFENSIVE 降噪拦截，保持原权重")

    # 3. Weight hysteresis (anti-churn deadband)
    if (
        prev_weights is not None
        and override == prev_override
        and override != "RISK_OFF"
        and weight_hysteresis_threshold > 0.0
    ):
        max_dw = max(
            abs(weights.get(k, 0.0) - prev_weights.get(k, 0.0))
            for k in ("DEFENSE_POOL", "FUTURES_TREND", "RANGE_GRID")
        )
        if 1e-6 < max_dw < (weight_hysteresis_threshold - 1e-6):
            weights = dict(prev_weights)
            notes.append(f"Hysteresis: 权重变动幅度 {max_dw*100:.1f}% < {weight_hysteresis_threshold*100:.0f}% 死区，维持上期权重防抖")

    return ValidatedDecision(
        regime_assessment=val_dec.regime_assessment,
        macro_override=override,
        target_weights=weights,
        blacklist=list(val_dec.blacklist),
        confidence=val_dec.confidence,
        reasoning_summary=val_dec.reasoning_summary,
        clamped_notes=notes,
    )


def is_kill_switch_active(state_dir: Path) -> bool:
    """Return True if operator placed `state/KILL_SWITCH` file."""
    return (state_dir / "KILL_SWITCH").exists()
