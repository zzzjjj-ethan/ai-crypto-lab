"""Shared modular core package for AI Crypto Lab V2.2+.

Unifies backtest & live signal generation (`core.signals`), non-price derivatives
factors (`core.alpha_factors`), AI/execution attribution (`core.attribution`),
and pure-stdlib Binance WebSocket real-time streaming (`core.ws_feed`).
"""

from __future__ import annotations

__all__ = [
    "alpha_factors",
    "attribution",
    "signals",
    "ws_feed",
]
