"""Non-price Binance Futures derivatives factors (OI, Taker Buy/Sell, Global Account L/S, Top Position L/S).

Pure-stdlib implementation with TTL caching, graceful per-endpoint fallback, squeeze/flush risk flags,
and optional hourly JSONL archiving under `data/derivatives/` for future zero-lookahead backtesting.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class DerivativesFactorCache:
    """Caches Binance Futures OI, Taker B/S, Global Account L/S & Top Trader Position L/S ratios."""

    def __init__(self, ttl_sec: float = 300.0, history_dir: Path | None = None) -> None:
        self.ttl_sec = max(float(ttl_sec), 30.0)
        self.history_dir: Path | None = Path(history_dir) if history_dir is not None else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._last_refresh_ts: float = 0.0
        self._last_archived_hour: dict[str, str] = {}

    def compute_factor_score(
        self,
        oi_chg_pct: float,
        taker_buy_sell_ratio: float,
        funding_7d_ann: float = 0.0,
        *,
        global_ls_account_ratio: float | None = None,
        top_ls_position_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Compute bounded directional derivatives score in [-1.0, +1.0], divergence & squeeze risk.

        Components:
        1. OI + Taker Flow (`flow_score`):
           - Rising OI + Taker B/S > 1.0 -> bullish inflow (+); Rising OI + Taker B/S < 1.0 -> bearish (-).
           - Falling OI indicates deleveraging / short-covering -> dampened to 0.30x.
        2. Retail Contrarian (`retail_contra`, from `globalLongShortAccountRatio`):
           - High retail L/S (> 1.0, crowd buying dips) -> contrarian bearish (-).
           - Low retail L/S (< 1.0, crowd piling into shorts) -> contrarian bullish (+).
        3. Smart-Money vs Retail Divergence (`whale_div`, from `topLongShortPositionRatio / globalLongShortAccountRatio`):
           - Top traders more long than retail -> bullish (+); top traders shorter than retail -> bearish (-).
        4. Liquidation Flush & Squeeze Guard:
           - `oi_flush`: 4H OI drop <= -5% signals forced deleveraging.
           - `squeeze_risk`: flags `SHORT_SQUEEZE_RISK` or `LONG_SQUEEZE_RISK` so waterfall market-chase
             safely falls back to passive pullback limit orders instead of getting squeezed at extremes.
        """
        oi_val = float(oi_chg_pct)
        bs_val = max(float(taker_buy_sell_ratio), 0.05)
        f_ann = float(funding_7d_ann)

        taker_bias = max(-1.0, min(1.0, (bs_val - 1.0) / 0.25))
        oi_mag = max(0.0, min(1.0, abs(oi_val) / 0.04))
        if oi_val >= 0.0:
            flow_score = taker_bias * (0.45 + 0.55 * oi_mag)
        else:
            flow_score = taker_bias * 0.30

        g_ls = float(global_ls_account_ratio) if (global_ls_account_ratio is not None and float(global_ls_account_ratio) > 0.0) else None
        t_ls = float(top_ls_position_ratio) if (top_ls_position_ratio is not None and float(top_ls_position_ratio) > 0.0) else None

        retail_contra = 0.0
        if g_ls is not None:
            # Multiplicatively symmetric log scale: ratio 2.34 -> -1.0, ratio 0.43 -> +1.0
            retail_contra = max(-1.0, min(1.0, -math.log(max(g_ls, 0.10)) / 0.85))

        whale_div = 0.0
        if g_ls is not None and t_ls is not None:
            # log(top_pos / global_acct): +1.0 when top traders are 2x more long than retail
            whale_div = max(-1.0, min(1.0, math.log(max(t_ls, 0.10) / max(g_ls, 0.10)) / 0.70))
        elif t_ls is not None:
            whale_div = max(-1.0, min(1.0, math.log(max(t_ls, 0.10)) / 0.70))

        # Preserve exact legacy flow_score when account/position L/S ratios are absent
        if g_ls is not None and t_ls is not None:
            raw_score = 0.50 * flow_score + 0.30 * whale_div + 0.20 * retail_contra
        elif g_ls is not None:
            raw_score = 0.70 * flow_score + 0.30 * retail_contra
        elif t_ls is not None:
            raw_score = 0.70 * flow_score + 0.30 * whale_div
        else:
            raw_score = flow_score

        crowd_flag = "NEUTRAL"
        if f_ann >= 0.35:
            crowd_flag = "CROWDED_LONG"
        elif f_ann <= -0.35:
            crowd_flag = "CROWDED_SHORT"

        retail_sentiment = "BALANCED"
        if g_ls is not None:
            if g_ls >= 2.0:
                retail_sentiment = "RETAIL_HEAVY_LONG"
            elif g_ls <= 0.80:
                retail_sentiment = "RETAIL_HEAVY_SHORT"

        oi_flush = oi_val <= -0.05
        squeeze_risk = "NONE"
        if g_ls is not None:
            if g_ls <= 0.65 or (g_ls <= 0.75 and (oi_flush or f_ann <= -0.25)):
                squeeze_risk = "SHORT_SQUEEZE_RISK"
            elif g_ls >= 3.00 or (g_ls >= 2.60 and (oi_flush or f_ann >= 0.30)):
                squeeze_risk = "LONG_SQUEEZE_RISK"

        rec: dict[str, Any] = {
            "oi_chg_pct": round(oi_val * 100.0, 2),
            "taker_bs_ratio": round(bs_val, 3),
            "funding_7d_ann_pct": round(f_ann * 100.0, 1),
            "global_ls_ratio": round(g_ls, 3) if g_ls is not None else None,
            "top_pos_ls_ratio": round(t_ls, 3) if t_ls is not None else None,
            "whale_retail_div": round(whale_div, 3),
            "oi_flush": bool(oi_flush),
            "retail_sentiment": retail_sentiment,
            "squeeze_risk": squeeze_risk,
            "deriv_score": round(max(-1.0, min(1.0, raw_score)), 3),
            "crowding": crowd_flag,
        }
        return rec

    def _archive_record_if_new_hour(self, sym: str, rec: dict[str, Any], now_ts: float) -> None:
        """Append at most one snapshot per symbol per UTC hour to `data/derivatives/deriv_{SYM}.jsonl`."""
        if self.history_dir is None:
            return
        dt_utc = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        hour_key = dt_utc.strftime("%Y-%m-%dT%H")
        if self._last_archived_hour.get(sym) == hour_key:
            return
        try:
            self.history_dir.mkdir(parents=True, exist_ok=True)
            path = self.history_dir / f"deriv_{sym}.jsonl"
            # Avoid duplicate hour entries across process restarts
            if sym not in self._last_archived_hour and path.exists():
                try:
                    lines = path.read_text(encoding="utf-8").splitlines()
                    if lines:
                        last_obj = json.loads(lines[-1])
                        if str(last_obj.get("hour_utc", "")) == hour_key:
                            self._last_archived_hour[sym] = hour_key
                            return
                except Exception:
                    pass
            row = {
                "ts_utc": dt_utc.isoformat(),
                "hour_utc": hour_key,
                "symbol": sym,
                "oi_chg_pct": rec.get("oi_chg_pct"),
                "taker_bs_ratio": rec.get("taker_bs_ratio"),
                "global_ls_ratio": rec.get("global_ls_ratio"),
                "top_pos_ls_ratio": rec.get("top_pos_ls_ratio"),
                "funding_7d_ann_pct": rec.get("funding_7d_ann_pct"),
                "whale_retail_div": rec.get("whale_retail_div"),
                "oi_flush": rec.get("oi_flush"),
                "squeeze_risk": rec.get("squeeze_risk"),
                "deriv_score": rec.get("deriv_score"),
            }
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            self._last_archived_hour[sym] = hour_key
        except Exception:
            pass

    def refresh_universe(
        self,
        client: Any,
        symbols: list[str],
        snapshots: dict[str, dict[str, Any]] | None = None,
        force: bool = False,
        now_ts: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Refresh OI, Taker B/S, Global Account L/S & Top Position L/S from Binance Futures public endpoints."""
        now = time.time() if now_ts is None else float(now_ts)
        if (not force) and self._cache and (now - self._last_refresh_ts) < self.ttl_sec:
            return dict(self._cache)

        out: dict[str, dict[str, Any]] = dict(self._cache)
        for sym in symbols:
            try:
                oi_rows = client.get_futures_open_interest_hist(sym, period="1h", limit=5)
                oi_chg = 0.0
                if isinstance(oi_rows, list) and len(oi_rows) >= 2:
                    v0 = float(oi_rows[0].get("sumOpenInterestValue", 0.0) or 0.0)
                    v1 = float(oi_rows[-1].get("sumOpenInterestValue", 0.0) or 0.0)
                    if v0 > 0:
                        oi_chg = (v1 - v0) / v0

                taker_rows = client.get_futures_taker_long_short_ratio(sym, period="1h", limit=2)
                bs_ratio = 1.0
                if isinstance(taker_rows, list) and taker_rows:
                    bs_ratio = float(taker_rows[-1].get("buySellRatio", 1.0) or 1.0)

                g_ls: float | None = None
                if hasattr(client, "get_futures_global_long_short_account_ratio"):
                    try:
                        g_rows = client.get_futures_global_long_short_account_ratio(sym, period="1h", limit=2)
                        if isinstance(g_rows, list) and g_rows:
                            val = float(g_rows[-1].get("longShortRatio", 0.0) or 0.0)
                            if val > 0:
                                g_ls = val
                    except Exception:
                        g_ls = None

                t_ls: float | None = None
                if hasattr(client, "get_futures_top_long_short_position_ratio"):
                    try:
                        t_rows = client.get_futures_top_long_short_position_ratio(sym, period="1h", limit=2)
                        if isinstance(t_rows, list) and t_rows:
                            val = float(t_rows[-1].get("longShortRatio", 0.0) or 0.0)
                            if val > 0:
                                t_ls = val
                    except Exception:
                        t_ls = None

                f_ann = float(((snapshots or {}).get(sym) or {}).get("funding_7d_ann", 0.0))
                rec = self.compute_factor_score(
                    oi_chg,
                    bs_ratio,
                    f_ann,
                    global_ls_account_ratio=g_ls,
                    top_ls_position_ratio=t_ls,
                )
                rec["updated_ts"] = now
                out[sym] = rec
                self._archive_record_if_new_hour(sym, rec, now)
            except Exception:
                continue

        self._cache = out
        self._last_refresh_ts = now
        return dict(self._cache)

    def get_snapshot(self) -> dict[str, dict[str, Any]]:
        return dict(self._cache)
