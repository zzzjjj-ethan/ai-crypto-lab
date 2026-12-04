"""Fetch and cache real Binance public historical 4H klines and 8H funding rates."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config import (
    DATA_3YR_DIR,
    DATA_DIR,
    INTERVAL,
    LOOKBACK_DAYS,
    SYMBOLS,
    VALIDATION_UNSEEN_SYMBOLS,
)

SPOT_KLINE_HOSTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
    "https://api3.binance.com/api/v3/klines",
]
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
USER_AGENT = "ai-crypto-lab-backtest/1.0 (Python urllib)"


def _build_opener() -> urllib.request.OpenerDirector:
    """Build URL opener respecting system proxies if configured."""
    proxies = urllib.request.getproxies()
    if proxies:
        return urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    return urllib.request.build_opener()


OPENER = _build_opener()


def _http_get_json(url: str, params: dict[str, Any], retries: int = 3) -> Any:
    """Perform GET request and parse JSON response with retry backoff."""
    query = urllib.parse.urlencode(params)
    full_url = f"{url}?{query}"
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(full_url, headers={"User-Agent": USER_AGENT})
        try:
            with OPENER.open(req, timeout=20) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} for {full_url}")
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            json.JSONDecodeError,
            TimeoutError,
            OSError,
            RuntimeError,
        ) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Request failed for {full_url}: {last_err}")


def fetch_spot_klines(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    """Fetch paginated 4H spot klines across fallback Binance public hosts."""
    rows: list[dict[str, Any]] = []
    cursor = start_ms
    host_idx = 0

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 1000,
        }
        batch = None
        last_exc: Exception | None = None
        for offset in range(len(SPOT_KLINE_HOSTS)):
            url = SPOT_KLINE_HOSTS[(host_idx + offset) % len(SPOT_KLINE_HOSTS)]
            try:
                batch = _http_get_json(url, params)
                host_idx = (host_idx + offset) % len(SPOT_KLINE_HOSTS)
                break
            except Exception as exc:
                last_exc = exc
        if batch is None:
            raise RuntimeError(f"All spot hosts failed for {symbol}: {last_exc}")
        if not batch:
            break

        for k in batch:
            open_time = int(k[0])
            if open_time > end_ms:
                continue
            rows.append(
                {
                    "open_time": open_time,
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "close": float(k[4]),
                    "volume": float(k[5]),
                    "close_time": int(k[6]),
                    "quote_volume": float(k[7]),
                }
            )

        last_open_time = int(batch[-1][0])
        if len(batch) < 1000 or last_open_time <= cursor:
            break
        cursor = last_open_time + 1
        time.sleep(0.08)

    # Deduplicate and sort strictly by open_time
    dedup = {r["open_time"]: r for r in rows}
    return [dedup[t] for t in sorted(dedup)]


def fetch_funding_rates(
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> list[dict[str, Any]]:
    """Fetch paginated 8H perpetual funding rate history from Binance FAPI."""
    rows: list[dict[str, Any]] = []
    cursor = start_ms

    while cursor < end_ms:
        params = {
            "symbol": symbol,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": 1000,
        }
        batch = _http_get_json(FUNDING_URL, params)
        if not batch:
            break

        for item in batch:
            ft = int(item["fundingTime"])
            if ft > end_ms:
                continue
            rows.append(
                {
                    "funding_time": ft,
                    "funding_rate": float(item["fundingRate"]),
                    "mark_price": float(item.get("markPrice") or 0.0),
                }
            )

        last_ft = int(batch[-1]["fundingTime"])
        if len(batch) < 1000 or last_ft <= cursor:
            break
        cursor = last_ft + 1
        time.sleep(0.08)

    dedup = {r["funding_time"]: r for r in rows}
    return [dedup[t] for t in sorted(dedup)]


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_data(
    symbols: list[str] | None = None,
    lookback_days: int = LOOKBACK_DAYS,
    interval: str = INTERVAL,
    force_refresh: bool = False,
    data_dir: Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Load cached data or fetch missing symbols from Binance public endpoints."""
    target_symbols = symbols or SYMBOLS
    out_dir = data_dir or DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    now_dt = datetime.now(timezone.utc)
    end_ms = int(now_dt.timestamp() * 1000)
    start_ms = int((now_dt - timedelta(days=lookback_days)).timestamp() * 1000)

    klines_map: dict[str, list[dict[str, Any]]] = {}
    funding_map: dict[str, list[dict[str, Any]]] = {}

    for sym in target_symbols:
        k_path = out_dir / f"klines_{sym}_{interval}.json"
        f_path = out_dir / f"funding_{sym}.json"

        if not force_refresh and k_path.exists():
            klines_map[sym] = _load_json(k_path)
        else:
            klines = fetch_spot_klines(sym, interval, start_ms, end_ms)
            _save_json(k_path, klines)
            klines_map[sym] = klines

        if not force_refresh and f_path.exists():
            funding_map[sym] = _load_json(f_path)
        else:
            funding = fetch_funding_rates(sym, start_ms, end_ms)
            _save_json(f_path, funding)
            funding_map[sym] = funding

    return klines_map, funding_map


def _fmt_ts(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Fetch Binance 4H klines and 8H funding rates.")
    parser.add_argument("--days", type=int, default=LOOKBACK_DAYS, help="Lookback window in days")
    parser.add_argument("--include-unseen", action="store_true", help="Also fetch 6 unseen validation symbols")
    parser.add_argument("--refresh", action="store_true", help="Force re-download even if cached")
    args = parser.parse_args()

    target_symbols = list(SYMBOLS) + (list(VALIDATION_UNSEEN_SYMBOLS) if args.include_unseen else [])
    target_dir = DATA_3YR_DIR if (args.days != LOOKBACK_DAYS or args.include_unseen) else DATA_DIR

    print(f"Fetching Binance {INTERVAL} spot klines & 8H funding ({args.days}d, {len(target_symbols)} symbols -> {target_dir})...")
    klines_map, funding_map = ensure_data(
        symbols=target_symbols,
        lookback_days=args.days,
        force_refresh=args.refresh,
        data_dir=target_dir,
    )

    for sym in target_symbols:
        ks = klines_map[sym]
        fs = funding_map[sym]
        if not ks or not fs:
            raise RuntimeError(f"Empty dataset for {sym}: klines={len(ks)}, funding={len(fs)}")
        print(
            f"  {sym:<8} | klines={len(ks):>4} ({_fmt_ts(ks[0]['open_time'])} -> {_fmt_ts(ks[-1]['open_time'])})"
            f" | funding={len(fs):>4} ({_fmt_ts(fs[0]['funding_time'])} -> {_fmt_ts(fs[-1]['funding_time'])})"
        )
    print(f"All {len(target_symbols)} symbols cached successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
