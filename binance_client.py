"""Pure-stdlib Binance Spot + USDT-M Futures REST adapter with strict live-arming gate."""

from __future__ import annotations

import gzip
import hashlib
import hmac
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from decimal import Decimal, ROUND_DOWN
from typing import Any, Callable

from env_loader import RuntimeConfig

SPOT_PUBLIC_HOSTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
]
SPOT_PRIVATE_HOST = "https://api.binance.com"
FUTURES_HOST = "https://fapi.binance.com"
USER_AGENT = "ai-crypto-lab-step2/1.0 (Python urllib)"


def format_decimal(val: Decimal) -> str:
    """Format Decimal cleanly without scientific notation or trailing zeros."""
    norm = val.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s else "0"


def round_step(qty: float, step_size: str | float) -> str:
    """Round quantity DOWN to exact exchange stepSize multiple."""
    q_dec = Decimal(str(qty))
    step_dec = Decimal(str(step_size))
    if step_dec <= 0:
        return format_decimal(q_dec)
    floored = (q_dec / step_dec).to_integral_value(rounding=ROUND_DOWN) * step_dec
    return format_decimal(floored)


def round_tick(price: float, tick_size: str | float) -> str:
    """Round price DOWN to exact exchange tickSize multiple."""
    return round_step(price, tick_size)


def sign_params(params: dict[str, Any], api_secret: str) -> str:
    """Build URL-encoded query string with Binance HMAC-SHA256 signature."""
    ordered = [(k, str(v)) for k, v in params.items() if v is not None]
    query = urllib.parse.urlencode(ordered)
    sig = hmac.new(api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{query}&signature={sig}"


class BinanceClient:
    """Binance Spot + USDT-M Futures REST client (public data + armed live orders)."""

    def __init__(
        self,
        cfg: RuntimeConfig,
        transport: Callable[[str, str, dict[str, str], bytes | None], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self._transport = transport
        proxies = urllib.request.getproxies()
        self._opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
            if proxies
            else urllib.request.build_opener()
        )
        self._filters_cache: dict[str, dict[str, dict[str, str]]] | None = None
        self._spot_valid_symbols: set[str] | None = None
        self._time_offset_ms: int = 0
        self._time_synced_at: float = 0.0

    @staticmethod
    def _decode_http_bytes(raw: bytes, content_encoding: str | None) -> bytes:
        enc = str(content_encoding or "").lower()
        if "gzip" in enc:
            return gzip.decompress(raw)
        if "deflate" in enc:
            try:
                return zlib.decompress(raw)
            except zlib.error:
                return zlib.decompress(raw, -zlib.MAX_WBITS)
        return raw

    def _request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        retries: int = 3,
    ) -> Any:
        hdrs = {
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
            **(headers or {}),
        }
        if self._transport is not None:
            return self._transport(method, url, hdrs, body)

        last_err: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
            try:
                with self._opener.open(req, timeout=15) as resp:
                    raw_bytes = self._decode_http_bytes(resp.read(), resp.headers.get("Content-Encoding"))
                    raw = raw_bytes.decode("utf-8")
                    return json.loads(raw)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {exc.code}: {err_body}" if err_body else f"HTTP Error {exc.code}: {exc.reason}")
                if 400 <= exc.code < 500:
                    break
                if attempt < retries - 1:
                    time.sleep(0.6 * (attempt + 1))
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                json.JSONDecodeError,
                TimeoutError,
                OSError,
            ) as exc:
                last_err = exc
                if attempt < retries - 1:
                    time.sleep(0.6 * (attempt + 1))
        clean_url = url.split("?", 1)[0]
        raise RuntimeError(f"Binance {method} {clean_url} failed: {last_err}")

    def sync_server_time(self, host: str = FUTURES_HOST) -> int:
        """Measure exchange serverTime minus local clock (ms) to prevent -1021 recvWindow errors."""
        endpoint = f"{host}/fapi/v1/time" if host == FUTURES_HOST else f"{host}/api/v3/time"
        resp = self._request("GET", endpoint, retries=2)
        offset = int(resp["serverTime"]) - int(time.time() * 1000)
        self._time_offset_ms = offset
        self._time_synced_at = time.time()
        return offset

    def _assert_live_armed(self) -> None:
        if not self.cfg.is_live_armed:
            raise PermissionError(
                "Live order blocked: requires RUN_MODE=live, LIVE_CONFIRM=YES_I_ACCEPT_140U_RISK, "
                "and BINANCE_API_KEY/SECRET in .env"
            )

    def _signed_request(self, method: str, host: str, path: str, params: dict[str, Any]) -> Any:
        self._assert_live_armed()
        if self._transport is None and (self._time_synced_at == 0.0 or time.time() - self._time_synced_at > 1800.0):
            try:
                self.sync_server_time(host)
            except Exception:
                pass

        def _send_signed() -> Any:
            payload = {**params, "timestamp": int(time.time() * 1000) + self._time_offset_ms, "recvWindow": 10000}
            signed_qs = sign_params(payload, self.cfg.binance_api_secret)
            headers = {"X-MBX-APIKEY": self.cfg.binance_api_key}
            if method == "GET" or method == "DELETE":
                return self._request(method, f"{host}{path}?{signed_qs}", headers=headers)
            headers["Content-Type"] = "application/x-www-form-urlencoded"
            return self._request(method, f"{host}{path}", headers=headers, body=signed_qs.encode("utf-8"))

        try:
            return _send_signed()
        except RuntimeError as exc:
            if "-1021" not in str(exc):
                raise
            self.sync_server_time(host)
            return _send_signed()

    # --- Public Market Data (No Key Required) ---

    def fetch_recent_klines(self, symbol: str, interval: str = "4h", limit: int = 320) -> list[dict[str, Any]]:
        qs = urllib.parse.urlencode({"symbol": symbol, "interval": interval, "limit": limit})
        last_exc: Exception | None = None
        for host in SPOT_PUBLIC_HOSTS:
            try:
                raw = self._request("GET", f"{host}/api/v3/klines?{qs}")
                return [
                    {
                        "open_time": int(k[0]),
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                        "close_time": int(k[6]),
                    }
                    for k in raw
                ]
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"Failed fetching klines for {symbol}: {last_exc}")

    def fetch_recent_funding(self, symbol: str, limit: int = 30) -> list[tuple[int, float]]:
        qs = urllib.parse.urlencode({"symbol": symbol, "limit": limit})
        raw = self._request("GET", f"{FUTURES_HOST}/fapi/v1/fundingRate?{qs}")
        return [(int(x["fundingTime"]), float(x["fundingRate"])) for x in raw]

    def fetch_ticker_prices(self, symbols: list[str]) -> dict[str, float]:
        deduped = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
        if self._spot_valid_symbols is not None:
            deduped = [s for s in deduped if s in self._spot_valid_symbols]
        if not deduped:
            return {}
        sym_set = set(deduped)
        for host in SPOT_PUBLIC_HOSTS:
            try:
                if len(deduped) == 1:
                    raw = self._request("GET", f"{host}/api/v3/ticker/price?symbol={deduped[0]}")
                elif len(deduped) <= 50:
                    qs = urllib.parse.quote(json.dumps(deduped, separators=(",", ":")), safe="")
                    raw = self._request("GET", f"{host}/api/v3/ticker/price?symbols={qs}")
                else:
                    raw = self._request("GET", f"{host}/api/v3/ticker/price")
                rows = [raw] if isinstance(raw, dict) else list(raw or [])
                return {x["symbol"]: float(x["price"]) for x in rows if isinstance(x, dict) and x.get("symbol") in sym_set}
            except Exception:
                if 1 < len(deduped) <= 50:
                    try:
                        raw = self._request("GET", f"{host}/api/v3/ticker/price")
                        rows = [raw] if isinstance(raw, dict) else list(raw or [])
                        if isinstance(raw, list) and len(rows) > len(deduped):
                            self._spot_valid_symbols = {x["symbol"] for x in rows if isinstance(x, dict) and x.get("symbol")}
                        return {x["symbol"]: float(x["price"]) for x in rows if isinstance(x, dict) and x.get("symbol") in sym_set}
                    except Exception:
                        continue
                continue
        raise RuntimeError("Failed fetching ticker prices")

    def get_spot_asset_prices(self, assets: list[str]) -> dict[str, float]:
        """Best-effort USDT valuation for arbitrary spot assets, including Binance Earn ``LD*`` wrappers.

        Binance lists flexible/locked Earn holdings as ``LDXXX`` inside the spot account, so a
        "total assets" figure that only counts USDT silently drops them (that is exactly the gap
        users see between the dashboard and the Binance app).
        """
        stable = {"USDT", "USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDP", "USD1"}
        candidates: dict[str, list[str]] = {}
        for raw in assets:
            asset = str(raw or "").strip().upper()
            if not asset:
                continue
            cands: list[str] = []
            if asset in stable:
                cands.append(f"{asset}USDT")
            if asset.startswith("LD") and len(asset) > 2:
                cands.append(f"{asset[2:]}USDT")
            cands.append(f"{asset}USDT")
            candidates[asset] = [c for idx, c in enumerate(cands) if c not in cands[:idx]]

        wanted = sorted({c for cands in candidates.values() for c in cands})
        prices_by_symbol: dict[str, float] = {}
        if wanted:
            try:
                prices_by_symbol = self.fetch_ticker_prices(wanted)
            except Exception:
                prices_by_symbol = {}

        out: dict[str, float] = {}
        for asset, cands in candidates.items():
            price = 0.0
            for symbol in cands:
                value = float(prices_by_symbol.get(symbol, 0.0) or 0.0)
                if value > 0:
                    price = value
                    break
            if price <= 0 and asset in stable:
                price = 1.0
            out[asset] = price
        return out

    def fetch_live_market_tickers(self, symbols: list[str]) -> tuple[dict[str, float], dict[str, float]]:
        """Fetch official Binance USDS-M Futures 24hr tickers (+ Spot 24hr for BTCUSDT)."""
        sym_set = set(symbols)
        prices: dict[str, float] = {}
        r24h: dict[str, float] = {}
        try:
            raw_fut = self._request("GET", f"{FUTURES_HOST}/fapi/v1/ticker/24hr")
            for item in raw_fut:
                s = item.get("symbol")
                if s in sym_set:
                    prices[s] = float(item["lastPrice"])
                    r24h[s] = float(item["priceChangePercent"])
        except Exception:
            prices = self.fetch_ticker_prices(symbols)
            return prices, r24h

        if "BTCUSDT" in sym_set:
            for host in SPOT_PUBLIC_HOSTS:
                try:
                    raw_btc = self._request("GET", f"{host}/api/v3/ticker/24hr?symbol=BTCUSDT")
                    prices["BTCUSDT"] = float(raw_btc["lastPrice"])
                    r24h["BTCUSDT"] = float(raw_btc["priceChangePercent"])
                    break
                except Exception:
                    continue

        if len(prices) < len(sym_set):
            try:
                spot_fallback = self.fetch_ticker_prices(symbols)
                for s in sym_set:
                    if s not in prices and s in spot_fallback:
                        prices[s] = spot_fallback[s]
            except Exception:
                pass
        return prices, r24h

    def fetch_fast_market_prices(self, symbols: list[str]) -> dict[str, float]:
        """Lightweight official price poll (Futures /fapi/v1/ticker/price + Spot BTC) for 1s active UI."""
        sym_set = set(symbols)
        prices: dict[str, float] = {}
        try:
            raw_fut = self._request("GET", f"{FUTURES_HOST}/fapi/v1/ticker/price", retries=1)
            for item in raw_fut:
                s = item.get("symbol")
                if s in sym_set:
                    prices[s] = float(item["price"])
        except Exception:
            return self.fetch_ticker_prices(symbols)

        if "BTCUSDT" in sym_set:
            for host in SPOT_PUBLIC_HOSTS:
                try:
                    raw_btc = self._request("GET", f"{host}/api/v3/ticker/price?symbol=BTCUSDT", retries=1)
                    prices["BTCUSDT"] = float(raw_btc["price"])
                    break
                except Exception:
                    continue
        return prices

    def fetch_exchange_filters(self, symbols: list[str]) -> dict[str, dict[str, dict[str, str]]]:
        """Fetch Spot & Futures tickSize / stepSize filters for exact order rounding."""
        if self._filters_cache is not None:
            return self._filters_cache

        sym_set = set(symbols)
        out: dict[str, dict[str, dict[str, str]]] = {"spot": {}, "futures": {}}

        spot_info = self._request("GET", f"{SPOT_PUBLIC_HOSTS[0]}/api/v3/exchangeInfo")
        for item in spot_info.get("symbols", []):
            s = item.get("symbol")
            if s not in sym_set:
                continue
            f_map = {f["filterType"]: f for f in item.get("filters", [])}
            out["spot"][s] = {
                "tickSize": f_map.get("PRICE_FILTER", {}).get("tickSize", "0.01"),
                "stepSize": f_map.get("LOT_SIZE", {}).get("stepSize", "0.0001"),
            }

        fut_info = self._request("GET", f"{FUTURES_HOST}/fapi/v1/exchangeInfo")
        for item in fut_info.get("symbols", []):
            s = item.get("symbol")
            if s not in sym_set:
                continue
            f_map = {f["filterType"]: f for f in item.get("filters", [])}
            out["futures"][s] = {
                "tickSize": f_map.get("PRICE_FILTER", {}).get("tickSize", "0.01"),
                "stepSize": f_map.get("LOT_SIZE", {}).get("stepSize", "0.001"),
            }

        self._filters_cache = out
        return out

    # --- Live Account & Order Execution (Strictly Gated) ---

    def get_spot_balances(self) -> dict[str, float]:
        acct = self._signed_request("GET", SPOT_PRIVATE_HOST, "/api/v3/account", {})
        return {
            b["asset"]: float(b["free"]) + float(b["locked"])
            for b in acct.get("balances", [])
            if float(b["free"]) + float(b["locked"]) > 0
        }

    def get_futures_account(self) -> dict[str, Any]:
        return self._signed_request("GET", FUTURES_HOST, "/fapi/v2/account", {})

    def get_futures_usdt_balance(self) -> dict[str, float]:
        acct = self.get_futures_account()
        return {
            "total_wallet_usdt": float(acct.get("totalWalletBalance", 0.0)),
            "available_usdt": float(acct.get("availableBalance", 0.0)),
            "unrealized_pnl": float(acct.get("totalUnrealizedProfit", 0.0)),
            "margin_balance_usdt": float(acct.get("totalMarginBalance", acct.get("totalWalletBalance", 0.0))),
        }

    def get_spot_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"symbol": symbol} if symbol else {}
        resp = self._signed_request("GET", SPOT_PRIVATE_HOST, "/api/v3/openOrders", params)
        return list(resp) if isinstance(resp, list) else []

    def get_futures_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"symbol": symbol} if symbol else {}
        resp = self._signed_request("GET", FUTURES_HOST, "/fapi/v1/openOrders", params)
        return list(resp) if isinstance(resp, list) else []

    def get_futures_user_trades(self, symbol: str, limit: int = 20) -> list[dict[str, Any]]:
        resp = self._signed_request("GET", FUTURES_HOST, "/fapi/v1/userTrades", {"symbol": symbol, "limit": limit})
        return list(resp) if isinstance(resp, list) else []

    def get_spot_my_trades(self, symbol: str, limit: int = 20) -> list[dict[str, Any]]:
        resp = self._signed_request("GET", SPOT_PRIVATE_HOST, "/api/v3/myTrades", {"symbol": symbol, "limit": limit})
        return list(resp) if isinstance(resp, list) else []

    def get_book_ticker(self, symbol: str, market: str = "futures") -> dict[str, float]:
        if market == "futures":
            qs = urllib.parse.urlencode({"symbol": symbol})
            resp = self._request("GET", f"{FUTURES_HOST}/fapi/v1/ticker/bookTicker?{qs}", retries=1)
            return {"bid": float(resp["bidPrice"]), "ask": float(resp["askPrice"])}
        if market == "spot":
            qs = urllib.parse.urlencode({"symbol": symbol})
            last_exc: Exception | None = None
            for host in SPOT_PUBLIC_HOSTS:
                try:
                    resp = self._request("GET", f"{host}/api/v3/ticker/bookTicker?{qs}", retries=1)
                    return {"bid": float(resp["bidPrice"]), "ask": float(resp["askPrice"])}
                except Exception as exc:
                    last_exc = exc
            raise RuntimeError(f"Failed fetching spot bookTicker for {symbol}: {last_exc}")
        raise ValueError(f"Unknown market {market}")

    def place_futures_post_only_limit(
        self,
        symbol: str,
        side: str,
        quantity: str,
        price: str,
        reduce_only: bool = False,
    ) -> Any:
        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "LIMIT",
            "timeInForce": "GTX",
            "quantity": quantity,
            "price": price,
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._signed_request("POST", FUTURES_HOST, "/fapi/v1/order", params)

    def place_spot_limit_maker(self, symbol: str, side: str, quantity: str, price: str) -> Any:
        params = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "LIMIT_MAKER",
            "quantity": quantity,
            "price": price,
        }
        return self._signed_request("POST", SPOT_PRIVATE_HOST, "/api/v3/order", params)

    def get_order_status(self, symbol: str, order_id: int | str, market: str) -> dict[str, Any]:
        params = {"symbol": symbol, "orderId": order_id}
        if market == "futures":
            resp = self._signed_request("GET", FUTURES_HOST, "/fapi/v1/order", params)
            return dict(resp) if isinstance(resp, dict) else {}
        if market == "spot":
            resp = self._signed_request("GET", SPOT_PRIVATE_HOST, "/api/v3/order", params)
            return dict(resp) if isinstance(resp, dict) else {}
        raise ValueError(f"Unknown market {market}")

    def cancel_order(self, symbol: str, order_id: int | str, market: str) -> Any:
        params = {"symbol": symbol, "orderId": order_id}
        if market == "futures":
            return self._signed_request("DELETE", FUTURES_HOST, "/fapi/v1/order", params)
        if market == "spot":
            return self._signed_request("DELETE", SPOT_PRIVATE_HOST, "/api/v3/order", params)
        raise ValueError(f"Unknown market {market}")

    @staticmethod
    def _extract_fill(resp: Any, market: str) -> tuple[float, float]:
        if not isinstance(resp, dict):
            return 0.0, 0.0
        exec_qty = float(resp.get("executedQty", 0.0) or 0.0)
        if market == "futures":
            avg_px = float(resp.get("avgPrice", 0.0) or 0.0)
            if avg_px <= 0 and exec_qty > 0:
                cum_q = float(resp.get("cumQuote", 0.0) or 0.0)
                if cum_q > 0:
                    avg_px = cum_q / exec_qty
            return exec_qty, avg_px
        cum_q = float(resp.get("cummulativeQuoteQty", 0.0) or 0.0)
        avg_px = (cum_q / exec_qty) if (exec_qty > 0 and cum_q > 0) else 0.0
        if avg_px <= 0 and exec_qty > 0:
            avg_px = float(resp.get("price", 0.0) or 0.0)
        return exec_qty, avg_px

    def execute_maker_first_order(
        self,
        symbol: str,
        market: str,
        side: str,
        quantity: str,
        tick_size: str,
        step_size: str,
        reduce_only: bool = False,
        timeout_sec: float | None = None,
        poll_sec: float = 2.0,
    ) -> dict[str, Any]:
        """Attempt Post-Only (GTX/LIMIT_MAKER) at top-of-book, then Market-fallback any remainder."""
        self._assert_live_armed()
        eff_timeout = (
            float(timeout_sec)
            if timeout_sec is not None
            else float(getattr(self.cfg, "maker_timeout_sec", 12.0))
        )
        side_up = side.upper()
        maker_qty = 0.0
        maker_px = 0.0
        oid: int | str | None = None
        limit_px_str = ""

        # Step A + B: fetch top-of-book & place passive Post-Only order
        try:
            book = self.get_book_ticker(symbol, market)
            raw_px = float(book["bid"] if side_up == "BUY" else book["ask"])
            if raw_px > 0:
                limit_px_str = round_tick(raw_px, tick_size)
                if Decimal(limit_px_str) > 0:
                    if market == "futures":
                        m_resp = self.place_futures_post_only_limit(
                            symbol, side_up, quantity, limit_px_str, reduce_only=reduce_only
                        )
                    elif market == "spot":
                        m_resp = self.place_spot_limit_maker(symbol, side_up, quantity, limit_px_str)
                    else:
                        raise ValueError(f"Unknown market {market}")

                    if isinstance(m_resp, dict):
                        oid = m_resp.get("orderId")
                        status = str(m_resp.get("status", "")).upper()
                        mq, mp = self._extract_fill(m_resp, market)
                        if status == "FILLED" and mq > 0:
                            eff_mp = mp if mp > 0 else float(limit_px_str)
                            return {
                                "avg_price": eff_mp,
                                "executed_qty": mq,
                                "is_maker": True,
                                "maker_qty": mq,
                                "taker_qty": 0.0,
                                "order_id": oid,
                                "fallback_used": False,
                            }
                        # Step C: Poll until FILLED / terminal / deadline
                        if status not in ("EXPIRED", "CANCELED", "REJECTED") and oid is not None:
                            deadline = time.monotonic() + max(eff_timeout, 0.0)
                            last_resp: dict[str, Any] = dict(m_resp)
                            while time.monotonic() < deadline:
                                rem_wait = deadline - time.monotonic()
                                if poll_sec > 0 and rem_wait > 0:
                                    time.sleep(min(poll_sec, rem_wait))
                                st_resp = self.get_order_status(symbol, oid, market)
                                if st_resp:
                                    last_resp = st_resp
                                st_up = str(last_resp.get("status", "")).upper()
                                if st_up in ("FILLED", "EXPIRED", "CANCELED", "REJECTED"):
                                    break
                            st_up = str(last_resp.get("status", "")).upper()
                            if st_up not in ("FILLED", "EXPIRED", "CANCELED", "REJECTED"):
                                try:
                                    self.cancel_order(symbol, oid, market)
                                except Exception:
                                    pass
                                try:
                                    st_final = self.get_order_status(symbol, oid, market)
                                    if st_final:
                                        last_resp = st_final
                                except Exception:
                                    pass
                            mq, mp = self._extract_fill(last_resp, market)
                            maker_qty = mq
                            maker_px = mp if mp > 0 else (float(limit_px_str) if mq > 0 else 0.0)
        except Exception:
            pass

        # Step D: Cancel done; execute MARKET fallback for remaining unfilled qty
        taker_qty = 0.0
        taker_px = 0.0
        rem_dec = Decimal(quantity) - Decimal(str(maker_qty))
        rem_str = round_step(float(rem_dec), step_size) if rem_dec > 0 else "0"
        if Decimal(rem_str) > 0:
            if market == "futures":
                t_resp = self.place_futures_market_order(symbol, side_up, rem_str, reduce_only=reduce_only)
            elif market == "spot":
                t_resp = self.place_spot_market_order(symbol, side_up, quantity=rem_str)
            else:
                raise ValueError(f"Unknown market {market}")
            tq, tp = self._extract_fill(t_resp, market)
            taker_qty = tq if tq > 0 else float(Decimal(rem_str))
            taker_px = tp

        total_qty = maker_qty + taker_qty
        if total_qty > 0:
            total_quote = (maker_qty * maker_px) + (taker_qty * taker_px)
            blended_px = (total_quote / total_qty) if total_quote > 0 else (taker_px or maker_px)
        else:
            blended_px = taker_px or maker_px

        return {
            "avg_price": blended_px,
            "executed_qty": total_qty,
            "is_maker": (taker_qty <= 0.0 and maker_qty > 0.0),
            "maker_qty": maker_qty,
            "taker_qty": taker_qty,
            "order_id": oid,
            "fallback_used": taker_qty > 0.0,
        }

    def get_futures_dual_side_mode(self) -> bool:
        resp = self._signed_request("GET", FUTURES_HOST, "/fapi/v1/positionSide/dual", {})
        return bool(resp.get("dualSidePosition", False))

    def get_futures_positions(self) -> dict[str, dict[str, Any]]:
        rows = self._signed_request("GET", FUTURES_HOST, "/fapi/v2/positionRisk", {})
        out: dict[str, dict[str, Any]] = {}
        for p in rows:
            amt = float(p.get("positionAmt", 0.0))
            if abs(amt) > 0:
                out[str(p["symbol"])] = {
                    "qty": abs(amt),
                    "side": 1 if amt > 0 else -1,
                    "entry_price": float(p.get("entryPrice", 0.0)),
                    "unrealized_pnl": float(p.get("unRealizedProfit", 0.0)),
                }
        return out

    def set_futures_leverage(self, symbol: str, leverage: int = 2) -> Any:
        return self._signed_request("POST", FUTURES_HOST, "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage})

    def place_spot_market_order(self, symbol: str, side: str, quantity: str | None = None, quote_qty: str | None = None) -> Any:
        params: dict[str, Any] = {"symbol": symbol, "side": side.upper(), "type": "MARKET"}
        if quote_qty is not None:
            params["quoteOrderQty"] = quote_qty
        elif quantity is not None:
            params["quantity"] = quantity
        else:
            raise ValueError("Either quantity or quote_qty is required")
        return self._signed_request("POST", SPOT_PRIVATE_HOST, "/api/v3/order", params)

    def place_spot_stop_limit(self, symbol: str, qty: str, stop_price: str, limit_price: str) -> Any:
        params = {
            "symbol": symbol,
            "side": "SELL",
            "type": "STOP_LOSS_LIMIT",
            "timeInForce": "GTC",
            "quantity": qty,
            "stopPrice": stop_price,
            "price": limit_price,
        }
        return self._signed_request("POST", SPOT_PRIVATE_HOST, "/api/v3/order", params)

    def place_futures_market_order(self, symbol: str, side: str, quantity: str, reduce_only: bool = False) -> Any:
        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "MARKET",
            "quantity": quantity,
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._signed_request("POST", FUTURES_HOST, "/fapi/v1/order", params)

    def get_futures_open_algo_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"symbol": symbol} if symbol else {}
        resp = self._signed_request("GET", FUTURES_HOST, "/fapi/v1/openAlgoOrders", params)
        if isinstance(resp, list):
            return list(resp)
        if isinstance(resp, dict):
            return list(resp.get("orders") or [])
        return []

    def place_futures_stop_market(self, symbol: str, close_side: str, stop_price: str) -> Any:
        params = {
            "symbol": symbol,
            "side": close_side.upper(),
            "algoType": "CONDITIONAL",
            "type": "STOP_MARKET",
            "triggerPrice": stop_price,
            "closePosition": "true",
            "workingType": "MARK_PRICE",
        }
        return self._signed_request("POST", FUTURES_HOST, "/fapi/v1/algoOrder", params)

    def place_futures_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: str,
        price: str,
        time_in_force: str = "GTC",
        reduce_only: bool = False,
    ) -> Any:
        """Place a standard futures LIMIT entry/exit order (GTC avoids Post-Only reject if price touches immediately)."""
        self._assert_live_armed()
        params: dict[str, Any] = {
            "symbol": symbol,
            "side": side.upper(),
            "type": "LIMIT",
            "timeInForce": str(time_in_force or "GTC").upper(),
            "quantity": quantity,
            "price": price,
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._signed_request("POST", FUTURES_HOST, "/fapi/v1/order", params)

    def place_futures_limit_tp(self, symbol: str, close_side: str, quantity: str, tp_price: str) -> Any:
        params = {
            "symbol": symbol,
            "side": close_side.upper(),
            "type": "LIMIT",
            "timeInForce": "GTC",
            "quantity": quantity,
            "price": tp_price,
            "reduceOnly": "true",
        }
        return self._signed_request("POST", FUTURES_HOST, "/fapi/v1/order", params)

    def cancel_all_open_orders(self, symbol: str, market: str) -> Any:
        if market == "spot":
            return self._signed_request("DELETE", SPOT_PRIVATE_HOST, "/api/v3/openOrders", {"symbol": symbol})
        if market == "futures":
            res = self._signed_request("DELETE", FUTURES_HOST, "/fapi/v1/allOpenOrders", {"symbol": symbol})
            try:
                self._signed_request("DELETE", FUTURES_HOST, "/fapi/v1/algoOpenOrders", {"symbol": symbol})
            except Exception:
                pass
            return res
        raise ValueError(f"Unknown market {market}")

    def flatten_all_bot_positions(
        self,
        tracked_spot: dict[str, float],
        tracked_futures: dict[str, tuple[int, float]],
        filters: dict[str, dict[str, dict[str, str]]] | None = None,
    ) -> list[dict[str, Any]]:
        """Cancel open protective orders and close only bot-tracked positions."""
        self._assert_live_armed()
        events: list[dict[str, Any]] = []
        for sym, qty in tracked_spot.items():
            try:
                self.cancel_all_open_orders(sym, "spot")
            except Exception:
                pass
            step = (filters or {}).get("spot", {}).get(sym, {}).get("stepSize", "0.0001")
            q_str = round_step(qty, step)
            if Decimal(q_str) > 0:
                resp = self.place_spot_market_order(sym, "SELL", quantity=q_str)
                events.append({"market": "spot", "symbol": sym, "qty": q_str, "resp": resp})

        for sym, (side, qty) in tracked_futures.items():
            try:
                self.cancel_all_open_orders(sym, "futures")
            except Exception:
                pass
            step = (filters or {}).get("futures", {}).get(sym, {}).get("stepSize", "0.001")
            q_str = round_step(qty, step)
            if Decimal(q_str) > 0:
                close_side = "SELL" if side == 1 else "BUY"
                resp = self.place_futures_market_order(sym, close_side, q_str, reduce_only=True)
                events.append({"market": "futures", "symbol": sym, "side": close_side, "qty": q_str, "resp": resp})

        return events

    def get_api_permissions(self) -> dict[str, bool]:
        """Query read-only boolean API Key permission flags."""
        resp = self._signed_request("GET", SPOT_PRIVATE_HOST, "/sapi/v1/account/apiRestrictions", {})
        if not isinstance(resp, dict):
            return {}
        return {k: v for k, v in resp.items() if isinstance(v, bool)}

    def transfer_usdt_between_spot_and_futures(self, direction: str, amount_usdt: float) -> dict[str, Any]:
        """Transfer USDT strictly between Spot (MAIN) and USD-M Futures (UMFUTURE) wallets."""
        dir_up = direction.strip().upper()
        type_map = {
            "SPOT_TO_FUTURES": "MAIN_UMFUTURE",
            "FUTURES_TO_SPOT": "UMFUTURE_MAIN",
        }
        if dir_up not in type_map:
            raise ValueError(f"Unsupported transfer direction: {direction}")
        amt_str = round_step(float(amount_usdt), "0.01")
        if Decimal(amt_str) < Decimal("1.00"):
            raise ValueError(f"Transfer amount {amt_str} USDT below minimum 1.00 USDT")
        t_type = type_map[dir_up]
        resp = self._signed_request(
            "POST",
            SPOT_PRIVATE_HOST,
            "/sapi/v1/asset/transfer",
            {"type": t_type, "asset": "USDT", "amount": amt_str},
        )
        return {
            "tranId": resp.get("tranId") if isinstance(resp, dict) else None,
            "direction": dir_up,
            "type": t_type,
            "asset": "USDT",
            "amount": float(amt_str),
        }

    # --- Futures Derivatives Public Factor Endpoints ---

    def get_futures_open_interest_hist(self, symbol: str, period: str = "1h", limit: int = 5) -> list[dict[str, Any]]:
        """Fetch historical USD-M Futures Open Interest statistics (public, no auth)."""
        qs = urllib.parse.urlencode({"symbol": symbol.upper(), "period": period, "limit": int(limit)})
        resp = self._request("GET", f"{FUTURES_HOST}/futures/data/openInterestHist?{qs}")
        return list(resp) if isinstance(resp, list) else []

    def get_futures_taker_long_short_ratio(self, symbol: str, period: str = "1h", limit: int = 2) -> list[dict[str, Any]]:
        """Fetch USD-M Futures Taker Buy/Sell Volume Ratio (public, no auth)."""
        qs = urllib.parse.urlencode({"symbol": symbol.upper(), "period": period, "limit": int(limit)})
        resp = self._request("GET", f"{FUTURES_HOST}/futures/data/takerlongshortRatio?{qs}")
        return list(resp) if isinstance(resp, list) else []

    def get_futures_global_long_short_account_ratio(
        self, symbol: str, period: str = "1h", limit: int = 2
    ) -> list[dict[str, Any]]:
        """Fetch USD-M Futures Global Long/Short Account Ratio (retail crowd sentiment, public)."""
        qs = urllib.parse.urlencode({"symbol": symbol.upper(), "period": period, "limit": int(limit)})
        resp = self._request("GET", f"{FUTURES_HOST}/futures/data/globalLongShortAccountRatio?{qs}")
        return list(resp) if isinstance(resp, list) else []

    def get_futures_top_long_short_position_ratio(
        self, symbol: str, period: str = "1h", limit: int = 2
    ) -> list[dict[str, Any]]:
        """Fetch USD-M Futures Top Trader Long/Short Position Ratio (whale/smart-money positioning, public)."""
        qs = urllib.parse.urlencode({"symbol": symbol.upper(), "period": period, "limit": int(limit)})
        resp = self._request("GET", f"{FUTURES_HOST}/futures/data/topLongShortPositionRatio?{qs}")
        return list(resp) if isinstance(resp, list) else []

    # --- Futures User Data Stream ListenKey Lifecycle ---

    def create_futures_listen_key(self) -> str:
        """Request a USD-M Futures User Data Stream listenKey (API key header, unsigned)."""
        if not self.cfg.binance_api_key:
            raise ValueError("Missing BINANCE_API_KEY for listenKey")
        resp = self._request(
            "POST",
            f"{FUTURES_HOST}/fapi/v1/listenKey",
            headers={"X-MBX-APIKEY": self.cfg.binance_api_key},
        )
        return str((resp or {}).get("listenKey") or "") if isinstance(resp, dict) else ""

    def keepalive_futures_listen_key(self, listen_key: str) -> Any:
        """Extend USD-M Futures User Data Stream listenKey by 60 minutes."""
        if not self.cfg.binance_api_key:
            raise ValueError("Missing BINANCE_API_KEY for listenKey keepalive")
        qs = urllib.parse.urlencode({"listenKey": listen_key})
        return self._request(
            "PUT",
            f"{FUTURES_HOST}/fapi/v1/listenKey?{qs}",
            headers={"X-MBX-APIKEY": self.cfg.binance_api_key},
        )

    def close_futures_listen_key(self, listen_key: str) -> Any:
        """Close an active USD-M Futures User Data Stream listenKey."""
        if not self.cfg.binance_api_key:
            return None
        qs = urllib.parse.urlencode({"listenKey": listen_key})
        return self._request(
            "DELETE",
            f"{FUTURES_HOST}/fapi/v1/listenKey?{qs}",
            headers={"X-MBX-APIKEY": self.cfg.binance_api_key},
        )
