"""Pure-stdlib RFC 6455 WebSocket client & Binance USD-M Futures real-time stream feed.

Zero third-party dependencies: implements TLS socket WebSocket handshake, masked
client framing, extended payload lengths (7/16/64-bit), Ping/Pong keepalive,
combined `<symbol>@bookTicker` price streaming, and optional Futures User Data
Stream (`listenKey`) for millisecond `ORDER_TRADE_UPDATE` execution notifications.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import time
import urllib.parse
from typing import Any, Callable

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

OPCODE_CONT = 0x0
OPCODE_TEXT = 0x1
OPCODE_BINARY = 0x2
OPCODE_CLOSE = 0x8
OPCODE_PING = 0x9
OPCODE_PONG = 0xA


def build_ws_accept_key(client_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept header value."""
    digest = hashlib.sha1((client_key.strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_ws_frame(payload: bytes, opcode: int = OPCODE_TEXT, masked: bool = True, fin: bool = True) -> bytes:
    """Encode a single RFC 6455 WebSocket frame."""
    first_byte = (0x80 if fin else 0x00) | (opcode & 0x0F)
    mask_bit = 0x80 if masked else 0x00
    length = len(payload)
    header = bytearray([first_byte])
    if length < 126:
        header.append(mask_bit | length)
    elif length < 65536:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))

    if masked:
        mask_key = os.urandom(4)
        header.extend(mask_key)
        masked_payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked_payload
    return bytes(header) + payload


def decode_ws_frame_from_reader(recv_exact: Callable[[int], bytes]) -> tuple[bool, int, bytes]:
    """Read and decode a single RFC 6455 WebSocket frame from a blocking `recv_exact(n)` reader."""
    b1, b2 = recv_exact(2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", recv_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", recv_exact(8))[0]
    mask_key = recv_exact(4) if masked else b""
    payload = recv_exact(length) if length > 0 else b""
    if masked and payload:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


class StdlibWebSocketClient:
    """Minimal, self-contained TLS WebSocket client using only Python stdlib."""

    def __init__(self, url: str, timeout: float = 15.0) -> None:
        self.url = url
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self._connected = False

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self.url)
        scheme = parsed.scheme.lower()
        if scheme not in ("ws", "wss"):
            raise ValueError(f"Unsupported WebSocket scheme: {scheme}")
        host = parsed.hostname or ""
        port = parsed.port or (443 if scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self.timeout)
        if scheme == "wss":
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock
        sock.settimeout(self.timeout)

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"User-Agent: ai-crypto-lab/2.2\r\n"
            f"\r\n"
        ).encode("ascii")
        sock.sendall(req)

        resp_buf = bytearray()
        while b"\r\n\r\n" not in resp_buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("WebSocket handshake closed before headers completed")
            resp_buf.extend(chunk)
            if len(resp_buf) > 32768:
                sock.close()
                raise ConnectionError("WebSocket handshake headers too large")

        head_raw = bytes(resp_buf).split(b"\r\n\r\n", 1)[0].decode("latin1", errors="replace")
        lines = head_raw.split("\r\n")
        if not lines or "101" not in lines[0]:
            sock.close()
            raise ConnectionError(f"WebSocket upgrade rejected: {lines[0] if lines else 'EMPTY'}")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        expected_accept = build_ws_accept_key(ws_key)
        if headers.get("sec-websocket-accept") != expected_accept:
            sock.close()
            raise ConnectionError("WebSocket Sec-WebSocket-Accept mismatch")

        self._sock = sock
        self._connected = True

    def _recv_exact(self, n: int) -> bytes:
        if self._sock is None:
            raise ConnectionError("WebSocket not connected")
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("WebSocket closed by peer")
            buf.extend(chunk)
        return bytes(buf)

    def send_frame(self, payload: bytes, opcode: int = OPCODE_TEXT) -> None:
        if self._sock is None:
            raise ConnectionError("WebSocket not connected")
        self._sock.sendall(encode_ws_frame(payload, opcode=opcode, masked=True))

    def recv_message(self) -> str | None:
        """Read next complete text message (handling Ping/Pong and fragmentation automatically)."""
        fragments: list[bytes] = []
        while True:
            fin, opcode, payload = decode_ws_frame_from_reader(self._recv_exact)
            if opcode == OPCODE_PING:
                self.send_frame(payload, opcode=OPCODE_PONG)
                continue
            if opcode == OPCODE_PONG:
                continue
            if opcode == OPCODE_CLOSE:
                self.close()
                return None
            if opcode in (OPCODE_TEXT, OPCODE_BINARY, OPCODE_CONT):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", errors="replace")

    def close(self) -> None:
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.sendall(encode_ws_frame(b"", opcode=OPCODE_CLOSE, masked=True))
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None


class BinanceRealtimeFeed:
    """Event-driven Binance USD-M Futures WebSocket feed with graceful REST fallback."""

    FSTREAM_COMBINED_BASE = "wss://fstream.binance.com/stream?streams="
    FSTREAM_USER_BASE = "wss://fstream.binance.com/ws/"

    def __init__(
        self,
        symbols: list[str],
        *,
        on_price_tick: Callable[[str, float, float, float], None] | None = None,
        on_user_event: Callable[[dict[str, Any]], None] | None = None,
        binance_client: Any = None,
        enable_user_stream: bool = False,
        enabled: bool = True,
        ws_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.symbols = [str(s).upper() for s in symbols]
        self.on_price_tick = on_price_tick
        self.on_user_event = on_user_event
        self.binance_client = binance_client
        self.enable_user_stream = bool(enable_user_stream)
        self.enabled = bool(enabled)
        self._ws_factory = ws_factory or (lambda u: StdlibWebSocketClient(u, timeout=20.0))

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._market_thread: threading.Thread | None = None
        self._user_thread: threading.Thread | None = None

        self.latest_prices: dict[str, float] = {}
        self.best_bid_ask: dict[str, tuple[float, float]] = {}
        self.market_connected: bool = False
        self.user_connected: bool = False
        self.msgs_received: int = 0
        self.user_events_received: int = 0
        self.reconnects: int = 0
        self.last_msg_ts: float = 0.0
        self.last_error: str = ""

    def build_market_stream_url(self) -> str:
        streams = "/".join(f"{s.lower()}@bookTicker" for s in self.symbols)
        return self.FSTREAM_COMBINED_BASE + streams

    def handle_market_message(self, raw_text: str) -> dict[str, Any] | None:
        """Parse combined `<sym>@bookTicker` payload, update price map, and notify callback."""
        try:
            obj = json.loads(raw_text)
        except Exception:
            return None
        data = obj.get("data") if isinstance(obj, dict) and "data" in obj else obj
        if not isinstance(data, dict):
            return None
        sym = str(data.get("s") or "").upper()
        if not sym:
            return None
        try:
            bid = float(data.get("b", 0.0) or 0.0)
            ask = float(data.get("a", 0.0) or 0.0)
        except Exception:
            return None
        if bid <= 0 or ask <= 0:
            return None
        mid = (bid + ask) * 0.5
        now = time.time()
        with self._lock:
            self.latest_prices[sym] = mid
            self.best_bid_ask[sym] = (bid, ask)
            self.msgs_received += 1
            self.last_msg_ts = now
        if self.on_price_tick is not None:
            try:
                self.on_price_tick(sym, mid, bid, ask)
            except Exception:
                pass
        return {"symbol": sym, "mid": mid, "bid": bid, "ask": ask}

    def handle_user_message(self, raw_text: str) -> dict[str, Any] | None:
        """Parse Binance Futures User Data Stream (`ORDER_TRADE_UPDATE` / `ACCOUNT_UPDATE`)."""
        try:
            obj = json.loads(raw_text)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        evt_type = str(obj.get("e") or "")
        if not evt_type:
            return None
        now = time.time()
        with self._lock:
            self.user_events_received += 1
            self.last_msg_ts = now
        parsed: dict[str, Any] = {"event_type": evt_type, "raw": obj}
        if evt_type == "ORDER_TRADE_UPDATE":
            o = obj.get("o") or {}
            parsed.update({
                "symbol": str(o.get("s") or "").upper(),
                "order_id": o.get("i"),
                "side": str(o.get("S") or ""),
                "order_type": str(o.get("o") or ""),
                "status": str(o.get("X") or ""),
                "exec_type": str(o.get("x") or ""),
                "avg_price": float(o.get("ap", 0.0) or 0.0),
                "filled_qty": float(o.get("z", 0.0) or 0.0),
                "realized_pnl": float(o.get("rp", 0.0) or 0.0),
                "commission": float(o.get("n", 0.0) or 0.0),
            })
        if self.on_user_event is not None:
            try:
                self.on_user_event(parsed)
            except Exception:
                pass
        return parsed

    def _market_loop(self) -> None:
        backoff = 1.0
        url = self.build_market_stream_url()
        while not self._stop_event.is_set():
            ws = None
            try:
                ws = self._ws_factory(url)
                ws.connect()
                with self._lock:
                    self.market_connected = True
                    self.last_error = ""
                backoff = 1.0
                while not self._stop_event.is_set():
                    try:
                        msg = ws.recv_message()
                    except socket.timeout:
                        try:
                            ws.send_frame(b"hb", opcode=OPCODE_PING)
                        except Exception:
                            break
                        continue
                    if msg is None:
                        break
                    self.handle_market_message(msg)
            except Exception as exc:
                with self._lock:
                    self.last_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            finally:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
                with self._lock:
                    self.market_connected = False
                    if not self._stop_event.is_set():
                        self.reconnects += 1
            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2.0, 30.0)

    def _user_loop(self) -> None:
        backoff = 2.0
        while not self._stop_event.is_set():
            if self.binance_client is None:
                self._stop_event.wait(5.0)
                continue
            ws = None
            listen_key = ""
            try:
                listen_key = str(self.binance_client.create_futures_listen_key() or "")
                if not listen_key:
                    raise RuntimeError("Empty listenKey")
                ws = self._ws_factory(self.FSTREAM_USER_BASE + listen_key)
                ws.connect()
                with self._lock:
                    self.user_connected = True
                last_keepalive = time.time()
                backoff = 2.0
                while not self._stop_event.is_set():
                    if (time.time() - last_keepalive) >= 1500.0:
                        try:
                            self.binance_client.keepalive_futures_listen_key(listen_key)
                            last_keepalive = time.time()
                        except Exception:
                            break
                    try:
                        msg = ws.recv_message()
                    except socket.timeout:
                        continue
                    if msg is None:
                        break
                    self.handle_user_message(msg)
            except Exception as exc:
                with self._lock:
                    self.last_error = f"UserStream:{type(exc).__name__}:{str(exc)[:100]}"
            finally:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
                with self._lock:
                    self.user_connected = False
            if not self._stop_event.is_set():
                self._stop_event.wait(backoff)
                backoff = min(backoff * 2.0, 60.0)

    def start(self) -> None:
        if not self.enabled:
            return
        self._stop_event.clear()
        if self._market_thread is None or not self._market_thread.is_alive():
            self._market_thread = threading.Thread(target=self._market_loop, name="binance-ws-market", daemon=True)
            self._market_thread.start()
        if self.enable_user_stream and self.binance_client is not None:
            if self._user_thread is None or not self._user_thread.is_alive():
                self._user_thread = threading.Thread(target=self._user_loop, name="binance-ws-user", daemon=True)
                self._user_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._market_thread is not None:
            self._market_thread.join(timeout=1.5)
        if self._user_thread is not None:
            self._user_thread.join(timeout=1.5)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            age = round(time.time() - self.last_msg_ts, 1) if self.last_msg_ts > 0 else None
            mode = "WS_LIVE" if self.market_connected else "REST_FALLBACK"
            return {
                "enabled": self.enabled,
                "mode": mode,
                "connected": self.market_connected,
                "user_stream_connected": self.user_connected,
                "msgs_received": self.msgs_received,
                "user_events_received": self.user_events_received,
                "reconnects": self.reconnects,
                "last_msg_age_sec": age,
                "symbols_tracked": len(self.latest_prices),
                "last_error": self.last_error,
            }
