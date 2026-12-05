"""Real-time on-chain whale transfer, exchange inflow/outflow, futures flow & breaking news monitor."""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable

from config import SYMBOLS


TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"

EVM_RPCS = {
    "ETH": "https://ethereum-rpc.publicnode.com",
    "BSC": "https://bsc-rpc.publicnode.com",
    "AVAX": "https://avalanche-c-chain-rpc.publicnode.com",
}
XRPL_RPC = "https://xrplcluster.com"

ERC20_CONTRACTS: dict[str, dict[str, Any]] = {
    "0xdac17f958d2ee523a2206206994597c13d831ec7": {"symbol": "USDT", "decimals": 6, "ex_usd": 10_000_000.0, "whale_usd": 25_000_000.0},
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": {"symbol": "USDC", "decimals": 6, "ex_usd": 10_000_000.0, "whale_usd": 25_000_000.0},
    "0x514910771af9ca656af840dff83e8264ecf986ca": {"symbol": "LINKUSDT", "decimals": 18, "ex_usd": 1_500_000.0, "whale_usd": 3_000_000.0},
}

KNOWN_EVM_EXCHANGES: dict[str, str] = {
    "0x28c6c06298d514db089934071355e5743bf21d60": "Binance",
    "0x21a31ee1afc51d94c2efccaa2092ad1028285549": "Binance",
    "0xdfd5293d8e347dfe59e90efd55b2956a1343963d": "Binance",
    "0x56eddb7aa87536c09ccc2793473599fd21a8b17f": "Binance",
    "0xf977814e90da44bfa03b6295a0616a897441acec": "Binance",
    "0xbe0eb53f46cd790cd13851d5eff43d12404d33e8": "Binance Cold",
    "0x8894e0a0c962cb723c1976a4421c95949be2d4e3": "Binance BSC",
    "0xe2fc31f812a9b94357bd9e62b430f6c5be965b83": "Binance BSC",
    "0x9f8c163cba728e99993abe7495f06c0a3c8ac8b9": "Binance AVAX",
    "0x4976a4a02f38326660d17bf34b431dc6e2eb2327": "Binance",
    "0xa9d1e08c7793af67e9d92fe308d5697fb81d3e43": "Coinbase",
    "0x503828976d22510aad0201ac7ec88293211d23da": "Coinbase",
    "0x71660c4005ba85c37ccec55d0c4493e66fe775d3": "Coinbase",
    "0x6cc5f688a315f3dc28a7781717a9a798a59fda7b": "OKX",
    "0x98ec059dc3adfbdd63429454aeb0c990fba4a128": "OKX",
    "0xf89d7b9c864f589bbf53a82105107622b35eaa40": "Bybit",
    "0x2910543af39aba0cd09dbb2d50200b3e800a63d2": "Kraken",
    "0x876eabf441b2ee5b5b0554fd502a8e0600950cfa": "Bitfinex",
}

KNOWN_BTC_EXCHANGES: dict[str, str] = {
    "bc1qm34lsc65zpw79lxes69zkqmk6ee3ewf0j77s3h": "Binance",
    "34xp4vRoCGJym3xR7yCVPFHoCNxv4Twseo": "Binance Cold",
    "3M219KR5vEneNb47ewrPfWyb5jQ2DjxRP6": "Binance",
    "1P5ZEDWTKTFGxQjZphgWPQUpe554WKDfHQ": "Coinbase/Institutional",
    "bc1qgdjqv0av3q56jvd82tkdjpy7gdp9ut8tlqmgrpmv24sq90ecnvqqjwvw97": "Bitfinex Cold",
    "3Kzh9qAqVWQhEsfQz7zEQL1EuSx5tyNLNS": "OKX",
}

KNOWN_XRP_EXCHANGES: dict[str, str] = {
    "rEb8TK3gBgk5auZkwc6sHnwrGVJH8DuaLh": "Binance",
    "rNxp4h8apvRis6mJf9Sh8C6iRxfrDWN7AV": "Binance",
    "rLHzPsX6oXkzU2qL12kHCH8G8cnZv1rBJh": "Bitstamp",
    "rw2ciyaNshpHe7bCHo4bRWq6pqqynnWKQg": "Coinbase",
    "rNzT5xopUaJK8L7mHbMehUGCSVKjS65hqF": "Upbit",
}

NEWS_FEEDS = [
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Decrypt", "https://decrypt.co/feed"),
]

_CRITICAL_NEWS_WORDS = (
    "sec ", "sec,", "etf", "federal reserve", "fed ", "powell", "cpi", "fomc",
    "rate cut", "rate hike", "hack", "hacked", "exploit", "bankrupt", "insolven",
    "depeg", "halt", "emergency", "lawsuit", "indict", "sanction", "tariff",
    "war ", "liquidation", "binance", "tether", "usdt", "blackrock", "trump",
)

_HIGH_NEWS_WORDS = (
    "whale", "inflow", "outflow", "surge", "plunge", "crash", "rally", "breakout",
    "unlock", "upgrade", "airdrop", "approval", "listing", "delist",
)

_COIN_KEYWORDS = {
    "BTCUSDT": ("bitcoin", "btc"),
    "ETHUSDT": ("ethereum", "eth"),
    "SOLUSDT": ("solana", "sol"),
    "BNBUSDT": ("bnb", "binance coin"),
    "XRPUSDT": ("xrp", "ripple"),
    "DOGEUSDT": ("dogecoin", "doge"),
    "ADAUSDT": ("cardano", "ada"),
    "AVAXUSDT": ("avalanche", "avax"),
    "LINKUSDT": ("chainlink", "link"),
    "SUIUSDT": ("sui ", "sui,"),
}


@dataclass
class IntelEvent:
    ts: str
    source: str
    category: str    # WHALE_INFLOW | WHALE_OUTFLOW | ONCHAIN_WHALE | BREAKING_NEWS | MARKET_WHALE_FLOW
    severity: str    # CRITICAL | HIGH | INFO
    symbol: str
    title: str
    detail: str
    amount_usd: float = 0.0
    bias: str = "NEUTRAL"  # BEARISH | BULLISH | NEUTRAL | VOLATILE
    ref_url: str = ""
    ai_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unpad_eth_addr(topic_hex: str) -> str:
    s = str(topic_hex or "").lower().replace("0x", "")
    if len(s) >= 40:
        return "0x" + s[-40:]
    return ""


def _iso_from_unix(ts_sec: float | int | None, fallback: str) -> str:
    """Convert Unix seconds to UTC ISO timestamp, falling back when missing/invalid."""
    if ts_sec is None:
        return fallback
    try:
        val = float(ts_sec)
        if val <= 0:
            return fallback
        return datetime.fromtimestamp(val, tz=timezone.utc).isoformat()
    except Exception:
        return fallback


class IntelMonitor:
    """Continuous background monitor for on-chain whales, futures whale flows & breaking news."""

    def __init__(
        self,
        logs_dir: Path,
        get_prices: Callable[[], dict[str, float]],
        on_critical_event: Callable[[dict[str, Any], bool], None] | None = None,
        http_transport: Callable[[str, str, dict[str, str], bytes | None], bytes] | None = None,
        wakeup_transport: Callable[[str, dict[str, str], bytes], Any] | None = None,
        poll_interval_sec: float = 45.0,
        ai_cooldown_sec: float = 600.0,
        global_ai_cooldown_sec: float = 600.0,
        get_last_decision_ts: Callable[[], float] | None = None,
        on_ai_wakeup: Callable[[dict[str, Any]], tuple[bool, str]] | None = None,
        enabled: bool = True,
        macro_calendar: Any = None,
        scan_native_evm_blocks: bool = True,
    ) -> None:
        self.logs_dir = logs_dir
        self.get_prices = get_prices
        self.on_critical_event = on_critical_event
        self.http_transport = http_transport
        self.wakeup_transport = wakeup_transport
        self.poll_interval_sec = max(float(poll_interval_sec), 10.0)
        self.ai_cooldown_sec = max(float(ai_cooldown_sec), 30.0)
        self.global_ai_cooldown_sec = max(float(global_ai_cooldown_sec), 0.0)
        self.get_last_decision_ts = get_last_decision_ts
        self.on_ai_wakeup = on_ai_wakeup
        self.enabled = enabled
        self.macro_calendar = macro_calendar
        self.scan_native_evm_blocks = bool(scan_native_evm_blocks)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._seen_news: set[str] = set()
        self._news_seeded = False
        self._feed_cache_headers: dict[str, dict[str, str]] = {}
        self._seen_txs: deque[str] = deque(maxlen=1500)
        self._seen_txs_set: set[str] = set()
        self._last_evm_block: dict[str, int] = {}
        self._last_xrp_ledger: int = 0
        self._last_oi_ts: dict[str, int] = {}
        self._ai_last_wakeup: dict[str, float] = {}
        self._ai_last_global_wakeup: float = 0.0
        self.last_ai_wakeup_iso: str = ""
        self.last_scan_iso: str = ""
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=30)
        self.stats: dict[str, Any] = {
            "scans": 0,
            "news_seen": 0,
            "btc_scanned": 0,
            "evm_blocks": 0,
            "xrp_ledgers": 0,
            "oi_scans": 0,
            "ai_wakeups": 0,
        }
        self._load_existing_events()

    def _load_existing_events(self) -> None:
        p = self.logs_dir / "intel_events.jsonl"
        if not p.exists():
            return
        try:
            parsed: list[dict[str, Any]] = []
            for ln in p.read_text(encoding="utf-8").splitlines()[-60:]:
                ln = ln.strip()
                if ln:
                    parsed.append(json.loads(ln))
            parsed.sort(key=lambda x: str(x.get("ts", "")), reverse=True)
            self.recent_events.extend(parsed[:30])
            for row in parsed:
                if row.get("ai_triggered") and row.get("ts"):
                    try:
                        ev_ts = datetime.fromisoformat(str(row["ts"]).replace("Z", "+00:00")).timestamp()
                        if ev_ts > self._ai_last_global_wakeup:
                            self._ai_last_global_wakeup = ev_ts
                            self.last_ai_wakeup_iso = str(row["ts"])
                    except Exception:
                        pass
        except Exception:
            pass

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

    def _http(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: int = 8,
    ) -> bytes:
        hdrs = {
            "User-Agent": "Mozilla/5.0 ai-crypto-lab/1.0",
            "Accept-Encoding": "gzip, deflate",
            **(headers or {}),
        }
        if self.http_transport is not None:
            return self.http_transport(method, url, hdrs, body)
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return self._decode_http_bytes(resp.read(), resp.headers.get("Content-Encoding"))

    def _fetch_feed_xml(self, feed_url: str, timeout: int = 8) -> bytes | None:
        """Fetch RSS XML using ETag / Last-Modified caching when supported by upstream."""
        cached = self._feed_cache_headers.get(feed_url, {})
        hdrs: dict[str, str] = {
            "User-Agent": "Mozilla/5.0 ai-crypto-lab/1.0",
            "Accept-Encoding": "gzip, deflate",
        }
        if cached.get("etag"):
            hdrs["If-None-Match"] = cached["etag"]
        if cached.get("last_modified"):
            hdrs["If-Modified-Since"] = cached["last_modified"]
        if self.http_transport is not None:
            return self.http_transport("GET", feed_url, hdrs, None)
        req = urllib.request.Request(feed_url, headers=hdrs, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                etag = str(resp.headers.get("ETag") or "").strip()
                last_mod = str(resp.headers.get("Last-Modified") or "").strip()
                if etag or last_mod:
                    self._feed_cache_headers[feed_url] = {"etag": etag, "last_modified": last_mod}
                return self._decode_http_bytes(resp.read(), resp.headers.get("Content-Encoding"))
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                return None
            raise

    def _json_get(self, url: str) -> Any:
        return json.loads(self._http("GET", url).decode("utf-8", errors="replace"))

    def _json_rpc(self, url: str, method: str, params: Any) -> Any:
        body = json.dumps({"jsonrpc": "2.0", "method": method, "params": params, "id": 1}).encode("utf-8")
        raw = self._http("POST", url, {"Content-Type": "application/json"}, body)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        return data.get("result")

    def _remember_tx(self, tx_key: str) -> bool:
        """Return True if tx_key is new and now remembered."""
        if tx_key in self._seen_txs_set:
            return False
        if len(self._seen_txs) >= self._seen_txs.maxlen:
            old = self._seen_txs.popleft()
            self._seen_txs_set.discard(old)
        self._seen_txs.append(tx_key)
        self._seen_txs_set.add(tx_key)
        return True

    def _persist_event(self, ev_dict: dict[str, Any]) -> None:
        with self._lock:
            self.recent_events.appendleft(ev_dict)
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            p = self.logs_dir / "intel_events.jsonl"
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev_dict, ensure_ascii=False) + "\n")
        except Exception:
            pass

    AI_WAKEUP_CATEGORIES: frozenset[str] = frozenset({
        "BREAKING_NEWS",
        "MACRO_CALENDAR",
        "WHALE_INFLOW",
        "WHALE_OUTFLOW",
        "MARKET_WHALE_FLOW",
    })

    @staticmethod
    def is_ai_wakeup_configured() -> bool:
        return bool(os.environ.get("ANTIGRAVITY_LS_ADDRESS") and os.environ.get("ANTIGRAVITY_CSRF_TOKEN"))

    def trigger_ai_wakeup(self, event_dict: dict[str, Any]) -> tuple[bool, str]:
        """Immediately wake AI Committee outside the schedule for high-signal critical events only."""
        cat = str(event_dict.get("category") or "").upper().strip()
        if cat and cat not in self.AI_WAKEUP_CATEGORIES:
            return False, f"非交易信号事件不触发 AI 唤醒 ({cat})"
        bucket = f"{event_dict.get('category')}:{event_dict.get('symbol')}"
        now_ts = time.time()
        with self._lock:
            if self.global_ai_cooldown_sec > 0 and (now_ts - self._ai_last_global_wakeup) < self.global_ai_cooldown_sec:
                rem = int(self.global_ai_cooldown_sec - (now_ts - self._ai_last_global_wakeup))
                return False, f"全局 AI 研判冷却中 ({rem}s)"
            if self.get_last_decision_ts is not None and self.global_ai_cooldown_sec > 0:
                try:
                    dec_ts = float(self.get_last_decision_ts() or 0.0)
                except Exception:
                    dec_ts = 0.0
                if dec_ts > 0 and (now_ts - dec_ts) < self.global_ai_cooldown_sec:
                    return False, f"距上次 AI 研判不足 {int(self.global_ai_cooldown_sec // 60)} 分钟"
            last_ts = self._ai_last_wakeup.get(bucket, 0.0)
            if now_ts - last_ts < self.ai_cooldown_sec:
                return False, f"AI 唤起冷却中 ({bucket})"
            self._ai_last_wakeup[bucket] = now_ts
            self._ai_last_global_wakeup = now_ts

        if self.on_ai_wakeup is not None:
            try:
                ok, msg = self.on_ai_wakeup(event_dict)
            except Exception as exc:
                return False, f"Gemini 紧急研判异常: {type(exc).__name__}: {str(exc)[:120]}"
            if ok:
                self.last_ai_wakeup_iso = datetime.now(timezone.utc).isoformat()
                self.stats["ai_wakeups"] = int(self.stats.get("ai_wakeups", 0)) + 1
            return ok, msg

        ls_addr = os.environ.get("ANTIGRAVITY_LS_ADDRESS", "").strip()
        csrf = os.environ.get("ANTIGRAVITY_CSRF_TOKEN", "").strip()
        proj_id = os.environ.get("ANTIGRAVITY_PROJECT_ID", "").strip()
        if (not ls_addr or not csrf) and self.wakeup_transport is None:
            return False, "未检测到本地对话唤醒环境变量"

        prompt = (
            f"【链上巨鲸/突发快讯紧急 AI 研判触发】\n"
            f"时间: {event_dict.get('ts')}\n"
            f"类别: {event_dict.get('category')} | 严重度: {event_dict.get('severity')} | 标的: {event_dict.get('symbol')}\n"
            f"倾向判断: {event_dict.get('bias')} | 涉及金额: ${float(event_dict.get('amount_usd', 0.0)):,.0f}\n"
            f"事件标题: {event_dict.get('title')}\n"
            f"详细信息: {event_dict.get('detail')}\n\n"
            f"请立即执行以下步骤：\n"
            f"1. 请求 http://127.0.0.1:8765/api/state?view=live&ui=0 并读取 state/live/runtime_state.json 与 logs/live/intel_events.jsonl。\n"
            f"2. 评估该突发消息或链上大额流动对当前在持仓位（现货/合约/网格）与宏观状态是否构成实质影响。\n"
            f"3. 若构成重大风险或明确的趋势/避险拐点，立即按规则更新 state/live/external_decision.json 与 state/paper/external_decision.json（服务端 10 秒内自动调仓，若设为 RISK_OFF 会立即避险平仓）；若评估仅为常规噪音/内部倒手，则保持原权重并在 reasoning_summary 记录研判结论。"
        )
        payload: dict[str, Any] = {
            "title": f"紧急研判 · {event_dict.get('symbol')} {event_dict.get('category')}",
            "model": "flash",
            "tags": ["crypto-emergency-ai"],
            "prompt": [{"text": prompt}],
        }
        if proj_id:
            payload["projectId"] = proj_id

        url = f"http://{ls_addr or '127.0.0.1:0'}/product.v1.ConversationService/CreateConversation"
        headers = {
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": csrf,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            if self.wakeup_transport is not None:
                self.wakeup_transport(url, headers, body)
            else:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=8) as r:
                    r.read()
            self.last_ai_wakeup_iso = datetime.now(timezone.utc).isoformat()
            self.stats["ai_wakeups"] = int(self.stats.get("ai_wakeups", 0)) + 1
            return True, "已紧急唤起 AI 研判对话"
        except Exception as exc:
            return False, f"AI 唤起失败: {type(exc).__name__}: {str(exc)[:120]}"

    def _emit_events(self, events: list[IntelEvent]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in events:
            d = ev.to_dict()
            ai_woken = False
            if ev.severity == "CRITICAL" and ev.category in self.AI_WAKEUP_CATEGORIES:
                ai_woken, _ = self.trigger_ai_wakeup(d)
                d["ai_triggered"] = ai_woken
            self._persist_event(d)
            out.append(d)
            if ev.severity == "CRITICAL" and self.on_critical_event is not None:
                try:
                    self.on_critical_event(d, ai_woken)
                except Exception:
                    pass
        return out

    # --- 1. Breaking News (RSS) ---

    @staticmethod
    def _classify_headline(title: str) -> tuple[str, str, str]:
        """Return (severity, symbol, bias) for a breaking news headline."""
        low = " " + title.lower() + " "
        matched_sym = "MARKET"
        for sym, kws in _COIN_KEYWORDS.items():
            if any(k in low for k in kws):
                matched_sym = sym
                break

        has_crit = any(k in low for k in _CRITICAL_NEWS_WORDS)
        has_high = any(k in low for k in _HIGH_NEWS_WORDS)
        if has_crit and (matched_sym != "MARKET" or any(x in low for x in ("crypto", "bitcoin", "btc", "sec", "fed", "fomc", "cpi", "binance", "tether"))):
            bias = "BEARISH" if any(b in low for b in ("hack", "exploit", "bankrupt", "insolven", "depeg", "lawsuit", "indict", "sanction", "crash", "halt", "rate hike")) else "VOLATILE"
            return "CRITICAL", matched_sym, bias
        if has_high and matched_sym != "MARKET":
            bias = "BULLISH" if any(b in low for b in ("surge", "rally", "breakout", "approval", "outflow")) else ("BEARISH" if any(b in low for b in ("plunge", "crash", "inflow", "unlock", "delist")) else "VOLATILE")
            return "HIGH", matched_sym, bias
        return "INFO", matched_sym, "NEUTRAL"

    def poll_breaking_news(self) -> list[IntelEvent]:
        """Poll CoinTelegraph, CoinDesk, Decrypt RSS. Seeds seen set on first run without emitting."""
        found: list[IntelEvent] = []
        first_run = not self._news_seeded
        now_iso = datetime.now(timezone.utc).isoformat()
        for src_name, feed_url in NEWS_FEEDS:
            try:
                raw_xml = self._fetch_feed_xml(feed_url)
                if not raw_xml:
                    continue
                root = ET.fromstring(raw_xml)
            except Exception:
                continue
            items = root.findall(".//item")[:15]
            for it in items:
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                guid = (it.findtext("guid") or link or title).strip()
                if not title or not guid:
                    continue
                if guid in self._seen_news:
                    continue
                self._seen_news.add(guid)
                self.stats["news_seen"] = len(self._seen_news)
                if first_run:
                    continue
                sev, sym, bias = self._classify_headline(title)
                if sev in ("CRITICAL", "HIGH"):
                    ev_ts = now_iso
                    pub_raw = (it.findtext("pubDate") or "").strip()
                    if pub_raw:
                        try:
                            pdt = parsedate_to_datetime(pub_raw)
                            if pdt.tzinfo is None:
                                pdt = pdt.replace(tzinfo=timezone.utc)
                            ev_ts = pdt.astimezone(timezone.utc).isoformat()
                        except Exception:
                            pass
                    found.append(
                        IntelEvent(
                            ts=ev_ts,
                            source=src_name,
                            category="BREAKING_NEWS",
                            severity=sev,
                            symbol=sym,
                            title=title[:140],
                            detail=f"来源 {src_name} 刚刚发布快讯：{title}",
                            amount_usd=0.0,
                            bias=bias,
                            ref_url=link,
                        )
                    )
        self._news_seeded = True
        return found

    # --- 2. BTC Mempool / Whale Poll ---

    def poll_btc_whales(self, btc_px: float) -> list[IntelEvent]:
        if btc_px <= 0:
            return []
        events: list[IntelEvent] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        txs: list[dict[str, Any]] = []
        try:
            raw = self._json_get("https://blockstream.info/api/mempool/recent")
            if isinstance(raw, list):
                txs = raw[:25]
        except Exception:
            return []

        for tx in txs:
            txid = str(tx.get("txid", ""))
            btc_val = float(tx.get("value", 0)) / 1e8
            if btc_val < 100.0 or not txid:
                continue
            self.stats["btc_scanned"] = int(self.stats.get("btc_scanned", 0)) + 1
            if btc_val < 200.0:
                continue
            if not self._remember_tx(f"BTC:{txid}"):
                continue
            usd_val = btc_val * btc_px
            # Optionally inspect detailed addresses & real block timestamp for high-value txs
            in_ex = ""
            out_ex = ""
            ev_ts = now_iso
            try:
                detail_tx = self._json_get(f"https://blockstream.info/api/tx/{txid}")
                blk_time = (detail_tx.get("status") or {}).get("block_time")
                ev_ts = _iso_from_unix(blk_time, now_iso)
                for vin in detail_tx.get("vin", []):
                    addr = ((vin.get("prevout") or {}).get("scriptpubkey_address") or "")
                    if addr in KNOWN_BTC_EXCHANGES:
                        in_ex = KNOWN_BTC_EXCHANGES[addr]
                        break
                for vout in detail_tx.get("vout", []):
                    addr = (vout.get("scriptpubkey_address") or "")
                    if addr in KNOWN_BTC_EXCHANGES:
                        out_ex = KNOWN_BTC_EXCHANGES[addr]
                        break
            except Exception:
                pass

            if out_ex and not in_ex:
                cat, bias, sev = "WHALE_INFLOW", "BEARISH", "CRITICAL"
                ttl = f"BTC 巨鲸转入 {out_ex} {btc_val:,.0f} BTC (${usd_val/1e6:.1f}M)"
            elif in_ex and not out_ex:
                cat, bias, sev = "WHALE_OUTFLOW", "BULLISH", "CRITICAL"
                ttl = f"BTC 巨鲸从 {in_ex} 提币 {btc_val:,.0f} BTC (${usd_val/1e6:.1f}M)"
            else:
                if btc_val < 500.0:
                    continue
                cat, bias, sev = "ONCHAIN_WHALE", "VOLATILE", "CRITICAL"
                ttl = f"BTC 链上超大额异动 {btc_val:,.0f} BTC (${usd_val/1e6:.1f}M)"

            events.append(
                IntelEvent(
                    ts=ev_ts,
                    source="Bitcoin Mainnet",
                    category=cat,
                    severity=sev,
                    symbol="BTCUSDT",
                    title=ttl,
                    detail=f"TxID: {txid[:16]}... | 数量 {btc_val:,.1f} BTC | 估值 ${usd_val:,.0f}",
                    amount_usd=round(usd_val, 2),
                    bias=bias,
                    ref_url=f"https://blockstream.info/tx/{txid}",
                )
            )
        return events

    # --- 3. EVM Chains (ETH + USDT/USDC/LINK, BSC BNB, AVAX C-Chain) ---

    def _scan_evm_chain(self, chain: str, native_sym: str, native_px: float, ex_min: float, whale_min: float, explorer_base: str) -> list[IntelEvent]:
        if native_px <= 0:
            return []
        if not self.scan_native_evm_blocks and chain != "ETH":
            return []
        rpc = EVM_RPCS[chain]
        try:
            blk_hex = self._json_rpc(rpc, "eth_blockNumber", [])
            if not blk_hex:
                return []
            blk_num = int(blk_hex, 16)
        except Exception:
            return []

        prev_blk = self._last_evm_block.get(chain)
        if prev_blk is None:
            self._last_evm_block[chain] = blk_num
            return []
        if blk_num <= prev_blk:
            return []

        start_blk = prev_blk + 1
        end_blk = blk_num
        self._last_evm_block[chain] = end_blk

        max_native = 4 if chain == "ETH" else 2
        native_from = max(start_blk, end_blk - max_native + 1)
        now_iso = datetime.now(timezone.utc).isoformat()
        block_ts_cache: dict[int, str] = {}
        events: list[IntelEvent] = []
        if self.scan_native_evm_blocks:
            for scan_blk in range(native_from, end_blk + 1):
                self.stats["evm_blocks"] = int(self.stats.get("evm_blocks", 0)) + 1
                try:
                    block = self._json_rpc(rpc, "eth_getBlockByNumber", [hex(scan_blk), True])
                except Exception:
                    continue
                if not isinstance(block, dict):
                    continue

                blk_ts_hex = block.get("timestamp")
                blk_ts_iso = _iso_from_unix(int(blk_ts_hex, 16), now_iso) if blk_ts_hex else now_iso
                block_ts_cache[scan_blk] = blk_ts_iso

                for tx in block.get("transactions") or []:
                    val_wei = int(tx.get("value", "0x0"), 16)
                    if val_wei <= 0:
                        continue
                    qty = val_wei / 1e18
                    if qty < ex_min:
                        continue
                    txh = str(tx.get("hash", "")).lower()
                    frm = str(tx.get("from", "")).lower()
                    to = str(tx.get("to") or "").lower()
                    from_ex = KNOWN_EVM_EXCHANGES.get(frm, "")
                    to_ex = KNOWN_EVM_EXCHANGES.get(to, "")
                    if from_ex and to_ex and qty < whale_min * 2.0:
                        continue  # Routine internal exchange sweep
                    if not (from_ex or to_ex) and qty < whale_min:
                        continue
                    if not self._remember_tx(f"{chain}:{txh}"):
                        continue

                    usd_val = qty * native_px
                    coin_short = native_sym.replace("USDT", "")
                    if to_ex and not from_ex:
                        cat, bias, sev = "WHALE_INFLOW", "BEARISH", "CRITICAL"
                        ttl = f"{coin_short} 巨鲸转入 {to_ex} {qty:,.0f} 枚 (${usd_val/1e6:.2f}M)"
                    elif from_ex and not to_ex:
                        cat, bias, sev = "WHALE_OUTFLOW", "BULLISH", "CRITICAL"
                        ttl = f"{coin_short} 巨鲸从 {from_ex} 提币 {qty:,.0f} 枚 (${usd_val/1e6:.2f}M)"
                    else:
                        cat, bias, sev = "ONCHAIN_WHALE", "VOLATILE", "CRITICAL" if usd_val >= 20_000_000 else "HIGH"
                        ttl = f"{coin_short} 链上大额转账 {qty:,.0f} 枚 (${usd_val/1e6:.2f}M)"

                    events.append(
                        IntelEvent(
                            ts=blk_ts_iso,
                            source=f"{chain} Mainnet",
                            category=cat,
                            severity=sev,
                            symbol=native_sym,
                            title=ttl,
                            detail=f"Block #{scan_blk} | {qty:,.1f} {coin_short} (${usd_val:,.0f}) | {frm[:10]} -> {to[:10]}",
                            amount_usd=round(usd_val, 2),
                            bias=bias,
                            ref_url=f"{explorer_base}{txh}",
                        )
                    )

        if chain == "ETH":
            events.extend(self._scan_eth_erc20_logs(rpc, start_blk, end_blk, native_px, block_ts_cache=block_ts_cache))
        return events

    def _scan_eth_erc20_logs(
        self,
        rpc: str,
        from_blk: int,
        to_blk: int,
        eth_px: float,
        block_ts_cache: dict[int, str] | None = None,
    ) -> list[IntelEvent]:
        eff_from = max(int(from_blk), int(to_blk) - 19)
        prices = self.get_prices() or {}
        ts_cache = block_ts_cache if block_ts_cache is not None else {}
        try:
            logs = self._json_rpc(
                rpc,
                "eth_getLogs",
                [{
                    "fromBlock": hex(eff_from),
                    "toBlock": hex(int(to_blk)),
                    "address": list(ERC20_CONTRACTS.keys()),
                    "topics": [TRANSFER_TOPIC],
                }],
            )
            self.stats["erc20_blocks_scanned"] = int(self.stats.get("erc20_blocks_scanned", 0)) + (int(to_blk) - eff_from + 1)
        except Exception:
            return []
        if not isinstance(logs, list):
            return []

        now_iso = datetime.now(timezone.utc).isoformat()
        events: list[IntelEvent] = []
        for lg in logs:
            caddr = str(lg.get("address", "")).lower()
            meta = ERC20_CONTRACTS.get(caddr)
            topics = lg.get("topics") or []
            if not meta or len(topics) < 3:
                continue
            try:
                raw_amt = int(str(lg.get("data", "0x0")), 16)
            except Exception:
                continue
            try:
                lg_blk = int(str(lg.get("blockNumber", hex(int(to_blk)))), 16)
            except Exception:
                lg_blk = int(to_blk)
            qty = raw_amt / (10 ** meta["decimals"])
            px = 1.0 if meta["symbol"] in ("USDT", "USDC") else float(prices.get(meta["symbol"], 0.0))
            if px <= 0:
                continue
            usd_val = qty * px
            if usd_val < meta["ex_usd"]:
                continue

            frm = _unpad_eth_addr(topics[1])
            to = _unpad_eth_addr(topics[2])
            from_ex = KNOWN_EVM_EXCHANGES.get(frm, "")
            to_ex = KNOWN_EVM_EXCHANGES.get(to, "")
            if from_ex and to_ex and usd_val < meta["whale_usd"] * 2.0:
                continue
            if not (from_ex or to_ex) and usd_val < meta["whale_usd"]:
                continue
            txh = str(lg.get("transactionHash", "")).lower()
            if not self._remember_tx(f"ERC20:{txh}:{caddr}"):
                continue

            lg_ts_iso = ts_cache.get(lg_blk)
            if lg_ts_iso is None:
                try:
                    blk_hdr = self._json_rpc(rpc, "eth_getBlockByNumber", [hex(lg_blk), False])
                    b_ts_hex = blk_hdr.get("timestamp") if isinstance(blk_hdr, dict) else None
                    lg_ts_iso = _iso_from_unix(int(b_ts_hex, 16), now_iso) if b_ts_hex else now_iso
                except Exception:
                    lg_ts_iso = now_iso
                ts_cache[lg_blk] = lg_ts_iso

            sym = meta["symbol"]
            is_stable = sym in ("USDT", "USDC")
            if to_ex and not from_ex:
                cat = "WHALE_INFLOW"
                bias = "BULLISH" if is_stable else "BEARISH"
                sev = "CRITICAL"
                ttl = f"{sym} 巨鲸充入 {to_ex} ${usd_val/1e6:.1f}M" + ("（潜在买盘弹药）" if is_stable else "（潜在抛压）")
            elif from_ex and not to_ex:
                cat = "WHALE_OUTFLOW"
                bias = "BEARISH" if is_stable else "BULLISH"
                sev = "CRITICAL"
                ttl = f"{sym} 巨鲸从 {from_ex} 提走 ${usd_val/1e6:.1f}M"
            else:
                is_massive = (is_stable and usd_val >= 50_000_000.0) or (not is_stable and usd_val >= 5_000_000.0)
                cat, bias, sev = "ONCHAIN_WHALE", "VOLATILE", ("CRITICAL" if is_massive else "HIGH")
                ttl = f"{sym} 链上大额转移 ${usd_val/1e6:.1f}M"

            events.append(
                IntelEvent(
                    ts=lg_ts_iso,
                    source="Ethereum ERC-20",
                    category=cat,
                    severity=sev,
                    symbol=sym if not is_stable else "MARKET",
                    title=ttl,
                    detail=f"Block #{lg_blk} | {qty:,.0f} {sym} (${usd_val:,.0f}) | {frm[:10]} -> {to[:10]}",
                    amount_usd=round(usd_val, 2),
                    bias=bias,
                    ref_url=f"https://etherscan.io/tx/{txh}",
                )
            )
        return events

    def poll_evm_whales(self, prices: dict[str, float]) -> list[IntelEvent]:
        events: list[IntelEvent] = []
        events.extend(self._scan_evm_chain("ETH", "ETHUSDT", float(prices.get("ETHUSDT", 0.0)), 1000.0, 2500.0, "https://etherscan.io/tx/"))
        events.extend(self._scan_evm_chain("BSC", "BNBUSDT", float(prices.get("BNBUSDT", 0.0)), 2000.0, 5000.0, "https://bscscan.com/tx/"))
        events.extend(self._scan_evm_chain("AVAX", "AVAXUSDT", float(prices.get("AVAXUSDT", 0.0)), 80_000.0, 200_000.0, "https://snowtrace.io/tx/"))
        return events

    # --- 4. XRPL (XRP) ---

    def poll_xrp_whales(self, xrp_px: float) -> list[IntelEvent]:
        if xrp_px <= 0:
            return []
        try:
            body = json.dumps({"method": "ledger", "params": [{"ledger_index": "validated", "transactions": True, "expand": True}]}).encode("utf-8")
            raw = json.loads(self._http("POST", XRPL_RPC, {"Content-Type": "application/json"}, body).decode("utf-8"))
            res = raw.get("result") or {}
            ledger = res.get("ledger") or {}
            l_idx = int(res.get("ledger_index") or ledger.get("ledger_index") or 0)
        except Exception:
            return []
        if l_idx <= 0:
            return []
        if self._last_xrp_ledger == 0:
            self._last_xrp_ledger = l_idx
            return []
        if l_idx <= self._last_xrp_ledger:
            return []
        self._last_xrp_ledger = l_idx
        self.stats["xrp_ledgers"] = int(self.stats.get("xrp_ledgers", 0)) + 1

        now_iso = datetime.now(timezone.utc).isoformat()
        close_time = ledger.get("close_time")
        ledger_ts_iso = (
            _iso_from_unix(int(close_time) + 946684800, now_iso)
            if close_time is not None
            else now_iso
        )
        events: list[IntelEvent] = []
        for tx in ledger.get("transactions") or []:
            if tx.get("TransactionType") != "Payment":
                continue
            meta = tx.get("metaData") or tx.get("meta") or {}
            if meta and meta.get("TransactionResult") != "tesSUCCESS":
                continue
            if "delivered_amount" in meta or "DeliveredAmount" in meta:
                deliv = meta.get("delivered_amount") if "delivered_amount" in meta else meta.get("DeliveredAmount")
                if not isinstance(deliv, str) or not deliv.isdigit():
                    continue
                amt_raw = deliv
            else:
                try:
                    if (int(tx.get("Flags") or 0) & 0x00020000) != 0:
                        continue
                except Exception:
                    continue
                amt_raw = tx.get("Amount")
                if not isinstance(amt_raw, str) or not amt_raw.isdigit():
                    continue
            try:
                xrp_qty = int(amt_raw) / 1_000_000.0
            except Exception:
                continue
            if xrp_qty < 3_000_000.0 or xrp_qty >= 5_000_000_000.0:
                continue
            frm = str(tx.get("Account", ""))
            to = str(tx.get("Destination", ""))
            from_ex = KNOWN_XRP_EXCHANGES.get(frm, "")
            to_ex = KNOWN_XRP_EXCHANGES.get(to, "")
            if not (from_ex or to_ex) and xrp_qty < 6_000_000.0:
                continue
            if from_ex and to_ex and xrp_qty < 12_000_000.0:
                continue
            txh = str(tx.get("hash", ""))
            if not txh or not self._remember_tx(f"XRP:{txh}"):
                continue
            usd_val = xrp_qty * xrp_px
            if to_ex and not from_ex:
                cat, bias, sev = "WHALE_INFLOW", "BEARISH", "CRITICAL"
                ttl = f"XRP 巨鲸转入 {to_ex} {xrp_qty/1e6:.2f}M 枚 (${usd_val/1e6:.2f}M)"
            elif from_ex and not to_ex:
                cat, bias, sev = "WHALE_OUTFLOW", "BULLISH", "CRITICAL"
                ttl = f"XRP 巨鲸从 {from_ex} 提币 {xrp_qty/1e6:.2f}M 枚 (${usd_val/1e6:.2f}M)"
            else:
                cat, bias, sev = "ONCHAIN_WHALE", "VOLATILE", ("CRITICAL" if xrp_qty >= 20_000_000.0 else "HIGH")
                ttl = f"XRP 链上大额转账 {xrp_qty/1e6:.2f}M 枚 (${usd_val/1e6:.2f}M)"
            events.append(
                IntelEvent(
                    ts=ledger_ts_iso,
                    source="XRPL Mainnet",
                    category=cat,
                    severity=sev,
                    symbol="XRPUSDT",
                    title=ttl,
                    detail=f"Ledger #{l_idx} | {xrp_qty:,.0f} XRP (${usd_val:,.0f})",
                    amount_usd=round(usd_val, 2),
                    bias=bias,
                    ref_url=f"https://xrpscan.com/tx/{txh}",
                )
            )
        return events

    # --- 5. All-10 Binance Futures 5m Whale OI & Taker Flow ---

    def poll_binance_whale_flow(self) -> list[IntelEvent]:
        events: list[IntelEvent] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for sym in SYMBOLS:
            try:
                oi_rows = self._json_get(f"https://fapi.binance.com/futures/data/openInterestHist?symbol={sym}&period=5m&limit=2")
                if not isinstance(oi_rows, list) or len(oi_rows) < 2:
                    continue
                prev_oi = float(oi_rows[-2]["sumOpenInterestValue"])
                cur_oi = float(oi_rows[-1]["sumOpenInterestValue"])
                ts_ms = int(oi_rows[-1]["timestamp"])
                if prev_oi <= 0 or ts_ms <= self._last_oi_ts.get(sym, 0):
                    continue
                self._last_oi_ts[sym] = ts_ms
                self.stats["oi_scans"] = int(self.stats.get("oi_scans", 0)) + 1

                oi_chg = (cur_oi / prev_oi) - 1.0
                delta_usd = abs(cur_oi - prev_oi)
                # Filter before fetching takerlongshortRatio (~95% fewer REST calls on calm bars)
                if abs(oi_chg) < 0.015 or delta_usd < 1_000_000.0:
                    continue
                tk_rows = self._json_get(f"https://fapi.binance.com/futures/data/takerlongshortRatio?symbol={sym}&period=5m&limit=1")
                ratio = float(tk_rows[-1]["buySellRatio"]) if isinstance(tk_rows, list) and tk_rows else 1.0

                is_oi_spike = abs(oi_chg) >= 0.03 and delta_usd >= 2_000_000.0
                is_taker_extreme = ratio >= 2.2 or ratio <= 0.45
                if not (is_oi_spike or is_taker_extreme):
                    continue

                sev = "CRITICAL" if abs(oi_chg) >= 0.05 else "HIGH"
                if ratio >= 1.35:
                    bias = "BULLISH"
                    act_cn = "大户主动吃买涌入"
                elif ratio <= 0.72:
                    bias = "BEARISH"
                    act_cn = "大户主动砸盘开空/平多"
                else:
                    bias = "VOLATILE"
                    act_cn = "合约持仓量剧烈异动"

                coin_short = sym.replace("USDT", "")
                ttl = f"{coin_short} 5分钟合约{act_cn} (OI {oi_chg*100:+.2f}% / 主动买卖比 {ratio:.2f})"
                events.append(
                    IntelEvent(
                        ts=_iso_from_unix(ts_ms / 1000.0, now_iso),
                        source="Binance Futures",
                        category="MARKET_WHALE_FLOW",
                        severity=sev,
                        symbol=sym,
                        title=ttl,
                        detail=f"5m 持仓量变化 ${delta_usd/1e6:.2f}M ({oi_chg*100:+.2f}%) | Taker Buy/Sell={ratio:.2f}",
                        amount_usd=round(delta_usd, 2),
                        bias=bias,
                        ref_url=f"https://www.binance.com/zh-CN/futures/{sym}",
                    )
                )
            except Exception:
                continue
        return events

    def poll_macro_calendar(self) -> list[IntelEvent]:
        if self.macro_calendar is None or not hasattr(self.macro_calendar, "check_pre_event_alerts"):
            return []
        try:
            alerts = self.macro_calendar.check_pre_event_alerts()
        except Exception:
            return []
        now_iso = datetime.now(timezone.utc).isoformat()
        events: list[IntelEvent] = []
        for ev in alerts:
            mins = max(1, int(round(float(ev.get("minutes_until", 60.0)))))
            events.append(
                IntelEvent(
                    ts=now_iso,
                    source="US Macro Calendar",
                    category="MACRO_CALENDAR",
                    severity="CRITICAL",
                    symbol="MARKET",
                    title=f"高危宏观倒计时：{ev['name_cn']} 将于 {mins} 分钟后公布",
                    detail=f"北京时间 {ev.get('ts_bjt', '')} 公布 {ev['name_cn']} ({ev.get('name_en', '')})，建议投委会评估是否提前降仓/进入防御模式。",
                    amount_usd=0.0,
                    bias="VOLATILE",
                )
            )
        return events

    def poll_once(self) -> list[dict[str, Any]]:
        if not self.enabled:
            return []
        prices = self.get_prices() or {}
        collected: list[IntelEvent] = []
        collected.extend(self.poll_macro_calendar())
        collected.extend(self.poll_breaking_news())
        collected.extend(self.poll_btc_whales(float(prices.get("BTCUSDT", 0.0))))
        collected.extend(self.poll_evm_whales(prices))
        collected.extend(self.poll_xrp_whales(float(prices.get("XRPUSDT", 0.0))))
        collected.extend(self.poll_binance_whale_flow())

        self.stats["scans"] = int(self.stats.get("scans", 0)) + 1
        self.last_scan_iso = datetime.now(timezone.utc).isoformat()
        if not collected:
            return []
        return self._emit_events(collected)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            self._stop_event.wait(self.poll_interval_sec)

    def start(self) -> None:
        if not self.enabled:
            return
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def get_status_payload(self) -> dict[str, Any]:
        with self._lock:
            evs = sorted(self.recent_events, key=lambda x: str(x.get("ts", "")), reverse=True)[:20]
        return {
            "running": self.enabled and (self._thread is not None and self._thread.is_alive()),
            "ai_wakeup_ready": bool(self.on_ai_wakeup is not None or self.is_ai_wakeup_configured()),
            "ai_wakeup_mode": ("GEMINI_API" if self.on_ai_wakeup is not None else "ANTIGRAVITY"),
            "poll_interval_sec": int(self.poll_interval_sec),
            "last_scan_iso": self.last_scan_iso,
            "last_ai_wakeup_iso": self.last_ai_wakeup_iso,
            "stats": dict(self.stats),
            "recent_events": evs,
        }
