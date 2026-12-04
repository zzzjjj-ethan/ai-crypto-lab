"""High-impact US macroeconomic event calendar (FOMC / CPI / NFP) with live feed & danger window detection."""

from __future__ import annotations

import json
import threading
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable


_BJT = timezone(timedelta(hours=8))

FF_FEED_URLS = [
    "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
    "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
]

# Built-in verified upcoming US FOMC, NFP, and CPI release schedule (UTC ISO timestamps).
BUILTIN_US_MACRO_EVENTS: list[dict[str, str]] = [
    # 2026 December
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2026-12-04T13:30:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2026-12-09T19:00:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2026-12-10T13:30:00+00:00"},
    # 2027 FOMC
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-01-27T19:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-03-17T18:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-04-28T18:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-06-16T18:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-07-28T18:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-09-15T18:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-10-27T18:00:00+00:00"},
    {"kind": "FOMC", "name_cn": "美联储 FOMC 利率决议", "name_en": "FOMC Rate Decision", "ts_utc": "2027-12-15T19:00:00+00:00"},
    # 2027 NFP
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-01-08T13:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-02-05T13:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-03-05T13:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-04-02T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-05-07T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-06-04T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-07-02T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-08-06T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-09-03T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-10-01T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-11-05T12:30:00+00:00"},
    {"kind": "NFP", "name_cn": "美国非农就业数据 (NFP)", "name_en": "US Non-Farm Payrolls", "ts_utc": "2027-12-03T13:30:00+00:00"},
    # 2027 CPI
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-01-13T13:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-02-10T13:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-03-10T13:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-04-13T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-05-12T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-06-10T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-07-14T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-08-11T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-09-14T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-10-13T12:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-11-10T13:30:00+00:00"},
    {"kind": "CPI", "name_cn": "美国 CPI 通胀数据", "name_en": "US CPI YoY/MoM", "ts_utc": "2027-12-14T13:30:00+00:00"},
]


def _classify_live_event(title: str) -> tuple[str, str] | None:
    low = title.lower()
    if "fomc" in low or "federal funds rate" in low:
        return "FOMC", "美联储 FOMC 利率决议"
    if "powell" in low:
        return "POWELL", "美联储主席鲍威尔讲话"
    if "cpi" in low:
        return "CPI", "美国 CPI 通胀数据"
    if "non-farm" in low or "nonfarm" in low:
        return "NFP", "美国非农就业数据 (NFP)"
    if "core pce" in low:
        return "PCE", "美国核心 PCE 通胀数据"
    return None


class MacroCalendar:
    """Tracks major US macro events (FOMC, CPI, NFP, PCE) and raises pre-event danger alerts."""

    def __init__(
        self,
        http_transport: Callable[[str], bytes] | None = None,
        enable_live_fetch: bool = True,
        warn_before_minutes: float = 120.0,
        post_event_minutes: float = 30.0,
        custom_events: list[dict[str, str]] | None = None,
    ) -> None:
        self.http_transport = http_transport
        self.enable_live_fetch = enable_live_fetch
        self.warn_before_minutes = float(warn_before_minutes)
        self.post_event_minutes = float(post_event_minutes)
        self._base_events = list(custom_events) if custom_events is not None else list(BUILTIN_US_MACRO_EVENTS)
        self._live_events: list[dict[str, str]] = []
        self._live_feed_ok = False
        self._last_refresh_ts = 0.0
        self._last_refresh_iso = ""
        self._alerted_ids: set[str] = set()
        self._lock = threading.Lock()

    def _fetch_url(self, url: str) -> bytes:
        if self.http_transport is not None:
            return self.http_transport(url)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 ai-crypto-lab/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            return resp.read()

    def refresh_if_needed(self, force: bool = False) -> bool:
        if not self.enable_live_fetch:
            return False
        now_ts = datetime.now(timezone.utc).timestamp()
        with self._lock:
            if not force and self._last_refresh_ts > 0 and (now_ts - self._last_refresh_ts) < 21600.0:
                return self._live_feed_ok

        fetched: list[dict[str, str]] = []
        any_ok = False
        for url in FF_FEED_URLS:
            try:
                raw = json.loads(self._fetch_url(url).decode("utf-8", errors="replace"))
                if not isinstance(raw, list):
                    continue
                any_ok = True
                for item in raw:
                    if str(item.get("country", "")).upper() != "USD":
                        continue
                    if str(item.get("impact", "")).lower() != "high":
                        continue
                    title = str(item.get("title", "")).strip()
                    classified = _classify_live_event(title)
                    if not classified:
                        continue
                    dt_raw = str(item.get("date", "")).strip()
                    if not dt_raw:
                        continue
                    try:
                        dt_utc = datetime.fromisoformat(dt_raw.replace("Z", "+00:00")).astimezone(timezone.utc)
                    except Exception:
                        continue
                    kind, name_cn = classified
                    fetched.append({
                        "kind": kind,
                        "name_cn": name_cn,
                        "name_en": title,
                        "ts_utc": dt_utc.isoformat(),
                        "source": "ForexFactory",
                    })
            except Exception:
                continue

        with self._lock:
            self._last_refresh_ts = now_ts
            self._last_refresh_iso = datetime.now(timezone.utc).isoformat()
            if fetched:
                self._live_events = fetched
            self._live_feed_ok = any_ok
            return any_ok

    def _merged_events(self) -> list[dict[str, str]]:
        merged: dict[tuple[str, str], dict[str, str]] = {}
        for ev in self._base_events:
            dt_str = str(ev["ts_utc"])
            key = (str(ev["kind"]), dt_str[:10])
            merged[key] = {**ev, "source": ev.get("source", "内置日历")}
        with self._lock:
            live_copy = list(self._live_events)
        for ev in live_copy:
            dt_str = str(ev["ts_utc"])
            key = (str(ev["kind"]), dt_str[:10])
            merged[key] = ev
        return list(merged.values())

    def get_upcoming_events(
        self,
        now_utc: datetime | None = None,
        horizon_hours: float = 360.0,
    ) -> list[dict[str, Any]]:
        self.refresh_if_needed(force=False)
        now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        out: list[dict[str, Any]] = []
        for ev in self._merged_events():
            try:
                ev_dt = datetime.fromisoformat(str(ev["ts_utc"]).replace("Z", "+00:00")).astimezone(timezone.utc)
            except Exception:
                continue
            mins = (ev_dt - now).total_seconds() / 60.0
            if mins < -self.post_event_minutes or mins > horizon_hours * 60.0:
                continue
            bjt_dt = ev_dt.astimezone(_BJT)
            ev_id = f"{ev['kind']}:{ev_dt.strftime('%Y-%m-%dT%H:%M')}"
            out.append({
                "id": ev_id,
                "kind": ev["kind"],
                "name_cn": ev["name_cn"],
                "name_en": ev["name_en"],
                "ts_utc": ev_dt.isoformat(),
                "ts_bjt": bjt_dt.strftime("%m-%d %H:%M"),
                "minutes_until": round(mins, 1),
                "in_danger_window": (-self.post_event_minutes <= mins <= self.warn_before_minutes),
                "source": ev.get("source", "内置日历"),
            })
        out.sort(key=lambda x: x["minutes_until"])
        return out

    def get_status_payload(self, now_utc: datetime | None = None) -> dict[str, Any]:
        events = self.get_upcoming_events(now_utc=now_utc, horizon_hours=360.0)
        danger_ev = next((e for e in events if e["in_danger_window"]), None)
        next_ev = events[0] if events else None
        if next_ev is None:
            # Fallback beyond 15d horizon so next_event is always informative
            long_evs = self.get_upcoming_events(now_utc=now_utc, horizon_hours=24 * 60.0)
            next_ev = long_evs[0] if long_evs else None
            next_3 = long_evs[:3]
        else:
            next_3 = events[:3]
        with self._lock:
            feed_ok = self._live_feed_ok
            last_ref = self._last_refresh_iso
        return {
            "danger_active": danger_ev is not None,
            "danger_event": danger_ev,
            "next_event": next_ev,
            "next_3": next_3,
            "upcoming_7d": [e for e in events if e["minutes_until"] <= 7 * 1440.0],
            "live_feed_ok": feed_ok,
            "last_refresh_iso": last_ref,
        }

    def check_pre_event_alerts(self, now_utc: datetime | None = None) -> list[dict[str, Any]]:
        """Return events newly inside (0, warn_before_minutes] once per event ID."""
        events = self.get_upcoming_events(now_utc=now_utc, horizon_hours=24.0)
        triggered: list[dict[str, Any]] = []
        with self._lock:
            for ev in events:
                mins = float(ev["minutes_until"])
                if 0.0 <= mins <= self.warn_before_minutes and ev["id"] not in self._alerted_ids:
                    self._alerted_ids.add(ev["id"])
                    triggered.append(ev)
        return triggered
