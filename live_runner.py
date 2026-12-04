"""CLI runner for Step 2: 140 USDT Live/Paper Execution + Agent/Gemini Committee + Shadow Arena."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from binance_client import BinanceClient
from config import DATA_3YR_DIR, SYMBOLS
from env_loader import RuntimeConfig, STATE_DIR, load_runtime_config
from risk_guardian import is_kill_switch_active
from shadow_arena import ShadowArena, compute_market_snapshots


def _load_live_snapshots(client: BinanceClient) -> dict[str, dict[str, Any]]:
    now_ms = int(time.time() * 1000)
    klines_by_sym: dict[str, list[dict[str, Any]]] = {}
    funding_by_sym: dict[str, list[tuple[int, float]]] = {}
    for sym in SYMBOLS:
        raw_k = client.fetch_recent_klines(sym, interval="4h", limit=330)
        closed_k = [k for k in raw_k if int(k["close_time"]) <= now_ms]
        klines_by_sym[sym] = closed_k[-320:]
        funding_by_sym[sym] = client.fetch_recent_funding(sym, limit=30)
    return compute_market_snapshots(klines_by_sym, funding_by_sym)


def _load_offline_smoke_snapshots(data_dir: Path = DATA_3YR_DIR) -> dict[str, dict[str, Any]]:
    klines_by_sym: dict[str, list[dict[str, Any]]] = {}
    funding_by_sym: dict[str, list[tuple[int, float]]] = {}
    for sym in SYMBOLS:
        k_path = data_dir / f"klines_{sym}_4h.json"
        f_path = data_dir / f"funding_{sym}.json"
        ks = json.loads(k_path.read_text(encoding="utf-8"))
        fs = json.loads(f_path.read_text(encoding="utf-8"))
        klines_by_sym[sym] = ks[-320:]
        funding_by_sym[sym] = [(int(x["funding_time"]), float(x["funding_rate"])) for x in fs[-30:]]
    return compute_market_snapshots(klines_by_sym, funding_by_sym)


def _seconds_until_next_4h_close() -> int:
    now = int(time.time())
    period = 4 * 3600
    next_close = ((now // period) + 1) * period + 15
    return max(next_close - now, 10)


def _run_check_live(cfg: RuntimeConfig, client: BinanceClient) -> int:
    """Non-destructive pre-flight audit before enabling RUN_MODE=live."""
    print("=== Pre-Flight Live Readiness Check ===")
    failures = 0

    try:
        filters = client.fetch_exchange_filters(SYMBOLS)
        prices = client.fetch_ticker_prices(SYMBOLS)
        print(f"[OK]   Public Binance API reachable ({len(prices)}/10 tickers, filters loaded).")
        _ = filters
    except Exception as exc:
        print(f"[FAIL] Public Binance API failed: {exc}")
        return 1

    if cfg.run_mode == "live" and cfg.live_confirm == "YES_I_ACCEPT_140U_RISK":
        print("[OK]   .env live confirmation flags armed.")
    else:
        print(f"[WARN] .env live gate is NOT armed (RUN_MODE={cfg.run_mode}, LIVE_CONFIRM={cfg.live_confirm}).")

    if not cfg.binance_api_key or not cfg.binance_api_secret:
        print("[FAIL] BINANCE_API_KEY / BINANCE_API_SECRET missing in .env.")
        return 1

    # Temporarily inspect private endpoints only if keys exist (requires armed live or explicit check)
    if not cfg.is_live_armed:
        print("[INFO] Set RUN_MODE=live and LIVE_CONFIRM=YES_I_ACCEPT_140U_RISK to verify private account balances & One-Way Mode.")
        return 0

    try:
        spot_bal = client.get_spot_balances()
        spot_usdt = spot_bal.get("USDT", 0.0)
        tag = "[OK]  " if spot_usdt >= 35.0 else "[WARN]"
        print(f"{tag} Spot USDT balance: {spot_usdt:.2f} USDT (recommended ~42 USDT for DEFENSE_POOL).")
    except Exception as exc:
        print(f"[FAIL] Spot private account check failed: {exc}")
        failures += 1

    try:
        fut_bal = client.get_futures_usdt_balance()
        tot_w = fut_bal["total_wallet_usdt"]
        avail = fut_bal["available_usdt"]
        tag = "[OK]  " if tot_w >= 80.0 else "[WARN]"
        print(f"{tag} Futures USDT wallet: {tot_w:.2f} USDT (available {avail:.2f}, recommended ~98 USDT).")
        dual = client.get_futures_dual_side_mode()
        if dual:
            print("[FAIL] Futures account is in Hedge Mode (dualSidePosition=true). Switch to One-Way Mode in Binance Futures settings!")
            failures += 1
        else:
            print("[OK]   Futures position mode: One-Way Mode (dualSidePosition=false).")
    except Exception as exc:
        print(f"[FAIL] Futures private account check failed: {exc}")
        failures += 1

    return 1 if failures > 0 else 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="AI Crypto Lab Step 2 Runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--once", action="store_true", help="Run one synchronized cycle via Gemini API and exit")
    group.add_argument("--loop", action="store_true", help="Run continuously aligned to 4H candle closes")
    group.add_argument("--status", action="store_true", help="Print current arena state and exit")
    group.add_argument("--flatten", action="store_true", help="Emergency flatten all open positions and exit")
    group.add_argument("--prepare-digest", action="store_true", help="Fetch latest snapshots and write digest for Agent Chair")
    group.add_argument("--apply-decision", action="store_true", help="Apply external Agent Chair decision JSON and run cycle")
    group.add_argument("--watch", action="store_true", help="Continuous 10s real-time tape monitor (stops, CB, live MTM)")
    group.add_argument("--check-live", action="store_true", help="Run non-destructive Binance live readiness check")
    parser.add_argument("--decision-file", type=str, default=str(STATE_DIR / "external_decision.json"), help="Path to Agent Chair decision JSON")
    parser.add_argument("--interval", type=int, default=10, help="Polling interval in seconds for --watch mode (default 10)")
    parser.add_argument("--max-ticks", type=int, default=0, help="Optional max ticks for --watch (0 = unlimited)")
    parser.add_argument("--offline-smoke", action="store_true", help="Use local cached data instead of live network")
    args = parser.parse_args()

    cfg = load_runtime_config()
    client = BinanceClient(cfg)
    arena = ShadowArena()

    print("=" * 68)
    print(
        f"AI Crypto Lab Step 2 | Mode: {'LIVE (ARMED)' if cfg.is_live_armed else 'PAPER (SAFE)'} | "
        f"Cap: {cfg.bot_capital_cap_usdt:.2f} USDT | Model: {cfg.gemini_model}"
    )
    print(f"Kill-switch path: {STATE_DIR / 'KILL_SWITCH'}")
    print("=" * 68)

    if args.check_live:
        return _run_check_live(cfg, client)

    if args.status:
        dec = arena.state.get("last_decision")
        gc = arena.state["group_c"]
        gb = arena.state["group_b"]
        print(f"Cycles: {arena.state['cycles']} | Last updated: {arena.state['last_updated']}")
        print(f"Group-B Cash/Fees/Trades: Fut={gb.fut_cash:.2f} Grid={gb.grid_cash:.2f} Def={gb.defense_cash:.2f} | Fees={gb.fees_paid:.2f} | Trades={gb.trades_count}")
        print(f"Group-C Cash/Fees/Trades: Fut={gc.fut_cash:.2f} Grid={gc.grid_cash:.2f} Def={gc.defense_cash:.2f} | Fees={gc.fees_paid:.2f} | AI=${gc.ai_cost_usd:.4f} | Trades={gc.trades_count}")
        if dec:
            print(f"Latest Decision: {dec}")
        return 0

    def _get_snaps() -> dict[str, dict[str, Any]]:
        return _load_offline_smoke_snapshots() if args.offline_smoke else _load_live_snapshots(client)

    if args.prepare_digest:
        snaps = _get_snaps()
        if cfg.is_live_armed and not args.offline_smoke:
            trades_log: list[dict[str, Any]] = []
            reconciled = arena.state["group_c"].reconcile_live_positions(snaps, client, trades_log)
            if reconciled:
                arena._append_jsonl("trades.jsonl", trades_log)
                arena.save()
                print(f"Reconciled live auto-closed positions: {reconciled}")
        snaps_path, digest_path = arena.prepare_digest(snaps, cfg, fetch_fng=not args.offline_smoke)
        digest = json.loads(digest_path.read_text(encoding="utf-8"))
        print(f"Digest written to: {digest_path} (snapshots -> {snaps_path})")
        print(f"Portfolio: {digest['portfolio']} | FearGreed: {digest['fear_greed']}")
        print(f"{'Sym':<9} {'Px':>9} {'R24h':>7} {'R7d':>7} {'R14d':>7} {'ADX':>6} {'RSI':>6} {'Fund7d':>8}")
        for sym, c in digest["coins"].items():
            print(f"{sym:<9} {c['px']:>9.3f} {c['r24h']:>+6.2f}% {c['r7d']:>+6.2f}% {c['r14d']:>+6.2f}% {c['adx']:>6.1f} {c['rsi']:>6.1f} {c['fund7d_ann']:>+7.1f}%")
        return 0

    if args.apply_decision:
        dec_path = Path(args.decision_file)
        if not dec_path.exists():
            raise FileNotFoundError(f"Decision file not found: {dec_path}")
        snaps_cache = STATE_DIR / "latest_snapshots.json"
        snaps = None
        if snaps_cache.exists():
            cached = json.loads(snaps_cache.read_text(encoding="utf-8"))
            age_ms = int(time.time() * 1000) - int(cached.get("saved_at_ms", 0))
            if args.offline_smoke or age_ms <= 20 * 60 * 1000:
                snaps = cached["snapshots"]
        if snaps is None:
            snaps = _get_snaps()
        res = arena.run_cycle(
            snaps, cfg,
            client=None if args.offline_smoke else client,
            external_decision_path=dec_path,
        )
        print(f"Agent decision applied: {json.dumps(res, ensure_ascii=False)}")
        return 0

    if args.flatten:
        snaps = _get_snaps()
        trades_log = []
        is_live = cfg.is_live_armed and not args.offline_smoke
        filters = client.fetch_exchange_filters(SYMBOLS) if is_live else None
        arena.state["group_c"].flatten_all(snaps, "MANUAL_FLATTEN", is_live, client, filters, trades_log)
        arena._append_jsonl("trades.jsonl", trades_log)
        arena.save()
        print(f"Flattened Group-C cleanly. Closed {len(trades_log)} position(s).")
        return 0

    if args.watch:
        interval_s = max(args.interval, 2)
        btc_window: list[tuple[float, float]] = []
        tick = 0
        print(f"Starting real-time tape watchdog every {interval_s}s (Ctrl+C to stop)...")
        while True:
            tick += 1
            if args.offline_smoke:
                snaps_tmp = _load_offline_smoke_snapshots()
                prices = {s: snaps_tmp[s]["close"] for s in SYMBOLS}
            else:
                prices = client.fetch_ticker_prices(SYMBOLS)

            res = arena.watch_tick(
                prices,
                cfg,
                client=None if args.offline_smoke else client,
                write_dashboard=True,
            )

            now_ts = time.time()
            btc_px = prices["BTCUSDT"]
            btc_window.append((now_ts, btc_px))
            btc_window = [(t, p) for t, p in btc_window if now_ts - t <= 300]
            shock_msg = ""
            if btc_window:
                base_px = btc_window[0][1]
                chg_5m = (btc_px / base_px) - 1.0 if base_px > 0 else 0.0
                if abs(chg_5m) >= 0.03:
                    shock_msg = f" | [SHOCK ALERT] BTC 5m move {chg_5m * 100:+.2f}%!"
                    STATE_DIR.mkdir(parents=True, exist_ok=True)
                    (STATE_DIR / "ALERT_ANOMALY.json").write_text(
                        json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "btc_5m_chg": chg_5m, "btc_px": btc_px}),
                        encoding="utf-8",
                    )

            now_hms = datetime.now().strftime("%H:%M:%S")
            ev_str = ",".join(res["events"]) if res["events"] else "OK"
            print(
                f"[{now_hms}] BTC={btc_px:,.2f} | EqC={res['eq_c']:.2f} | EqB={res['eq_b']:.2f} | "
                f"EqA={res['eq_a']:.2f} | OpenC={res['open_c']} | Events={ev_str}{shock_msg}"
            )

            if res["kill_switch"]:
                print("KILL_SWITCH triggered flatten. Exiting watchdog.")
                return 0
            if args.max_ticks > 0 and tick >= args.max_ticks:
                return 0
            time.sleep(interval_s)

    if args.once:
        snaps = _get_snaps()
        res = arena.run_cycle(snaps, cfg, client=None if args.offline_smoke else client)
        print(f"Cycle complete: {json.dumps(res, ensure_ascii=False)}")
        return 0

    # --loop mode with 5-minute kill-switch heartbeat
    while True:
        if is_kill_switch_active(STATE_DIR):
            print(f"[{datetime.now(timezone.utc).isoformat()}] KILL_SWITCH detected! Flattening and exiting.")
            snaps = _get_snaps()
            trades_log = []
            is_live = cfg.is_live_armed and not args.offline_smoke
            filters = client.fetch_exchange_filters(SYMBOLS) if is_live else None
            arena.state["group_c"].flatten_all(snaps, "KILL_SWITCH", is_live, client, filters, trades_log)
            arena._append_jsonl("trades.jsonl", trades_log)
            arena.save()
            return 0

        snaps = _get_snaps()
        res = arena.run_cycle(snaps, cfg, client=None if args.offline_smoke else client)
        print(f"[{datetime.now(timezone.utc).isoformat()}] Cycle #{res.get('cycle')} -> EqC={res.get('eq_c')} EqB={res.get('eq_b')} EqA={res.get('eq_a')}")

        wait_s = _seconds_until_next_4h_close()
        while wait_s > 0:
            if is_kill_switch_active(STATE_DIR):
                break
            chunk = min(wait_s, 300)
            time.sleep(chunk)
            wait_s -= chunk


if __name__ == "__main__":
    raise SystemExit(main())
