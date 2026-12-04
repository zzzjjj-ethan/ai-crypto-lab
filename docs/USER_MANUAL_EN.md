# AI Crypto Lab User Manual (English)

> Pure-stdlib Python 3.12+ quantitative trading system for **Binance Spot & USDT-M Futures**. Combines the **T3g 3-sleeve execution engine**, a guardrailed **Gemini AI Investment Committee**, a **real-time Web Dashboard**, an **on-chain / news intelligence monitor**, and **automatic exchange protective-order repair**.

---

## 1. Security Checklist Before Publishing to GitHub

1. **Keep Secrets & Live State Local**:
   - `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), `state/`, `logs/`, `data/`, `reports/live_dashboard.md`, `*.bak`, `*.jsonl`, `*.log`, and `*.key`/`*.pem`.
   - Always verify `git status --short` before pushing so that `.env` and live account snapshots are never staged.
2. **Binance API Least-Privilege Setup**:
   - Enable **Spot & Margin Trading** and **Futures Trading** ONLY; **NEVER enable Withdrawals**.
   - Bind your IP whitelist on Binance (or run inside an isolated sub-account).
   - Set Binance USDT-M Futures Position Mode to **One-Way Mode** (Hedge Mode is not supported).
3. **Live Double-Confirmation Gate**:
   - Real orders execute ONLY when `.env` sets **both** `RUN_MODE=live` and `LIVE_CONFIRM=YES_I_ACCEPT_LIVE_RISK` alongside valid `BINANCE_API_KEY` / `BINANCE_API_SECRET`. Otherwise the engine remains strictly in paper/simulation mode.

---

## 2. Environment Setup & `.env` Reference

No third-party `pip` packages are needed — the entire stack runs on Python `3.12+` standard library.

```powershell
Copy-Item .env.example .env
```

Key `.env` variables:

| Variable | Default / Example | Purpose |
|---|---|---|
| `RUN_MODE` | `paper` / `live` | Always start with `paper` to verify setup |
| `LIVE_CONFIRM` | `NO` / `YES_I_ACCEPT_LIVE_RISK` | Required live safety confirmation phrase |
| `BOT_CAPITAL_CAP_USDT` | `250.0` | Capital reference / hard position-sizing fence |
| `BINANCE_API_KEY` / `SECRET` | blank | Binance REST API credentials (live mode only) |
| `GEMINI_API_KEY` | blank | Google Gemini key (falls back cleanly to static `T3g` weights if empty) |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Primary committee model (with automatic model failover) |
| `SMTP_HOST` / `SMTP_PORT` | `smtp.qq.com` / `465` | SMTP SSL server for email alerts |
| `SMTP_USER` / `SMTP_PASSWORD` / `ALERT_EMAIL_TO` | — | Sender account, SMTP auth token, and recipient email |
| `EMAIL_NOTIFY_ENABLED` | `true` | Enable/disable email alerts |
| `FUT_ENTRY_MODE` | `atr_pullback` | Option A: `±1.0×ATR` Maker pullback limit entries |
| `FUT_PULLBACK_ATR_MULT` | `1.0` | Pullback offset in ATR multiples |
| `FUT_PULLBACK_TTL_SEC` | `86400` | Pending pullback limit order lifetime (24h default) |

---

## 3. Strategy Overview & Risk Rails

### 3.1 14-Coin Universe & 3-Sleeve Allocation (`T3g`: 10% / 75% / 15%)
Universe (`config.py`): `BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, SUI, ZEC, PAXG, XLM, FIL`.

1. **`DEFENSE_POOL` (10%)**: Slow `EMA300` Spot Trend (`5.0×ATR` trailing stop) + opportunistic `FUNDING_ARB`.
2. **`FUTURES_TREND` (75%)**: Bi-directional 4H trend sleeve (`3` slots max, up to `2.0x` bucket exposure):
   - Hangs **Option-A `±1.0×ATR` Pullback Maker Limit** orders (`24h` TTL, strict 3-slot first-come-first-served);
   - Immediately attaches Binance native `STOP_MARKET` protection upon fill;
   - `TP1 (6.0×ATR)` closes `50%` and shifts stop toward breakeven + `3.2×ATR` trailing;
   - Exits stagnant trades after `36` 4H bars (`6` days) if favorable progress `< 1.2×ATR`.
3. **`RANGE_GRID` (15%)**: Mean-reversion grid (`2` slots max) with trend guard & Maker limit entry (`12h` TTL).

### 3.2 AI Risk Committee & Guardrails (`risk_guardian.py`)
- **Directional News Analysis**: Evaluates whether breaking news is bullish, bearish, or an exchange/depeg failure relative to existing positions (e.g., bearish macro headlines align with existing `SHORT`s and will not blindly flatten trend-aligned shorts).
- **Rebalance Pending-Order Trimming & TTL Inheritance**: When weights are reduced (e.g., entering `DEFENSIVE`), oversized or excess pending limit orders are canceled (`REBALANCE_TRIM`) **before** wallet rebalancing/transfers. Re-placing the same coin & side under the smaller allocation **preserves the original remaining TTL** instead of resetting to 24h.
- **Hard Circuit Breakers & 5-Minute Stop Audit**: Soft scale-down at `-12%` drawdown, full flatten + cooldown at `-18%`, gross leverage capped at `1.60x`, plus automated 5-minute Binance stop/TP auditing and repair.

---

## 4. Running the System

### 4.1 Run Offline Test Suite (72 Tests)
```powershell
python -m unittest test_engine test_step2 test_notify_recovery test_wallet_totals -v
```

### 4.2 Start the Web Dashboard & Trading Daemon
```powershell
# Standard 30s polling server on http://127.0.0.1:8765
python dashboard_server.py --port 8765 --interval 30

# Auto-arm live engine on startup (when valid live keys & LIVE_CONFIRM exist in .env)
python dashboard_server.py --host 0.0.0.0 --port 8765 --interval 30 --auto-live
```

### 4.3 Windows Watchdog & Boot Autostart
`run_watchdog.ps1` uses a OS Mutex (`Local\AiCryptoLabWatchdog_8765`) to prevent duplicate instances and auto-restarts `dashboard_server.py` on crash:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File ".\run_watchdog.ps1" -AutoLive
```
To auto-start silently on Windows login, place a `.vbs` launcher inside `shell:startup`:
```vbscript
CreateObject("WScript.Shell").Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""PATH_TO_REPO\run_watchdog.ps1"" -AutoLive", 0, False
```

### 4.4 CLI Utilities
```powershell
# Non-destructive Binance connectivity, mode & balance check
python live_runner.py --check-live

# Print current Paper/Live arena state
python live_runner.py --status

# Serve UI from cached state without external network requests
python dashboard_server.py --offline-smoke --port 8765
```

---

## 5. Email Notifications & Bandwidth Optimization

- **Focused Email Policy**: Emails are sent **ONLY** for:
  1. **Service Health**: system errors (deduplicated/cooldown-throttled), recovery notices, and the `21:00 BJT` daily heartbeat digest;
  2. **Live Group-C Executions**: actual position **opens** (`【实盘开仓】`) and **closes** (`【实盘结单】`) — unfilled pending orders, paper trades, and breaking crypto news/whale alerts do not spam your inbox.
- **Low-Traffic Mode**: `30s` polling interval, 1s UI turbo poll disabled (`ui_turbo_active=false`), `gzip/deflate` HTTP compression, symbol-scoped Spot ticker requests, `120s`-throttled `24hr` tickers, batched `GET /fapi/v1/openOrders` checks when `>= 2` pending orders exist, and `180s` `IntelMonitor` using `ETag` RSS caching and `eth_getLogs` without full EVM block downloads.

---

## 6. Historical Backtesting & 3-Year Validation

```powershell
# Download 3 years of 4H klines & funding history
python data_fetcher.py --days 1100 --dir data/3yr

# Run V2.1 540-day backtest -> reports/backtest_report_v2.md
python run_backtest.py

# Run 3-year In-Sample / Out-of-Sample / Unseen-6 validation -> reports/strategy_validation_3yr.md
python validate_v2.py
```

---

## 7. Emergency Stop & Troubleshooting

- **Emergency Flatten / Kill Switch**: Click **Emergency Stop** in the dashboard, run `python live_runner.py --flatten`, or create an empty file at `state/KILL_SWITCH` (remove the file to re-enable new entries).
- **Binance `-1021 Timestamp` errors**: Sync Windows system time; the client also auto-resyncs exchange server offset on `-1021`.
- **SMTP Authentication Errors**: Use your email provider's app-specific SMTP authorization token rather than your login password.
