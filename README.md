# AI Crypto Lab (V2.3 · Strict-Causal Quant + Waterfall Breakout + XS L/S + Guarded AI Committee)

[English Manual](docs/USER_MANUAL_EN.md) | [中文使用说明](docs/USER_MANUAL_ZH.md)

> Pure-stdlib Python 3.12+ cryptocurrency quantitative trading framework for **Binance Spot & USDT-M Futures**, combining deterministic multi-sleeve trend/waterfall/market-neutral execution (`V2.3`: 6-phase strict-causal `+537.6%` / Sharpe `1.68` / MDD `-29.5%`) with a guardrailed **Gemini AI Investment Committee**, real-time **Wall Street Web Dashboard**, **on-chain / news intelligence monitor**, and **exchange-native stop/TP auditing**.

> [!CAUTION]
> **Security First Before Pushing to GitHub**:
> Your API keys, SMTP passwords, runtime positions, and logs live in `.env`, `state/`, `logs/`, `data/`, and `reports/live_dashboard.md`. All of these are excluded in `.gitignore`. **Never** delete or bypass `.gitignore`, and **never** commit `.env`!

---

## Core Architecture / 核心架构

- **3-Sleeve V2.3 (`15% Defense / 65% Futures Trend / 20% Market-Neutral XS L/S`)** across 14 liquid Binance pairs (`BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, SUI, ZEC, PAXG, XLM, FIL`):
  - **`DEFENSE_POOL` (15%)**: Slow `EMA300` Spot Trend (`SPOT_CORE`) + opportunistic `FUNDING_ARB`.
  - **`FUTURES_TREND` (65%)**: Bi-directional 4H trend engine (`3` slots, `1.65x` max open exposure with **Inverse-Vol Risk Parity** sizing), **`±0.70×ATR` Pullback Maker Limit** + **Donchian-20 Waterfall Immediate Breakout (`WATERFALL_BREAKOUT`)** + **`2.0×ATR` Drift-Cancel (`DRIFT_EXPIRED`)** + `REBALANCE_UPSIZE`, `TP1 (6.0×ATR)` 50% partial lock + breakeven trailing stop, `36`-bar stagnation exit.
  - **`RANGE_GRID` -> `XS_LS_V2` (20%)**: Market-neutral vol-parity Cross-Sectional L/S pair (blended 7d/14d relative strength, `[0.30, 0.70]` inverse-vol leg weights, `18`-bar hold, `3.0×ATR` stop; retires the bleeding classic RSI grid).
- **Modular Shared Core (`core/`)**:
  - `core/signals.py`: Single source of truth shared by both strict-causal backtester (`portfolio_v2.py`) and live engine (`shadow_arena.py`) — C1_EMA60_Floor stops, `0.70×ATR` pullback limits, `2.0×ATR` drift-cancel, Donchian-20 waterfall breakout detection, funding-crowding scoring, inverse-vol sizing, and vol-neutral `XS_LS_V2` pair selection.
  - `core/alpha_factors.py`: Binance Futures Open Interest, Taker Buy/Sell Volume Ratio, Global Account L/S Ratio & Top Trader Position L/S Ratio derivatives factor cache (`5m` TTL), squeeze-risk waterfall guard (`SHORT_SQUEEZE_RISK` / `LONG_SQUEEZE_RISK`), and deduplicated hourly local archiving (`data/derivatives/`).
  - `core/attribution.py`: Real-time **AI Alpha Scorecard** (Group-C vs Group-B delta, API cost drag, model health, override audit) & **Execution Microstructure** (Maker share, fee bps, Option-A distance-to-fill, C/B exposure parity).
  - `core/ws_feed.py`: Zero-dependency RFC 6455 WebSocket client streaming Binance USD-M Futures `<symbol>@bookTicker` & optional `listenKey` User Data Stream with graceful `REST_FALLBACK`.
- **Hard-Coded Risk Guardian, Auto-Compounding & AI Noise Control (`risk_guardian.py`, `intel_monitor.py`, `ai_committee.py`)**: Automatic profit compounding (`BOT_ALLOW_COMPOUNDING=true`) within strict `1.60x` gross futures leverage and `50%` single-order bounds, suppresses `ONCHAIN_WHALE` custodial routing noise from waking Gemini, enforces directional anti-false-flatten hard guards (blocks `RISK_OFF` flattening trend-aligned shorts on bearish news), applies `10%` weight hysteresis, `30m` wallet transfer cooldown + `6%` deadband, and `10m` per-model HTTP 429 backoff.
- **Dual-Mode Shadow Arena (`shadow_arena.py`)**: Runs **Paper** and **Live** side by side, comparing **Group C (`V2.3 + Gemini`)** against **Group A (`50/50 BTC Buy & Hold`)** and **Group B (`Pure Code V2.3`)**.
- **Real-Time Watchdog & Binance VIP Dashboard (`dashboard_server.py`, `dashboard/index.html`)**: `1s` WebSocket-backed live UI with Binance VIP dark matte-gold theme, clickable per-position/pending-order entry-logic drawers, 14-coin Derivatives Sentiment Radar, `30s` intrabar strategy scan (3-tick confirmation), automatic Binance wallet reconciliation, 5-minute exchange protective order (`STOP_MARKET` / `LIMIT`) audit & auto-repair, and automatic Spot↔Futures USDT sync.
- **Bandwidth-Optimized Networking (`binance_client.py`, `intel_monitor.py`)**: `gzip/deflate` HTTP compression, scoped Spot `?symbols=` queries, `120s` throttled `24hr` tickers, single batched `openOrders` status queries, `180s` RSS (`ETag`/`If-Modified-Since`) & `eth_getLogs` intelligence scanning.
- **Focused Email Alerts (`notifier.py`)**: Notifies **ONLY** on LIVE Group-C opens/closes, system health/recovery alerts, and 21:00 BJT daily heartbeats (breaking news & whale alerts stay on dashboard + AI risk wakeup only).

---

## Project Layout / 目录结构

| File / Directory | Description | 说明 |
|---|---|---|
| `config.py` | 14-coin universe, fee/slippage rates & constants | 14 币池配置与手续费/滑点参数 |
| `env_loader.py` / `.env.example` | Stdlib `.env` config loader & live double-gate | 本地环境变量读取与双确认安全锁 |
| `risk_guardian.py` | Hard leverage, weight & drawdown safety bounds | 杠杆、权重与熔断硬风控护栏 |
| `binance_client.py` | Pure-stdlib Binance Spot/Futures REST adapter | 零依赖币安现货/合约 REST 适配器 |
| `ai_committee.py` | Gemini Investment Committee + directional news analysis | Gemini AI 投委会研判模块 |
| `intel_monitor.py` & `macro_calendar.py` | On-chain whale logs, RSS news & US macro countdown | 链上日志、RSS 快讯与美国宏观日历监控 |
| `notifier.py` | QQ/SMTP email alerts (live open/close + system health) | SMTP 邮件通知（开平仓 + 服务健康/日报） |
| `shadow_arena.py` | Core V2.1 execution engine, trailing stops & rebalance | V2.1 核心执行引擎、移动止损与调仓 |
| `dashboard_server.py` & `dashboard/index.html` | HTTP server + real-time Bloomberg-style web terminal | 本地 Web 看板后端与实时监控页面 |
| `live_runner.py` & `run_watchdog.ps1` | CLI runner & Windows single-instance auto-restart watchdog | 命令行运行入口与 Windows 看门狗脚本 |
| `data_fetcher.py`, `run_backtest.py`, `validate_v2.py` | 3-year historical data fetcher & out-of-sample backtests | 3 年历史数据下载与多轮样本外回测 |
| `core/` | Shared signals, OI/Taker factors, AI/execution attribution & stdlib WebSocket | 共享信号内核、衍生品因子、AI/微结构归因与纯标准库 WebSocket |
| `validate_v22.py`, `validate_v23.py` | 3-year strict-causal 6-phase IS/OOS/Unseen-6/2x-friction & crash-capture validation suites | 3 年严格零前视 6 相位、样本内外、盲测、2x 摩擦与暴跌捕获验证套件 |
| `test_*.py` | 92 offline unit & integration tests (incl. adversarial zero-lookahead, derivatives & V2.3 tests) | 92 项全离线单测与集成回归测试（含零前视、衍生品与 V2.3 专项测试） |
| `docs/USER_MANUAL_*.md` | Step-by-step English & Chinese user manuals | 中英文详细操作与部署使用说明 |

---

## Quick Start / 快速上手

**Requirements / 环境要求**: Python `3.12+` (zero third-party `pip` dependencies required).

```powershell
# 1. Configure local environment (NEVER commit `.env`)
Copy-Item .env.example .env

# 2. Verify all 92 offline tests pass
python -m unittest test_engine test_step2 test_notify_recovery test_wallet_totals test_v22_upgrades test_v23_upgrades -v

# 3. Run paper mode & open local Web Dashboard (http://127.0.0.1:8765)
python dashboard_server.py --port 8765 --interval 30

# 4. Run 3-year historical backtest / validation (optional: fetch data first)
python data_fetcher.py --days 1100 --dir data/3yr
python validate_v2.py
```

For full live-trading setup, Binance API permissions, Windows Startup autostart, and troubleshooting:
- English: **[docs/USER_MANUAL_EN.md](docs/USER_MANUAL_EN.md)**
- 中文: **[docs/USER_MANUAL_ZH.md](docs/USER_MANUAL_ZH.md)**
