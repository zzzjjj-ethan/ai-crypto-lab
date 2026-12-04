# AI Crypto Lab (V2.1 · T3g Quant + AI Risk Committee)

[English Manual](docs/USER_MANUAL_EN.md) | [中文使用说明](docs/USER_MANUAL_ZH.md)

> Pure-stdlib Python 3.12+ cryptocurrency quantitative trading framework for **Binance Spot & USDT-M Futures**, combining deterministic multi-sleeve trend/grid execution (`T3g`) with a guardrailed **Gemini AI Investment Committee**, real-time **Wall Street Web Dashboard**, **on-chain / news intelligence monitor**, and **exchange-native stop/TP auditing**.

> [!CAUTION]
> **Security First Before Pushing to GitHub**:
> Your API keys, SMTP passwords, runtime positions, and logs live in `.env`, `state/`, `logs/`, `data/`, and `reports/live_dashboard.md`. All of these are excluded in `.gitignore`. **Never** delete or bypass `.gitignore`, and **never** commit `.env`!

---

## Core Architecture / 核心架构

- **3-Sleeve V2.1 (`T3g`: 10% Defense / 75% Futures Trend / 15% Range Grid)** across 14 liquid Binance pairs (`BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK, SUI, ZEC, PAXG, XLM, FIL`):
  - **`DEFENSE_POOL` (10%)**: Slow `EMA300` Spot Trend (`SPOT_CORE`) + opportunistic `FUNDING_ARB`.
  - **`FUTURES_TREND` (75%)**: Bi-directional 4H trend engine (up to `3` slots, `2.0x` max open exposure), **Option-A `±1.0×ATR` Pullback Maker Limit** entry (`24h` TTL), `TP1 (6.0×ATR)` 50% partial lock + breakeven trailing stop, `36`-bar stagnation exit.
  - **`RANGE_GRID` (15%)**: Counter-trend mean-reversion grid with BTC/asset trend guard & Maker limit entry (`12h` TTL).
- **Hard-Coded Risk Guardian (`risk_guardian.py`)**: Clamps AI weights into safe bounds, caps gross futures leverage (`1.60x`), enforces `-12%` soft / `-18%` hard drawdown circuit breakers, trims oversized pending orders on weight cuts while preserving remaining order TTL, and checks `state/KILL_SWITCH`.
- **Dual-Mode Shadow Arena (`shadow_arena.py`)**: Runs **Paper** and **Live** side by side, comparing **Group C (`V2.1 + Gemini`)** against **Group A (`50/50 BTC Buy & Hold`)** and **Group B (`Pure Code V2.1`)**.
- **Real-Time Watchdog & Dashboard (`dashboard_server.py`, `dashboard/index.html`)**: `30s` real-time strategy loop, `127.0.0.1:8765` live UI, automatic Binance wallet reconciliation, 5-minute exchange protective order (`STOP_MARKET` / `LIMIT`) audit & auto-repair, and automatic Spot↔Futures USDT sync.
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
| `test_*.py` | 72 offline unit & integration tests | 72 项全离线单测与集成回归测试 |
| `docs/USER_MANUAL_*.md` | Step-by-step English & Chinese user manuals | 中英文详细操作与部署使用说明 |

---

## Quick Start / 快速上手

**Requirements / 环境要求**: Python `3.12+` (zero third-party `pip` dependencies required).

```powershell
# 1. Configure local environment (NEVER commit `.env`)
Copy-Item .env.example .env

# 2. Verify all 72 offline tests pass
python -m unittest test_engine test_step2 test_notify_recovery test_wallet_totals -v

# 3. Run paper mode & open local Web Dashboard (http://127.0.0.1:8765)
python dashboard_server.py --port 8765 --interval 30

# 4. Run 3-year historical backtest / validation (optional: fetch data first)
python data_fetcher.py --days 1100 --dir data/3yr
python validate_v2.py
```

For full live-trading setup, Binance API permissions, Windows Startup autostart, and troubleshooting:
- English: **[docs/USER_MANUAL_EN.md](docs/USER_MANUAL_EN.md)**
- 中文: **[docs/USER_MANUAL_ZH.md](docs/USER_MANUAL_ZH.md)**
