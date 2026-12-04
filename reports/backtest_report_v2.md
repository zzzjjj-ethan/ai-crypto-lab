# AI Crypto Lab V2 — 4-Sleeve Multi-Instrument Backtest Report

- **Window**: `2025-07-26` -> `2026-11-28` (2940 x 4H bars, ~490 days)
- **Primary Capital**: `140.00 USDT` (~1,000 RMB) + `1,000.00 USDT` scale check
- **Universe (10 Coins)**: `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT, LINKUSDT, SUIUSDT`
- **Friction**: Spot `0.10%` taker + `0.05%` slip; Perp `0.05%` taker + `0.05%` slip (`0.02%` maker limit TP only in Range/Grid); exact 8H funding cashflows; real Binance `MIN_NOTIONAL`

## 1. Overall Strategy Comparison

| Strategy | Init (U) | Final (U) | Total Ret | CAGR | Avg Mo | Sharpe | Max DD | Calmar | Trades (/Mo) | Win Rate | Fees (U) | Net Funding (U) | CB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A1** (50% BTC + 50% USDT) | 140 | 104.95 | -25.04% | -19.32% | -1.56% | -1.20 | -28.16% | -0.69 | 1 (0.1/mo) | 0.0% | 0.07 | +0.00 | 0 |
| **A2** (100% BTC Hold) | 140 | 69.90 | -50.07% | -40.40% | -3.25% | -1.04 | -54.76% | -0.74 | 1 (0.1/mo) | 0.0% | 0.14 | +0.00 | 0 |
| **V1-B2** (V1 Spot Active + Pullback) | 140 | 109.23 | -21.98% | -16.88% | -1.31% | -0.67 | -35.70% | -0.47 | 343 (20.2/mo) | 29.7% | 15.80 | +0.00 | 6 |
| **V2-S1** (Spot Core Standalone) | 140 | 143.41 | +2.44% | +1.81% | +0.27% | 0.20 | -27.44% | 0.07 | 65 (3.8/mo) | 36.9% | 8.83 | +0.00 | 0 |
| **V2-S2** (Bidir Futures Trend Standalone) | 140 | 259.50 | +85.36% | +58.38% | +4.44% | 1.13 | -33.78% | 1.73 | 174 (10.2/mo) | 41.4% | 20.26 | -3.22 | 0 |
| **V2-S3** (Regime Range Grid Standalone) | 140 | 161.36 | +15.26% | +11.16% | +0.89% | 0.92 | -10.81% | 1.03 | 38 (2.2/mo) | 57.9% | 2.29 | +0.40 | 0 |
| **V2-S4** (Funding Arb + Cash Standalone) | 140 | 140.00 | +0.00% | +0.00% | +0.00% | 0.00 | +0.00% | 0.00 | 0 (0.0/mo) | 0.0% | 0.00 | +0.00 | 0 |
| **V2-PORT-140** (4-Sleeve Portfolio (140U)) | 140 | 188.43 | +34.59% | +24.78% | +1.89% | 1.03 | -15.08% | 1.64 | 277 (16.3/mo) | 42.6% | 9.55 | -1.06 | 0 |
| **V2-PORT-1000** (4-Sleeve Portfolio (1000U)) | 1000 | 1341.92 | +34.19% | +24.50% | +1.87% | 1.02 | -15.17% | 1.62 | 277 (16.3/mo) | 42.6% | 68.10 | -7.58 | 0 |

## 2. Month-by-Month Returns (Target Anchor: >= +3.00%/mo)

| Month | A1 | A2 | V1-B2 | V2-S2 | V2-S3 | V2-PORT-140 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2025-07` | -1.04% | -2.09% | -3.85% | +1.28% | +0.00% | +0.20% |
| `2025-08` | -3.21% | -6.49% | +4.16% * | -6.05% | +0.00% | -2.21% |
| `2025-09` | +2.56% | +5.36% * | -3.82% | +8.14% * | -2.19% | +4.35% * |
| `2025-10` | -1.91% | -3.89% | -2.41% | +19.98% * | -4.32% | +7.60% * |
| `2025-11` | -8.44% | -17.56% | -0.49% | +17.81% * | +0.00% | +7.92% * |
| `2025-12` | -1.30% | -3.00% | -9.07% | -0.79% | +3.27% * | +0.53% |
| `2026-01` | -4.32% | -10.16% | -1.90% | +21.68% * | -0.09% | +8.87% * |
| `2026-02` | -5.97% | -14.94% | -1.65% | +6.71% * | +2.71% | +4.01% * |
| `2026-03` | +0.71% | +1.96% | -5.10% | -3.88% | +3.54% * | -1.63% |
| `2026-04` | +4.32% * | +11.81% * | -5.24% | -7.95% | +3.66% * | -2.60% |
| `2026-05` | -1.37% | -3.50% | -2.14% | +0.05% | +3.32% * | +0.39% |
| `2026-06` | -7.83% | -20.43% | +0.00% | +22.41% * | -5.88% | +8.64% * |
| `2026-07` | +2.41% | +7.27% * | +0.00% | -22.74% | +4.05% * | -9.00% |
| `2026-08` | +8.66% * | +24.95% * | +4.45% * | +15.86% * | -2.11% | +5.81% * |
| `2026-09` | +2.56% | +6.42% * | +13.77% * | -3.88% | +5.98% * | -0.97% |
| `2026-10` | -2.99% | -7.22% | -8.96% | -4.88% | -1.19% | -3.50% |
| `2026-11` | -9.42% | -23.79% | +0.00% | +11.68% * | +4.39% * | +3.65% * |

### Monthly Hit-Rate & Tail Comparison

| Strategy | Months >= +3% | Positive Months | Best Month | Worst Month |
| :--- | ---: | ---: | ---: | ---: |
| **A1** | 2/17 | 6/17 | +8.66% | -9.42% |
| **A2** | 5/17 | 6/17 | +24.95% | -23.79% |
| **V1-B2** | 3/17 | 3/17 | +13.77% | -9.07% |
| **V2-S2** | 8/17 | 10/17 | +22.41% | -22.74% |
| **V2-S3** | 7/17 | 8/17 | +5.98% | -5.88% |
| **V2-PORT-140** | 8/17 | 11/17 | +8.87% | -9.00% |

## 3. Goal Decomposition vs Realized Sleeve Contribution (`V2-PORT-140`)

| Sleeve | Weight | Instrument | Design Role / Target | Init Alloc (U) | Realized Net PnL (U) | Ret on Sleeve | Trades (L/S) | Win Rate | Fees (U) | Funding Net (U) |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SPOT_CORE** | 20% | Spot (BTC/ETH/BNB) | +0.30%/mo (Defense) | 28.00 | -1.25 | -4.45% | 65 | 36.9% | 2.06 | +0.00 |
| **FUTURES_TREND** | 45% | USDT-M Perp (Bidir) | +2.00%/mo (Main Engine) | 63.00 | +43.20 | +68.57% | 174 (69L/105S) | 41.4% | 6.83 | -1.16 |
| **RANGE_GRID** | 25% | USDT-M Perp (Range/Grid) | +0.60%/mo (Chop Patch) | 35.00 | +6.48 | +18.50% | 38 (13L/25S) | 57.9% | 0.65 | +0.10 |
| **FUNDING_ARB** | 10% | Spot+1xPerp (Delta-Neutral) | +0.10%/mo (Carry/Buffer) | 14.00 | -0.00 | -0.00% | 0 | 0.0% | 0.00 | +0.00 |
| **TOTAL PORTFOLIO** | **100%** | **Multi-Instrument** | **+3.00%/mo Anchor** | **140.00** | **+48.43** | **+34.59%** | **277** | **42.6%** | **9.55** | **-1.06** |

## 4. Small-Capital Fidelity (`140 USDT` vs `1,000 USDT`)

- `V2-PORT-140`: Final `188.43 USDT` (+34.59%), Sharpe `1.03`, MaxDD `-15.08%`, Trades `277`
- `V2-PORT-1000`: Final `1341.92 USDT` (+34.19%), Sharpe `1.02`, MaxDD `-15.17%`, Trades `277`
- **Return Divergence (140 vs 1,000)**: `+0.40 pct pts`

## 5. Per-Coin Attribution (`V2-PORT-140`, Ex-Funding Trade PnL)

| Symbol | Total Trades | Total Trade PnL (U) | Long Trades | Long PnL (U) | Short Trades | Short PnL (U) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ADAUSDT | 17 | +26.89 | 3 | -0.13 | 14 | +27.02 |
| LINKUSDT | 20 | +13.21 | 13 | -0.67 | 7 | +13.89 |
| BNBUSDT | 42 | +12.60 | 32 | +12.18 | 10 | +0.42 |
| ETHUSDT | 51 | +9.13 | 34 | -10.24 | 17 | +19.38 |
| SUIUSDT | 24 | +8.12 | 7 | +1.98 | 17 | +6.14 |
| AVAXUSDT | 24 | +1.41 | 6 | -0.82 | 18 | +2.22 |
| BTCUSDT | 24 | -2.76 | 24 | -2.76 | 0 | +0.00 |
| DOGEUSDT | 17 | -3.98 | 4 | +8.51 | 13 | -12.49 |
| SOLUSDT | 31 | -5.99 | 18 | -3.04 | 13 | -2.94 |
| XRPUSDT | 27 | -9.15 | 6 | -1.85 | 21 | -7.29 |

## 6. Step 2 AI Investment Committee Hooks

Instead of letting an LLM bypass math and chase candles, the Step 2 AI layer will output structured JSON every 4H/24H (plus volatility-spike triggers) to modulate only these bounded levers:
1. **Dynamic Sleeve Weights (`w_spot, w_fut, w_grid, w_arb`)**: Shift capital between trend, range-grid, and cash/arb based on macro & narrative regime.
2. **Macro Regime Override**: Force defensive bias (`RISK_OFF` / halt new longs or grid fades) ahead of FOMC/CPI or exchange/regulatory shocks.
3. **Event Coin Blacklist**: Exclude coins facing token-unlock dumps, hacks, or delisting rumors before technicals break.
4. **Hard-Coded Safety Rails (AI Cannot Override)**: Intrabar ATR stop-losses, `MIN_NOTIONAL` checks, max sleeve leverage, and `-12% / -18%` portfolio drawdown circuit breakers.
