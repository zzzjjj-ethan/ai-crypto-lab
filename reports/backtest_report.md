# 140 USDT (~1,000 RMB) 10-Coin Binance Historical Backtest Report

- **Window**: `2025-07-26` -> `2026-11-28` (2940 x 4H bars, ~490 days)
- **Initial Capital**: `140.00 USDT` (~1,000 RMB)
- **Universe (10 Coins)**: `BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT, LINKUSDT, SUIUSDT`
- **Friction**: Spot taker `0.10%/side`, Perp taker `0.05%/side`, Slippage `0.05%/side`, Binance `MIN_NOTIONAL` enforced (`>=10 USDT` spot, `10-100 USDT` perp)

## 1. Strategy Comparison Summary

| Strategy | Final Equity (USDT) | Total Return | Ann. Return (CAGR) | Avg Monthly | Sharpe | Max Drawdown | Trades (Trades/Mo) | Win Rate | Fees Paid (USDT) | CB Triggers |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A1** (50% BTC + 50% USDT) | 104.95 | -25.04% | -19.32% | -1.56% | -1.20 | -28.16% | 1 (0.1/mo) | 0.0% | 0.07 | 0 |
| **A2** (100% BTC Hold) | 69.90 | -50.07% | -40.40% | -3.25% | -1.04 | -54.76% | 1 (0.1/mo) | 0.0% | 0.14 | 0 |
| **B1** (Core-Satellite Balanced) | 93.42 | -33.27% | -26.03% | -2.30% | -1.36 | -43.51% | 203 (11.9/mo) | 30.0% | 13.44 | 6 |
| **B2** (Active Trend + Choppy Pullback) | 109.23 | -21.98% | -16.88% | -1.31% | -0.67 | -35.70% | 343 (20.2/mo) | 29.7% | 15.80 | 6 |

## 2. Month-by-Month Returns (Target Anchor: >= +3.00%/mo)

| Month | A1 | A2 | B1 | B2 |
| :--- | ---: | ---: | ---: | ---: |
| `2025-07` | -1.04% | -2.09% | +1.73% | -3.85% |
| `2025-08` | -3.21% | -6.49% | +2.10% | +4.16% * |
| `2025-09` | +2.56% | +5.36% * | -3.36% | -3.82% |
| `2025-10` | -1.91% | -3.89% | -1.80% | -2.41% |
| `2025-11` | -8.44% | -17.56% | -0.03% | -0.49% |
| `2025-12` | -1.30% | -3.00% | -4.02% | -9.07% |
| `2026-01` | -4.32% | -10.16% | -1.90% | -1.90% |
| `2026-02` | -5.97% | -14.94% | -2.92% | -1.65% |
| `2026-03` | +0.71% | +1.96% | -1.30% | -5.10% |
| `2026-04` | +4.32% * | +11.81% * | +0.70% | -5.24% |
| `2026-05` | -1.37% | -3.50% | -5.30% | -2.14% |
| `2026-06` | -7.83% | -20.43% | -0.22% | +0.00% |
| `2026-07` | +2.41% | +7.27% * | -7.45% | +0.00% |
| `2026-08` | +8.66% * | +24.95% * | -3.07% | +4.45% * |
| `2026-09` | +2.56% | +6.42% * | -2.22% | +13.77% * |
| `2026-10` | -2.99% | -7.22% | -9.94% | -8.96% |
| `2026-11` | -9.42% | -23.79% | +0.00% | +0.00% |

### Monthly Distribution Stats

| Strategy | Months >= +3% | Positive Months | Best Month | Worst Month |
| :--- | ---: | ---: | ---: | ---: |
| **A1** | 2/17 | 6/17 | +8.66% | -9.42% |
| **A2** | 5/17 | 6/17 | +24.95% | -23.79% |
| **B1** | 0/17 | 3/17 | +2.10% | -9.94% |
| **B2** | 3/17 | 3/17 | +13.77% | -9.07% |

## 3. Active Strategy Attribution (Per-Coin & Sleeves)

### B1: Core-Satellite Balanced
- **Regime Bars**: `RISK_ON=1014`, `CHOPPY=1131`, `RISK_OFF=795`
- **Funding Arb Sleeve**: `0` trades | Funding Collected=`+0.00 USDT` | Net Arb PnL (after spot+perp fees)=`+0.00 USDT`

| Symbol | Trades | Net PnL (USDT) |
| :--- | ---: | ---: |
| BNBUSDT | 43 | +5.28 |
| DOGEUSDT | 8 | +4.79 |
| ETHUSDT | 33 | +0.53 |
| ADAUSDT | 10 | -1.66 |
| XRPUSDT | 7 | -5.37 |
| SOLUSDT | 19 | -6.26 |
| BTCUSDT | 27 | -7.94 |
| AVAXUSDT | 18 | -11.26 |
| LINKUSDT | 24 | -11.26 |
| SUIUSDT | 14 | -13.45 |

### B2: Active Trend + Choppy Pullback
- **Regime Bars**: `RISK_ON=1014`, `CHOPPY=1131`, `RISK_OFF=795`
- **Funding Arb Sleeve**: `0` trades | Funding Collected=`+0.00 USDT` | Net Arb PnL (after spot+perp fees)=`+0.00 USDT`

| Symbol | Trades | Net PnL (USDT) |
| :--- | ---: | ---: |
| BNBUSDT | 58 | +5.58 |
| DOGEUSDT | 16 | +3.08 |
| SOLUSDT | 38 | +0.06 |
| SUIUSDT | 20 | -0.02 |
| AVAXUSDT | 33 | -1.05 |
| LINKUSDT | 37 | -2.35 |
| ADAUSDT | 21 | -3.21 |
| BTCUSDT | 47 | -8.30 |
| XRPUSDT | 18 | -10.00 |
| ETHUSDT | 55 | -14.56 |

## 4. Step 2 Readiness Notes (140 USDT Live + Parallel Shadow Arena)

- **Capital & MIN_NOTIONAL Fit**: At `140 USDT`, 2 concentrated directional slots (~40-60 USDT/slot) cleanly clear Binance `10 USDT` spot minimums, while Funding Arb can deploy `40-70 USDT` into non-BTC majors (`PERP_MIN_NOTIONAL <= 20 USDT`).
- **LLM Token Overhead Warning**: On a `140 USDT` live account, a `3%` monthly target is `4.20 USDT/month`. Keep LLM API spend well below `1-2 USDT/month` (e.g. 4H/daily regime committee + compact JSON context) so AI intelligence adds net alpha instead of eroding small capital.
