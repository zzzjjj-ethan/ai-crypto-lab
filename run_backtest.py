"""Run V1 + V2 10-coin historical backtest comparison and emit Markdown report."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from typing import Any

from config import INITIAL_CAPITAL_USDT, REPORTS_DIR, SYMBOLS
from data_fetcher import ensure_data
from portfolio_v2 import (
    DEFAULT_SLEEVE_WEIGHTS,
    SLEEVE_NAMES,
    V2BacktestResult,
    run_sleeve_funding_arb,
    run_sleeve_futures_trend,
    run_sleeve_range_grid,
    run_sleeve_spot_core,
    run_v2_portfolio,
)
from strategies import BacktestResult, StrategyConfig, run_buy_and_hold, run_core_satellite


def align_klines(
    klines_map: dict[str, list[dict[str, Any]]],
) -> tuple[list[int], dict[str, dict[str, list[float]]]]:
    """Intersect 4H timestamps across all 10 symbols cleanly."""
    ts_sets = [set(k["open_time"] for k in klines_map[sym]) for sym in SYMBOLS]
    common_ts = sorted(set.intersection(*ts_sets))
    if len(common_ts) < 400:
        raise RuntimeError(f"Too few aligned timestamps across all symbols: {len(common_ts)}")

    aligned: dict[str, dict[str, list[float]]] = {}
    for sym in SYMBOLS:
        by_ts = {k["open_time"]: k for k in klines_map[sym]}
        aligned[sym] = {
            "open": [by_ts[t]["open"] for t in common_ts],
            "high": [by_ts[t]["high"] for t in common_ts],
            "low": [by_ts[t]["low"] for t in common_ts],
            "close": [by_ts[t]["close"] for t in common_ts],
            "volume": [by_ts[t]["volume"] for t in common_ts],
        }
    return common_ts, aligned


def _fmt_pct(val: float) -> str:
    return f"{val * 100:+.2f}%"


def _fmt_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def render_v2_report(
    all_results: list[BacktestResult | V2BacktestResult],
    port_140: V2BacktestResult,
    port_1000: V2BacktestResult,
    start_ts: int,
    end_ts: int,
    n_bars: int,
) -> str:
    """Render comprehensive V2 multi-instrument report."""
    lines: list[str] = []
    lines.append("# AI Crypto Lab V2 — 4-Sleeve Multi-Instrument Backtest Report")
    lines.append("")
    lines.append(
        f"- **Window**: `{_fmt_date(start_ts)}` -> `{_fmt_date(end_ts)}` ({n_bars} x 4H bars, ~{n_bars / 6:.0f} days)"
    )
    lines.append(f"- **Primary Capital**: `{INITIAL_CAPITAL_USDT:.2f} USDT` (~1,000 RMB) + `1,000.00 USDT` scale check")
    lines.append(f"- **Universe (10 Coins)**: `{', '.join(SYMBOLS)}`")
    lines.append(
        "- **Friction**: Spot `0.10%` taker + `0.05%` slip; Perp `0.05%` taker + `0.05%` slip "
        "(`0.02%` maker limit TP only in Range/Grid); exact 8H funding cashflows; real Binance `MIN_NOTIONAL`"
    )
    lines.append("")

    # 1. Overall Comparison
    lines.append("## 1. Overall Strategy Comparison")
    lines.append("")
    lines.append(
        "| Strategy | Init (U) | Final (U) | Total Ret | CAGR | Avg Mo | Sharpe | Max DD | Calmar | Trades (/Mo) | Win Rate | Fees (U) | Net Funding (U) | CB |"
    )
    lines.append(
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in all_results:
        net_fund = r.net_funding_usdt if isinstance(r, V2BacktestResult) else r.arb_funding_pnl
        lines.append(
            f"| **{r.name}** ({r.label}) | {r.initial_capital:.0f} | {r.final_equity:.2f} | "
            f"{_fmt_pct(r.total_return)} | {_fmt_pct(r.cagr)} | {_fmt_pct(r.avg_monthly_return)} | "
            f"{r.sharpe:.2f} | {_fmt_pct(r.max_dd)} | {r.calmar:.2f} | {r.total_trades} ({r.trades_per_month:.1f}/mo) | "
            f"{r.win_rate * 100:.1f}% | {r.total_fees:.2f} | {net_fund:+.2f} | {r.cb_triggers} |"
        )
    lines.append("")

    # 2. Month-by-Month Returns
    monthly_cols = [r for r in all_results if r.name in ("A1", "A2", "V1-B2", "V2-S2", "V2-S3", "V2-PORT-140")]
    all_months = sorted({m for r in monthly_cols for m in r.monthly_rets})
    lines.append("## 2. Month-by-Month Returns (Target Anchor: >= +3.00%/mo)")
    lines.append("")
    lines.append("| Month | " + " | ".join(r.name for r in monthly_cols) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in monthly_cols) + " |")
    for m in all_months:
        row = [f"| `{m}`"]
        for r in monthly_cols:
            v = r.monthly_rets.get(m, 0.0)
            row.append(f"{_fmt_pct(v)}{' *' if v >= 0.03 else ''}")
        lines.append(" | ".join(row) + " |")
    lines.append("")

    lines.append("### Monthly Hit-Rate & Tail Comparison")
    lines.append("")
    lines.append("| Strategy | Months >= +3% | Positive Months | Best Month | Worst Month |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for r in monthly_cols:
        vals = list(r.monthly_rets.values())
        ge3 = sum(1 for v in vals if v >= 0.03)
        pos = sum(1 for v in vals if v > 0.0)
        lines.append(
            f"| **{r.name}** | {ge3}/{len(vals)} | {pos}/{len(vals)} | "
            f"{_fmt_pct(max(vals) if vals else 0.0)} | {_fmt_pct(min(vals) if vals else 0.0)} |"
        )
    lines.append("")

    # 3. Goal Decomposition vs Actual Realized Sleeve Contribution
    lines.append("## 3. Goal Decomposition vs Realized Sleeve Contribution (`V2-PORT-140`)")
    lines.append("")
    target_monthly_notes = {
        "SPOT_CORE": "+0.30%/mo (Defense)",
        "FUTURES_TREND": "+2.00%/mo (Main Engine)",
        "RANGE_GRID": "+0.60%/mo (Chop Patch)",
        "FUNDING_ARB": "+0.10%/mo (Carry/Buffer)",
    }
    lines.append(
        "| Sleeve | Weight | Instrument | Design Role / Target | Init Alloc (U) | Realized Net PnL (U) | "
        "Ret on Sleeve | Trades (L/S) | Win Rate | Fees (U) | Funding Net (U) |"
    )
    lines.append("| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    total_sleeve_pnl = 0.0
    for sname in SLEEVE_NAMES:
        ss = port_140.sleeve_summaries[sname]
        total_sleeve_pnl += ss.net_pnl_usdt
        ls_str = f"{ss.trades} ({ss.long_trades}L/{ss.short_trades}S)" if sname in ("FUTURES_TREND", "RANGE_GRID") else f"{ss.trades}"
        lines.append(
            f"| **{sname}** | {ss.weight * 100:.0f}% | {ss.instrument} | {target_monthly_notes[sname]} | "
            f"{ss.initial_capital:.2f} | {ss.net_pnl_usdt:+.2f} | {_fmt_pct(ss.return_on_allocated)} | "
            f"{ls_str} | {ss.win_rate * 100:.1f}% | {ss.fees_usdt:.2f} | {ss.funding_net_usdt:+.2f} |"
        )
    lines.append(
        f"| **TOTAL PORTFOLIO** | **100%** | **Multi-Instrument** | **+3.00%/mo Anchor** | "
        f"**{port_140.initial_capital:.2f}** | **{total_sleeve_pnl:+.2f}** | **{_fmt_pct(port_140.total_return)}** | "
        f"**{port_140.total_trades}** | **{port_140.win_rate * 100:.1f}%** | **{port_140.total_fees:.2f}** | **{port_140.net_funding_usdt:+.2f}** |"
    )
    lines.append("")

    # 4. Small-Capital MIN_NOTIONAL Fidelity Check
    lines.append("## 4. Small-Capital Fidelity (`140 USDT` vs `1,000 USDT`)")
    lines.append("")
    diff_ret = (port_140.total_return - port_1000.total_return) * 100
    lines.append(
        f"- `V2-PORT-140`: Final `{port_140.final_equity:.2f} USDT` ({_fmt_pct(port_140.total_return)}), "
        f"Sharpe `{port_140.sharpe:.2f}`, MaxDD `{_fmt_pct(port_140.max_dd)}`, Trades `{port_140.total_trades}`"
    )
    lines.append(
        f"- `V2-PORT-1000`: Final `{port_1000.final_equity:.2f} USDT` ({_fmt_pct(port_1000.total_return)}), "
        f"Sharpe `{port_1000.sharpe:.2f}`, MaxDD `{_fmt_pct(port_1000.max_dd)}`, Trades `{port_1000.total_trades}`"
    )
    lines.append(f"- **Return Divergence (140 vs 1,000)**: `{diff_ret:+.2f} pct pts`")
    lines.append("")

    # 5. Per-Coin Attribution (Long vs Short)
    lines.append("## 5. Per-Coin Attribution (`V2-PORT-140`, Ex-Funding Trade PnL)")
    lines.append("")
    lines.append("| Symbol | Total Trades | Total Trade PnL (U) | Long Trades | Long PnL (U) | Short Trades | Short PnL (U) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sym in sorted(SYMBOLS, key=lambda s: port_140.coin_pnl.get(s, 0.0), reverse=True):
        ls = port_140.coin_long_short.get(sym, {})
        lines.append(
            f"| {sym} | {port_140.coin_trades.get(sym, 0)} | {port_140.coin_pnl.get(sym, 0.0):+.2f} | "
            f"{int(ls.get('long_n', 0))} | {ls.get('long_pnl', 0.0):+.2f} | "
            f"{int(ls.get('short_n', 0))} | {ls.get('short_pnl', 0.0):+.2f} |"
        )
    lines.append("")

    # 6. Step 2 AI Integration Hooks
    lines.append("## 6. Step 2 AI Investment Committee Hooks")
    lines.append("")
    lines.append(
        "Instead of letting an LLM bypass math and chase candles, the Step 2 AI layer will output structured JSON "
        "every 4H/24H (plus volatility-spike triggers) to modulate only these bounded levers:"
    )
    lines.append("1. **Dynamic Sleeve Weights (`w_spot, w_fut, w_grid, w_arb`)**: Shift capital between trend, range-grid, and cash/arb based on macro & narrative regime.")
    lines.append("2. **Macro Regime Override**: Force defensive bias (`RISK_OFF` / halt new longs or grid fades) ahead of FOMC/CPI or exchange/regulatory shocks.")
    lines.append("3. **Event Coin Blacklist**: Exclude coins facing token-unlock dumps, hacks, or delisting rumors before technicals break.")
    lines.append("4. **Hard-Coded Safety Rails (AI Cannot Override)**: Intrabar ATR stop-losses, `MIN_NOTIONAL` checks, max sleeve leverage, and `-12% / -18%` portfolio drawdown circuit breakers.")
    return "\n".join(lines) + "\n"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    klines_map, funding_map = ensure_data()
    timestamps, aligned = align_klines(klines_map)
    funding_by_symbol = {
        sym: [(item["funding_time"], item["funding_rate"]) for item in funding_map[sym]]
        for sym in SYMBOLS
    }

    start_bar = 300
    res_a1 = run_buy_and_hold(timestamps, aligned["BTCUSDT"]["close"], start_bar, 0.50, "A1", "50% BTC + 50% USDT")
    res_a2 = run_buy_and_hold(timestamps, aligned["BTCUSDT"]["close"], start_bar, 1.00, "A2", "100% BTC Hold")
    v1_b2_cfg = StrategyConfig(
        name="V1-B2",
        label="V1 Spot Active + Pullback",
        max_slots=3,
        rebalance_bars=3,
        hysteresis_rank=4,
        risk_on_alloc=0.90,
        choppy_alloc=0.55,
        enable_funding_arb=True,
        enable_pullback=True,
    )
    res_v1_b2 = run_core_satellite(timestamps, aligned, funding_by_symbol, v1_b2_cfg, start_bar=start_bar)

    res_s1 = run_sleeve_spot_core(timestamps, aligned, funding_by_symbol, start_bar, INITIAL_CAPITAL_USDT)
    res_s2 = run_sleeve_futures_trend(timestamps, aligned, funding_by_symbol, start_bar, INITIAL_CAPITAL_USDT)
    res_s3 = run_sleeve_range_grid(timestamps, aligned, funding_by_symbol, start_bar, INITIAL_CAPITAL_USDT)
    res_s4 = run_sleeve_funding_arb(timestamps, aligned, funding_by_symbol, start_bar, INITIAL_CAPITAL_USDT)
    port_140 = run_v2_portfolio(
        timestamps, aligned, funding_by_symbol, DEFAULT_SLEEVE_WEIGHTS, start_bar, INITIAL_CAPITAL_USDT,
        name="V2-PORT-140", label="4-Sleeve Portfolio (140U)",
    )
    port_1000 = run_v2_portfolio(
        timestamps, aligned, funding_by_symbol, DEFAULT_SLEEVE_WEIGHTS, start_bar, 1000.0,
        name="V2-PORT-1000", label="4-Sleeve Portfolio (1000U)",
    )

    all_results: list[BacktestResult | V2BacktestResult] = [
        res_a1, res_a2, res_v1_b2, res_s1, res_s2, res_s3, res_s4, port_140, port_1000
    ]

    report_md = render_v2_report(
        all_results=all_results,
        port_140=port_140,
        port_1000=port_1000,
        start_ts=timestamps[start_bar],
        end_ts=timestamps[-1],
        n_bars=len(timestamps) - start_bar,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "backtest_report_v2.md"
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write(report_md)

    print("=== AI Crypto Lab V2 Backtest Summary ===")
    print(f"Window: {_fmt_date(timestamps[start_bar])} -> {_fmt_date(timestamps[-1])} ({len(timestamps) - start_bar} bars)")
    print(f"{'Name':<13} {'Init':>5} {'Final':>8} {'TotRet':>8} {'AvgMo':>7} {'Sharpe':>7} {'MaxDD':>8} {'Tr':>5} {'Fees':>7} {'Fund':>7}")
    for r in all_results:
        nf = r.net_funding_usdt if isinstance(r, V2BacktestResult) else r.arb_funding_pnl
        print(
            f"{r.name:<13} {r.initial_capital:>5.0f} {r.final_equity:>8.2f} {_fmt_pct(r.total_return):>8} "
            f"{_fmt_pct(r.avg_monthly_return):>7} {r.sharpe:>7.2f} {_fmt_pct(r.max_dd):>8} "
            f"{r.total_trades:>5} {r.total_fees:>7.2f} {nf:>+7.2f}"
        )
    print(f"Report written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
