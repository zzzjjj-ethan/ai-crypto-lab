"""3-year multi-cycle validation & anti-overfitting audit for V2 4-sleeve portfolio."""

from __future__ import annotations

import math
import statistics
import sys
from datetime import datetime, timezone
from typing import Any

from config import (
    DATA_3YR_DIR,
    INITIAL_CAPITAL_USDT,
    REPORTS_DIR,
    SYMBOLS,
    VALIDATION_LOOKBACK_DAYS,
    VALIDATION_UNSEEN_SYMBOLS,
)
from data_fetcher import ensure_data
from indicators import max_drawdown
from portfolio_v2 import (
    DEFAULT_SLEEVE_WEIGHTS,
    FUNDING_ARB_UNIVERSE,
    FUTURES_TREND_UNIVERSE,
    RANGE_GRID_UNIVERSE,
    SLEEVE_NAMES,
    SPOT_CORE_UNIVERSE,
    V2BacktestResult,
    V2Params,
    run_sleeve_funding_arb,
    run_sleeve_futures_trend,
    run_sleeve_range_grid,
    run_sleeve_spot_core,
    run_v2_portfolio,
)
from strategies import BacktestResult, run_buy_and_hold


def align_symbols(
    klines_map: dict[str, list[dict[str, Any]]],
    symbols: list[str],
) -> tuple[list[int], dict[str, dict[str, list[float]]]]:
    """Intersect 4H timestamps across requested symbol list."""
    ts_sets = [set(k["open_time"] for k in klines_map[sym]) for sym in symbols]
    common_ts = sorted(set.intersection(*ts_sets))
    if len(common_ts) < 1000:
        raise RuntimeError(f"Too few aligned timestamps ({len(common_ts)}) for {symbols}")
    aligned: dict[str, dict[str, list[float]]] = {}
    for sym in symbols:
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


def _yearly_stats(timestamps: list[int], equity_curve: list[float]) -> dict[str, tuple[float, float]]:
    """Return {YYYY: (year_return, year_max_dd)} from aligned bar equity curve."""
    by_year: dict[str, list[float]] = {}
    last_eq_prev_year: dict[str, float] = {}
    prev_y: str | None = None
    prev_eq = equity_curve[0]
    for ts, eq in zip(timestamps, equity_curve):
        y = datetime.fromtimestamp(ts / 1000, tz=timezone.utc).strftime("%Y")
        if y not in by_year:
            by_year[y] = []
            last_eq_prev_year[y] = prev_eq
        by_year[y].append(eq)
        prev_y = y
        prev_eq = eq

    out: dict[str, tuple[float, float]] = {}
    for y in sorted(by_year):
        base = last_eq_prev_year[y]
        end = by_year[y][-1]
        ret = (end / base) - 1.0 if base > 0 else 0.0
        mdd = max_drawdown(by_year[y])
        out[y] = (ret, mdd)
    return out


def _daily_returns(curve: list[float], step: int = 6) -> list[float]:
    """Sample bar equity every `step` bars (24h) and compute simple returns."""
    pts = curve[::step]
    if len(pts) < 3:
        return []
    return [(pts[i] / pts[i - 1]) - 1.0 if pts[i - 1] > 0 else 0.0 for i in range(1, len(pts))]


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    xs, ys = xs[:n], ys[:n]
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0
    return num / (dx * dy)


def _universe_without(dropped: set[str]) -> V2Params:
    return V2Params(
        spot_universe=tuple(s for s in SPOT_CORE_UNIVERSE if s not in dropped),
        fut_universe=tuple(s for s in FUTURES_TREND_UNIVERSE if s not in dropped),
        grid_universe=tuple(s for s in RANGE_GRID_UNIVERSE if s not in dropped),
        arb_universe=tuple(s for s in FUNDING_ARB_UNIVERSE if s not in dropped),
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    all_16 = list(SYMBOLS) + list(VALIDATION_UNSEEN_SYMBOLS)
    klines_map, funding_map = ensure_data(
        symbols=all_16,
        lookback_days=VALIDATION_LOOKBACK_DAYS,
        data_dir=DATA_3YR_DIR,
    )

    ts_10, aligned_10 = align_symbols(klines_map, SYMBOLS)
    funding_10 = {
        sym: [(x["funding_time"], x["funding_rate"]) for x in funding_map[sym]]
        for sym in SYMBOLS
    }
    start_bar = 300

    # --- Suite 1: 3-Year Full Cycle ---
    res_a1 = run_buy_and_hold(ts_10, aligned_10["BTCUSDT"]["close"], start_bar, 0.50, "A1", "50% BTC + 50% USDT")
    res_a2 = run_buy_and_hold(ts_10, aligned_10["BTCUSDT"]["close"], start_bar, 1.00, "A2", "100% BTC Hold")
    res_s1 = run_sleeve_spot_core(ts_10, aligned_10, funding_10, start_bar, INITIAL_CAPITAL_USDT)
    res_s2 = run_sleeve_futures_trend(ts_10, aligned_10, funding_10, start_bar, INITIAL_CAPITAL_USDT)
    res_s3 = run_sleeve_range_grid(ts_10, aligned_10, funding_10, start_bar, INITIAL_CAPITAL_USDT)
    res_s4 = run_sleeve_funding_arb(ts_10, aligned_10, funding_10, start_bar, INITIAL_CAPITAL_USDT)
    port_140 = run_v2_portfolio(
        ts_10, aligned_10, funding_10, DEFAULT_SLEEVE_WEIGHTS, start_bar, INITIAL_CAPITAL_USDT,
        name="V2-PORT-140", label="4-Sleeve Portfolio (140U)",
    )
    port_1000 = run_v2_portfolio(
        ts_10, aligned_10, funding_10, DEFAULT_SLEEVE_WEIGHTS, start_bar, 1000.0,
        name="V2-PORT-1000", label="4-Sleeve Portfolio (1000U)",
    )
    suite1: list[BacktestResult | V2BacktestResult] = [
        res_a1, res_a2, res_s1, res_s2, res_s3, res_s4, port_140, port_1000
    ]

    # --- Suite 2: 4x4 Sleeve + BTC Correlation Matrix (on standalone daily returns) ---
    ret_series = {
        "SPOT_CORE": _daily_returns(res_s1.equity_curve),
        "FUTURES_TREND": _daily_returns(res_s2.equity_curve),
        "RANGE_GRID": _daily_returns(res_s3.equity_curve),
        "FUNDING_ARB": _daily_returns(res_s4.equity_curve),
        "BTC_HOLD": _daily_returns(res_a2.equity_curve),
    }

    # --- Suite 3: Parameter Sensitivity (+/- 20%) ---
    sens_configs: list[tuple[str, dict[str, float] | None, V2Params]] = [
        ("V2-Default", None, V2Params()),
        ("Tighter Stops (-20%)", None, V2Params(spot_atr_mult=3.0, fut_init_atr=2.4, fut_trail_atr=2.56, grid_atr_stop=1.6)),
        ("Wider Stops (+20%)", None, V2Params(spot_atr_mult=4.56, fut_init_atr=3.6, fut_trail_atr=3.84, grid_atr_stop=2.4)),
        ("Stricter Entry (+20%)", None, V2Params(fut_adx_min=21.6, fut_ret14_min=0.048, grid_btc_adx_max=22.0, grid_coin_adx_max=18.0)),
        ("Looser Entry (-20%)", None, V2Params(fut_adx_min=14.4, fut_ret14_min=0.032, grid_btc_adx_max=30.0, grid_coin_adx_max=26.0)),
        ("Slower Rebal (48h)", None, V2Params(fut_rebal_bars=12)),
        ("Conservative Wts (30/35/25/10)", {"SPOT_CORE": 0.30, "FUTURES_TREND": 0.35, "RANGE_GRID": 0.25, "FUNDING_ARB": 0.10}, V2Params()),
    ]
    sens_results = [
        run_v2_portfolio(ts_10, aligned_10, funding_10, w, start_bar, INITIAL_CAPITAL_USDT, name=lbl, label=lbl, params=prm)
        for lbl, w, prm in sens_configs
    ]

    # --- Suite 4: Coin Selection & Anti-Survivorship ---
    ranked_coins = sorted(
        [(port_140.coin_pnl.get(s, 0.0), s) for s in SYMBOLS if s != "BTCUSDT"],
        reverse=True,
    )
    top1 = ranked_coins[0][1]
    top2 = [ranked_coins[0][1], ranked_coins[1][1]]

    loo1_res = run_v2_portfolio(
        ts_10, aligned_10, funding_10, DEFAULT_SLEEVE_WEIGHTS, start_bar, INITIAL_CAPITAL_USDT,
        name=f"Leave-Top1 ({top1})", label="Drop #1 Contributor", params=_universe_without({top1}),
    )
    loo2_res = run_v2_portfolio(
        ts_10, aligned_10, funding_10, DEFAULT_SLEEVE_WEIGHTS, start_bar, INITIAL_CAPITAL_USDT,
        name=f"Leave-Top2 ({','.join(top2)})", label="Drop Top-2 Contributors", params=_universe_without(set(top2)),
    )

    unseen_with_btc = ["BTCUSDT"] + list(VALIDATION_UNSEEN_SYMBOLS)
    ts_unseen, aligned_unseen = align_symbols(klines_map, unseen_with_btc)
    funding_unseen = {
        sym: [(x["funding_time"], x["funding_rate"]) for x in funding_map[sym]]
        for sym in unseen_with_btc
    }
    unseen_params = V2Params(
        spot_universe=("BTCUSDT", "LTCUSDT", "UNIUSDT"),
        fut_universe=tuple(VALIDATION_UNSEEN_SYMBOLS),
        grid_universe=tuple(VALIDATION_UNSEEN_SYMBOLS),
        arb_universe=tuple(VALIDATION_UNSEEN_SYMBOLS),
    )
    unseen_res = run_v2_portfolio(
        ts_unseen, aligned_unseen, funding_unseen, DEFAULT_SLEEVE_WEIGHTS, start_bar, INITIAL_CAPITAL_USDT,
        name="Unseen-6-OOS", label="6 Unseen Coins (Zero Tuning)", params=unseen_params,
    )
    unseen_btc_a2 = run_buy_and_hold(
        ts_unseen, aligned_unseen["BTCUSDT"]["close"], start_bar, 1.00, "Unseen-BTC-A2", "100% BTC (Same Window)"
    )

    # --- Suite 5: Friction Stress Test ---
    stress_results = [
        run_v2_portfolio(
            ts_10, aligned_10, funding_10, DEFAULT_SLEEVE_WEIGHTS, start_bar, INITIAL_CAPITAL_USDT,
            name=f"Friction {mult:.1f}x", label=f"{mult:.1f}x Fees+Slip",
            params=V2Params(fee_multiplier=mult, slip_multiplier=mult),
        )
        for mult in (1.0, 1.5, 2.0)
    ]

    # --- Build Markdown Report ---
    lines: list[str] = []
    lines.append("# V2 Strategy 3-Year Multi-Cycle & Anti-Overfitting Validation Report")
    lines.append("")
    lines.append(
        f"- **3-Year Window (10 Primary Coins)**: `{_fmt_date(ts_10[start_bar])}` -> `{_fmt_date(ts_10[-1])}` "
        f"({len(ts_10) - start_bar} x 4H bars, ~{(len(ts_10) - start_bar) / 6:.0f} days)"
    )
    lines.append(f"- **Primary Capital**: `{INITIAL_CAPITAL_USDT:.2f} USDT` (~1,000 RMB) + `1,000.00 USDT` scale check")
    lines.append(f"- **Unseen 6-Coin OOS Window**: `{_fmt_date(ts_unseen[start_bar])}` -> `{_fmt_date(ts_unseen[-1])}` (`{', '.join(VALIDATION_UNSEEN_SYMBOLS)}`)")
    lines.append("")

    lines.append("## 1. 3-Year Full-Cycle Performance (Bull + Chop + Bear)")
    lines.append("")
    lines.append(
        "| Strategy | Init | Final (U) | Total Ret | CAGR | Avg Mo | Sharpe | Max DD | Calmar | Trades (/Mo) | Win Rate | Fees (U) | Net Fund (U) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in suite1:
        nf = r.net_funding_usdt if isinstance(r, V2BacktestResult) else 0.0
        lines.append(
            f"| **{r.name}** | {r.initial_capital:.0f} | {r.final_equity:.2f} | {_fmt_pct(r.total_return)} | "
            f"{_fmt_pct(r.cagr)} | {_fmt_pct(r.avg_monthly_return)} | {r.sharpe:.2f} | {_fmt_pct(r.max_dd)} | "
            f"{r.calmar:.2f} | {r.total_trades} ({r.trades_per_month:.1f}/mo) | {r.win_rate * 100:.1f}% | "
            f"{r.total_fees:.2f} | {nf:+.2f} |"
        )
    lines.append("")

    # Yearly breakdown
    lines.append("### Calendar Year Breakdown (`2024`, `2025`, `2026`)")
    lines.append("")
    yearly_targets = [res_a1, res_a2, res_s1, res_s2, res_s3, res_s4, port_140]
    years_all = sorted({y for r in yearly_targets for y in _yearly_stats(r.timestamps, r.equity_curve)})
    lines.append("| Strategy | " + " | ".join(f"{y} Ret (MDD)" for y in years_all) + " | Months >= +3% | Pos Months | Worst Mo |")
    lines.append("| :--- | " + " | ".join("---:" for _ in years_all) + " | ---: | ---: | ---: |")
    for r in yearly_targets:
        ymap = _yearly_stats(r.timestamps, r.equity_curve)
        ycells = []
        for y in years_all:
            if y in ymap:
                yr, ymdd = ymap[y]
                ycells.append(f"{_fmt_pct(yr)} ({_fmt_pct(ymdd)})")
            else:
                ycells.append("—")
        mvals = list(r.monthly_rets.values())
        ge3 = sum(1 for v in mvals if v >= 0.03)
        pos = sum(1 for v in mvals if v > 0.0)
        worst = min(mvals) if mvals else 0.0
        lines.append(f"| **{r.name}** | " + " | ".join(ycells) + f" | {ge3}/{len(mvals)} | {pos}/{len(mvals)} | {_fmt_pct(worst)} |")
    lines.append("")

    # 3-Year Sleeve Attribution
    lines.append("### 3-Year Sleeve Attribution (`V2-PORT-140`)")
    lines.append("")
    lines.append("| Sleeve | Weight | Init (U) | Net PnL (U) | Ret on Sleeve | Trades (L/S) | Win Rate | Fees (U) | Funding Net (U) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sname in SLEEVE_NAMES:
        ss = port_140.sleeve_summaries[sname]
        ls_str = f"{ss.trades} ({ss.long_trades}L/{ss.short_trades}S)" if sname in ("FUTURES_TREND", "RANGE_GRID") else f"{ss.trades}"
        lines.append(
            f"| **{sname}** | {ss.weight * 100:.0f}% | {ss.initial_capital:.2f} | {ss.net_pnl_usdt:+.2f} | "
            f"{_fmt_pct(ss.return_on_allocated)} | {ls_str} | {ss.win_rate * 100:.1f}% | {ss.fees_usdt:.2f} | {ss.funding_net_usdt:+.2f} |"
        )
    lines.append("")

    # Suite 2: Correlation Matrix
    lines.append("## 2. Daily Return Correlation Matrix (Diversification Proof)")
    lines.append("")
    keys = ["SPOT_CORE", "FUTURES_TREND", "RANGE_GRID", "FUNDING_ARB", "BTC_HOLD"]
    lines.append("| Sleeve | " + " | ".join(keys) + " |")
    lines.append("| :--- | " + " | ".join("---:" for _ in keys) + " |")
    for k1 in keys:
        row = [f"| **{k1}**"]
        for k2 in keys:
            c = _pearson(ret_series[k1], ret_series[k2])
            row.append(f"{c:+.3f}")
        lines.append(" | ".join(row) + " |")
    lines.append("")

    # Suite 3: Parameter Sensitivity
    lines.append("## 3. Parameter Sensitivity Sweep (+/- 20% Perturbation)")
    lines.append("")
    lines.append("| Config | Final (U) | Total Ret | CAGR | Sharpe | Max DD | Trades | Fees (U) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sens_results:
        lines.append(
            f"| **{r.name}** | {r.final_equity:.2f} | {_fmt_pct(r.total_return)} | {_fmt_pct(r.cagr)} | "
            f"{r.sharpe:.2f} | {_fmt_pct(r.max_dd)} | {r.total_trades} | {r.total_fees:.2f} |"
        )
    lines.append("")

    # Suite 4: Coin Selection & Anti-Survivorship
    lines.append("## 4. Coin Selection & Out-of-Sample Unseen Basket Audit")
    lines.append("")
    lines.append("| Test | Final (U) | Total Ret | CAGR | Avg Mo | Sharpe | Max DD | Trades |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in (port_140, loo1_res, loo2_res, unseen_res, unseen_btc_a2):
        lines.append(
            f"| **{r.name}** | {r.final_equity:.2f} | {_fmt_pct(r.total_return)} | {_fmt_pct(r.cagr)} | "
            f"{_fmt_pct(r.avg_monthly_return)} | {r.sharpe:.2f} | {_fmt_pct(r.max_dd)} | {r.total_trades} |"
        )
    lines.append("")

    # Per-coin attribution over 3 years
    lines.append("### 3-Year Per-Coin Trade PnL (`V2-PORT-140`, Ex-Funding)")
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

    # Suite 5: Friction Stress
    lines.append("## 5. Friction Stress Test (Fees & Slippage 1.0x / 1.5x / 2.0x)")
    lines.append("")
    lines.append("| Stress Level | Final (U) | Total Ret | CAGR | Sharpe | Max DD | Fees Paid (U) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in stress_results:
        lines.append(
            f"| **{r.name}** | {r.final_equity:.2f} | {_fmt_pct(r.total_return)} | {_fmt_pct(r.cagr)} | "
            f"{r.sharpe:.2f} | {_fmt_pct(r.max_dd)} | {r.total_fees:.2f} |"
        )
    lines.append("")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "strategy_validation_3yr.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== 3-Year V2 Validation Summary ===")
    print(f"Window: {_fmt_date(ts_10[start_bar])} -> {_fmt_date(ts_10[-1])} ({len(ts_10) - start_bar} bars)")
    for r in (res_a1, res_a2, port_140, port_1000, loo1_res, loo2_res, unseen_res, unseen_btc_a2):
        print(f"  {r.name:<28} Final={r.final_equity:>7.2f} Ret={_fmt_pct(r.total_return):>8} CAGR={_fmt_pct(r.cagr):>8} Sharpe={r.sharpe:>5.2f} MDD={_fmt_pct(r.max_dd):>8}")
    print(f"Full report written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
