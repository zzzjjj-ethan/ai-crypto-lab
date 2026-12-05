"""3-year IS / OOS / Unseen-6 & 2.0x friction ablation study for V2.2 Alpha upgrades on unified T3g engine."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DATA_3YR_DIR, REPORTS_DIR, SYMBOLS, VALIDATION_UNSEEN_SYMBOLS
from portfolio_v2 import (
    T3G_SLEEVE_WEIGHTS,
    V2Params,
    precompute_indicators,
    run_t3g_portfolio,
)
from validate_v2 import align_symbols


def load_local_3yr_dataset(symbols: list[str]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[tuple[int, float]]]]:
    klines_map: dict[str, list[dict[str, Any]]] = {}
    funding_map: dict[str, list[tuple[int, float]]] = {}
    for sym in symbols:
        kp = DATA_3YR_DIR / f"klines_{sym}_4h.json"
        fp = DATA_3YR_DIR / f"funding_{sym}.json"
        klines_map[sym] = json.loads(kp.read_text(encoding="utf-8"))
        raw_f = json.loads(fp.read_text(encoding="utf-8"))
        funding_map[sym] = [(int(r.get("funding_time", r.get("fundingTime", 0))), float(r.get("funding_rate", r.get("fundingRate", 0.0)))) for r in raw_f]
    return klines_map, funding_map


def slice_window(
    timestamps: list[int],
    aligned: dict[str, dict[str, list[float]]],
    start_idx: int,
    end_idx: int,
) -> tuple[list[int], dict[str, dict[str, list[float]]]]:
    ts_s = timestamps[start_idx:end_idx]
    al_s = {
        sym: {k: v[start_idx:end_idx] for k, v in d.items()}
        for sym, d in aligned.items()
    }
    return ts_s, al_s


def run_ablation_suite(initial_capital: float = 250.54) -> list[dict[str, Any]]:
    all_syms = list(dict.fromkeys(SYMBOLS + VALIDATION_UNSEEN_SYMBOLS))
    klines_map, funding_map = load_local_3yr_dataset(all_syms)

    ts_14, al_14 = align_symbols(klines_map, SYMBOLS)
    unseen_with_btc = ["BTCUSDT"] + list(VALIDATION_UNSEEN_SYMBOLS)
    ts_u6, al_u6 = align_symbols(klines_map, unseen_with_btc)

    # Split IS (first half after warmup) and OOS (second half, with 300-bar warmup prefix)
    split_bar = 300 + (len(ts_14) - 300) // 2
    ts_is, al_is = slice_window(ts_14, al_14, 0, split_bar)
    oos_prefix = max(0, split_bar - 300)
    ts_oos, al_oos = slice_window(ts_14, al_14, oos_prefix, len(ts_14))
    oos_start_bar = split_bar - oos_prefix

    ind_14 = precompute_indicators(al_14)
    ind_is = precompute_indicators(al_is)
    ind_oos = precompute_indicators(al_oos)
    ind_u6 = precompute_indicators(al_u6)

    configs: list[tuple[str, str, dict[str, Any]]] = [
        ("00_T3g_Baseline", "Unified T3g (10/75/15, Pos3, OptA+TP1+Stag36)", {}),
        ("01_CorrDedup_0.85", "+ Rolling Corr Dedup (<=0.85)", {"fut_corr_dedup_max": 0.85}),
        ("02_CorrDedup_0.78", "+ Rolling Corr Dedup (<=0.78)", {"fut_corr_dedup_max": 0.78}),
        ("03_VolParity", "+ Inverse-Vol Slot Sizing (Risk Parity)", {"fut_vol_parity": True}),
        ("04_FundingCrowd_0.35", "+ Funding Crowding Score (str=0.35, th=25%)", {"fut_funding_crowd_strength": 0.35, "fut_funding_crowd_thresh": 0.25}),
        ("05_FundingCrowd_0.60", "+ Funding Crowding Score (str=0.60, th=20%)", {"fut_funding_crowd_strength": 0.60, "fut_funding_crowd_thresh": 0.20}),
        ("06_XS_LS_Pair", "+ Cross-Sectional L/S Pair in Grid Sleeve", {"xs_ls_enabled": True, "xs_ls_notional_frac": 0.25, "xs_ls_min_spread": 0.14}),
        ("07_Corr0.85+Fund0.35", "Combo: Corr(<=0.85) + FundingCrowd(0.35)", {"fut_corr_dedup_max": 0.85, "fut_funding_crowd_strength": 0.35, "fut_funding_crowd_thresh": 0.25}),
        ("08_Corr0.85+VolParity", "Combo: Corr(<=0.85) + VolParity", {"fut_corr_dedup_max": 0.85, "fut_vol_parity": True}),
        ("09_Corr0.85+VolP+Fund", "Combo: Corr(<=0.85) + VolParity + FundCrowd", {"fut_corr_dedup_max": 0.85, "fut_vol_parity": True, "fut_funding_crowd_strength": 0.35, "fut_funding_crowd_thresh": 0.25}),
        ("10_Full_V22_With_XS", "Combo: Corr + VolParity + Fund + XS_LS", {"fut_corr_dedup_max": 0.85, "fut_vol_parity": True, "fut_funding_crowd_strength": 0.35, "xs_ls_enabled": True, "xs_ls_notional_frac": 0.25, "xs_ls_min_spread": 0.14}),
    ]

    u6_fut = tuple(VALIDATION_UNSEEN_SYMBOLS)
    u6_grid = tuple(VALIDATION_UNSEEN_SYMBOLS)
    u6_spot = ("BTCUSDT",) + tuple(VALIDATION_UNSEEN_SYMBOLS[:3])

    rows: list[dict[str, Any]] = []
    for name, desc, ov in configs:
        p_full = V2Params.t3g(**ov)
        r_full = run_t3g_portfolio(ts_14, al_14, funding_map, initial_capital=initial_capital, name=name, params=p_full, precomputed_ind=ind_14)
        r_is = run_t3g_portfolio(ts_is, al_is, funding_map, start_bar=300, initial_capital=initial_capital, name=name, params=p_full, precomputed_ind=ind_is)
        r_oos = run_t3g_portfolio(ts_oos, al_oos, funding_map, start_bar=oos_start_bar, initial_capital=initial_capital, name=name, params=p_full, precomputed_ind=ind_oos)

        p_u6 = V2Params.t3g(spot_universe=u6_spot, fut_universe=u6_fut, grid_universe=u6_grid, **ov)
        r_u6 = run_t3g_portfolio(ts_u6, al_u6, funding_map, initial_capital=initial_capital, name=name, params=p_u6, precomputed_ind=ind_u6)

        p_2x = V2Params.t3g(fee_multiplier=2.0, slip_multiplier=2.0, **ov)
        r_2x = run_t3g_portfolio(ts_14, al_14, funding_map, initial_capital=initial_capital, name=name, params=p_2x, precomputed_ind=ind_14)

        row = {
            "name": name,
            "desc": desc,
            "full_ret": r_full.total_return,
            "full_sharpe": r_full.sharpe,
            "full_dd": r_full.max_dd,
            "full_calmar": r_full.calmar,
            "full_final": r_full.final_equity,
            "full_trades": r_full.total_trades,
            "is_ret": r_is.total_return,
            "is_sharpe": r_is.sharpe,
            "oos_ret": r_oos.total_return,
            "oos_sharpe": r_oos.sharpe,
            "oos_dd": r_oos.max_dd,
            "u6_ret": r_u6.total_return,
            "u6_sharpe": r_u6.sharpe,
            "u6_dd": r_u6.max_dd,
            "stress2x_ret": r_2x.total_return,
            "stress2x_sharpe": r_2x.sharpe,
        }
        rows.append(row)
        print(
            f"{name:22s} | Full: {row['full_ret']*100:+6.1f}% Sh={row['full_sharpe']:.2f} DD={row['full_dd']*100:5.1f}% Cal={row['full_calmar']:.2f} "
            f"| IS={row['is_ret']*100:+5.1f}%({row['is_sharpe']:.2f}) OOS={row['oos_ret']*100:+5.1f}%({row['oos_sharpe']:.2f}) "
            f"| U6={row['u6_ret']*100:+5.1f}%({row['u6_sharpe']:.2f}) | 2xFric={row['stress2x_ret']*100:+6.1f}%",
            flush=True,
        )

    # Write markdown report
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# AI Crypto Lab V2.2 共享信号内核与 Alpha 增量 3 年消融报告",
        "",
        f"- **生成时间**: `{now_str}`",
        f"- **基准资金**: `{initial_capital:.2f} USDT`（T3g 权重 `10% SPOT / 75% FUTURES / 15% GRID`，共享 `core/signals.py`）",
        f"- **数据窗口**: 14 币完整 3 年 4H K 线 + 资金费率（`{len(ts_14)}` bars），划分 IS / OOS Holdout、Unseen-6 盲测（`{', '.join(VALIDATION_UNSEEN_SYMBOLS)}`）及 `2.0x` 双倍摩擦压力测试。",
        "",
        "| 实验组 | 说明 | Full 3yr 收益 / 夏普 / 回撤 / Calmar | 终值(U) | IS 收益(夏普) | OOS 收益(夏普/回撤) | Unseen-6 盲测 | 2.0x 摩擦收益 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {r['desc']} | "
            f"**{r['full_ret']*100:+.1f}%** / {r['full_sharpe']:.2f} / {r['full_dd']*100:.1f}% / {r['full_calmar']:.2f} | "
            f"{r['full_final']:.1f} | "
            f"{r['is_ret']*100:+.1f}% ({r['is_sharpe']:.2f}) | "
            f"{r['oos_ret']*100:+.1f}% ({r['oos_sharpe']:.2f} / {r['oos_dd']*100:.1f}%) | "
            f"{r['u6_ret']*100:+.1f}% ({r['u6_sharpe']:.2f}) | "
            f"{r['stress2x_ret']*100:+.1f}% |"
        )
    out_path = REPORTS_DIR / "v22_alpha_optimization_3yr.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to: {out_path}")
    return rows


if __name__ == "__main__":
    run_ablation_suite()
