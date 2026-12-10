# Calendar-year breakdown, stress episodes, Carino-Brinson attribution, and FF5/HXZ regressions.

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from metrics import (
    BENCHMARK,
    OFFICIAL_DEC2018_TIERS,
    PROJECT,
    TRADING_DAYS,
    drawdown_details,
    resolve_raw_data_dir,
)

STRESS_EPISODES: list[tuple[str, str, str]] = [
    ("2019-2020 Bull & Recovery", "2019-01-02", "2020-12-31"),
    ("COVID-19 Shock (Q1 2020)", "2020-01-20", "2020-03-23"),
    ("2021 CSI-500 Mid-Cap Rally", "2021-01-04", "2021-12-31"),
    ("2022 A-Share Bear Market", "2022-01-04", "2022-10-31"),
    ("Early-2024 Small-Cap Crunch", "2024-01-02", "2024-02-05"),
    ("2023-2024 Slowdown (to Aug 24)", "2023-01-03", "2024-08-30"),
]


def _carino_weights(port_daily: np.ndarray, bench_daily: np.ndarray) -> np.ndarray:
    # Carino (1999) logarithmic linking factors so daily active contributions sum to cumulative active return.
    cum_p = float(np.prod(1.0 + port_daily) - 1.0)
    cum_b = float(np.prod(1.0 + bench_daily) - 1.0)
    diff_total = cum_p - cum_b
    k_total = (1.0 / (1.0 + cum_p)) if abs(diff_total) < 1e-12 else (np.log1p(cum_p) - np.log1p(cum_b)) / diff_total

    diff_t = port_daily - bench_daily
    safe_diff = np.where(np.abs(diff_t) < 1e-12, 1.0, diff_t)
    k_t = np.where(
        np.abs(diff_t) < 1e-12,
        1.0 / (1.0 + port_daily),
        (np.log1p(port_daily) - np.log1p(bench_daily)) / safe_diff,
    )
    return k_t / k_total


def calendar_year_performance(
    daily_returns_df: pd.DataFrame,
    risk_free: pd.Series,
    benchmark: str = BENCHMARK,
) -> pd.DataFrame:
    rf = risk_free.reindex(daily_returns_df.index)
    rows = []
    for year, sub in daily_returns_df.groupby(daily_returns_df.index.year, sort=True):
        rf_y = rf.loc[sub.index]
        bench_tot = float((1.0 + sub[benchmark]).prod() - 1.0)
        for strat in sub.columns:
            r = sub[strat]
            tot = float((1.0 + r).prod() - 1.0)
            vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
            ex = r - rf_y
            sr = float(ex.mean() / ex.std(ddof=1) * np.sqrt(TRADING_DAYS))
            mdd = float(drawdown_details(r)["max_drawdown"])
            rows.append({
                "year": int(year),
                "trading_days": len(sub),
                "strategy": strat,
                "total_return": tot,
                "active_return": tot - bench_tot,
                "ann_volatility": vol,
                "sharpe_rf": sr,
                "max_drawdown": mdd,
                "beat_benchmark": bool(tot > bench_tot) if strat != benchmark else np.nan,
            })
    return pd.DataFrame(rows)


def stress_episode_performance(
    daily_returns_df: pd.DataFrame,
    risk_free: pd.Series,
    benchmark: str = BENCHMARK,
    episodes: list[tuple[str, str, str]] = STRESS_EPISODES,
) -> pd.DataFrame:
    rf = risk_free.reindex(daily_returns_df.index)
    rows = []
    for label, start, end in episodes:
        sub = daily_returns_df.loc[start:end]
        if sub.empty:
            continue
        rf_sub = rf.loc[sub.index]
        bench_tot = float((1.0 + sub[benchmark]).prod() - 1.0)
        bench_mdd = float(drawdown_details(sub[benchmark])["max_drawdown"])
        for strat in sub.columns:
            r = sub[strat]
            tot = float((1.0 + r).prod() - 1.0)
            vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
            ex = r - rf_sub
            sr = float(ex.mean() / ex.std(ddof=1) * np.sqrt(TRADING_DAYS)) if ex.std(ddof=1) > 1e-12 else np.nan
            mdd = float(drawdown_details(r)["max_drawdown"])
            rows.append({
                "episode": label,
                "start_date": sub.index[0].strftime("%Y-%m-%d"),
                "end_date": sub.index[-1].strftime("%Y-%m-%d"),
                "trading_days": len(sub),
                "strategy": strat,
                "total_return": tot,
                "active_return": tot - bench_tot,
                "ann_volatility": vol,
                "sharpe_rf": sr,
                "max_drawdown": mdd,
                "dd_reduction_vs_1N": mdd - bench_mdd,
            })
    return pd.DataFrame(rows)


def size_tier_attribution(
    asset_returns: pd.DataFrame,
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    benchmark: str = BENCHMARK,
    tiers: dict[str, list[str]] = OFFICIAL_DEC2018_TIERS,
) -> pd.DataFrame:
    # Daily Brinson-Fachler decomposition across Dec 2018 size tiers, linked via Carino (1999).
    r_mat = asset_returns.to_numpy(dtype=float)
    w_bench_mat = replays[benchmark]["daily_start_weights"].to_numpy(dtype=float)
    r_bench_vec = replays[benchmark]["daily_returns"].to_numpy(dtype=float)
    col_pos = {t: i for i, t in enumerate(asset_returns.columns)}
    tier_indices = {name: np.array([col_pos[t] for t in tickers]) for name, tickers in tiers.items()}

    wb_tier = {g: w_bench_mat[:, idx].sum(axis=1) for g, idx in tier_indices.items()}
    rb_tier = {
        g: (w_bench_mat[:, idx] * r_mat[:, idx]).sum(axis=1) / wb_tier[g]
        for g, idx in tier_indices.items()
    }

    rows = []
    for strat, rep in replays.items():
        if strat == benchmark:
            continue
        w_p_mat = rep["daily_start_weights"].to_numpy(dtype=float)
        r_p_vec = rep["daily_returns"].to_numpy(dtype=float)
        c_t = _carino_weights(r_p_vec, r_bench_vec)

        cum_active = float(np.prod(1.0 + r_p_vec) - np.prod(1.0 + r_bench_vec))
        total_linked_check = 0.0

        for g, idx in tier_indices.items():
            wp_g = w_p_mat[:, idx].sum(axis=1)
            wb_g = wb_tier[g]
            nonzero = wp_g > 1e-12
            rp_g = np.where(
                nonzero,
                (w_p_mat[:, idx] * r_mat[:, idx]).sum(axis=1) / np.where(nonzero, wp_g, 1.0),
                rb_tier[g],
            )
            rb_g = rb_tier[g]

            alloc_t = (wp_g - wb_g) * (rb_g - r_bench_vec)
            select_t = wb_g * (rp_g - rb_g)
            interact_t = (wp_g - wb_g) * (rp_g - rb_g)
            total_t = alloc_t + select_t + interact_t

            alloc_cum = float(np.sum(c_t * alloc_t))
            select_cum = float(np.sum(c_t * select_t))
            interact_cum = float(np.sum(c_t * interact_t))
            total_cum = alloc_cum + select_cum + interact_cum
            total_linked_check += total_cum

            rows.append({
                "strategy": strat,
                "tier": g,
                "avg_weight": float(wp_g.mean()),
                "bench_avg_weight": float(wb_g.mean()),
                "avg_active_weight": float((wp_g - wb_g).mean()),
                "allocation_cum": alloc_cum,
                "selection_cum": select_cum,
                "interaction_cum": interact_cum,
                "total_active_cum": total_cum,
                "arith_active_ann": float(total_t.mean() * TRADING_DAYS),
                "strategy_cum_active_total": cum_active,
            })

        if abs(total_linked_check - cum_active) > 1e-10:
            raise AssertionError(f"Carino Brinson identity failed for {strat}")
    return pd.DataFrame(rows)


def stock_level_attribution(
    asset_returns: pd.DataFrame,
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    benchmark: str = BENCHMARK,
    tiers: dict[str, list[str]] = OFFICIAL_DEC2018_TIERS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r_mat = asset_returns.to_numpy(dtype=float)
    w_bench_mat = replays[benchmark]["daily_start_weights"].to_numpy(dtype=float)
    r_bench_vec = replays[benchmark]["daily_returns"].to_numpy(dtype=float)
    tickers = list(asset_returns.columns)
    ticker_tier = {t: g for g, names in tiers.items() for t in names}
    stock_cum_returns = (1.0 + asset_returns).prod(axis=0) - 1.0

    detail_rows = []
    summary_rows = []
    for strat, rep in replays.items():
        if strat == benchmark:
            continue
        w_p_mat = rep["daily_start_weights"].to_numpy(dtype=float)
        r_p_vec = rep["daily_returns"].to_numpy(dtype=float)
        c_t = _carino_weights(r_p_vec, r_bench_vec)

        active_w = w_p_mat - w_bench_mat
        daily_active_contrib = active_w * r_mat
        linked_contrib = (c_t[:, None] * daily_active_contrib).sum(axis=0)
        arith_ann_contrib = daily_active_contrib.mean(axis=0) * TRADING_DAYS

        cum_active = float(np.prod(1.0 + r_p_vec) - np.prod(1.0 + r_bench_vec))
        if abs(float(linked_contrib.sum()) - cum_active) > 1e-10:
            raise AssertionError(f"Carino stock identity failed for {strat}")

        for i, ticker in enumerate(tickers):
            detail_rows.append({
                "strategy": strat,
                "ticker": ticker,
                "dec2018_tier": ticker_tier[ticker],
                "stock_total_return": float(stock_cum_returns.iloc[i]),
                "avg_weight": float(w_p_mat[:, i].mean()),
                "bench_avg_weight": float(w_bench_mat[:, i].mean()),
                "avg_active_weight": float(active_w[:, i].mean()),
                "linked_active_contrib_cum": float(linked_contrib[i]),
                "arith_active_contrib_ann": float(arith_ann_contrib[i]),
            })

        order = np.argsort(linked_contrib)
        worst_idx, best_idx = int(order[0]), int(order[-1])
        pos_mask = linked_contrib > 0
        pos_sum = float(linked_contrib[pos_mask].sum()) if pos_mask.any() else 0.0
        top3_pos_share = (
            float(np.sort(linked_contrib)[-3:].clip(min=0).sum() / pos_sum)
            if pos_sum > 1e-12
            else np.nan
        )
        summary_rows.append({
            "strategy": strat,
            "cum_active_return": cum_active,
            "n_positive_contributors": int(pos_mask.sum()),
            "top1_ticker": tickers[best_idx],
            "top1_tier": ticker_tier[tickers[best_idx]],
            "top1_contrib_cum": float(linked_contrib[best_idx]),
            "top3_share_of_positive": top3_pos_share,
            "worst1_ticker": tickers[worst_idx],
            "worst1_tier": ticker_tier[tickers[worst_idx]],
            "worst1_contrib_cum": float(linked_contrib[worst_idx]),
            "sum_abs_contrib": float(np.abs(linked_contrib).sum()),
        })

    return pd.DataFrame(detail_rows), pd.DataFrame(summary_rows).set_index("strategy")


def load_monthly_factors(
    test_periods: pd.PeriodIndex,
    family: str = "ff5",
    raw_dir: Path | str | None = None,
) -> pd.DataFrame:
    # Prefer raw FF5/HXZ CSVs (include 2024-08-31), falling back to local cache if raw data is absent.
    fam = family.lower()
    upper = family.upper()
    cache_path = PROJECT / "data" / "evaluation" / f"aligned_monthly_{fam}.csv"

    source_path: Path | None = None
    try:
        cand = resolve_raw_data_dir(raw_dir) / f"{upper}.csv"
        if cand.exists():
            source_path = cand
    except FileNotFoundError:
        pass

    if source_path is None and cache_path.exists():
        source_path = cache_path
    if source_path is None:
        source_path = (
            PROJECT / "data" / "processed" / "factors" / "monthly" / fam / f"monthly_{fam}_factors.csv"
        )

    df = pd.read_csv(source_path, index_col=0, parse_dates=True)
    df.columns = [c if c.startswith(f"{upper}_") else f"{upper}_{c}" for c in df.columns]
    df.index = df.index.to_period("M")
    aligned = df.reindex(test_periods)
    if aligned.isna().any().any():
        missing = aligned.index[aligned.isna().any(axis=1)].tolist()
        raise ValueError(f"Missing {upper} monthly observations: {missing}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_cache = aligned.copy()
    out_cache.index = out_cache.index.to_timestamp("M")
    out_cache.index.name = "date"
    out_cache.to_csv(cache_path)
    return aligned


def factor_regressions(
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    risk_free: pd.Series,
    benchmark: str = BENCHMARK,
    nw_lags: int = 3,
) -> pd.DataFrame:
    # Monthly FF5 and HXZ regressions (total excess and active vs 1/N) with Newey-West HAC SEs.
    monthly_rf = (1.0 + risk_free).groupby(risk_free.index.to_period("M"), sort=False).prod() - 1.0
    test_periods = monthly_rf.index

    monthly_port = pd.DataFrame({
        s: pd.Series(
            rep["monthly_returns"].to_numpy(dtype=float),
            index=rep["monthly_returns"].index.to_period("M"),
        )
        for s, rep in replays.items()
    }).reindex(test_periods)

    factor_tables = {
        "FF5": load_monthly_factors(test_periods, "ff5"),
        "HXZ": load_monthly_factors(test_periods, "hxz"),
    }

    rows = []
    for model_name, factors in factor_tables.items():
        X = sm.add_constant(factors)
        factor_cols = list(factors.columns)

        for spec in ("total_excess", "active_vs_1N"):
            for strat in monthly_port.columns:
                if spec == "active_vs_1N" and strat == benchmark:
                    continue
                y = (monthly_port[strat] - monthly_rf) if spec == "total_excess" else (
                    monthly_port[strat] - monthly_port[benchmark]
                )
                fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
                alpha_m = float(fit.params["const"])
                row: dict[str, object] = {
                    "factor_model": model_name,
                    "specification": spec,
                    "strategy": strat,
                    "n_months": int(fit.nobs),
                    "alpha_monthly": alpha_m,
                    "alpha_ann_simple": alpha_m * 12.0,
                    "alpha_se_nw": float(fit.bse["const"]),
                    "alpha_tstat_nw": float(fit.tvalues["const"]),
                    "alpha_pval_nw": float(fit.pvalues["const"]),
                    "r_squared": float(fit.rsquared),
                    "adj_r_squared": float(fit.rsquared_adj),
                    "resid_vol_ann": float(fit.resid.std(ddof=int(fit.df_model) + 1) * np.sqrt(12.0)),
                }
                for fcol in factor_cols:
                    short = fcol.split("_", 1)[1]
                    row[f"beta_{short}"] = float(fit.params[fcol])
                    row[f"tstat_{short}"] = float(fit.tvalues[fcol])
                    row[f"pval_{short}"] = float(fit.pvalues[fcol])
                rows.append(row)

    return pd.DataFrame(rows)
