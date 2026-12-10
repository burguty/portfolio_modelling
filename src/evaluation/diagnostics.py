# Transaction costs, tradability frictions, portfolio risk calibration, and model ablations.

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from metrics import (
    BENCHMARK,
    PROJECT,
    TRADING_DAYS,
    drawdown_details,
    replay_portfolio,
    resolve_raw_data_dir,
)

DEFAULT_COST_GRID_BPS: tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 50.0)


def apply_transaction_costs(
    daily_returns: pd.Series,
    turnover: pd.Series,
    cost_bps_per_side: float,
) -> pd.Series:
    # Deduct two-sided turnover drag (2 * one_way_turnover * cost_bps_per_side) on rebalance days.
    net = daily_returns.astype(float).copy()
    if cost_bps_per_side <= 0.0:
        return net
    rate = float(cost_bps_per_side) * 1e-4
    for reb_date, to_val in turnover.iloc[1:].items():
        if to_val > 0.0 and reb_date in net.index:
            net.loc[reb_date] = (1.0 + net.loc[reb_date]) * (1.0 - 2.0 * rate * float(to_val)) - 1.0
    return net


def _net_summary(r_net: pd.Series, risk_free: pd.Series) -> dict[str, float]:
    rf = risk_free.reindex(r_net.index).astype(float)
    ex = r_net - rf
    wealth = (1.0 + r_net).cumprod()
    return {
        "ann_return": float(wealth.iloc[-1] ** (TRADING_DAYS / len(r_net)) - 1.0),
        "ann_volatility": float(r_net.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe_rf": float(ex.mean() / ex.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "max_drawdown": float(drawdown_details(r_net)["max_drawdown"]),
    }


def transaction_cost_analysis(
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    risk_free: pd.Series,
    cost_grid_bps: tuple[float, ...] = DEFAULT_COST_GRID_BPS,
    benchmark: str = BENCHMARK,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for bps in cost_grid_bps:
        bench_net = apply_transaction_costs(
            replays[benchmark]["daily_returns"], replays[benchmark]["turnover"], bps
        )
        bench_stats = _net_summary(bench_net, risk_free)
        for strat, rep in replays.items():
            r_net = apply_transaction_costs(rep["daily_returns"], rep["turnover"], bps)
            st = _net_summary(r_net, risk_free)
            rows.append({
                "cost_bps_per_side": float(bps),
                "strategy": strat,
                **st,
                "delta_return_vs_1N": st["ann_return"] - bench_stats["ann_return"],
                "delta_sharpe_vs_1N": st["sharpe_rf"] - bench_stats["sharpe_rf"],
                "avg_monthly_turnover": float(rep["turnover"].iloc[1:].mean()),
            })
    grid_df = pd.DataFrame(rows)

    be_rows = []
    bench_rep = replays[benchmark]
    bench_gross = _net_summary(bench_rep["daily_returns"], risk_free)
    bench_to = float(bench_rep["turnover"].iloc[1:].mean())

    for strat, rep in replays.items():
        if strat == benchmark:
            continue
        gross = _net_summary(rep["daily_returns"], risk_free)
        strat_to = float(rep["turnover"].iloc[1:].mean())

        def sr_gap(bps: float) -> float:
            s_sr = _net_summary(apply_transaction_costs(rep["daily_returns"], rep["turnover"], bps), risk_free)["sharpe_rf"]
            b_sr = _net_summary(apply_transaction_costs(bench_rep["daily_returns"], bench_rep["turnover"], bps), risk_free)["sharpe_rf"]
            return s_sr - b_sr

        def ret_gap(bps: float) -> float:
            s_r = _net_summary(apply_transaction_costs(rep["daily_returns"], rep["turnover"], bps), risk_free)["ann_return"]
            b_r = _net_summary(apply_transaction_costs(bench_rep["daily_returns"], bench_rep["turnover"], bps), risk_free)["ann_return"]
            return s_r - b_r

        if sr_gap(0.0) <= 0.0:
            be_sr, status_sr = 0.0, "trails_gross"
        elif sr_gap(200.0) >= 0.0:
            be_sr, status_sr = np.inf, ">200_bps"
        else:
            be_sr, status_sr = float(brentq(sr_gap, 0.0, 200.0, xtol=1e-4)), "exact"

        if ret_gap(0.0) <= 0.0:
            be_ret = 0.0
        elif ret_gap(200.0) >= 0.0:
            be_ret = np.inf
        else:
            be_ret = float(brentq(ret_gap, 0.0, 200.0, xtol=1e-4))

        be_rows.append({
            "strategy": strat,
            "gross_ann_return": gross["ann_return"],
            "gross_delta_return_vs_1N": gross["ann_return"] - bench_gross["ann_return"],
            "gross_sharpe_rf": gross["sharpe_rf"],
            "gross_delta_sharpe_vs_1N": gross["sharpe_rf"] - bench_gross["sharpe_rf"],
            "avg_monthly_turnover": strat_to,
            "excess_monthly_turnover_vs_1N": strat_to - bench_to,
            "breakeven_bps_sharpe": be_sr,
            "breakeven_status": status_sr,
            "breakeven_bps_return": be_ret,
        })

    return grid_df, pd.DataFrame(be_rows).set_index("strategy")


def load_trading_flags(
    asset_returns: pd.DataFrame,
    raw_dir: Path | str | None = None,
) -> pd.DataFrame:
    cache_path = PROJECT / "data" / "evaluation" / "aligned_trading_flags.csv"
    full_ret = pd.read_csv(
        PROJECT / "data" / "processed" / "returns" / "daily_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    valid_dates = full_ret.loc["2018-12-01":asset_returns.index[-1]].index
    tickers = set(asset_returns.columns)

    try:
        rdir = resolve_raw_data_dir(raw_dir)
        frames = []
        for flag_name, fname in (("BLACKLIST", "BLACKLIST.pkl"), ("UNTRADABLE", "UNTRADABLE.pkl")):
            idx = pd.read_pickle(rdir / fname).index
            df = pd.DataFrame({
                "date": pd.to_datetime(idx.get_level_values("date")),
                "asset": idx.get_level_values("asset").astype(str),
            }).drop_duplicates()
            df = df[df["asset"].isin(tickers) & df["date"].isin(valid_dates)].copy()
            df["flag"] = flag_name
            frames.append(df)
        out = pd.concat(frames, ignore_index=True).sort_values(["flag", "date", "asset"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache_path, index=False)
        return out
    except FileNotFoundError:
        if cache_path.exists():
            return pd.read_csv(cache_path, parse_dates=["date"])
        raise


def tradability_friction_analysis(
    asset_returns: pd.DataFrame,
    weights_map: dict[str, pd.DataFrame],
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    risk_free: pd.Series,
    raw_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Freeze untradable holdings and liquidate tradable blacklisted names at prior-close execution dates.
    flags = load_trading_flags(asset_returns, raw_dir=raw_dir)
    full_ret = pd.read_csv(
        PROJECT / "data" / "processed" / "returns" / "daily_returns.csv",
        index_col=0,
        parse_dates=True,
    )
    months = list(asset_returns.groupby(asset_returns.index.to_period("M"), sort=False))
    reb_dates = pd.DatetimeIndex([p.index[0] for _, p in months], name="rebalance_date")
    exec_dates = full_ret.index[full_ret.index.get_indexer(reb_dates) - 1]

    bl_by_date = flags[flags["flag"] == "BLACKLIST"].groupby("date")["asset"].apply(set).to_dict()
    un_by_date = flags[flags["flag"] == "UNTRADABLE"].groupby("date")["asset"].apply(set).to_dict()

    event_rows = []
    for reb_d, exec_d in zip(reb_dates, exec_dates):
        for flag_type, mapping in (("BLACKLIST", bl_by_date), ("UNTRADABLE", un_by_date)):
            for asset in sorted(mapping.get(exec_d, set())):
                event_rows.append({
                    "rebalance_date": reb_d.strftime("%Y-%m-%d"),
                    "exec_date_prior_close": exec_d.strftime("%Y-%m-%d"),
                    "timing": "execution_prior_close",
                    "flag": flag_type,
                    "asset": asset,
                })
            for asset in sorted(mapping.get(reb_d, set())):
                event_rows.append({
                    "rebalance_date": reb_d.strftime("%Y-%m-%d"),
                    "exec_date_prior_close": exec_d.strftime("%Y-%m-%d"),
                    "timing": "rebalance_day_open_to_close",
                    "flag": flag_type,
                    "asset": asset,
                })
    events_df = pd.DataFrame(event_rows)

    tickers = list(asset_returns.columns)
    rows = []
    for strat, target_w_df in weights_map.items():
        exec_weights_rows = []
        prev_end: np.ndarray | None = None
        n_blocked_untradable = 0
        n_forced_blacklist_exits = 0

        for (_, period), (_, w_row), exec_d in zip(
            months, target_w_df.iterrows(), exec_dates, strict=True
        ):
            w_exec = w_row.to_numpy(dtype=float).copy()
            un_mask = np.array([t in un_by_date.get(exec_d, set()) for t in tickers], dtype=bool)
            bl_mask = np.array([t in bl_by_date.get(exec_d, set()) for t in tickers], dtype=bool)

            if un_mask.any():
                n_blocked_untradable += int(un_mask.sum())
                frozen_vals = np.zeros(len(tickers)) if prev_end is None else prev_end
                w_exec[un_mask] = frozen_vals[un_mask]

            tradable_bl = bl_mask & (~un_mask)
            if tradable_bl.any():
                n_forced_blacklist_exits += int(tradable_bl.sum())
                w_exec[tradable_bl] = 0.0

            free_mask = (~un_mask) & (~tradable_bl)
            remaining_budget = max(0.0, 1.0 - float(w_exec[un_mask].sum()))
            free_target_sum = float(w_exec[free_mask].sum())
            if free_target_sum > 1e-12:
                w_exec[free_mask] *= remaining_budget / free_target_sum
            else:
                w_exec[free_mask] = remaining_budget / max(1, int(free_mask.sum()))

            exec_weights_rows.append(w_exec)
            growth = (1.0 + period.to_numpy(dtype=float)).prod(axis=0)
            end = w_exec * growth
            prev_end = end / end.sum()

        exec_w_df = pd.DataFrame(exec_weights_rows, index=reb_dates, columns=tickers)
        fric_rep = replay_portfolio(asset_returns, exec_w_df)
        base_st = _net_summary(replays[strat]["daily_returns"], risk_free)
        fric_st = _net_summary(fric_rep["daily_returns"], risk_free)

        rows.append({
            "strategy": strat,
            "base_ann_return": base_st["ann_return"],
            "fric_ann_return": fric_st["ann_return"],
            "delta_ann_return": fric_st["ann_return"] - base_st["ann_return"],
            "base_sharpe_rf": base_st["sharpe_rf"],
            "fric_sharpe_rf": fric_st["sharpe_rf"],
            "delta_sharpe_rf": fric_st["sharpe_rf"] - base_st["sharpe_rf"],
            "base_max_drawdown": base_st["max_drawdown"],
            "fric_max_drawdown": fric_st["max_drawdown"],
            "base_avg_monthly_to": float(replays[strat]["turnover"].iloc[1:].mean()),
            "fric_avg_monthly_to": float(fric_rep["turnover"].iloc[1:].mean()),
            "untradable_locks_count": n_blocked_untradable,
            "blacklist_exits_count": n_forced_blacklist_exits,
        })

    return pd.DataFrame(rows).set_index("strategy"), events_df


def discover_covariance_models(cov_path: Path | None = None) -> tuple[list[str], str]:
    target = cov_path or (PROJECT / "data" / "risk" / "covariance_forecasts.npz")
    store = np.load(target, allow_pickle=True)
    meta_keys = {"dates", "tickers", "preferred_model"}
    models = [k for k in store.files if k not in meta_keys]
    return models, str(store["preferred_model"])


def risk_calibration_analysis(
    asset_returns: pd.DataFrame,
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    cov_path: Path | None = None,
) -> pd.DataFrame:
    # Evaluate ex-ante portfolio risk calibration (bias statistic, QLIKE, VaR breach rate) per covariance model.
    target = cov_path or (PROJECT / "data" / "risk" / "covariance_forecasts.npz")
    store = np.load(target, allow_pickle=True)
    cov_dates = pd.DatetimeIndex(store["dates"]).astype(asset_returns.index.dtype)
    if list(store["tickers"]) != list(asset_returns.columns) or not cov_dates.equals(asset_returns.index):
        raise ValueError("Covariance forecasts must match test_returns tickers and dates.")

    cov_models, preferred = discover_covariance_models(target)
    rows = []
    for cov_model in cov_models:
        cov_all = store[cov_model]
        for strat, rep in replays.items():
            w_mat = rep["daily_start_weights"].to_numpy(dtype=float)
            r_vec = rep["daily_returns"].to_numpy(dtype=float)
            pred_var = np.einsum("ti,tij,tj->t", w_mat, cov_all, w_mat)
            pred_vol = np.sqrt(pred_var)

            bias_stat = float((r_vec / pred_vol).std(ddof=1))
            qlike = float(np.mean(np.log(pred_var) + (r_vec ** 2) / pred_var))
            pred_vol_ann = float(np.sqrt(pred_var.mean()) * np.sqrt(TRADING_DAYS))
            real_vol_ann = float(r_vec.std(ddof=1) * np.sqrt(TRADING_DAYS))
            var95_breach = float(np.mean(r_vec < -1.6448536269514722 * pred_vol))

            rows.append({
                "cov_model": cov_model,
                "is_preferred_cov": bool(cov_model == preferred),
                "strategy": strat,
                "bias_statistic": bias_stat,
                "abs_bias_error": abs(bias_stat - 1.0),
                "pred_vol_ann": pred_vol_ann,
                "real_vol_ann": real_vol_ann,
                "real_to_pred_vol_ratio": real_vol_ann / pred_vol_ann,
                "portfolio_qlike": qlike,
                "normal_var95_breach_rate": var95_breach,
            })

    return pd.DataFrame(rows)


def constraint_ablation(
    scorecard_constrained: pd.DataFrame,
    scorecard_long_only: pd.DataFrame,
) -> pd.DataFrame:
    common = [s for s in scorecard_constrained.index if s in scorecard_long_only.index]
    rows = []
    for s in common:
        c = scorecard_constrained.loc[s]
        u = scorecard_long_only.loc[s]
        rows.append({
            "strategy": s,
            "lo_ann_return": u["ann_return"],
            "con_ann_return": c["ann_return"],
            "delta_ann_return": c["ann_return"] - u["ann_return"],
            "lo_ann_vol": u["ann_volatility"],
            "con_ann_vol": c["ann_volatility"],
            "delta_ann_vol": c["ann_volatility"] - u["ann_volatility"],
            "lo_sharpe_rf": u["sharpe_rf"],
            "con_sharpe_rf": c["sharpe_rf"],
            "delta_sharpe_rf": c["sharpe_rf"] - u["sharpe_rf"],
            "lo_max_dd": u["max_drawdown"],
            "con_max_dd": c["max_drawdown"],
            "delta_max_dd": c["max_drawdown"] - u["max_drawdown"],
            "lo_es95": u["es_95_daily"],
            "con_es95": c["es_95_daily"],
            "lo_turnover": u["avg_monthly_turnover"],
            "con_turnover": c["avg_monthly_turnover"],
            "lo_eff_n": u["avg_effective_n"],
            "con_eff_n": c["avg_effective_n"],
        })
    return pd.DataFrame(rows).set_index("strategy")


def return_model_ablation(
    portfolio_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = portfolio_dir or (PROJECT / "data" / "portfolio")
    fq = pd.read_csv(base / "forecast_quality.csv", index_col=0)
    sens = pd.read_csv(base / "sensitivity_return_model.csv")
    merged = sens.merge(fq, left_on="forecast", right_index=True, how="left")

    bl_ic = pd.read_csv(base / "constrained" / "bl_ic_used.csv", index_col=0, parse_dates=True)
    ic_diag = pd.DataFrame([
        {
            "series": col,
            "mean_ic_used": float(bl_ic[col].mean()),
            "median_ic_used": float(bl_ic[col].median()),
            "min_ic_used": float(bl_ic[col].min()),
            "max_ic_used": float(bl_ic[col].max()),
            "months_at_zero_floor": int((bl_ic[col] <= 1e-12).sum()),
            "share_months_at_zero": float((bl_ic[col] <= 1e-12).mean()),
            "first_zero_month": (
                bl_ic.index[bl_ic[col] <= 1e-12][0].strftime("%Y-%m-%d")
                if (bl_ic[col] <= 1e-12).any()
                else "Never"
            ),
        }
        for col in bl_ic.columns
    ]).set_index("series")
    return merged, ic_diag


def covariance_model_ablation(
    asset_returns: pd.DataFrame,
    risk_free: pd.Series,
    regime: str = "constrained",
    forecast_name: str = "fama_macbeth",
    cov_path: Path | None = None,
) -> pd.DataFrame:
    # Swap each covariance estimator into Part 3 while holding forecast and constraints fixed.
    cache_path = PROJECT / "data" / "evaluation" / "tables" / f"ablation_covariance_{regime}.csv"
    try:
        sys.path.insert(0, str(PROJECT / "src" / "portfolio"))
        import portfolio_construction as pc  # noqa: E402
    except ImportError:
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raise

    target = cov_path or (PROJECT / "data" / "risk" / "covariance_forecasts.npz")
    store = np.load(target, allow_pickle=True)
    cov_dates = pd.DatetimeIndex(store["dates"]).astype(asset_returns.index.dtype)
    cov_pos = {d: i for i, d in enumerate(cov_dates)}
    cov_models, preferred = discover_covariance_models(target)

    pred = pd.read_csv(
        PROJECT / "data" / "predictions" / f"{forecast_name}.csv",
        index_col=0,
        parse_dates=True,
    )
    tiers = pc.size_tiers(asset_returns.columns)
    tier_idx = [np.array([asset_returns.columns.get_loc(t) for t in names]) for names in tiers.values()]
    cfg = (
        pc.Config(floor=0.005, cap=0.10, tier_band=0.15, te_budget=0.02)
        if regime == "constrained"
        else pc.Config(te_budget=0.02)
    )

    rows = []
    for cov_model in cov_models:
        cov_all = store[cov_model]
        frames, _, _, _ = pc.run(asset_returns, pred, cov_all, cov_pos, cfg, tier_idx)
        replays = {s: replay_portfolio(asset_returns, w_df) for s, w_df in frames.items()}
        bench_r = replays[BENCHMARK]["daily_returns"]

        for strat, rep in replays.items():
            r = rep["daily_returns"]
            st = _net_summary(r, risk_free)
            st15 = _net_summary(apply_transaction_costs(r, rep["turnover"], 15.0), risk_free)

            w_mat = rep["daily_start_weights"].to_numpy(dtype=float)
            r_vec = r.to_numpy(dtype=float)
            pred_var = np.einsum("ti,tij,tj->t", w_mat, cov_all, w_mat)
            bias_stat = float((r_vec / np.sqrt(pred_var)).std(ddof=1))

            active = r - bench_r
            te = float(active.std(ddof=1) * np.sqrt(TRADING_DAYS)) if active.std(ddof=1) > 1e-12 else 0.0

            rows.append({
                "regime": regime,
                "cov_model": cov_model,
                "is_preferred_cov": bool(cov_model == preferred),
                "strategy": strat,
                "ann_return": st["ann_return"],
                "ann_volatility": st["ann_volatility"],
                "sharpe_rf": st["sharpe_rf"],
                "sharpe_net_15bps": st15["sharpe_rf"],
                "max_drawdown": st["max_drawdown"],
                "tracking_error": te,
                "avg_monthly_turnover": float(rep["turnover"].iloc[1:].mean()),
                "avg_effective_n": float((1.0 / (frames[strat] ** 2).sum(axis=1)).mean()),
                "bias_statistic": bias_stat,
            })

    return pd.DataFrame(rows)
