# Core evaluation metrics, independent backtest replay, and stationary block bootstrap tests.

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[2]
TRADING_DAYS = 252
BENCHMARK = "equal_weight"

PREFERRED_STRATEGY_ORDER = (
    "equal_weight",
    "gmv",
    "max_diversification",
    "risk_parity",
    "mvo_raw",
    "black_litterman",
    "black_litterman_monthly_ic",
    "active_mvo",
)

# Official Dec 31, 2018 formation-date CSI 500 size tiers (select_csi500.py, seed=4020).
OFFICIAL_DEC2018_TIERS = {
    "small": [
        "600169.SH", "000049.SZ", "600428.SH", "002064.SZ", "000501.SZ",
        "603000.SH", "000712.SZ", "600580.SH", "600017.SH", "603355.SH",
    ],
    "mid": [
        "600138.SH", "000718.SZ", "002444.SZ", "600597.SH", "002285.SZ",
        "600729.SH", "000062.SZ", "002463.SZ", "002603.SZ", "603883.SH",
    ],
    "large": [
        "600718.SH", "600507.SH", "002583.SZ", "601718.SH", "600835.SH",
        "002268.SZ", "002092.SZ", "600098.SH", "002340.SZ", "300001.SZ",
    ],
}


def resolve_raw_data_dir(raw_dir: Path | str | None = None) -> Path:
    candidates = []
    if raw_dir is not None:
        candidates.append(Path(raw_dir))
    candidates.extend([PROJECT / "data" / "raw", PROJECT.parent / "Data"])
    for candidate in candidates:
        if candidate.exists() and (candidate / "risk_free.csv").exists():
            return candidate
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"risk_free.csv not found in: {searched}")


def load_test_returns(path: Path | None = None) -> pd.DataFrame:
    target = path or (PROJECT / "data" / "processed" / "returns" / "test_returns.csv")
    df = pd.read_csv(target, index_col=0, parse_dates=True)
    if (
        df.empty
        or not isinstance(df.index, pd.DatetimeIndex)
        or df.index.hasnans
        or not df.index.is_unique
        or not df.index.is_monotonic_increasing
        or not np.isfinite(df.to_numpy(dtype=float)).all()
    ):
        raise ValueError(f"Invalid return matrix in {target}")
    df.index.name = "date"
    return df


def load_risk_free(dates: pd.DatetimeIndex, raw_dir: Path | str | None = None) -> pd.Series:
    cache_path = PROJECT / "data" / "evaluation" / "aligned_risk_free.csv"
    try:
        rf_path = resolve_raw_data_dir(raw_dir) / "risk_free.csv"
    except FileNotFoundError:
        if cache_path.exists():
            rf_path = cache_path
        else:
            raise

    rf_frame = pd.read_csv(rf_path)
    date_col = rf_frame.columns[0]
    val_col = "RF" if "RF" in rf_frame.columns else rf_frame.columns[1]
    rf_frame[date_col] = pd.to_datetime(rf_frame[date_col])
    rf_series = rf_frame.set_index(date_col)[val_col].astype(float).sort_index()
    if not rf_series.index.is_unique:
        raise ValueError(f"Duplicate dates in {rf_path}")

    aligned = rf_series.reindex(dates)
    if aligned.isna().any() or not np.isfinite(aligned.to_numpy()).all():
        raise ValueError(f"Risk-free series missing {int(aligned.isna().sum())} test dates")
    aligned.name = "RF"
    return aligned


def discover_strategies(regime_dir: Path) -> list[str]:
    found = [p.stem.removeprefix("weights_") for p in sorted(regime_dir.glob("weights_*.csv"))]
    if not found:
        raise FileNotFoundError(f"No weights_*.csv files found in {regime_dir}")
    ordered = [s for s in PREFERRED_STRATEGY_ORDER if s in found]
    return ordered + [s for s in found if s not in ordered]


def load_regime_weights(portfolio_dir: Path | None = None, regime: str = "constrained") -> dict[str, pd.DataFrame]:
    base = portfolio_dir or (PROJECT / "data" / "portfolio")
    regime_dir = base / regime
    weights = {}
    for strategy in discover_strategies(regime_dir):
        df = pd.read_csv(regime_dir / f"weights_{strategy}.csv", index_col=0, parse_dates=True)
        df.index.name = "rebalance_date"
        weights[strategy] = df
    return weights


def replay_portfolio(
    asset_returns: pd.DataFrame,
    rebalance_weights: pd.DataFrame,
) -> dict[str, pd.DataFrame | pd.Series]:
    # Replay monthly-rebalanced portfolios with daily drifting weights.
    months = list(asset_returns.groupby(asset_returns.index.to_period("M"), sort=False))
    expected_rebalance_dates = pd.DatetimeIndex(
        [period.index[0] for _, period in months], name="rebalance_date"
    )
    if not rebalance_weights.index.equals(expected_rebalance_dates):
        raise ValueError("Rebalance weight dates do not match first trading days of test months.")
    if not rebalance_weights.columns.equals(asset_returns.columns):
        raise ValueError("Rebalance weight tickers do not match asset return columns.")

    daily_returns = pd.Series(index=asset_returns.index, dtype=float, name="daily_return")
    daily_start_weights = pd.DataFrame(
        index=asset_returns.index, columns=asset_returns.columns, dtype=float
    )
    monthly_returns = pd.Series(index=expected_rebalance_dates, dtype=float, name="monthly_return")
    turnover = pd.Series(index=expected_rebalance_dates, dtype=float, name="one_way_turnover")
    drifted_pre_rebalance = pd.DataFrame(
        index=expected_rebalance_dates, columns=asset_returns.columns, dtype=float
    )

    prev_end_weights: np.ndarray | None = None
    for (_, period), (reb_date, w_row) in zip(months, rebalance_weights.iterrows(), strict=True):
        w_target = w_row.to_numpy(dtype=float)
        if prev_end_weights is None:
            turnover.loc[reb_date] = 0.0
            drifted_pre_rebalance.loc[reb_date] = w_target
        else:
            turnover.loc[reb_date] = 0.5 * float(np.abs(w_target - prev_end_weights).sum())
            drifted_pre_rebalance.loc[reb_date] = prev_end_weights

        period_ret = period.to_numpy(dtype=float)
        curr_weights = w_target.copy()
        day_port_rets = np.empty(len(period), dtype=float)
        day_weights = np.empty_like(period_ret)

        for t_idx in range(len(period)):
            day_weights[t_idx] = curr_weights
            r_vec = period_ret[t_idx]
            day_port_rets[t_idx] = float(curr_weights @ r_vec)
            gross_vec = curr_weights * (1.0 + r_vec)
            curr_weights = gross_vec / gross_vec.sum()

        daily_returns.loc[period.index] = day_port_rets
        daily_start_weights.loc[period.index] = day_weights
        monthly_returns.loc[reb_date] = float(np.prod(1.0 + day_port_rets) - 1.0)
        prev_end_weights = curr_weights

    return {
        "daily_returns": daily_returns,
        "daily_start_weights": daily_start_weights,
        "monthly_returns": monthly_returns,
        "turnover": turnover,
        "drifted_pre_rebalance": drifted_pre_rebalance,
    }


def audit_regime(
    asset_returns: pd.DataFrame,
    portfolio_dir: Path | None = None,
    regime: str = "constrained",
    floor: float = 0.005,
    cap: float = 0.10,
    tier_band: float = 0.15,
    tol: float = 1e-5,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame | pd.Series]]]:
    base = portfolio_dir or (PROJECT / "data" / "portfolio")
    regime_dir = base / regime
    weights_map = load_regime_weights(base, regime)

    part3_daily = pd.read_csv(regime_dir / "daily_returns.csv", index_col=0, parse_dates=True)
    part3_monthly = pd.read_csv(regime_dir / "monthly_returns.csv", index_col=0, parse_dates=True)

    replays: dict[str, dict[str, pd.DataFrame | pd.Series]] = {}
    audit_rows = []
    tier_cols = {k: list(v) for k, v in OFFICIAL_DEC2018_TIERS.items()}

    for strategy, w_df in weights_map.items():
        replay = replay_portfolio(asset_returns, w_df)
        replays[strategy] = replay

        vals = w_df.to_numpy(dtype=float)
        max_sum_err = float(np.abs(vals.sum(axis=1) - 1.0).max())
        min_w = float(vals.min())
        max_w = float(vals.max())

        tier_shares = {k: w_df[cols].sum(axis=1) for k, cols in tier_cols.items()}
        min_tier = float(min(s.min() for s in tier_shares.values()))
        max_tier = float(max(s.max() for s in tier_shares.values()))

        daily_diff = (
            float(np.abs(replay["daily_returns"] - part3_daily[strategy]).max())
            if strategy in part3_daily.columns
            else np.nan
        )
        monthly_diff = (
            float(np.abs(replay["monthly_returns"] - part3_monthly[strategy]).max())
            if strategy in part3_monthly.columns
            else np.nan
        )

        long_only_ok = (min_w >= -tol) and (max_sum_err <= tol)
        if regime == "constrained":
            box_ok = (min_w >= floor - tol) and (max_w <= cap + tol)
            tier_ok = (min_tier >= 1 / 3 - tier_band - tol) and (max_tier <= 1 / 3 + tier_band + tol)
        else:
            box_ok = True
            tier_ok = True

        replay_ok = (np.isnan(daily_diff) or daily_diff < 1e-10) and (
            np.isnan(monthly_diff) or monthly_diff < 1e-10
        )

        audit_rows.append({
            "regime": regime,
            "strategy": strategy,
            "rebalances": len(w_df),
            "trading_days": len(replay["daily_returns"]),
            "max_weight_sum_err": max_sum_err,
            "min_weight": min_w,
            "max_weight": max_w,
            "min_dec2018_tier_weight": min_tier,
            "max_dec2018_tier_weight": max_tier,
            "max_daily_replay_diff": daily_diff,
            "max_monthly_replay_diff": monthly_diff,
            "long_only_ok": bool(long_only_ok),
            "box_bounds_ok": bool(box_ok),
            "dec2018_tier_bounds_ok": bool(tier_ok),
            "replay_matches_part3": bool(replay_ok),
            "all_checks_passed": bool(long_only_ok and box_ok and tier_ok and replay_ok),
        })

    return pd.DataFrame(audit_rows), replays


def drawdown_details(daily_returns: pd.Series) -> dict[str, object]:
    wealth = (1.0 + daily_returns).cumprod()
    running_peak = wealth.cummax()
    dd = wealth / running_peak - 1.0

    trough_date = dd.idxmin()
    max_dd = float(dd.loc[trough_date])
    peak_date = wealth.loc[:trough_date].idxmax()

    peak_pos = daily_returns.index.get_loc(peak_date)
    trough_pos = daily_returns.index.get_loc(trough_date)
    peak_to_trough_days = int(trough_pos - peak_pos)

    after_trough = wealth.loc[trough_date:]
    recovered = after_trough[after_trough >= wealth.loc[peak_date] - 1e-12]
    if len(recovered) > 0:
        recovery_date = recovered.index[0]
        recovery_days = int(daily_returns.index.get_loc(recovery_date) - peak_pos)
    else:
        recovery_date = pd.NaT
        recovery_days = np.nan

    max_underwater = 0
    curr = 0
    for flag in dd < -1e-12:
        if flag:
            curr += 1
            if curr > max_underwater:
                max_underwater = curr
        else:
            curr = 0

    return {
        "max_drawdown": max_dd,
        "peak_date": peak_date.strftime("%Y-%m-%d"),
        "trough_date": trough_date.strftime("%Y-%m-%d"),
        "recovery_date": recovery_date.strftime("%Y-%m-%d") if pd.notna(recovery_date) else "Unrecovered",
        "peak_to_trough_days": peak_to_trough_days,
        "peak_to_recovery_days": recovery_days,
        "longest_underwater_days": int(max_underwater),
    }


def compute_core_metrics(
    daily_returns: pd.Series,
    risk_free: pd.Series,
    benchmark_returns: pd.Series,
    rebalance_weights: pd.DataFrame,
    turnover: pd.Series,
) -> dict[str, object]:
    r = daily_returns.astype(float)
    rf = risk_free.reindex(r.index).astype(float)
    b = benchmark_returns.reindex(r.index).astype(float)
    excess = r - rf
    active = r - b
    n_days = len(r)

    wealth = (1.0 + r).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    ann_return = float(wealth.iloc[-1] ** (TRADING_DAYS / n_days) - 1.0)
    ann_return_arith = float(r.mean() * TRADING_DAYS)
    ann_excess_arith = float(excess.mean() * TRADING_DAYS)
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    ann_excess_vol = float(excess.std(ddof=1) * np.sqrt(TRADING_DAYS))

    sharpe_rf = float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe_rf0 = float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))

    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS))
    sortino_rf = float(ann_excess_arith / downside_vol) if downside_vol > 1e-12 else np.nan

    dd_info = drawdown_details(r)
    max_dd = float(dd_info["max_drawdown"])
    calmar = float(ann_return / abs(max_dd)) if abs(max_dd) > 1e-12 else np.nan

    # Historical 95% daily VaR and Expected Shortfall expressed as positive losses.
    losses = -r.to_numpy()
    var_95 = float(np.quantile(losses, 0.95))
    tail_losses = losses[losses >= var_95]
    es_95 = float(tail_losses.mean()) if len(tail_losses) > 0 else var_95

    active_std = float(active.std(ddof=1))
    if active_std > 1e-12:
        te = float(active_std * np.sqrt(TRADING_DAYS))
        active_ann_arith = float(active.mean() * TRADING_DAYS)
        ir = float(active.mean() / active_std * np.sqrt(TRADING_DAYS))
        active_tstat = float(active.mean() / active_std * np.sqrt(n_days))
        b_wealth = (1.0 + b).cumprod()
        b_ann_ret = float(b_wealth.iloc[-1] ** (TRADING_DAYS / n_days) - 1.0)
        active_ann_geom = ann_return - b_ann_ret
    else:
        te = 0.0
        active_ann_arith = 0.0
        active_ann_geom = 0.0
        ir = np.nan
        active_tstat = np.nan

    avg_monthly_to = float(turnover.iloc[1:].mean())
    ann_to = avg_monthly_to * 12.0
    avg_max_w = float(rebalance_weights.max(axis=1).mean())
    avg_eff_n = float((1.0 / (rebalance_weights ** 2).sum(axis=1)).mean())

    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_return_arith": ann_return_arith,
        "ann_excess_return_arith": ann_excess_arith,
        "ann_volatility": ann_vol,
        "ann_excess_volatility": ann_excess_vol,
        "sharpe_rf": sharpe_rf,
        "sharpe_rf0": sharpe_rf0,
        "sortino_rf": sortino_rf,
        "calmar_ratio": calmar,
        "max_drawdown": max_dd,
        "var_95_daily": var_95,
        "es_95_daily": es_95,
        "skewness": float(stats.skew(r.to_numpy(), bias=False)),
        "excess_kurtosis": float(stats.kurtosis(r.to_numpy(), fisher=True, bias=False)),
        "tracking_error": te,
        "active_return_geom": active_ann_geom,
        "active_return_arith": active_ann_arith,
        "information_ratio": ir,
        "active_return_tstat": active_tstat,
        "avg_monthly_turnover": avg_monthly_to,
        "ann_turnover": ann_to,
        "avg_max_weight": avg_max_w,
        "avg_effective_n": avg_eff_n,
        "dd_peak_date": dd_info["peak_date"],
        "dd_trough_date": dd_info["trough_date"],
        "dd_recovery_date": dd_info["recovery_date"],
        "dd_peak_to_trough_days": dd_info["peak_to_trough_days"],
        "dd_peak_to_recovery_days": dd_info["peak_to_recovery_days"],
        "longest_underwater_days": dd_info["longest_underwater_days"],
    }


def build_scorecard(
    replays: dict[str, dict[str, pd.DataFrame | pd.Series]],
    weights_map: dict[str, pd.DataFrame],
    risk_free: pd.Series,
    benchmark: str = BENCHMARK,
) -> pd.DataFrame:
    if benchmark not in replays:
        raise KeyError(f"Benchmark '{benchmark}' not found in strategies: {list(replays)}")
    bench_ret = replays[benchmark]["daily_returns"]
    rows = {
        strategy: compute_core_metrics(
            daily_returns=replay["daily_returns"],
            risk_free=risk_free,
            benchmark_returns=bench_ret,
            rebalance_weights=weights_map[strategy],
            turnover=replay["turnover"],
        )
        for strategy, replay in replays.items()
    }
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "strategy"
    return df


def memmel_sharpe_test(excess_a: np.ndarray, excess_b: np.ndarray) -> tuple[float, float]:
    # Jobson-Korkie-Memmel (2003) asymptotic z-test for equal Sharpe ratios.
    t_len = len(excess_a)
    sr_a = excess_a.mean() / excess_a.std(ddof=1)
    sr_b = excess_b.mean() / excess_b.std(ddof=1)
    rho = float(np.corrcoef(excess_a, excess_b)[0, 1])
    theta = (1.0 / t_len) * (
        2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2))
    )
    if theta <= 1e-18:
        return np.nan, np.nan
    z_stat = float((sr_a - sr_b) / np.sqrt(theta))
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    return z_stat, p_val


def stationary_bootstrap_indices(
    t_len: int,
    n_boot: int = 5000,
    avg_block_len: float = 21.0,
    seed: int = 4020,
) -> np.ndarray:
    # Politis-Romano (1994) stationary block bootstrap index matrix of shape (n_boot, t_len).
    rng = np.random.default_rng(seed)
    p_new = 1.0 / float(avg_block_len)
    indices = np.empty((n_boot, t_len), dtype=np.int32)
    indices[:, 0] = rng.integers(0, t_len, size=n_boot)

    for t_idx in range(1, t_len):
        jump = rng.random(n_boot) < p_new
        fresh = rng.integers(0, t_len, size=n_boot)
        continued = (indices[:, t_idx - 1] + 1) % t_len
        indices[:, t_idx] = np.where(jump, fresh, continued)
    return indices


def bootstrap_sharpe_tests(
    daily_returns_df: pd.DataFrame,
    risk_free: pd.Series,
    benchmark: str = BENCHMARK,
    n_boot: int = 5000,
    avg_block_len: float = 21.0,
    seed: int = 4020,
) -> tuple[pd.DataFrame, dict[str, float]]:
    # Joint stationary block bootstrap for Sharpe differences vs benchmark and White's Reality Check.
    rf = risk_free.reindex(daily_returns_df.index).to_numpy(dtype=float)[:, None]
    excess_df = daily_returns_df.astype(float) - rf
    strategies = [c for c in excess_df.columns if c != benchmark]
    mat = excess_df[[benchmark] + strategies].to_numpy(dtype=float)
    t_len = mat.shape[0]

    scale = np.sqrt(TRADING_DAYS)
    obs_sr = mat.mean(axis=0) / mat.std(axis=0, ddof=1) * scale
    obs_bench_sr = obs_sr[0]
    obs_delta_sr = obs_sr[1:] - obs_bench_sr
    obs_active_ann = (mat[:, 1:] - mat[:, [0]]).mean(axis=0) * TRADING_DAYS

    boot_idx = stationary_bootstrap_indices(t_len, n_boot=n_boot, avg_block_len=avg_block_len, seed=seed)
    boot_delta_sr = np.empty((n_boot, len(strategies)), dtype=float)
    boot_active_ann = np.empty((n_boot, len(strategies)), dtype=float)

    chunk = 250
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        sample = mat[boot_idx[start:end]]
        means = sample.mean(axis=1)
        stds = sample.std(axis=1, ddof=1)
        sr = means / stds * scale
        boot_delta_sr[start:end] = sr[:, 1:] - sr[:, [0]]
        boot_active_ann[start:end] = (means[:, 1:] - means[:, [0]]) * TRADING_DAYS

    centered_sr = boot_delta_sr - obs_delta_sr[None, :]
    boot_se_sr = boot_delta_sr.std(axis=0, ddof=1)
    boot_t_obs = obs_delta_sr / boot_se_sr
    boot_t_null = centered_sr / boot_se_sr[None, :]

    max_delta_obs = float(np.max(obs_delta_sr))
    rc_pval_onesided_diff = float((np.sum(np.max(centered_sr, axis=1) >= max_delta_obs) + 1) / (n_boot + 1))

    max_t_obs = float(np.max(boot_t_obs))
    rc_pval_onesided_t = float((np.sum(np.max(boot_t_null, axis=1) >= max_t_obs) + 1) / (n_boot + 1))

    max_abs_t_obs = float(np.max(np.abs(boot_t_obs)))
    max_abs_t_null = np.max(np.abs(boot_t_null), axis=1)
    rc_pval_twosided_t = float((np.sum(max_abs_t_null >= max_abs_t_obs) + 1) / (n_boot + 1))

    rows = []
    for j, strat in enumerate(strategies):
        diff_j = float(obs_delta_sr[j])
        pct_lo, pct_hi = np.quantile(boot_delta_sr[:, j], [0.025, 0.975])
        basic_lo = float(2.0 * diff_j - pct_hi)
        basic_hi = float(2.0 * diff_j - pct_lo)
        p_boot_two = float((np.sum(np.abs(centered_sr[:, j]) >= abs(diff_j)) + 1) / (n_boot + 1))
        p_boot_one = float((np.sum(centered_sr[:, j] >= diff_j) + 1) / (n_boot + 1))
        p_adj_two = float((np.sum(max_abs_t_null >= abs(boot_t_obs[j])) + 1) / (n_boot + 1))

        act_j = float(obs_active_ann[j])
        act_centered = boot_active_ann[:, j] - act_j
        p_act_two = float((np.sum(np.abs(act_centered) >= abs(act_j)) + 1) / (n_boot + 1))
        act_lo, act_hi = np.quantile(boot_active_ann[:, j], [0.025, 0.975])
        memmel_z, memmel_p = memmel_sharpe_test(mat[:, j + 1], mat[:, 0])

        rows.append({
            "strategy": strat,
            "sharpe_rf": float(obs_sr[j + 1]),
            "benchmark_sharpe_rf": float(obs_bench_sr),
            "delta_sharpe": diff_j,
            "boot_se_delta_sharpe": float(boot_se_sr[j]),
            "boot_t_stat": float(boot_t_obs[j]),
            "ci95_pct_lo": float(pct_lo),
            "ci95_pct_hi": float(pct_hi),
            "ci95_basic_lo": basic_lo,
            "ci95_basic_hi": basic_hi,
            "boot_pval_twosided": p_boot_two,
            "boot_pval_onesided_gt0": p_boot_one,
            "max_t_adj_pval_twosided": p_adj_two,
            "memmel_z": memmel_z,
            "memmel_pval_twosided": memmel_p,
            "active_return_ann": act_j,
            "active_ci95_lo": float(act_lo),
            "active_ci95_hi": float(act_hi),
            "active_boot_pval_twosided": p_act_two,
        })

    summary = {
        "n_strategies_tested": len(strategies),
        "n_boot": int(n_boot),
        "avg_block_len": float(avg_block_len),
        "best_strategy_by_delta_sr": strategies[int(np.argmax(obs_delta_sr))],
        "max_delta_sharpe": max_delta_obs,
        "reality_check_pval_onesided_diff": rc_pval_onesided_diff,
        "best_strategy_by_t_stat": strategies[int(np.argmax(boot_t_obs))],
        "max_t_stat": max_t_obs,
        "reality_check_pval_onesided_t": rc_pval_onesided_t,
        "max_abs_t_stat": max_abs_t_obs,
        "reality_check_pval_twosided_abs_t": rc_pval_twosided_t,
    }
    return pd.DataFrame(rows).set_index("strategy"), summary
