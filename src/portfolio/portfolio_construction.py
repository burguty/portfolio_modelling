"""Part 3: portfolio construction from the Part 1 return forecasts and Part 2 covariance forecasts.

Weights are reset on the first trading day of each test month (using the inline monthly_backtest
helper below) using only forecasts dated that day. The forecast for date t is
built from data strictly before t, and every quantity estimated from realised returns (the
forecast's information coefficient) uses completed months only, so there is no look-ahead.

Strategies
  equal_weight          1/N benchmark
  gmv                   global minimum variance                      (risk only)
  max_diversification   maximum diversification ratio               (risk only)
  risk_parity           equal risk contributions                     (risk only)
  mvo_raw               plug-in mean-variance with the raw forecast  (naive reference)
  black_litterman       equilibrium prior (1/N market proxy) + forecast views; view strength = the
                        model's realised daily IC so far (its accuracy at the horizon it forecasts)
  black_litterman_monthly_ic
                        same, but view strength = realised IC of the forecast over the one-month
                        holding period (what the strategy actually needs the forecast to do)
  active_mvo            benchmark-relative mean-variance: the forecast ranking is always used, but
                        the amount of risk taken against 1/N is capped (tracking-error budget)

Constraint sets (applied identically to every optimiser)
  long_only      w >= 0, sum w = 1                               (required by the project brief)
  constrained    + floor <= w <= cap per stock (default 0.5% / 10%)
                 + each size tier (small / mid / large) within +-tier_band of 1/3

Outputs in data/portfolio/: see main().
"""

import argparse
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src/risk_models"))
from risk_model import read_returns  # noqa: E402


def monthly_backtest(returns, weights):
    """Evaluate portfolio weights reset on the first test trading day of each month."""
    months = returns.groupby(returns.index.to_period("M"), sort=False)
    rebalance_dates = pd.DatetimeIndex(
        [period.index[0] for _, period in months], name="rebalance_date"
    )
    if not weights.index.equals(rebalance_dates) or not weights.columns.equals(returns.columns):
        raise ValueError("Weights must match the first test trading day of each month and ordered tickers.")
    if not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-8):
        raise ValueError("Weights must sum to one at each rebalance.")

    records = []
    for (_, period), (date, allocation) in zip(months, weights.iterrows(), strict=True):
        asset_returns = (1 + period).prod() - 1
        records.append({
            "rebalance_date": date,
            "period_end": period.index[-1],
            "trading_days": len(period),
            "portfolio_return": float(allocation @ asset_returns),
        })

    results = pd.DataFrame(records).set_index("rebalance_date")
    results["cumulative_return"] = (1 + results["portfolio_return"]).cumprod() - 1
    return results

TRADING_DAYS = 252
MONTH_DAYS = 21
SCALE = 1e4   # solver conditioning: L is the Cholesky factor of SCALE * covariance
STRATEGIES = ("equal_weight", "gmv", "max_diversification", "risk_parity",
              "mvo_raw", "black_litterman", "black_litterman_monthly_ic", "active_mvo")


# ------------------------------------------------------------------ settings
class Config:
    def __init__(self, **kw):
        self.floor = 0.0          # min weight per stock
        self.cap = 1.0            # max weight per stock
        self.tier_band = None     # size tiers within 1/3 +- band
        self.delta = 2.5          # risk aversion (monthly units) for BL / raw MVO
        self.tau = 0.05           # BL prior uncertainty
        self.ic_prior = 0.02      # prior monthly IC of a return forecast
        self.ic_prior_obs = 252   # daily observations of pseudo-evidence behind that prior
        self.ic_prior_obs_monthly = 12
        self.te_budget = 0.02     # annual tracking-error budget of active_mvo
        self.__dict__.update(kw)


# Official Dec 31, 2018 formation-date CSI 500 size tiers (src/preprocessing/select_csi500.py, seed=4020).
FORMATION_SIZE_TIERS = {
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


def size_tiers(assets=None):
    """Official Dec 31, 2018 formation-date Small / Mid / Large tiers from select_csi500.py."""
    expected = [t for names in FORMATION_SIZE_TIERS.values() for t in names]
    if assets is not None and not isinstance(assets, (str, Path)):
        if set(assets) != set(expected) or len(assets) != len(expected):
            raise ValueError("Assets do not match the official Dec 2018 30-stock CSI 500 universe.")
    return {name: list(names) for name, names in FORMATION_SIZE_TIERS.items()}


# --------------------------------------------------------------- constraints
def constraints(w, scale, cfg, tier_idx):
    """Constraints written as homogeneous in `scale`, so they hold for w (scale = 1) and for the
    un-normalised variable y of max-diversification / risk parity (scale = sum y)."""
    cons = [w >= cfg.floor * scale, w <= cfg.cap * scale]
    if cfg.tier_band is not None:
        lo, hi = 1 / 3 - cfg.tier_band, 1 / 3 + cfg.tier_band
        for idx in tier_idx:
            cons += [cp.sum(w[idx]) >= lo * scale, cp.sum(w[idx]) <= hi * scale]
    return cons


def solve(problem):
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Optimiser failed: {problem.status}")


def fit_direct(objective, cfg, n, tier_idx, extra=()):
    w = cp.Variable(n)
    obj = objective(w)
    prob = cp.Problem(obj, [cp.sum(w) == 1, *constraints(w, 1, cfg, tier_idx), *extra(w)] if extra else
                      [cp.sum(w) == 1, *constraints(w, 1, cfg, tier_idx)])
    solve(prob)
    out = np.clip(w.value, 0, None)
    return out / out.sum()


def w_gmv(cov, L, cfg, tier_idx, **_):
    return fit_direct(lambda w: cp.Minimize(cp.sum_squares(L.T @ w)), cfg, len(cov), tier_idx)


def w_mean_variance(cov, L, mu, delta, cfg, tier_idx, **_):
    """max  w'mu - (delta/2) w'Σw."""
    return fit_direct(lambda w: cp.Maximize(SCALE * (mu @ w) - delta / 2 * cp.sum_squares(L.T @ w)),
                      cfg, len(cov), tier_idx)


def w_max_diversification(cov, L, cfg, tier_idx, **_):
    """max w'σ / sqrt(w'Σw)  <=>  min y'Σy  s.t. σ'y = 1, y >= 0, then w = y / sum(y)."""
    y = cp.Variable(len(cov))
    sigma = np.sqrt(np.diag(cov))
    prob = cp.Problem(cp.Minimize(cp.sum_squares(L.T @ y)),
                      [sigma @ y == 1, *constraints(y, cp.sum(y), cfg, tier_idx)])
    solve(prob)
    return np.clip(y.value, 0, None) / np.clip(y.value, 0, None).sum()


def w_risk_parity(cov, L, cfg, tier_idx, **_):
    """Equal risk contributions: min 0.5 y'Σy - (1/N) sum log y (Bruder-Roncalli), w = y / sum(y).
    With constraints this is the closest feasible risk-parity portfolio."""
    n = len(cov)
    y = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(L.T @ y) - cp.sum(cp.log(y)) / n),
                      constraints(y, cp.sum(y), cfg, tier_idx))
    solve(prob)
    return y.value / y.value.sum()


def w_active_mvo(cov, L, z, w_b, cfg, tier_idx, **_):
    """max alpha'w - (gamma/2) (w-w_b)'Σ(w-w_b), with gamma set so that, before constraints, the
    tracking error equals the budget: gamma = sqrt(alpha' Σ^-1 alpha) / TE.  alpha = sigma_i * z_i.
    The forecast's *ranking* is always used; the budget alone sets how far we move from 1/N."""
    sigma = np.sqrt(np.diag(cov))
    alpha = sigma * z
    te = cfg.te_budget * np.sqrt(MONTH_DAYS / TRADING_DAYS)
    gamma = np.sqrt(alpha @ np.linalg.solve(cov, alpha)) / te
    return fit_direct(
        lambda w: cp.Maximize(SCALE * (alpha @ w) - gamma / 2 * cp.sum_squares(L.T @ (w - w_b))),
        cfg, len(cov), tier_idx,
        extra=lambda w: [cp.sum_squares(L.T @ (w - w_b)) <= SCALE * te ** 2])


def black_litterman_mu(cov, w_b, alpha, cfg):
    """Posterior expected returns (monthly).  Prior: reverse-optimised from the benchmark
    (pi = delta * Σ w_b).  Views: q = pi + alpha for every stock, with view uncertainty
    Omega = diag(tau Σ) (He-Litterman).  alpha comes from Grinold's rule, so a forecast with no
    track record produces no view and the posterior collapses to the prior (= 1/N)."""
    pi = cfg.delta * cov @ w_b
    ts = cfg.tau * cov
    omega = np.diag(np.diag(ts))
    return pi + ts @ np.linalg.solve(ts + omega, alpha)


# ------------------------------------------------------------ forecast quality
def monthly_returns_by_stock(returns):
    period = returns.index.to_period("M")
    first = returns.index[~period.duplicated()]
    monthly = (1 + returns).groupby(period).prod() - 1
    monthly.index = first
    return first, monthly


def monthly_ic(pred, returns):
    """Cross-sectional correlation between the forecast on the rebalance day and that month's return."""
    first, monthly = monthly_returns_by_stock(returns)
    return pd.Series([np.corrcoef(pred.loc[d], monthly.loc[d])[0, 1] for d in first], index=first)


def forecast_quality(pred_dir, returns):
    first, monthly = monthly_returns_by_stock(returns)
    rows = []
    for path in sorted(Path(pred_dir).glob("*.csv")):
        pred = read_returns(path)
        daily = pred.corrwith(returns, axis=1)
        daily_rank = pred.corrwith(returns, axis=1, method="spearman")
        m_ic = monthly_ic(pred, returns)
        m_rank = pd.Series([pred.loc[d].corr(monthly.loc[d], method="spearman") for d in first], index=first)
        rows.append({
            "model": path.stem,
            "daily_IC": daily.mean(), "daily_IC_tstat": daily.mean() / daily.std() * np.sqrt(len(daily)),
            "daily_rankIC": daily_rank.mean(),
            "monthly_IC": m_ic.mean(), "monthly_IC_tstat": m_ic.mean() / m_ic.std() * np.sqrt(len(m_ic)),
            "monthly_rankIC": m_rank.mean(), "monthly_hit_rate": (m_ic > 0).mean(),
        })
    return pd.DataFrame(rows).set_index("model")


# --------------------------------------------------------------- the backtest
def build_weights(returns, pred, cov_all, cov_pos, cfg, tier_idx, strategies=STRATEGIES):
    first, _ = monthly_returns_by_stock(returns)
    ic_monthly = monthly_ic(pred, returns)
    ic_daily = pred.corrwith(returns, axis=1)                  # one value per day, uses day-t return only
    n = returns.shape[1]
    w_b = np.full(n, 1 / n)
    weights = {s: [] for s in strategies}
    ic_used = []
    for m, d in enumerate(first):
        day = returns.index.get_loc(d)
        cov_d = cov_all[cov_pos[d]]
        cov = cov_d * MONTH_DAYS                                  # monthly covariance
        L = np.linalg.cholesky(cov * SCALE)
        f = pred.loc[d].to_numpy()
        z = (f - f.mean()) / f.std()
        # IC track records use only information available before d, are shrunk toward a prior IC
        # (so the first months are not driven by a handful of observations) and are floored at 0.
        past_d = ic_daily.iloc[:day]
        ic_d = max(0.0, (past_d.sum() + cfg.ic_prior * cfg.ic_prior_obs) / (len(past_d) + cfg.ic_prior_obs))
        past_m = ic_monthly.iloc[:m]
        ic_m = max(0.0, (past_m.sum() + cfg.ic_prior * cfg.ic_prior_obs_monthly) / (m + cfg.ic_prior_obs_monthly))
        ic_used.append((ic_d, ic_m))
        sigma = np.sqrt(np.diag(cov))
        kw = dict(cov=cov, L=L, cfg=cfg, tier_idx=tier_idx, delta=cfg.delta, w_b=w_b, z=z)
        for s in strategies:
            if s == "equal_weight":
                w = w_b
            elif s == "gmv":
                w = w_gmv(**kw)
            elif s == "max_diversification":
                w = w_max_diversification(**kw)
            elif s == "risk_parity":
                w = w_risk_parity(**kw)
            elif s == "mvo_raw":
                w = w_mean_variance(mu=f * MONTH_DAYS, **kw)
            elif s in ("black_litterman", "black_litterman_monthly_ic"):
                ic_hat = ic_d if s == "black_litterman" else ic_m
                mu = black_litterman_mu(cov, w_b, ic_hat * sigma * z, cfg)
                w = w_mean_variance(mu=mu, **kw)
            elif s == "active_mvo":
                w = w_active_mvo(**kw)
            weights[s].append(w)
    index = pd.DatetimeIndex(first, name="rebalance_date")
    frames = {s: pd.DataFrame(rows, index=index, columns=returns.columns) for s, rows in weights.items()}
    return frames, pd.DataFrame(ic_used, index=index, columns=["ic_daily_based", "ic_monthly_based"])


def drift(returns, weights):
    """Daily portfolio returns and one-way turnover at each rebalance (holdings drift with prices)."""
    daily = pd.Series(index=returns.index, dtype=float)
    turnover, previous = [], None
    for (_, period), (date, w) in zip(returns.groupby(returns.index.to_period("M"), sort=False),
                                      weights.iterrows(), strict=True):
        growth = (1 + period).cumprod().to_numpy()
        value = growth @ w.to_numpy()
        daily.loc[period.index] = value / np.r_[1.0, value[:-1]] - 1
        turnover.append(0.0 if previous is None else 0.5 * np.abs(w.to_numpy() - previous).sum())
        end = w.to_numpy() * growth[-1]
        previous = end / end.sum()
    return daily, pd.Series(turnover, index=weights.index)


def summarise(daily, turnover, weights, benchmark):
    out = {}
    for name in daily:
        r = daily[name]
        wealth = (1 + r).cumprod()
        active = r - daily[benchmark]
        w = weights[name]
        out[name] = {
            "annualised_return": wealth.iloc[-1] ** (TRADING_DAYS / len(r)) - 1,
            "annualised_volatility": r.std(ddof=1) * np.sqrt(TRADING_DAYS),
            # Risk-free rate = 0 here. Part 4 reports the standard Sharpe excess of the risk-free rate (sharpe_rf).
            "sharpe_ratio": r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS),
            "max_drawdown": (wealth / wealth.cummax() - 1).min(),
            "tracking_error_vs_1/N": active.std(ddof=1) * np.sqrt(TRADING_DAYS),
            "information_ratio_vs_1/N": (active.mean() / active.std(ddof=1) * np.sqrt(TRADING_DAYS)
                                         if active.std() > 1e-12 else np.nan),
            "active_return_tstat": (active.mean() / active.std(ddof=1) * np.sqrt(len(active))
                                    if active.std() > 1e-12 else np.nan),
            "avg_monthly_turnover": turnover[name].iloc[1:].mean(),
            "avg_max_weight": w.max(axis=1).mean(),
            "avg_effective_N": (1 / (w ** 2).sum(axis=1)).mean(),
        }
    return pd.DataFrame(out).T


def check_constraints(frames, cfg, tier_idx):
    """Raise if any strategy breaks the constraints it was supposed to satisfy."""
    tol = 1e-5
    for s, w in frames.items():
        v = w.to_numpy()
        ok = (v >= cfg.floor - tol).all() and (v <= cfg.cap + tol).all() and np.allclose(v.sum(axis=1), 1)
        if cfg.tier_band is not None:
            for idx in tier_idx:
                share = v[:, idx].sum(axis=1)
                ok &= ((share >= 1 / 3 - cfg.tier_band - tol) & (share <= 1 / 3 + cfg.tier_band + tol)).all()
        if not ok:
            raise ValueError(f"{s}: constraint violated")


def run(returns, pred, cov_all, cov_pos, cfg, tier_idx, strategies=STRATEGIES):
    frames, ic_used = build_weights(returns, pred, cov_all, cov_pos, cfg, tier_idx, strategies)
    check_constraints(frames, cfg, tier_idx)
    daily, turnover = {}, {}
    for s, frame in frames.items():
        monthly_backtest(returns, frame)               # validates the weights (dates, sum to one)
        daily[s], turnover[s] = drift(returns, frame)
    daily = pd.DataFrame(daily)
    return frames, daily, summarise(daily, turnover, frames, "equal_weight"), ic_used


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--returns", type=Path, default=PROJECT / "data/processed/returns/test_returns.csv")
    p.add_argument("--predictions-dir", type=Path, default=PROJECT / "data/predictions")
    p.add_argument("--forecast", default="fama_macbeth", help="Part 1 model used as the return forecast")
    p.add_argument("--covariance", type=Path, default=PROJECT / "data/risk/covariance_forecasts.npz")
    p.add_argument("--cov-model", default=None, help="sample / ledoit_wolf / ewma (default: validation-preferred)")
    p.add_argument("--cap", type=float, default=0.10)
    p.add_argument("--floor", type=float, default=0.005)
    p.add_argument("--tier-band", type=float, default=0.15)
    p.add_argument("--te-budget", type=float, default=0.02, help="annual tracking-error budget of active_mvo")
    p.add_argument("--out", type=Path, default=PROJECT / "data/portfolio")
    a = p.parse_args()

    returns = read_returns(a.returns)
    store = np.load(a.covariance, allow_pickle=True)
    model = a.cov_model or str(store["preferred_model"])
    cov_all, cov_dates = store[model], pd.DatetimeIndex(store["dates"]).astype(returns.index.dtype)
    if list(store["tickers"]) != list(returns.columns) or not cov_dates.equals(returns.index):
        raise ValueError("Covariance forecasts must share tickers and dates with the test returns.")
    cov_pos = {d: i for i, d in enumerate(cov_dates)}
    tiers = size_tiers(returns.columns)
    tier_idx = [np.array([returns.columns.get_loc(t) for t in names]) for names in tiers.values()]
    pred = read_returns(a.predictions_dir / f"{a.forecast}.csv")

    sets = {
        "long_only": Config(te_budget=a.te_budget),
        "constrained": Config(floor=a.floor, cap=a.cap, tier_band=a.tier_band, te_budget=a.te_budget),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tiers.values(), index=tiers.keys()).T.to_csv(a.out / "size_tiers.csv", index=False)
    forecast_quality(a.predictions_dir, returns).to_csv(a.out / "forecast_quality.csv")

    summaries = {}
    for name, cfg in sets.items():
        frames, daily, summary, ic_used = run(returns, pred, cov_all, cov_pos, cfg, tier_idx)
        summaries[name] = summary
        folder = a.out / name
        folder.mkdir(exist_ok=True)
        for s, frame in frames.items():
            frame.to_csv(folder / f"weights_{s}.csv")
        daily.to_csv(folder / "daily_returns.csv")
        pd.DataFrame({s: monthly_backtest(returns, f)["portfolio_return"] for s, f in frames.items()}
                     ).to_csv(folder / "monthly_returns.csv")
        summary.to_csv(folder / "performance_summary.csv")
        pd.DataFrame({s: f.mean() for s, f in frames.items()}).to_csv(folder / "average_weights.csv")
        ic_used.to_csv(folder / "bl_ic_used.csv")
        print(f"\n=== {name} | covariance={model} | forecast={a.forecast} ===")
        print(summary.round(4).to_string())

    # How much does the choice of return model matter?  (forecast-using strategies only)
    cfg = sets["constrained"]
    rows = []
    for path in sorted(a.predictions_dir.glob("*.csv")):
        _, _, summary, _ = run(returns, read_returns(path), cov_all, cov_pos, cfg, tier_idx,
                               ("equal_weight", "black_litterman", "black_litterman_monthly_ic", "active_mvo"))
        for s in ("black_litterman", "black_litterman_monthly_ic", "active_mvo"):
            rows.append({"forecast": path.stem, "strategy": s, **summary.loc[s]})
    pd.DataFrame(rows).to_csv(a.out / "sensitivity_return_model.csv", index=False)

    # How much risk we take against 1/N (active_mvo only)
    rows = []
    for budget in (0.01, 0.02, 0.04, 0.06):
        _, _, summary, _ = run(returns, pred, cov_all, cov_pos, Config(
            floor=a.floor, cap=a.cap, tier_band=a.tier_band, te_budget=budget), tier_idx,
            ("equal_weight", "active_mvo"))
        rows.append({"te_budget": budget, **summary.loc["active_mvo"]})
    pd.DataFrame(rows).to_csv(a.out / "sensitivity_te_budget.csv", index=False)


if __name__ == "__main__":
    main()
