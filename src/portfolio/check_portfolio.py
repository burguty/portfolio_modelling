"""Sanity checks for portfolio_construction.py. Run:  python src/portfolio/check_portfolio.py
Each line prints a result you can compare with the expectation in brackets."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import portfolio_construction as pc  # noqa: E402

P = pc.PROJECT
r = pd.read_csv(P / "data/processed/returns/test_returns.csv", index_col=0, parse_dates=True)
store = np.load(P / "data/risk/covariance_forecasts.npz", allow_pickle=True)
cov_all = store["ledoit_wolf"]
pos = {d: i for i, d in enumerate(pd.DatetimeIndex(store["dates"]))}
pred = pd.read_csv(P / "data/predictions/fama_macbeth.csv", index_col=0, parse_dates=True)
tiers = pc.size_tiers(P / "data/processed/characteristics/train_characteristics.npz")
tidx = [np.array([r.columns.get_loc(t) for t in v]) for v in tiers.values()]
n = 30
d = r.index[~r.index.to_period("M").duplicated()][30]          # one arbitrary rebalance month
cov = cov_all[pos[d]] * 21
L = np.linalg.cholesky(cov * pc.SCALE)
long_only = pc.Config()
constrained = pc.Config(floor=0.005, cap=0.10, tier_band=0.15)
kw = lambda c: dict(cov=cov, L=L, cfg=c, tier_idx=tidx)
scipy_solve = lambda f: minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(0, 1)] * n,
                                 constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
                                 options={"ftol": 1e-14, "maxiter": 1000}).x

w = pc.w_gmv(**kw(long_only)); ref = scipy_solve(lambda x: x @ cov @ x)
print(f"1 GMV risk: ours {w @ cov @ w:.6e} vs scipy {ref @ cov @ ref:.6e}   [equal]")

w = pc.w_risk_parity(**kw(long_only)); rc = w * (cov @ w) / (w @ cov @ w)
print(f"2 Risk parity contributions: min {rc.min():.4f}, max {rc.max():.4f}   [both 1/30 = 0.0333]")

sig = np.sqrt(np.diag(cov)); ratio = lambda x: (x @ sig) / np.sqrt(x @ cov @ x)
w = pc.w_max_diversification(**kw(long_only)); ref = scipy_solve(lambda x: -ratio(x))
print(f"3 Diversification ratio: ours {ratio(w):.4f} vs scipy {ratio(ref):.4f}   [equal]")

for name, fn in (("gmv", pc.w_gmv), ("max_div", pc.w_max_diversification), ("risk_parity", pc.w_risk_parity)):
    w = fn(**kw(constrained))
    print(f"4 {name}: min {w.min():.4f}, max {w.max():.4f}, sum {w.sum():.6f}, tier shares "
          f"{np.round([w[i].sum() for i in tidx], 3)}   [min>=0.005, max<=0.10, sum=1, tiers in 0.183-0.483]")

w_b = np.full(n, 1 / n)
mu = pc.black_litterman_mu(cov, w_b, np.zeros(n), constrained)
w = pc.w_mean_variance(mu=mu, delta=2.5, **kw(constrained))
print(f"5 Black-Litterman with no views: max |w - 1/N| = {abs(w - w_b).max():.1e}   [about 0]")

z = ((pred.loc[d] - pred.loc[d].mean()) / pred.loc[d].std()).to_numpy()
w = pc.w_active_mvo(z=z, w_b=w_b, **kw(constrained)); x = w - w_b
print(f"6 Active MVO tracking error: {100 * np.sqrt(x @ cov @ x) * np.sqrt(252 / 21):.2f}% a year   [<= 2%]")

frames, daily, _, _ = pc.run(r, pred, cov_all, pos, constrained, tidx, ("equal_weight",))
team = pd.read_csv(P / "data/backtest/monthly_returns.csv", index_col=0, parse_dates=True)
mine = pc.monthly_backtest(r, frames["equal_weight"])
print(f"7 1/N matches the team's backtest file: {np.allclose(mine.portfolio_return, team.portfolio_return)}   [True]")
comp = (1 + daily["equal_weight"]).groupby(r.index.to_period("M")).prod() - 1
print(f"8 Daily returns compound to the monthly returns: {np.allclose(comp.values, mine.portfolio_return.values)}   [True]")

r2, p2 = r.copy(), pred.copy()
r2.loc[r2.index > d] *= -1; p2.loc[p2.index > d] *= 7           # scramble everything after d
a, _ = pc.build_weights(r, pred, cov_all, pos, constrained, tidx, ("black_litterman", "active_mvo"))
b, _ = pc.build_weights(r2, p2, cov_all, pos, constrained, tidx, ("black_litterman", "active_mvo"))
for s in a:
    print(f"9 No look-ahead, {s}: weights on {d.date()} change by {abs(a[s].loc[d] - b[s].loc[d]).max():.1e}   [0]")
