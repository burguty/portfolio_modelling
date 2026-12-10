# Part 4 notes: out-of-sample performance evaluation

Run all tables and figures (from `portfolio_modelling/`):
```powershell
python src/evaluation/run_evaluation.py
```
Verify replay, constraints, and determinism:
```powershell
python src/evaluation/check_evaluation.py
```
Interactive summary: `src/evaluation/performance_evaluation.ipynb`.
Outputs are written to `data/evaluation/tables/` and `data/evaluation/figures/`. The pipeline reads strategies from `data/portfolio/` and covariance forecasts from `data/risk/covariance_forecasts.npz` dynamically.

## 1. Setup and audit
- Sample: 30 CSI 500 stocks (10 small / 10 mid / 10 large as of Dec 31, 2018), 1,376 trading days (`2019-01-02` to `2024-08-30`), 68 monthly rebalances (`2019-01-02` to `2024-08-01`).
- Primary inputs: Part 1 `fama_macbeth` return forecasts and Part 2 `ledoit_wolf` covariance forecasts across all 8 Part 3 allocation rules under `constrained` (0.5% to 10% weights, official Dec 2018 size tiers within 1/3 +- 15 pp) and `long_only`.
- Definitions: geometric CAGR for annualized return, daily sample volatility x sqrt(252), signed maximum drawdown (negative), historical 95% daily VaR and Expected Shortfall as positive losses, and average one-way monthly turnover over rebalances 2 to 68.
- Risk-free rate: official Sharpe (`sharpe_rf`) subtracts aligned daily `Data/risk_free.csv` (mean 0.00653%/day, ~1.65%/yr on a 252-day basis). Zero-risk-free Sharpe (`sharpe_rf0`) is reported alongside to match Part 3's table.
- Independent replay (`audit_report.csv`): replaying drifting weights matches Part 3 `daily_returns.csv` to `6.8e-16` (`constrained`) and `1.5e-15` (`long_only`), and matches `performance_summary.csv` to `< 3.2e-14`. All box and Dec 2018 tier bounds hold on 68/68 rebalances.

## 2. Scorecard and statistical significance (constrained)

| Strategy | Ann. ret | Ann. vol | Sharpe (rf) | Sharpe (rf=0) | Max DD | 95% ES | TE vs 1/N | TO / mo | Eff. N | dSR 95% CI | Boot p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| equal_weight | 9.14% | 21.45% | 0.439 | 0.516 | -29.4% | 3.13% | - | 3.4% | 30.0 | - | - |
| gmv | 8.32% | 18.96% | 0.430 | 0.517 | -25.3% | 2.74% | 8.59% | 9.2% | 14.0 | [-0.352, +0.338] | 0.960 |
| max_diversification | 9.36% | 21.11% | 0.452 | 0.530 | -26.9% | 2.97% | 7.29% | 10.1% | 15.2 | [-0.297, +0.311] | 0.934 |
| risk_parity | 9.20% | 20.53% | 0.451 | 0.532 | -27.9% | 2.99% | 2.27% | 4.0% | 28.3 | [-0.068, +0.096] | 0.764 |
| mvo_raw | 10.77% | 24.09% | 0.477 | 0.546 | -34.6% | 3.48% | 9.66% | 46.1% | 11.6 | [-0.286, +0.386] | 0.825 |
| black_litterman | 8.50% | 23.08% | 0.398 | 0.470 | -33.3% | 3.40% | 5.82% | 31.9% | 18.9 | [-0.231, +0.156] | 0.690 |
| black_litterman_monthly_ic | 7.88% | 21.43% | 0.385 | 0.462 | -29.4% | 3.15% | 1.46% | 6.7% | 29.0 | [-0.123, -0.000] | 0.079 |
| active_mvo | 9.40% | 22.00% | 0.444 | 0.519 | -30.2% | 3.22% | 2.63% | 15.7% | 26.5 | [-0.092, +0.106] | 0.915 |

- Including the risk-free rate lowers every Sharpe by ~0.07-0.09 and puts `gmv` (0.430) slightly below `1/N` (0.439), whereas `gmv` sat marginally above `1/N` under `rf = 0`.
- Stationary block bootstrap (`B = 5,000`, expected block length `L = 21` trading days) matches the analytical Memmel (2003) test across all strategies. No strategy beats `1/N` significantly: White's Reality Check across all 7 strategies gives one-sided `p = 0.820` (`max-t p = 0.885`) in `constrained` and `p = 0.762` (`max-t p = 0.886`) in `long_only`, consistent with DeMiguel, Garlappi & Uppal (2009).
- Risk-only strategies do reduce realized risk: `gmv` cuts volatility by 2.5 pp, max drawdown by 4.1 pp, 95% ES by 0.39 pp, and longest underwater stretch from 720 to 367 days. `risk_parity` and `max_diversification` also lower volatility and drawdown while slightly exceeding `1/N` return.

## 3. Attribution and crisis behavior
- Crisis windows (`fig1_wealth_drawdown.png`, `fig3_calendar_and_stress.png`): risk-only portfolios protected capital in every major A-share selloff.
  - COVID-19 (Q1 2020): `1/N` -12.6% vs `max_diversification` -9.8%, `gmv` -10.9%, `risk_parity` -12.0% (forecast strategies -13.7% to -14.9%).
  - 2022 bear market: `1/N` -15.8% vs `gmv` -12.6%, `risk_parity` -14.6%.
  - Early-2024 small-cap crunch: `1/N` -19.4% vs `gmv` -12.6%, `max_diversification` -16.4%, `risk_parity` -17.6% (forecast strategies -20.3% to -21.7%).
- Concentration in `mvo_raw` (`fig4_attribution_tier_stock.png`): `mvo_raw` trailed `1/N` in 4 of 6 calendar years (2019, 2020, 2021, 2023). Under Carino (1999) multi-period linking, one stock (`000062.SZ`, +26.41% active contribution) accounts for nearly twice `mvo_raw`'s entire +13.61% cumulative gross active return; within-tier Brinson stock selection was -14.52%.
- `black_litterman_monthly_ic` (`bl_ic_diagnostics.csv`): its expanding monthly IC hit the 0.0 floor on `2019-03-01` and stayed at 0.0 for 63 of 68 months (92.7%), so it held exact `1/N` from 2020 to 2024. Its entire -9.90% lag occurred in early 2019 (`603000.SH` alone -6.92%).
- Factor regressions (`fig5_factor_exposures.png`, 68 months, Newey-West 3 lags): no strategy has statistically significant alpha in FF5 or HXZ (`|t| < 0.65`). In FF5 active regressions against `1/N` (MKT beta 1.152), defensive tilts explain the crash protection: `gmv` has active MKT -0.134 (`t = -2.57`) and HML +0.111 (`t = +3.38`, R^2 = 27.7%); `risk_parity` has active MKT -0.033 (`t = -2.49`) and HML +0.027 (`t = +3.37`, R^2 = 29.5%). HXZ shows the same negative active MKT tilt (`gmv` -0.211, `t = -3.81`; `risk_parity` -0.052, `t = -3.58`).

## 4. Implementation frictions and links to Parts 1-3
- Transaction costs (`fig2_cost_decay_and_bootstrap.png`): at realistic China A-share costs of 15-30 bps/side, high-turnover forecast strategies fall well below `1/N` (0.433 at 15 bps, 0.427 at 30 bps):
  - `mvo_raw` (46.1%/mo turnover): break-even 9.0 bps/side; net Sharpe drops to 0.407 at 15 bps and 0.337 at 30 bps.
  - `active_mvo` (15.7%/mo): break-even 3.8 bps/side (0.418 at 15 bps).
  - `max_diversification` (10.1%/mo): break-even 16.6 bps/side (0.434 at 15 bps).
  - `risk_parity` (4.0%/mo): break-even 151.0 bps/side; remains ahead of `1/N` across the full 0-50 bps range (0.444 at 15 bps, 0.437 at 30 bps, 0.428 at 50 bps).
- Trading restrictions (`tradability_frictions_constrained.csv`): enforcing `BLACKLIST.pkl` (3 exits on `002092.SZ` in May-Jul 2024 before its -15.4% drop) and `UNTRADABLE.pkl` (5 prior-close locks) across all strategies and `1/N` raises returns slightly (+0.04 to +0.20 pp/yr) without changing rankings.
- Risk calibration and covariance ablation (`fig6_risk_calibration_and_cov_ablation.png`): the Bias Statistic `std(r / sigma_hat)` is higher on variance-minimizing portfolios (`gmv` 1.087-1.136, `max_diversification` 1.075-1.131) than on `1/N` (1.016-1.073), reflecting eigenfactor bias. `ewma` has the tightest daily calibration (1.016 on `1/N`) while `ledoit_wolf` (1.073) shrinks positive correlations toward zero, but in optimization `ledoit_wolf` gives the lowest turnover (`gmv` 9.2% vs 12.3% EWMA) and shallowest drawdowns (`gmv` -25.3% vs -30.5%; `max_diversification` -26.9% vs -38.1%).
- Return-model and constraint ablations (`fig7_parts1_and_3_ablations.png`): `fama_macbeth` has positive 1-day IC (+0.019, `t = 2.73`) but near-zero 1-month IC (-0.009, `t = -0.29`); swapping all 7 Part 1 models into Black-Litterman shows negative-IC models (`pca_factor`, `factor`) matching or beating `fama_macbeth`. Adding Part 3's constraints lifts `gmv` by +2.18 pp/yr (+0.104 Sharpe), `max_diversification` by +1.35 pp/yr (+0.061 Sharpe), and cuts `mvo_raw` volatility by 18.4 pp and max drawdown by 12.6 pp (Eff. N 1.8 to 11.6).

## 5. Summary
- Over 2019-2024 on 30 CSI 500 stocks, no strategy beats `1/N` with statistical significance (White's Reality Check `p = 0.82`), and raw mean-variance plug-in fails once transaction costs (>= 9 bps/side) and single-stock concentration (`000062.SZ`) are accounted for.
- Constrained Risk Parity (Ledoit-Wolf) is the strongest practical choice: it reduces volatility (20.5% vs 21.5%), drawdown (-27.9% vs -29.4%), and tail ES (2.99% vs 3.13%), cushions all three A-share selloffs via statistically significant low-beta and value tilts, adds minimal turnover (4.0% vs 3.4%), and stays ahead of `1/N` net of 15-30 bps trading costs.
- Main improvement for future work: match Part 1's forecast horizon to the 1-month holding period, and test constant-correlation or factor-model shrinkage in Part 2 to improve daily risk calibration without EWMA's turnover spike.
