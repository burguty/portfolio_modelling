# Part 3 notes: portfolio construction

Run: `python src/portfolio/portfolio_construction.py` (needs `pip install -r requirements.txt`, now includes `cvxpy`).
Everything below is reproduced by that one script; results are in `data/portfolio/`.

## 1. Setup
- Weights reset on the first trading day of each test month (68 rebalances, 2019-01 to 2024-08), using the forecasts
  dated that day. Holdings drift with prices between rebalances.
- Return input: Part 1 forecasts (default `fama_macbeth`). Risk input: Part 2 covariance, Ledoit-Wolf (validation-preferred),
  scaled to a monthly horizon (x21).
- Benchmark: 1/N.

## 2. Constraints (applied identically to every optimiser)
| Set | Constraints |
|---|---|
| `long_only` | sum w = 1, w >= 0 (required by the project brief) |
| `constrained` | + 0.5% <= w_i <= 10% for every stock; + each size tier (small / mid / large, 10 stocks each) within 1/3 +- 15 pp |

Why: caps and floors stop the optimiser from putting most of the money in one or two stocks and force all 30 names to be held
(estimation error in 30 stocks is large relative to the signal). The tier band stops an unintended large bet on size.
Size tiers use the official December 31, 2018 formation-date CSI 500 tiers from `src/preprocessing/select_csi500.py`
(10 small / 10 mid / 10 large, `seed=4020`). `data/portfolio/size_tiers.csv` lists them.
The script checks after every run that all constraints hold at every rebalance.

## 3. Methods
| Strategy | Uses return forecast? | Idea |
|---|---|---|
| equal_weight | no | benchmark |
| gmv | no | minimise w'Σw |
| max_diversification | no | maximise w'σ / sqrt(w'Σw) |
| risk_parity | no | equal risk contributions (constrained version: closest feasible) |
| mvo_raw | yes, fully | max w'μ - δ/2 w'Σw with μ = raw forecast (naive plug-in; reference) |
| black_litterman | yes, via views | prior π = δ Σ w_1/N (so the prior optimum is 1/N); views q = π + α, α = IC x σ_i x z_i (Grinold's rule, z = cross-sectional z-score of the forecast); IC = the model's realised **daily** IC so far |
| black_litterman_monthly_ic | yes, via views | same, but IC = realised IC of the forecast over the **one-month holding period** |
| active_mvo | yes (ranking) | max α'w - γ/2 (w-w_b)'Σ(w-w_b) with γ set so the tracking error vs 1/N equals a budget (default 2% a year). The forecast ranking is always used; the budget alone sets how far we move from 1/N |

Every IC track record uses only data before the rebalance date, is shrunk toward a prior IC of 0.02, and is floored at 0.

## 4. Why the return forecast has to be handled carefully (the justification)
1. **Horizon mismatch.** Part 1 forecasts the *next day's* return. Part 3 holds for a *month*. Measured on what the strategy needs
   (the forecast on the rebalance day vs the stock's return over that month), the Fama-MacBeth IC is -0.009 (t = -0.29, 68 months).
   No model has a statistically significant monthly IC; the best, Characteristic, has 0.029 (t = 0.83). See `forecast_quality.csv`.
2. **The signal is small even at its own horizon.** Fama-MacBeth's daily IC is 0.019 (t = 2.7): statistically detectable but economically tiny.
   By Grinold's rule the expected alpha of a stock one standard deviation above average is IC x monthly vol, about 0.019 x 11.6% = 0.22% a month.
   The standard error of a stock's average monthly return after 68 months is about 1.4%, i.e. 6 times larger. Plugging raw forecasts into an
   optimiser treats them as exact.
3. **Mean-variance amplifies errors.** The optimiser puts the most weight where forecasts are largest, which is where the error is largest.
   The naive plug-in (`mvo_raw`, long-only) ends up with an effective N of 1.8 stocks, a 71.7% average maximum weight and a -47% maximum drawdown.
   Constraints fix the concentration, but turnover is still 46% a month.
4. **Team's own evidence.** In `model_comparison.csv` no model beats a forecast of zero on squared error (OOS R-squared vs zero <= 0 for the Fama-MacBeth model,
   and about 0 for the best others).

Hence the design: use risk inputs (reliable) for the core strategies, and bring the return forecasts in through **controlled** channels
(Black-Litterman views scaled by evidence, or a tracking-error budget around 1/N), not as raw expected returns.

## 5. Results (constrained set, Fama-MacBeth forecast, Ledoit-Wolf covariance, 2019-01 to 2024-08)
| Strategy | Ann. return | Ann. vol | Sharpe (excess of rf) | Sharpe (rf = 0) | Max DD | TE vs 1/N | IR vs 1/N | t-stat of active return | Monthly turnover |
|---|---|---|---|---|---|---|---|---|---|
| equal_weight | 9.1% | 21.5% | 0.44 | 0.52 | -29.4% | - | - | - | 3.4% |
| gmv | 8.3% | 19.0% | 0.43 | 0.52 | -25.3% | 8.6% | -0.15 | -0.34 | 9.2% |
| max_diversification | 9.4% | 21.1% | 0.45 | 0.53 | -26.9% | 7.3% | 0.02 | 0.04 | 10.1% |
| risk_parity | 9.2% | 20.5% | 0.45 | 0.53 | -27.9% | 2.3% | -0.06 | -0.15 | 4.0% |
| mvo_raw | 10.8% | 24.1% | 0.48 | 0.55 | -34.6% | 9.7% | 0.22 | 0.50 | 46.1% |
| black_litterman | 8.5% | 23.1% | 0.40 | 0.47 | -33.3% | 5.8% | -0.04 | -0.09 | 31.9% |
| black_litterman_monthly_ic | 7.9% | 21.4% | 0.39 | 0.46 | -29.4% | 1.5% | -0.80 | -1.86 | 6.7% |
| active_mvo | 9.4% | 22.0% | 0.44 | 0.52 | -30.2% | 2.6% | 0.13 | 0.31 | 15.7% |

**Sharpe convention (use this in the presentation and report).** The headline Sharpe is the one *excess of the risk-free rate*
(about 1.65% a year), the standard definition, and it is the number Part 4 reports (`sharpe_rf` in
`data/evaluation/tables/scorecard_constrained.csv`). This Part 3 output (`data/portfolio/*/performance_summary.csv`, column `sharpe_ratio`)
uses a zero risk-free rate, so it is higher by about 0.07-0.09 for every strategy; the ranking is almost unchanged, but gmv falls slightly
below 1/N once the risk-free rate is subtracted (0.430 vs 0.439). Both are shown above so the tables in Parts 3 and 4 can be matched.

Honest reading:
- **No strategy beats 1/N with statistical significance** (all |t| < 2 over 68 months). Do not present small Sharpe gaps as skill.
- The risk-only strategies lower volatility and drawdown (gmv: vol 19.0%, DD -25.3%) but give up return, so Sharpe is about the same as 1/N (gmv is marginally below it once the risk-free rate is subtracted).
- `mvo_raw` has the highest Sharpe here, but it is the least reliable result: it needs 46% monthly turnover, a 9.7% tracking error, and its
  active-return t-stat is 0.5. Its constraint-free version had a -47% drawdown. Transaction costs are not charged in these numbers.
- Evidence the differences are noise: using a model with *negative* IC (e.g. pca_factor) as the return forecast gives Black-Litterman results as good as or better
  than Fama-MacBeth (`sensitivity_return_model.csv`). If the forecasts carried information, ordering by IC should show up in performance.
- `active_mvo` information ratio is stable (about 0.13-0.14) for tracking-error budgets from 1% to 6% (`sensitivity_te_budget.csv`), so the result does not depend on the budget I picked.
- Constraints help: compare `long_only` and `constrained` summaries. The unconstrained gmv puts up to 23% in one stock (average maximum weight) and loses 3 points of return a year versus 1/N.

## 6. Caveats to state in the report
- The Fama-MacBeth model was chosen as the default because it achieved the highest 2018 validation Pearson IC (`+0.0619` vs. next-best `+0.0104`, strictly out of sample before the 2019–2024 test period) as well as the highest test IC (`+0.0194`). `sensitivity_return_model.csv` also shows portfolio results across all seven return models.
- Constraint levels (10% cap, 0.5% floor, +-15 pp tier band, 2% TE budget, risk aversion 2.5, tau 0.05) were fixed in advance and not tuned on test results.
- The 5.7-year test period (68 monthly rebalances) is short; no transaction costs are modelled.
- Size tiers use the official December 31, 2018 formation-date CSI 500 selection tiers (`src/preprocessing/select_csi500.py`, `seed=4020`) rather than training-sample averages, matching the universe selection and Part 4 attribution.
