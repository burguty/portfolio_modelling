# Portfolio Modelling (STA4020 Final Project)

Out-of-sample return forecasting, covariance modeling, portfolio construction, and performance evaluation on a fixed 30-stock China A-share CSI 500 universe (`2019-01-02` to `2024-08-30`, 1,376 trading days, 68 monthly rebalances).

## Team and Responsibilities

| Part | Scope | Primary Owner | Main Entry Point |
|---|---|---|---|
| Data & Part 1 | Universe selection, data preparation, return forecasting | Nikita Sevryukov | `src/preprocessing/prepare_data.ipynb`, `src/return_models/` |
| Part 2 | Daily covariance estimation and risk diagnostics | Felicia Agnesta | `src/risk_models/risk_model.py`, `src/risk_models/risk_diagnostics.ipynb` |
| Part 3 | Constrained and long-only portfolio construction | Joanne Marpaung | `src/portfolio/portfolio_construction.py`, `src/portfolio/part3_notes.md` |
| Part 4 | Out-of-sample performance evaluation, attribution, and frictions | Joshua Tannery| `src/evaluation/run_evaluation.py`, `src/evaluation/performance_evaluation.ipynb`, `src/evaluation/part4_notes.md` |

## Universe and Sample Splits

- **Universe:** 30 CSI 500 stocks formed as of `2018-12-31` (10 Small / 10 Mid / 10 Large market-cap tertiles, `seed=4020`, strictly using historical data `<= 2018-12-31` with no test-period survivorship screen; see `src/preprocessing/select_csi500.py`).
- **Train:** `2015-05-14` to `2017-12-29` (646 trading days)
- **Validation:** `2018-01-02` to `2018-12-28` (243 trading days)
- **Out-of-Sample Test:** `2019-01-02` to `2024-08-30` (1,376 trading days, 68 monthly rebalances)

## 2018 Validation Selection Summary

Both upstream inputs fed into the primary Part 3 / Part 4 pipeline were selected strictly on the 2018 validation split:

### Part 1: Return Models (selected by 2018 Validation IC)

| Model | Selected configuration | 2018 Valid IC | 2019–2024 Test IC |
|---|---|---:|---:|
| `fama_macbeth` (selected) | Extended (8 features), rolling 252d | **+0.0619** | +0.0194 |
| `factor` (Observable Factor) | `MKT_EW30`, rolling 126d, AR(1) | +0.0104 | -0.0038 |
| `pca_factor` (PCA Factor) | 1 PC, rolling 126d, AR(1) | +0.0104 | -0.0038 |
| `baseline` | Historical mean, rolling 128d | +0.0101 | -0.0047 |
| `var` | Lag window 2 | +0.0069 | +0.0025 |
| `characteristic` | Extended (8 features) | +0.0016 | +0.0103 |
| `boosting` (CatBoost) | Extended (8 features) | -0.0297 | -0.0159 |

### Part 2: Risk Models (selected by 2018 Validation Gaussian loss, lower is better)

| Model | Selected configuration | 2018 Valid Gaussian loss | 2019–2024 Test Gaussian loss |
|---|---|---:|---:|
| `ledoit_wolf` (selected) | Rolling 252d | **-6.938** | -6.678 |
| `ewma` | Rolling 252d, half-life 63d | -6.910 | -6.661 |
| `sample` | Rolling 252d | -6.901 | -6.621 |

## Sharpe Ratio Convention

The headline Sharpe ratio is **excess of the risk-free rate** (about 1.65% a year), as reported in Part 4 (`sharpe_rf` in `data/evaluation/tables/scorecard_*.csv`;
equal-weight 0.44). Part 3's `performance_summary.csv` column `sharpe_ratio` and the Part 1/3 sensitivity tables use a zero risk-free rate (equal-weight 0.52), which is
about 0.07-0.09 higher for every strategy. Always state which one a number refers to.

## Setup and Run Commands

Install dependencies from the repository root:
```powershell
pip install -r requirements.txt
```

All processed inputs, return predictions, risk forecasts, portfolio weights, and evaluation outputs are already saved under `data/`. To reproduce each stage from the repository root:

1. **Part 1 (Return Models):** Run the model notebooks in `src/return_models/` followed by `src/return_models/model_comparison.ipynb` (writes `data/predictions/*.csv` and `data/results/return_models/`).
2. **Part 2 (Risk Models):**
   ```powershell
   python src/risk_models/risk_model.py
   ```
   Writes `data/risk/covariance_forecasts.npz`, validation/test tables, and `risk_diagnostics.png` (also displayed in `src/risk_models/risk_diagnostics.ipynb`).
3. **Part 3 (Portfolio Construction):**
   ```powershell
   python src/portfolio/portfolio_construction.py
   python src/portfolio/check_portfolio.py
   ```
   Writes `data/portfolio/` (`constrained/` and `long_only/` weights, returns, summaries, and sensitivity tables). See `src/portfolio/part3_notes.md`.
4. **Part 4 (Performance Evaluation):**
   ```powershell
   python src/evaluation/run_evaluation.py
   python src/evaluation/check_evaluation.py
   ```
   Writes all 30 evaluation CSV tables to `data/evaluation/tables/` and 7 figures to `data/evaluation/figures/`. Interactive summary: `src/evaluation/performance_evaluation.ipynb`; written notes: `src/evaluation/part4_notes.md`.

## Repository Structure

```text
data/
  processed/     Aligned daily returns, characteristics, and factor series
  predictions/   Out-of-sample daily return forecasts from all 7 Part 1 models
  results/       Part 1 model comparison tables
  risk/          Daily covariance forecasts (.npz) and Part 2 diagnostics
  portfolio/     Part 3 weights, returns, summaries, and sensitivity tables
  evaluation/    Part 4 aligned caches, 30 evaluation tables, and 7 figures
src/
  preprocessing/ Universe selection (select_csi500.py) and data prep notebook
  return_models/ Part 1 notebooks and evaluation helper
  risk_models/   Part 2 covariance estimator script and diagnostics notebook
  portfolio/     Part 3 optimizer, verification checks, and notes
  evaluation/    Part 4 evaluation modules, runner, checks, notebook, and notes
```
