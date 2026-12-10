# Sanity checks for Part 4 evaluation: python src/evaluation/check_evaluation.py

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribution as attr  # noqa: E402
import diagnostics as diag  # noqa: E402
import metrics as m  # noqa: E402


def main() -> None:
    asset_returns = m.load_test_returns()
    risk_free = m.load_risk_free(asset_returns.index)

    for regime in ("constrained", "long_only"):
        audit_df, replays = m.audit_regime(asset_returns, regime=regime)
        assert audit_df["all_checks_passed"].all(), f"Audit failed for {regime}"
        weights_map = m.load_regime_weights(regime=regime)
        scorecard = m.build_scorecard(replays, weights_map, risk_free)
        part3_perf = pd.read_csv(
            m.PROJECT / "data" / "portfolio" / regime / "performance_summary.csv", index_col=0
        )
        max_p3_diff = max(
            float(np.abs(scorecard["sharpe_rf0"] - part3_perf["sharpe_ratio"]).max()),
            float(np.abs(scorecard["ann_return"] - part3_perf["annualised_return"]).max()),
            float(np.abs(scorecard["max_drawdown"] - part3_perf["max_drawdown"]).max()),
            float(np.abs(scorecard["avg_monthly_turnover"] - part3_perf["avg_monthly_turnover"]).max()),
        )
        assert max_p3_diff < 1e-10
        print(
            f"{regime:11s} | replay diff={audit_df['max_daily_replay_diff'].max():.2e}, "
            f"summary diff={max_p3_diff:.2e}, constraints=ok"
        )

        # Verify attribution accounting identities and 68-month factor alignment
        attr.size_tier_attribution(asset_returns, replays)
        attr.stock_level_attribution(asset_returns, replays)
        factor_df = attr.factor_regressions(replays, risk_free, nw_lags=3)
        assert (factor_df["n_months"] == 68).all()

        # Verify cost monotonicity and 0 bps match
        cost_grid, _ = diag.transaction_cost_analysis(replays, risk_free)
        g0 = cost_grid[cost_grid["cost_bps_per_side"] == 0.0].set_index("strategy")
        assert np.allclose(g0["ann_return"], scorecard.loc[g0.index, "ann_return"], atol=1e-12)
        for strat in replays:
            s_rets = cost_grid[cost_grid["strategy"] == strat].sort_values("cost_bps_per_side")["ann_return"]
            assert (np.diff(s_rets) <= 1e-12).all()

        diag.tradability_friction_analysis(asset_returns, weights_map, replays, risk_free)
        diag.risk_calibration_analysis(asset_returns, replays)

    # Verify stationary block bootstrap determinism and average block length (~21d)
    idx1 = m.stationary_bootstrap_indices(len(asset_returns), n_boot=200, avg_block_len=21.0, seed=4020)
    idx2 = m.stationary_bootstrap_indices(len(asset_returns), n_boot=200, avg_block_len=21.0, seed=4020)
    assert np.array_equal(idx1, idx2)
    emp_block_len = 1.0 / float((idx1[:, 1:] != (idx1[:, :-1] + 1) % len(asset_returns)).mean())
    assert 18.0 < emp_block_len < 24.5
    print(f"bootstrap   | deterministic=ok, empirical block length={emp_block_len:.2f}d")

    cov_abl = diag.covariance_model_ablation(asset_returns, risk_free, regime="constrained")
    print(f"cov models  | {', '.join(cov_abl['cov_model'].unique())}")


if __name__ == "__main__":
    main()
