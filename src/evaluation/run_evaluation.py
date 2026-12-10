# End-to-end Part 4 evaluation runner: python src/evaluation/run_evaluation.py

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attribution as attr  # noqa: E402
import diagnostics as diag  # noqa: E402
import metrics as m  # noqa: E402
import plots  # noqa: E402


def run_all(
    raw_dir: Path | str | None = None,
    out_dir: Path | None = None,
    n_boot: int = 5000,
    avg_block_len: float = 21.0,
    seed: int = 4020,
    run_cov_ablation: bool = True,
) -> dict[str, object]:
    base_out = out_dir or (m.PROJECT / "data" / "evaluation")
    tables_dir = base_out / "tables"
    figures_dir = base_out / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    asset_returns = m.load_test_returns()
    risk_free = m.load_risk_free(asset_returns.index, raw_dir=raw_dir)
    risk_free.to_frame().to_csv(base_out / "aligned_risk_free.csv")

    results: dict[str, object] = {
        "asset_returns": asset_returns,
        "risk_free": risk_free,
        "regimes": {},
    }
    all_audits = []

    for regime in ("constrained", "long_only"):
        audit_df, replays = m.audit_regime(asset_returns, regime=regime)
        if not audit_df["all_checks_passed"].all():
            raise RuntimeError(f"Audit checks failed for {regime}:\n{audit_df}")
        all_audits.append(audit_df)

        weights_map = m.load_regime_weights(regime=regime)
        daily_df = pd.DataFrame({s: rep["daily_returns"] for s, rep in replays.items()})

        scorecard = m.build_scorecard(replays, weights_map, risk_free)
        boot_df, rc_summary = m.bootstrap_sharpe_tests(
            daily_df, risk_free, n_boot=n_boot, avg_block_len=avg_block_len, seed=seed
        )
        cal_df = attr.calendar_year_performance(daily_df, risk_free)
        stress_df = attr.stress_episode_performance(daily_df, risk_free)
        tier_df = attr.size_tier_attribution(asset_returns, replays)
        stock_detail, stock_summary = attr.stock_level_attribution(asset_returns, replays)
        factor_df = attr.factor_regressions(replays, risk_free, nw_lags=3)
        cost_grid, breakeven = diag.transaction_cost_analysis(replays, risk_free)
        fric_df, events_df = diag.tradability_friction_analysis(
            asset_returns, weights_map, replays, risk_free, raw_dir=raw_dir
        )
        calib_df = diag.risk_calibration_analysis(asset_returns, replays)

        scorecard.to_csv(tables_dir / f"scorecard_{regime}.csv")
        boot_df.to_csv(tables_dir / f"bootstrap_tests_{regime}.csv")
        pd.DataFrame([rc_summary]).to_csv(tables_dir / f"reality_check_{regime}.csv", index=False)
        cal_df.to_csv(tables_dir / f"calendar_years_{regime}.csv", index=False)
        stress_df.to_csv(tables_dir / f"stress_episodes_{regime}.csv", index=False)
        tier_df.to_csv(tables_dir / f"size_tier_attribution_{regime}.csv", index=False)
        stock_detail.to_csv(tables_dir / f"stock_attribution_detail_{regime}.csv", index=False)
        stock_summary.to_csv(tables_dir / f"stock_attribution_summary_{regime}.csv")
        factor_df.to_csv(tables_dir / f"factor_regressions_{regime}.csv", index=False)
        cost_grid.to_csv(tables_dir / f"cost_sensitivity_{regime}.csv", index=False)
        breakeven.to_csv(tables_dir / f"cost_breakeven_{regime}.csv")
        fric_df.to_csv(tables_dir / f"tradability_frictions_{regime}.csv")
        calib_df.to_csv(tables_dir / f"risk_calibration_{regime}.csv", index=False)
        if regime == "constrained":
            events_df.to_csv(tables_dir / "tradability_events_log.csv", index=False)

        results["regimes"][regime] = {
            "audit": audit_df,
            "replays": replays,
            "weights": weights_map,
            "daily_returns": daily_df,
            "scorecard": scorecard,
            "bootstrap": boot_df,
            "reality_check": rc_summary,
            "calendar_years": cal_df,
            "stress_episodes": stress_df,
            "size_tier": tier_df,
            "stock_detail": stock_detail,
            "stock_summary": stock_summary,
            "factor_regressions": factor_df,
            "cost_grid": cost_grid,
            "cost_breakeven": breakeven,
            "tradability_frictions": fric_df,
            "tradability_events": events_df,
            "risk_calibration": calib_df,
        }

    pd.concat(all_audits, ignore_index=True).to_csv(tables_dir / "audit_report.csv", index=False)

    con_abl = diag.constraint_ablation(
        results["regimes"]["constrained"]["scorecard"],
        results["regimes"]["long_only"]["scorecard"],
    )
    con_abl.to_csv(tables_dir / "ablation_constraints.csv")

    ret_abl, bl_ic_diag = diag.return_model_ablation()
    ret_abl.to_csv(tables_dir / "ablation_return_models.csv", index=False)
    bl_ic_diag.to_csv(tables_dir / "bl_ic_diagnostics.csv")

    cov_cache = tables_dir / "ablation_covariance_constrained.csv"
    if run_cov_ablation:
        cov_abl = diag.covariance_model_ablation(asset_returns, risk_free, regime="constrained")
        cov_abl.to_csv(cov_cache, index=False)
    elif cov_cache.exists():
        cov_abl = pd.read_csv(cov_cache)
    else:
        raise FileNotFoundError(f"Missing cached covariance ablation at {cov_cache}")

    con = results["regimes"]["constrained"]
    lo = results["regimes"]["long_only"]
    fig_paths = plots.generate_all_figures(
        replays_con=con["replays"],
        scorecard_lo=lo["scorecard"],
        scorecard_con=con["scorecard"],
        boot_con=con["bootstrap"],
        rc_con=con["reality_check"],
        cal_con=con["calendar_years"],
        stress_con=con["stress_episodes"],
        tier_con=con["size_tier"],
        stock_summary_con=con["stock_summary"],
        factor_con=con["factor_regressions"],
        cost_grid_con=con["cost_grid"],
        calib_con=con["risk_calibration"],
        cov_abl_con=cov_abl,
        ret_abl=ret_abl,
        out_dir=figures_dir,
    )

    results["ablation_constraints"] = con_abl
    results["ablation_return_models"] = ret_abl
    results["bl_ic_diagnostics"] = bl_ic_diag
    results["ablation_covariance"] = cov_abl
    results["figure_paths"] = fig_paths
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 4 portfolio evaluation.")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--block-len", type=float, default=21.0)
    parser.add_argument("--seed", type=int, default=4020)
    parser.add_argument("--skip-cov-ablation", action="store_true")
    args = parser.parse_args()

    res = run_all(
        raw_dir=args.raw_dir,
        out_dir=args.out,
        n_boot=args.n_boot,
        avg_block_len=args.block_len,
        seed=args.seed,
        run_cov_ablation=not args.skip_cov_ablation,
    )
    print(f"Saved tables to {m.PROJECT / 'data/evaluation/tables'} and {len(res['figure_paths'])} figures to {m.PROJECT / 'data/evaluation/figures'}.")


if __name__ == "__main__":
    main()
