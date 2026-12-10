# Matplotlib figures for Part 4 performance evaluation.

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from metrics import BENCHMARK  # noqa: E402

STRATEGY_SHORT: dict[str, str] = {
    "equal_weight": "1/N",
    "gmv": "GMV",
    "max_diversification": "Max Div",
    "risk_parity": "Risk Parity",
    "mvo_raw": "MVO Raw",
    "black_litterman": "BL (Daily)",
    "black_litterman_monthly_ic": "BL (Mo IC)",
    "active_mvo": "Active MVO",
}

STRATEGY_COLORS: dict[str, str] = {
    "equal_weight": "#222222",
    "risk_parity": "#1f77b4",
    "max_diversification": "#2ca02c",
    "gmv": "#17becf",
    "active_mvo": "#ff7f0e",
    "mvo_raw": "#d62728",
    "black_litterman": "#9467bd",
    "black_litterman_monthly_ic": "#7f7f7f",
}

COV_COLORS: list[str] = ["#4c72b0", "#dd8452", "#55a868", "#8172b3", "#ccb974", "#64b5cd"]


def _label(name: str) -> str:
    return STRATEGY_SHORT.get(name, name.replace("_", " ").title())


def _color(name: str, idx: int = 0) -> str:
    return STRATEGY_COLORS.get(name, COV_COLORS[idx % len(COV_COLORS)])


def _apply_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 180,
    })


def plot_wealth_and_drawdown(
    daily_returns_df: pd.DataFrame,
    out_path: Path,
    regime_label: str = "Constrained",
) -> None:
    _apply_style()
    wealth = (1.0 + daily_returns_df).cumprod()
    dd = wealth / wealth.cummax() - 1.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]}
    )

    crises = [
        ("2020-01-20", "2020-03-23", "COVID-19"),
        ("2022-01-04", "2022-10-31", "2022 Bear"),
        ("2024-01-02", "2024-02-05", "2024 Crunch"),
    ]
    for start, end, tag in crises:
        s_dt, e_dt = pd.Timestamp(start), pd.Timestamp(end)
        ax1.axvspan(s_dt, e_dt, color="#efefef", zorder=0)
        ax2.axvspan(s_dt, e_dt, color="#efefef", zorder=0)
        ax1.text(
            s_dt + (e_dt - s_dt) / 2, 0.97, tag,
            transform=ax1.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color="#666666",
        )

    for idx, strat in enumerate(daily_returns_df.columns):
        is_bench = strat == BENCHMARK
        is_muted = strat in ("black_litterman", "black_litterman_monthly_ic")
        lw = 1.9 if is_bench else (1.0 if is_muted else 1.45)
        ls = "--" if is_bench else ("-." if strat == "black_litterman_monthly_ic" else "-")
        alpha = 0.7 if is_muted else 0.95
        col = _color(strat, idx)

        ax1.plot(wealth.index, wealth[strat], label=_label(strat), color=col, lw=lw, ls=ls, alpha=alpha)
        ax2.plot(dd.index, dd[strat], color=col, lw=lw, ls=ls, alpha=alpha)

    ax1.axhline(1.0, color="#aaaaaa", lw=0.7, ls=":")
    ax1.set_title(f"{regime_label} Portfolios: Cumulative Wealth and Drawdowns (2019–2024)")
    ax1.set_ylabel("Wealth (Start = 1)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)

    ax2.axhline(0.0, color="#666666", lw=0.7)
    ax2.set_ylabel("Drawdown")
    ax2.set_xlabel("Date")
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.grid(axis="y", alpha=0.25)
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cost_decay_and_bootstrap(
    cost_grid: pd.DataFrame,
    boot_df: pd.DataFrame,
    rc_summary: dict[str, float],
    out_path: Path,
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.1, 1.0]})

    ax1.axvspan(15.0, 30.0, color="#f7eed2", alpha=0.7, zorder=0, label="15–30 bps band")
    for idx, strat in enumerate(dict.fromkeys(cost_grid["strategy"])):
        sub = cost_grid[cost_grid["strategy"] == strat].sort_values("cost_bps_per_side")
        is_bench = strat == BENCHMARK
        is_muted = strat == "black_litterman_monthly_ic"
        ax1.plot(
            sub["cost_bps_per_side"],
            sub["sharpe_rf"],
            marker="o" if not is_muted else None,
            markersize=3.5,
            lw=2.0 if is_bench else (1.1 if is_muted else 1.6),
            ls="--" if is_bench else ("-." if is_muted else "-"),
            color=_color(strat, idx),
            label=_label(strat),
        )
    ax1.set_title("Net Sharpe Ratio vs. One-Way Cost")
    ax1.set_xlabel("Transaction Cost (bps per side)")
    ax1.set_ylabel("Annualized Excess Sharpe Ratio")
    ax1.set_xlim(-1, 51)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8, ncol=2)

    ordered = boot_df.sort_values("delta_sharpe", ascending=True)
    y_pos = np.arange(len(ordered))
    ax2.axvline(0.0, color="#222222", lw=1.0, ls="--")
    for i, (strat, row) in enumerate(ordered.iterrows()):
        col = _color(strat, i)
        ax2.errorbar(
            row["delta_sharpe"],
            i,
            xerr=[[row["delta_sharpe"] - row["ci95_pct_lo"]], [row["ci95_pct_hi"] - row["delta_sharpe"]]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=3.5,
            markersize=5.5,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([_label(s) for s in ordered.index])
    ax2.set_xlabel("Sharpe Difference vs. 1/N (95% Block Bootstrap CI)")
    ax2.set_title(
        f"Sharpe Difference vs. 1/N (Reality Check p = {rc_summary['reality_check_pval_onesided_diff']:.2f})"
    )
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_calendar_and_stress(
    cal_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    strategy_order: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

    piv = cal_df.pivot(index="strategy", columns="year", values="total_return").reindex(strategy_order) * 100.0
    vmax = float(np.nanmax(np.abs(piv.to_numpy())))
    im = ax1.imshow(piv.to_numpy(), cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    ax1.set_xticks(np.arange(piv.shape[1]))
    ax1.set_xticklabels([f"{y}*" if y == 2024 else str(y) for y in piv.columns])
    ax1.set_yticks(np.arange(piv.shape[0]))
    ax1.set_yticklabels([_label(s) for s in piv.index])
    ax1.set_title("Calendar-Year Returns (%)")
    ax1.set_xlabel("*2024 through Aug 30")

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.iloc[i, j]
            txt_col = "white" if abs(val) > 0.65 * vmax else "#111111"
            ax1.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=8.5, color=txt_col)
    fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03, label="Return (%)")

    crises = ["COVID-19 Shock (Q1 2020)", "2022 A-Share Bear Market", "Early-2024 Small-Cap Crunch"]
    short_crises = ["COVID-19\n(Q1 2020)", "2022 Bear\nMarket", "Early-2024\nCrunch"]
    sub = stress_df[stress_df["episode"].isin(crises)]
    spiv = sub.pivot(index="episode", columns="strategy", values="total_return").reindex(crises)[strategy_order] * 100.0

    focus = [s for s in ("equal_weight", "gmv", "max_diversification", "risk_parity", "active_mvo", "mvo_raw") if s in spiv.columns]
    x = np.arange(len(crises))
    width = 0.13
    for k, strat in enumerate(focus):
        offset = (k - (len(focus) - 1) / 2.0) * width
        ax2.bar(
            x + offset,
            spiv[strat].to_numpy(),
            width=width * 0.9,
            label=_label(strat),
            color=_color(strat, k),
        )

    ax2.axhline(0.0, color="#222222", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_crises)
    ax2.set_ylabel("Cumulative Return (%)")
    ax2.set_ylim(float(spiv[focus].min().min()) - 4.0, 2.0)
    ax2.set_title("Crisis-Period Returns")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_attribution_tier_and_stock(
    tier_df: pd.DataFrame,
    stock_summary: pd.DataFrame,
    strategy_order: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    non_bench = [s for s in strategy_order if s != BENCHMARK and s in stock_summary.index]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    agg = tier_df.groupby("strategy")[["allocation_cum", "selection_cum", "interaction_cum", "total_active_cum"]].sum().reindex(non_bench) * 100.0
    y = np.arange(len(non_bench))
    h = 0.25

    ax1.axvline(0.0, color="#222222", lw=0.8)
    ax1.barh(y + h, agg["allocation_cum"], height=h, color="#4c72b0", label="Allocation")
    ax1.barh(y, agg["selection_cum"], height=h, color="#dd8452", label="Selection")
    ax1.barh(y - h, agg["interaction_cum"], height=h, color="#aaaaaa", label="Interaction")
    ax1.scatter(agg["total_active_cum"], y, color="#111111", marker="D", s=38, zorder=5, label="Net active")

    ax1.set_yticks(y)
    ax1.set_yticklabels([_label(s) for s in non_bench])
    ax1.invert_yaxis()
    ax1.set_xlabel("Cumulative Active Return vs. 1/N (%)")
    ax1.set_title("Size-Tier Attribution (Brinson–Fachler)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    ss = stock_summary.reindex(non_bench)
    ax2.axvline(0.0, color="#222222", lw=0.8)
    ax2.barh(y - 0.17, ss["top1_contrib_cum"] * 100.0, height=0.30, color="#55a868", label="Top stock")
    ax2.barh(y + 0.17, ss["worst1_contrib_cum"] * 100.0, height=0.30, color="#c44e52", label="Worst stock")
    ax2.scatter(ss["cum_active_return"] * 100.0, y, color="#111111", marker="D", s=38, zorder=5, label="Net active")

    for i, (_, row) in enumerate(ss.iterrows()):
        ax2.text(row["top1_contrib_cum"] * 100.0 + 0.6, i - 0.17, row["top1_ticker"], va="center", ha="left", fontsize=7.8, color="#2b6e3c")
        ax2.text(row["worst1_contrib_cum"] * 100.0 - 0.6, i + 0.17, row["worst1_ticker"], va="center", ha="right", fontsize=7.8, color="#8f292d")

    ax2.set_yticks(y)
    ax2.set_yticklabels([_label(s) for s in non_bench])
    ax2.invert_yaxis()
    ax2.set_xlim(float(ss["worst1_contrib_cum"].min() * 100.0) - 11.0, float(ss["top1_contrib_cum"].max() * 100.0) + 10.5)
    ax2.set_xlabel("Cumulative Active Return (%)")
    ax2.set_title("Top and Bottom Stock Contributors")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_factor_exposures(
    factor_df: pd.DataFrame,
    strategy_order: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    non_bench = [s for s in strategy_order if s != BENCHMARK]
    ff5_act = (
        factor_df[(factor_df["factor_model"] == "FF5") & (factor_df["specification"] == "active_vs_1N")]
        .set_index("strategy")
        .reindex(non_bench)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    factors = ["MKT", "SMB", "HML", "RMW", "CMA"]
    f_colors = ["#4c72b0", "#ccb974", "#55a868", "#8172b3", "#dd8452"]
    x = np.arange(len(non_bench))
    w = 0.15
    for k, fac in enumerate(factors):
        offset = (k - (len(factors) - 1) / 2.0) * w
        ax1.bar(x + offset, ff5_act[f"beta_{fac}"], width=w * 0.9, label=fac, color=f_colors[k])

    ax1.axhline(0.0, color="#222222", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(s) for s in non_bench], rotation=22, ha="right")
    ax1.set_ylabel("Active Beta vs. 1/N")
    ax1.set_title("FF5 Active Factor Exposures")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", ncol=5, fontsize=8.2)

    y = np.arange(len(non_bench))
    alpha_ann = ff5_act["alpha_ann_simple"].to_numpy() * 100.0
    ci95 = 1.96 * ff5_act["alpha_se_nw"].to_numpy() * 12.0 * 100.0

    ax2.axvline(0.0, color="#222222", lw=1.0, ls="--")
    for i, strat in enumerate(non_bench):
        col = _color(strat, i)
        ax2.errorbar(alpha_ann[i], i, xerr=ci95[i], fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.5, markersize=5.5)

    ax2.set_yticks(y)
    ax2.set_yticklabels([_label(s) for s in non_bench])
    ax2.invert_yaxis()
    ax2.set_xlabel("Annualized Active Alpha (%, 95% Newey–West CI)")
    ax2.set_title("FF5 Active Alpha vs. 1/N")
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_risk_calibration_and_cov_ablation(
    calib_df: pd.DataFrame,
    cov_abl: pd.DataFrame,
    strategy_order: list[str],
    out_path: Path,
) -> None:
    _apply_style()
    cov_models = list(dict.fromkeys(calib_df["cov_model"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    bpiv = calib_df.pivot(index="strategy", columns="cov_model", values="bias_statistic").reindex(strategy_order)
    x = np.arange(len(strategy_order))
    w = 0.72 / max(1, len(cov_models))
    for k, cm in enumerate(cov_models):
        offset = (k - (len(cov_models) - 1) / 2.0) * w
        ax1.bar(x + offset, bpiv[cm], width=w * 0.9, label=cm, color=COV_COLORS[k % len(COV_COLORS)])

    ax1.axhline(1.0, color="#222222", lw=1.0, ls="--", label="ideal (1.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(s) for s in strategy_order], rotation=24, ha="right")
    ax1.set_ylim(0.95, float(bpiv.max().max()) + 0.04)
    ax1.set_ylabel("Bias Statistic  std(r / σ_hat)")
    ax1.set_title("Portfolio Risk Calibration")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.2)

    risk_strats = [s for s in ("gmv", "max_diversification", "risk_parity", "active_mvo", "mvo_raw") if s in cov_abl["strategy"].unique()]
    spiv = cov_abl.pivot(index="strategy", columns="cov_model", values="sharpe_net_15bps").reindex(risk_strats)
    bench_net15 = float(cov_abl[cov_abl["strategy"] == BENCHMARK]["sharpe_net_15bps"].iloc[0])

    x2 = np.arange(len(risk_strats))
    w2 = 0.72 / max(1, len(cov_models))
    for k, cm in enumerate(cov_models):
        offset = (k - (len(cov_models) - 1) / 2.0) * w2
        ax2.bar(x2 + offset, spiv[cm], width=w2 * 0.9, label=cm, color=COV_COLORS[k % len(COV_COLORS)])

    ax2.axhline(bench_net15, color="#222222", lw=1.0, ls="--", label=f"1/N ({bench_net15:.3f})")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([_label(s) for s in risk_strats], rotation=18, ha="right")
    ax2.set_ylim(0.18, float(spiv.max().max()) + 0.09)
    ax2.set_ylabel("Net Excess Sharpe (15 bps/side)")
    ax2.set_title("Covariance Model Comparison (Constrained)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.2, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_parts1_and_3_ablations(
    scorecard_lo: pd.DataFrame,
    scorecard_con: pd.DataFrame,
    ret_abl: pd.DataFrame,
    out_path: Path,
) -> None:
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    for idx, strat in enumerate(scorecard_con.index):
        c = scorecard_con.loc[strat]
        u = scorecard_lo.loc[strat]
        col = _color(strat, idx)

        if strat == BENCHMARK:
            ax1.scatter(c["ann_volatility"] * 100, c["ann_return"] * 100, color=col, marker="*", s=130, zorder=6, label="1/N")
            continue

        ax1.scatter(u["ann_volatility"] * 100, u["ann_return"] * 100, facecolors="none", edgecolors=col, s=55, lw=1.4, zorder=4)
        ax1.scatter(c["ann_volatility"] * 100, c["ann_return"] * 100, color=col, s=60, zorder=5, label=_label(strat))

        dist = np.hypot((c["ann_volatility"] - u["ann_volatility"]) * 100, (c["ann_return"] - u["ann_return"]) * 100)
        if dist > 0.4:
            ax1.annotate(
                "",
                xy=(c["ann_volatility"] * 100, c["ann_return"] * 100),
                xytext=(u["ann_volatility"] * 100, u["ann_return"] * 100),
                arrowprops=dict(arrowstyle="->", color=col, lw=1.3, shrinkA=5, shrinkB=5),
            )
        if strat in ("mvo_raw", "gmv", "max_diversification"):
            dy_lbl = 0.05 if strat == "gmv" else -0.45
            ax1.text(u["ann_volatility"] * 100 + 0.6, u["ann_return"] * 100 + dy_lbl, f"{_label(strat)} (LO)", fontsize=7.8, color=col)

    ax1.set_ylim(5.4, float(scorecard_lo["ann_return"].max() * 100) + 1.0)
    ax1.set_xlim(17.2, float(scorecard_lo["ann_volatility"].max() * 100) + 5.5)
    ax1.set_xlabel("Annualized Volatility (%)")
    ax1.set_ylabel("Annualized Return (%)")
    ax1.set_title("Long-Only (hollow) vs. Constrained (filled)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8, ncol=2)

    bench_sr0 = float(scorecard_con.loc[BENCHMARK, "sharpe_rf0"])
    ax2.axvline(0.0, color="#888888", lw=0.8, ls=":")
    ax2.axhline(bench_sr0, color="#222222", lw=1.0, ls="--", label=f"1/N ({bench_sr0:.3f})")

    strat_styles = {
        "black_litterman": ("o", "#9467bd", "BL (Daily)"),
        "active_mvo": ("s", "#ff7f0e", "Active MVO"),
    }
    for strat, (marker, col, lbl) in strat_styles.items():
        sub = ret_abl[ret_abl["strategy"] == strat]
        ax2.scatter(sub["monthly_IC"], sub["sharpe_ratio"], marker=marker, s=55, color=col, label=lbl, zorder=4)
        if strat == "black_litterman":
            for _, row in sub.iterrows():
                dy = 0.004 if row["forecast"] != "factor" else -0.011
                dx = -0.0015 if row["forecast"] == "characteristic" else 0.0012
                ha = "right" if row["forecast"] == "characteristic" else "left"
                ax2.text(row["monthly_IC"] + dx, row["sharpe_ratio"] + dy, row["forecast"], fontsize=7.8, color="#333333", ha=ha)

    ax2.set_ylim(float(ret_abl["sharpe_ratio"].min()) - 0.01, float(ret_abl["sharpe_ratio"].max()) + 0.018)
    ax2.set_xlim(float(ret_abl["monthly_IC"].min()) - 0.004, float(ret_abl["monthly_IC"].max()) + 0.008)
    ax2.set_xlabel("1-Month Forecast IC")
    ax2.set_ylabel("Constrained Portfolio Sharpe (rf = 0)")
    ax2.set_title("Return Model Monthly IC vs. Portfolio Sharpe")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    replays_con: dict[str, dict[str, pd.DataFrame | pd.Series]],
    scorecard_lo: pd.DataFrame,
    scorecard_con: pd.DataFrame,
    boot_con: pd.DataFrame,
    rc_con: dict[str, float],
    cal_con: pd.DataFrame,
    stress_con: pd.DataFrame,
    tier_con: pd.DataFrame,
    stock_summary_con: pd.DataFrame,
    factor_con: pd.DataFrame,
    cost_grid_con: pd.DataFrame,
    calib_con: pd.DataFrame,
    cov_abl_con: pd.DataFrame,
    ret_abl: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    strategy_order = list(replays_con.keys())
    daily_con = pd.DataFrame({s: rep["daily_returns"] for s, rep in replays_con.items()})

    paths = [
        out_dir / "fig1_wealth_drawdown.png",
        out_dir / "fig2_cost_decay_and_bootstrap.png",
        out_dir / "fig3_calendar_and_stress.png",
        out_dir / "fig4_attribution_tier_stock.png",
        out_dir / "fig5_factor_exposures.png",
        out_dir / "fig6_risk_calibration_and_cov_ablation.png",
        out_dir / "fig7_parts1_and_3_ablations.png",
    ]

    plot_wealth_and_drawdown(daily_con, paths[0], regime_label="Constrained")
    plot_cost_decay_and_bootstrap(cost_grid_con, boot_con, rc_con, paths[1])
    plot_calendar_and_stress(cal_con, stress_con, strategy_order, paths[2])
    plot_attribution_tier_and_stock(tier_con, stock_summary_con, strategy_order, paths[3])
    plot_factor_exposures(factor_con, strategy_order, paths[4])
    plot_risk_calibration_and_cov_ablation(calib_con, cov_abl_con, strategy_order, paths[5])
    plot_parts1_and_3_ablations(scorecard_lo, scorecard_con, ret_abl, paths[6])
    return paths
