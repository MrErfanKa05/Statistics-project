"""Figures used in the Phase 3 statistical inference report (NHANES 2021–2023)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import norm, probplot


PALETTE = {
    "navy": "#1F4E79",
    "teal": "#2A9D8F",
    "coral": "#C45D4D",
    "amber": "#D49B38",
    "slate": "#5B6C7D",
    "sage": "#6B8E6E",
    "light_gray": "#E9ECEF",
}


def _save(fig, output_dir: Path, filename: str, show: bool = True) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)
    return path


def plot_sampling_distributions(
    mean_summary: pd.DataFrame,
    mean_dists: dict[int, np.ndarray],
    prop_summary: pd.DataFrame,
    prop_dists: dict[int, np.ndarray],
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Visualize sampling distributions of mean BMI and P(BMI >= 25) across n."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = [PALETTE["coral"], PALETTE["amber"], PALETTE["navy"]]

    ax = axes[0]
    for color, (_, row) in zip(colors, mean_summary.iterrows()):
        n = int(row["n"])
        vals = mean_dists[n]
        ax.hist(vals, bins=35, density=True, alpha=0.35, color=color,
                label=f"n={n} (SE={row['sim_se']:.3f})")
        grid = np.linspace(vals.min(), vals.max(), 200)
        ax.plot(grid, norm.pdf(grid, row["center_observed"], row["analytical_se"]),
                color=color, linewidth=1.8)
    ax.axvline(mean_summary["center_observed"].iloc[0], color="#222222",
               linestyle="--", linewidth=1.2, label="Observed mean")
    ax.set_xlabel("Sample mean BMI (kg/m²)")
    ax.set_ylabel("Density")
    ax.set_title("Sampling Distribution of Mean BMI (5,000 replicates)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)

    ax = axes[1]
    for color, (_, row) in zip(colors, prop_summary.iterrows()):
        n = int(row["n"])
        vals = prop_dists[n]
        ax.hist(vals, bins=30, density=True, alpha=0.35, color=color,
                label=f"n={n} (SE={row['sim_se']:.3f})")
        grid = np.linspace(vals.min(), vals.max(), 200)
        ax.plot(grid, norm.pdf(grid, row["center_observed"], row["analytical_se"]),
                color=color, linewidth=1.8)
    ax.axvline(prop_summary["center_observed"].iloc[0], color="#222222",
               linestyle="--", linewidth=1.2, label="Observed p")
    ax.set_xlabel("Sample proportion with BMI ≥ 25")
    ax.set_ylabel("Density")
    ax.set_title("Sampling Distribution of P(BMI ≥ 25) (5,000 replicates)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.2)

    return _save(fig, output_dir, "sampling_distribution_mean_prop.png", show=show)


def plot_weighted_vs_unweighted_ci(
    mean_rows: list[dict],
    prop_rows: list[dict],
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Compare 95% CIs across SRS, Kish weighted, Taylor linearization, and PSU bootstrap."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["navy"], PALETTE["teal"]]

    for ax, rows, xlabel, title in [
        (axes[0], mean_rows, "BMI (kg/m²)", "95% CI Comparison: Mean Adult BMI"),
        (axes[1], prop_rows, "Proportion (BMI ≥ 25)", "95% CI Comparison: Proportion BMI ≥ 25"),
    ]:
        y_pos = np.arange(len(rows))[::-1]
        for y, r, c in zip(y_pos, rows, colors):
            ax.errorbar(
                r["estimate"], y,
                xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                fmt="o", color=c, ecolor=c, elinewidth=2.4, capsize=6, markersize=7,
            )
            ax.text(
                r["ci_high"] + (0.015 if "BMI (" in xlabel else 0.002),
                y,
                f"{r['estimate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
                va="center", fontsize=8.0, color="#222222",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["method"] for r in rows], fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        xmin = min(r["ci_low"] for r in rows)
        xmax = max(r["ci_high"] for r in rows)
        span = xmax - xmin
        ax.set_xlim(xmin - 0.15 * span, xmax + 1.35 * span)
        ax.grid(axis="x", alpha=0.25)

    return _save(fig, output_dir, "weighted_vs_unweighted_ci.png", show=show)


def plot_group_estimates_ci(
    group_mean_df: pd.DataFrame,
    group_prop_df: pd.DataFrame,
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Plot unweighted and Taylor-weighted 95% CIs across sex and age groups."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))

    for ax, df, ylabel, title in [
        (axes[0], group_mean_df, "Mean BMI (kg/m²)", "Mean BMI by Sex and Age Group (95% CI)"),
        (axes[1], group_prop_df, "Proportion with BMI ≥ 25", "P(BMI ≥ 25) by Sex and Age Group (95% CI)"),
    ]:
        x = np.arange(len(df))
        offset = 0.14
        ax.errorbar(
            x - offset, df["est_unweighted"],
            yerr=[df["est_unweighted"] - df["ci_low_u"], df["ci_high_u"] - df["est_unweighted"]],
            fmt="o", color=PALETTE["slate"], elinewidth=2.0, capsize=5, markersize=6,
            label="Unweighted (SRS)",
        )
        ax.errorbar(
            x + offset, df["est_weighted"],
            yerr=[df["est_weighted"] - df["ci_low_w"], df["ci_high_w"] - df["est_weighted"]],
            fmt="s", color=PALETTE["navy"], elinewidth=2.0, capsize=5, markersize=6,
            label="Weighted (WTMEC2YR, Taylor)",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(df["label"], fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

    return _save(fig, output_dir, "group_comparisons_ci.png", show=show)


def plot_two_group_differences_forest(
    diff_df: pd.DataFrame,
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Forest plot of mean BMI differences (kg/m²) with zero and ±1.0 kg/m² band."""
    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    y_pos = np.arange(len(diff_df))[::-1]

    ax.axvspan(-1.0, 1.0, color=PALETTE["light_gray"], alpha=0.65,
               label="Small practical band (±1.0 kg/m²)")
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="No difference (0)")

    for y, (_, r) in zip(y_pos, diff_df.iterrows()):
        color = PALETTE["navy"] if r.get("weighted", False) else PALETTE["coral"]
        marker = "s" if r.get("weighted", False) else "o"
        ax.errorbar(
            r["diff"], y,
            xerr=[[r["diff"] - r["ci_low"]], [r["ci_high"] - r["diff"]]],
            fmt=marker, color=color, ecolor=color, elinewidth=2.2, capsize=5, markersize=6.5,
        )
        ax.text(
            r["ci_high"] + 0.08, y,
            f"{r['diff']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]",
            va="center", fontsize=8.0, color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(diff_df["label"], fontsize=8.8)
    ax.set_xlabel("Difference in Mean BMI (kg/m²)")
    ax.set_title("Group Differences in Mean BMI (95% CI): Statistical vs. Practical Magnitude")
    xmin = min(diff_df["ci_low"].min(), -1.3)
    xmax = max(diff_df["ci_high"].max(), 1.3)
    ax.set_xlim(xmin - 0.35, xmax + 1.45)

    handles, _ = ax.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], marker="o", color=PALETTE["coral"], linewidth=2, markersize=6, label="Unweighted (Welch CI)"),
        Line2D([0], [0], marker="s", color=PALETTE["navy"], linewidth=2, markersize=6, label="Weighted (Taylor CI)"),
    ])
    ax.legend(handles=handles, loc="lower left", fontsize=8.0)
    ax.grid(axis="x", alpha=0.2)

    return _save(fig, output_dir, "two_group_differences_forest.png", show=show)


def plot_bootstrap_distributions(
    panels: list[dict],
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Four-panel grid of bootstrap distributions comparing percentile/BCa vs standard CIs."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for ax, p in zip(axes.flat, panels):
        boot = p["boot"]
        ax.hist(boot, bins=40, density=True, alpha=0.45, color=p.get("color", PALETTE["teal"]))
        ax.axvline(p["observed"], color="#111111", linewidth=1.6, label=f"Observed = {p['observed']:.3f}")
        ax.axvline(p["boot_low"], color=PALETTE["navy"], linestyle="-", linewidth=1.8,
                   label=f"Bootstrap 95% CI [{p['boot_low']:.3f}, {p['boot_high']:.3f}]")
        ax.axvline(p["boot_high"], color=PALETTE["navy"], linestyle="-", linewidth=1.8)
        if p.get("std_low") is not None:
            ax.axvline(p["std_low"], color=PALETTE["coral"], linestyle="--", linewidth=1.6,
                       label=f"{p.get('std_label', 'Standard CI')} [{p['std_low']:.3f}, {p['std_high']:.3f}]")
            ax.axvline(p["std_high"], color=PALETTE["coral"], linestyle="--", linewidth=1.6)
        ax.set_xlabel(p["xlabel"])
        ax.set_ylabel("Density")
        ax.set_title(p["title"], fontsize=10.5)
        ax.legend(fontsize=7.6)
        ax.grid(alpha=0.2)

    return _save(fig, output_dir, "bootstrap_distributions.png", show=show)


def plot_anova_diagnostics(
    anova_res: dict,
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Residual diagnostics for one-way ANOVA across adult age groups."""
    resid = anova_res["residuals"]
    fitted = anova_res["fitted"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))

    ax = axes[0]
    ax.hist(resid, bins=35, density=True, alpha=0.5, color=PALETTE["teal"], label="Residuals")
    grid = np.linspace(resid.min(), resid.max(), 400)
    ax.plot(grid, norm.pdf(grid, 0.0, resid.std(ddof=1)), color=PALETTE["coral"],
            linewidth=2.0, label="Normal reference")
    ax.set_xlabel("Residual BMI (kg/m²)")
    ax.set_ylabel("Density")
    ax.set_title(f"Residual Distribution (skew={anova_res['resid_skewness']:.2f})")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.2)

    ax = axes[1]
    probplot(resid, dist="norm", plot=ax)
    ax.set_title("Normal Q–Q Plot of ANOVA Residuals")
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Observed residual quantiles")
    ax.grid(alpha=0.2)

    ax = axes[2]
    rng = np.random.default_rng(2026)
    jitter = rng.normal(0.0, 0.04, size=len(fitted))
    ax.scatter(fitted + jitter, resid, alpha=0.14, s=8, color=PALETTE["navy"])
    ax.axhline(0.0, color=PALETTE["coral"], linestyle="--", linewidth=1.2)
    ax.set_xlabel("Fitted group mean BMI (kg/m²)")
    ax.set_ylabel("Residual BMI (kg/m²)")
    ax.set_title(f"Residuals vs. Group Means (Levene p={anova_res['levene_p']:.2e})")
    ax.grid(alpha=0.2)

    return _save(fig, output_dir, "anova_residuals_diagnostics.png", show=show)


def plot_anova_posthoc(
    posthoc_df: pd.DataFrame,
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Compare Games–Howell and Tukey HSD 95% CIs for pairwise age-group contrasts."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    y_pos = np.arange(len(posthoc_df))[::-1]
    offset = 0.13

    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="No difference (0)")
    for y, (_, r) in zip(y_pos, posthoc_df.iterrows()):
        ax.errorbar(
            r["mean_diff"], y + offset,
            xerr=[[r["mean_diff"] - r["tukey_ci_low"]], [r["tukey_ci_high"] - r["mean_diff"]]],
            fmt="o", color=PALETTE["slate"], ecolor=PALETTE["slate"], elinewidth=2.0, capsize=5,
            label="Tukey HSD (equal var.)" if y == y_pos[0] else None,
        )
        ax.errorbar(
            r["mean_diff"], y - offset,
            xerr=[[r["mean_diff"] - r["gh_ci_low"]], [r["gh_ci_high"] - r["mean_diff"]]],
            fmt="s", color=PALETTE["navy"], ecolor=PALETTE["navy"], elinewidth=2.2, capsize=5,
            label="Games–Howell (unequal var.)" if y == y_pos[0] else None,
        )
        ax.text(
            r["gh_ci_high"] + 0.08, y - offset,
            f"d={r['cohen_d']:+.2f}, p_GH={r['gh_p']:.2e}",
            va="center", fontsize=8.0, color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(posthoc_df["comparison"], fontsize=9.5)
    ax.set_xlabel("Difference in Mean BMI (kg/m²)")
    ax.set_title("Post-Hoc Pairwise Comparisons of Adult Age Groups (95% CI)")
    xmin = min(posthoc_df["gh_ci_low"].min(), posthoc_df["tukey_ci_low"].min(), -1.8)
    xmax = max(posthoc_df["gh_ci_high"].max(), posthoc_df["tukey_ci_high"].max(), 2.0)
    ax.set_xlim(xmin - 0.3, xmax + 1.15)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="x", alpha=0.2)

    return _save(fig, output_dir, "anova_posthoc_games_howell.png", show=show)


def plot_age_sex_interaction(
    cell_df: pd.DataFrame,
    output_dir: Path,
    show: bool = True,
) -> Path:
    """Profile plot of mean BMI across age groups stratified by sex (unweighted & weighted)."""
    age_order = ["20–39", "40–59", "60+"]
    x = np.arange(len(age_order))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)

    for ax, mode, title in [
        (axes[0], "u", "Unweighted Sample Mean BMI (95% t-CI)"),
        (axes[1], "w", "Weighted Population Mean BMI (95% Taylor CI)"),
    ]:
        for sx, color, marker, shift in [
            ("Male", PALETTE["navy"], "o", -0.05),
            ("Female", PALETTE["coral"], "s", +0.05),
        ]:
            sub = cell_df.loc[cell_df["Sex"] == sx].set_index("AgeGroup").reindex(age_order)
            est = sub[f"mean_{'unweighted' if mode == 'u' else 'weighted'}"].to_numpy()
            lo = sub[f"ci_low_{mode}"].to_numpy()
            hi = sub[f"ci_high_{mode}"].to_numpy()
            ax.errorbar(
                x + shift, est, yerr=[est - lo, hi - est],
                fmt=f"{marker}-", color=color, ecolor=color, linewidth=2.2,
                elinewidth=2.0, capsize=5, markersize=7, label=sx,
            )
            for xi, ei in zip(x + shift, est):
                ax.annotate(f"{ei:.2f}", (xi, ei), textcoords="offset points",
                            xytext=(0, 9 if sx == "Female" else -15),
                            ha="center", fontsize=8.0, color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(age_order, fontsize=9.5)
        ax.set_xlabel("Age Group (years)")
        ax.set_title(title)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Mean BMI (kg/m²)")
    return _save(fig, output_dir, "age_sex_interaction_means.png", show=show)
