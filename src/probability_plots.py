"""Figures used in the Phase 2 probability report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, probplot


def _save(fig, output_dir: Path, filename: str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return path


def plot_binomial_comparison(table, summary, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = table["k"].to_numpy()
    width = 0.38
    ax.bar(x - width / 2, table["empirical_probability"], width,
           label="Empirical subsets", alpha=0.8)
    ax.bar(x + width / 2, table["binomial_probability"], width,
           label=f"Binomial(n={summary['n']}, p={summary['p']:.3f})", alpha=0.8)
    ax.set_xlabel("Number with BMI ≥ 25 in a subset of 10")
    ax.set_ylabel("Probability")
    ax.set_title("Empirical Count Distribution vs. Binomial Model")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    return _save(fig, output_dir, "binomial_empirical_comparison.png")


def plot_bmi_normal_comparison(values, output_dir):
    x = values.dropna().to_numpy()
    mu = float(x.mean())
    sigma = float(x.std(ddof=1))
    grid = np.linspace(x.min(), x.max(), 500)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(x, bins=35, density=True, alpha=0.55, label="Observed BMI")
    ax.plot(grid, norm.pdf(grid, mu, sigma), linewidth=2,
            label=f"Normal fit (μ={mu:.2f}, SD={sigma:.2f})")
    ax.set_xlabel("BMI (kg/m²)")
    ax.set_ylabel("Density")
    ax.set_title("BMI Distribution and Normal Approximation")
    ax.legend()
    ax.grid(alpha=0.2)
    return _save(fig, output_dir, "bmi_normal_distribution.png")


def plot_bmi_qq(values, output_dir):
    x = values.dropna().to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    probplot(x, dist="norm", plot=ax)
    ax.set_title("Normal Q–Q Plot of BMI")
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Observed BMI quantiles")
    ax.grid(alpha=0.2)
    return _save(fig, output_dir, "bmi_normal_qq.png")


def plot_age_bmi_scatter(age, bmi, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(age, bmi, alpha=0.22, s=13)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("BMI (kg/m²)")
    ax.set_title("Relationship Between Age and BMI")
    ax.grid(alpha=0.2)
    return _save(fig, output_dir, "age_bmi_scatter.png")
