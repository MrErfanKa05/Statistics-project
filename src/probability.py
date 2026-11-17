"""Reusable probability calculations for Phase 2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binom


def binary_event(values: pd.Series, threshold: float = 25) -> pd.Series:
    """Return a Boolean event indicator for values at/above a threshold."""
    return values.ge(threshold).where(values.notna())


def empirical_probability(event: pd.Series) -> float:
    """Estimate an event probability as its observed relative frequency."""
    return float(event.dropna().astype(bool).mean())


def conditional_probability(event: pd.Series, group: pd.Series) -> pd.Series:
    """Estimate P(event | group) for each observed group."""
    frame = pd.DataFrame({"event": event, "group": group}).dropna()
    return frame.groupby("group", observed=True)["event"].mean()


def weighted_probability(event: pd.Series, weights: pd.Series) -> float:
    """Compute a weighted event proportion using positive, nonmissing weights."""
    frame = pd.DataFrame({"event": event, "weight": weights}).dropna()
    frame = frame.loc[frame["weight"] > 0]
    if frame.empty or frame["weight"].sum() == 0:
        return float("nan")
    return float((frame["event"].astype(float) * frame["weight"]).sum() / frame["weight"].sum())


def binomial_comparison(
    event: pd.Series,
    n: int = 10,
    repetitions: int = 20_000,
    seed: int = 2026,
) -> tuple[pd.DataFrame, dict]:
    """Compare a Binomial(n,p) model with counts in repeated sample subsets.

    Each simulated subset contains n distinct records sampled without replacement
    from the observed analytic sample. This is a descriptive model comparison,
    not a design-based NHANES inference procedure.
    """
    observed = event.dropna().astype(bool).to_numpy()
    if len(observed) < n:
        raise ValueError("The number of valid observations must be at least n.")
    p = float(observed.mean())
    rng = np.random.default_rng(seed)
    counts = np.empty(repetitions, dtype=int)
    for i in range(repetitions):
        selected = rng.choice(observed, size=n, replace=False)
        counts[i] = int(selected.sum())

    support = np.arange(n + 1)
    empirical = np.bincount(counts, minlength=n + 1) / repetitions
    theoretical = binom.pmf(support, n, p)
    table = pd.DataFrame({
        "k": support,
        "empirical_probability": empirical,
        "binomial_probability": theoretical,
    })
    summary = {
        "n": n,
        "p": p,
        "expected_value": n * p,
        "variance": n * p * (1 - p),
        "repetitions": repetitions,
        "seed": seed,
    }
    return table, summary


def bmi_moments(values: pd.Series) -> dict:
    """Return empirical mean, sample variance, SD, skewness and quantiles."""
    x = values.dropna()
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "variance": float(x.var(ddof=1)),
        "std": float(x.std(ddof=1)),
        "skewness": float(x.skew()),
        "q25": float(x.quantile(0.25)),
        "median": float(x.median()),
        "q75": float(x.quantile(0.75)),
        "minimum": float(x.min()),
        "maximum": float(x.max()),
    }
