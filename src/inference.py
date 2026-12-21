"""Reusable statistical inference calculations for Phase 3 (NHANES 2021–2023).

Only standard project dependencies (numpy, pandas, scipy) are required.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "nhanes_2021_2023_adults.csv"

AGE_BINS = [19, 39, 59, 80]
AGE_LABELS = ["20–39", "40–59", "60+"]
SEX_MAP = {1.0: "Male", 2.0: "Female"}
SEX_MAP_FA = {1.0: "مرد", 2.0: "زن"}


def load_processed_adults(path: Path = PROCESSED_PATH) -> pd.DataFrame:
    """Load the processed adult dataset created by ``src.prepare_data``."""
    return pd.read_csv(path)


def prepare_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add Phase 1–2 consistent grouping and binary event columns."""
    out = df.copy()
    out["AgeGroup"] = pd.cut(
        out["RIDAGEYR"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=False,
    )
    out["Sex"] = out["RIAGENDR"].map(SEX_MAP)
    out["SexFa"] = out["RIAGENDR"].map(SEX_MAP_FA)
    out["BMI_25_plus"] = out["BMXBMI"].ge(25).where(out["BMXBMI"].notna()).astype("Float64")
    out["Age_40_plus"] = out["RIDAGEYR"].ge(40).where(out["RIDAGEYR"].notna()).astype("Float64")
    return out


def parameter_estimator_table() -> pd.DataFrame:
    """Document key population parameters and sample/weighted estimators."""
    rows = [
        ("μ (BMI)", "میانگین شاخص توده بدنی در جمعیت بزرگسالان ۲۰+ سال آمریکا",
         "میانگین نمونه‌ای (x̄)", "میانگین وزن‌دار (WTMEC2YR)"),
        ("p (BMI≥25)", "نسبت بزرگسالان ۲۰+ سال دارای BMI≥25 در جمعیت",
         "نسبت نمونه‌ای (p̂)", "نسبت وزن‌دار (WTMEC2YR)"),
        ("M (BMI)", "میانه BMI در جمعیت بزرگسالان ۲۰+ سال",
         "میانه نمونه‌ای (m)", "فاصله اطمینان بازنمونه‌گیری (Bootstrap)"),
        ("μ_M − μ_F", "تفاوت میانگین BMI بین مردان و زنان بزرگسال",
         "x̄_M − x̄_F (مستقل)", "μ̂_w,M − μ̂_w,F (خطی‌سازی تیلور)"),
        ("p_M − p_F", "تفاوت نسبت BMI≥25 بین مردان و زنان بزرگسال",
         "p̂_M − p̂_F (مستقل)", "p̂_w,M − p̂_w,F (خطی‌سازی تیلور)"),
        ("μ_20–39, μ_40–59, μ_60+", "میانگین BMI در سه گروه سنی بزرگسالان",
         "میانگین هر گروه (ANOVA)", "میانگین وزن‌دار هر گروه (Wald F)"),
    ]
    return pd.DataFrame(rows, columns=["پارامتر جمعیت", "تعریف", "برآوردگر ساده", "برآوردگر جمعیتی وزن‌دار"])


def sampling_distribution_simulation(
    values: pd.Series,
    sample_sizes: tuple[int, ...] = (30, 100, 400),
    repetitions: int = 5_000,
    seed: int = 2026,
    is_proportion: bool = False,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Simulate sampling variability of a sample mean or proportion across sample sizes."""
    arr = values.dropna().to_numpy(dtype=float)
    pop_mean = float(arr.mean())
    pop_sd = float(arr.std(ddof=1))
    rng = np.random.default_rng(seed)

    rows = []
    distributions: dict[int, np.ndarray] = {}
    for n in sample_sizes:
        means = np.empty(repetitions, dtype=float)
        chunk = 1000
        for start in range(0, repetitions, chunk):
            end = min(start + chunk, repetitions)
            idx = rng.integers(0, len(arr), size=(end - start, n))
            means[start:end] = arr[idx].mean(axis=1)
        distributions[n] = means
        if is_proportion:
            se_theoretical = float(np.sqrt(pop_mean * (1.0 - pop_mean) / n))
        else:
            se_theoretical = float(pop_sd / np.sqrt(n))
        rows.append({
            "n": n,
            "repetitions": repetitions,
            "center_observed": pop_mean,
            "sim_mean": float(means.mean()),
            "sim_se": float(means.std(ddof=1)),
            "analytical_se": se_theoretical,
            "sim_skewness": float(stats.skew(means)),
            "sim_q025": float(np.quantile(means, 0.025)),
            "sim_q975": float(np.quantile(means, 0.975)),
        })
    return pd.DataFrame(rows), distributions


def one_sample_mean_ci(values: pd.Series, alpha: float = 0.05) -> dict:
    """Two-sided Student t confidence interval for a population mean."""
    x = values.dropna().to_numpy(dtype=float)
    n = int(x.size)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    me = t_crit * se
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": float(se),
        "df": n - 1,
        "t_crit": t_crit,
        "margin_of_error": float(me),
        "ci_low": float(mean - me),
        "ci_high": float(mean + me),
        "alpha": alpha,
    }


def one_sample_proportion_ci(event: pd.Series, alpha: float = 0.05) -> dict:
    """Two-sided Wald and Wilson score confidence intervals for a proportion."""
    x = event.dropna().to_numpy(dtype=float)
    n = int(x.size)
    k = int(x.sum())
    p = k / n
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se_wald = float(np.sqrt(p * (1.0 - p) / n))
    wald_low = max(0.0, p - z * se_wald)
    wald_high = min(1.0, p + z * se_wald)

    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n) / denom
    return {
        "n": n,
        "successes": k,
        "proportion": float(p),
        "se_wald": se_wald,
        "wald_low": float(wald_low),
        "wald_high": float(wald_high),
        "wilson_low": float(max(0.0, center - half)),
        "wilson_high": float(min(1.0, center + half)),
        "alpha": alpha,
    }


def one_sample_t_test(values: pd.Series, mu0: float, alpha: float = 0.05) -> dict:
    """Two-sided one-sample t-test against a clinical reference value mu0."""
    x = values.dropna().to_numpy(dtype=float)
    n = int(x.size)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    t_stat = (mean - mu0) / se
    df = n - 1
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    cohen_d = (mean - mu0) / sd
    ci = one_sample_mean_ci(values, alpha=alpha)
    return {
        "n": n,
        "mu0": mu0,
        "mean": mean,
        "diff": float(mean - mu0),
        "se": float(se),
        "t_stat": float(t_stat),
        "df": df,
        "p_value": p_val,
        "cohen_d": float(cohen_d),
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "reject_h0": bool(p_val < alpha),
        "alpha": alpha,
    }


def _strata_psu_variance(
    z: np.ndarray,
    strata: np.ndarray,
    psu: np.ndarray,
) -> tuple[float, int, int, int]:
    """Compute design-based variance of a sum of linearized scores z."""
    frame = pd.DataFrame({"z": z, "strata": strata, "psu": psu})
    psu_totals = frame.groupby(["strata", "psu"], observed=True)["z"].sum().reset_index()

    total_var = 0.0
    total_strata = 0
    total_psus = 0
    for _, grp in psu_totals.groupby("strata", observed=True):
        vals = grp["z"].to_numpy(dtype=float)
        n_h = len(vals)
        total_strata += 1
        total_psus += n_h
        if n_h < 2:
            continue
        z_bar = vals.mean()
        total_var += (n_h / (n_h - 1.0)) * float(np.sum((vals - z_bar) ** 2))

    df = max(total_psus - total_strata, 1)
    return float(total_var), df, total_strata, total_psus


def taylor_linearized_estimate(
    df: pd.DataFrame,
    value_col: str,
    domain_mask: pd.Series | None = None,
    weight_col: str = "WTMEC2YR",
    strata_col: str = "SDMVSTRA",
    psu_col: str = "SDMVPSU",
    is_proportion: bool = False,
    alpha: float = 0.05,
) -> dict:
    """Estimate a domain mean or proportion using NHANES Taylor series linearization."""
    work = df[[value_col, weight_col, strata_col, psu_col]].copy()
    if domain_mask is None:
        in_domain = work[value_col].notna() & work[weight_col].notna() & (work[weight_col] > 0)
    else:
        in_domain = (
            domain_mask.reindex(work.index).fillna(False).astype(bool)
            & work[value_col].notna()
            & work[weight_col].notna()
            & (work[weight_col] > 0)
        )

    w = np.where(in_domain, work[weight_col].fillna(0.0).to_numpy(dtype=float), 0.0)
    y = np.where(in_domain, work[value_col].fillna(0.0).to_numpy(dtype=float), 0.0)
    w_sum = float(w.sum())
    if w_sum <= 0:
        raise ValueError("Total positive survey weight in domain must be > 0.")

    est_w = float((w * y).sum() / w_sum)
    z = np.where(in_domain, w * (y - est_w) / w_sum, 0.0)
    var_w, df_design, n_strata, n_psus = _strata_psu_variance(
        z,
        work[strata_col].to_numpy(),
        work[psu_col].to_numpy(),
    )
    se_w = float(np.sqrt(var_w))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_design))

    y_dom = work.loc[in_domain, value_col].to_numpy(dtype=float)
    n_dom = int(y_dom.size)
    est_srs = float(y_dom.mean())
    if is_proportion:
        var_srs = float(est_srs * (1.0 - est_srs) / n_dom)
    else:
        var_srs = float(y_dom.var(ddof=1) / n_dom)
    se_srs = float(np.sqrt(var_srs))
    deff = float(var_w / var_srs) if var_srs > 0 else float("nan")

    w_dom = work.loc[in_domain, weight_col].to_numpy(dtype=float)
    n_eff_kish = float((w_dom.sum() ** 2) / np.sum(w_dom**2))
    if is_proportion:
        se_naive_w = float(np.sqrt(est_w * (1.0 - est_w) / n_eff_kish))
    else:
        var_w_pop = float((w_dom * (y_dom - est_w) ** 2).sum() / w_dom.sum())
        se_naive_w = float(np.sqrt(var_w_pop / n_eff_kish))

    return {
        "n": n_dom,
        "pop_weight_sum": w_sum,
        "n_strata": n_strata,
        "n_psus": n_psus,
        "df": df_design,
        "estimate_unweighted": est_srs,
        "se_unweighted": se_srs,
        "estimate_weighted": est_w,
        "se_weighted_tsl": se_w,
        "se_weighted_kish": se_naive_w,
        "n_eff_kish": n_eff_kish,
        "deff": deff,
        "t_crit": t_crit,
        "ci_low": float(est_w - t_crit * se_w),
        "ci_high": float(est_w + t_crit * se_w),
        "ci_low_kish": float(est_w - t_crit * se_naive_w),
        "ci_high_kish": float(est_w + t_crit * se_naive_w),
        "alpha": alpha,
    }


def taylor_linearized_domain_diff(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    group_a,
    group_b,
    weight_col: str = "WTMEC2YR",
    strata_col: str = "SDMVSTRA",
    psu_col: str = "SDMVPSU",
    alpha: float = 0.05,
) -> dict:
    """Design-based Taylor series linearization contrast (mean_a - mean_b)."""
    valid_base = df[value_col].notna() & df[weight_col].notna() & (df[weight_col] > 0)
    mask_a = valid_base & (df[group_col] == group_a)
    mask_b = valid_base & (df[group_col] == group_b)

    w_a = np.where(mask_a, df[weight_col].fillna(0.0).to_numpy(dtype=float), 0.0)
    w_b = np.where(mask_b, df[weight_col].fillna(0.0).to_numpy(dtype=float), 0.0)
    y = np.where(valid_base, df[value_col].fillna(0.0).to_numpy(dtype=float), 0.0)

    sum_wa = float(w_a.sum())
    sum_wb = float(w_b.sum())
    mean_a = float((w_a * y).sum() / sum_wa)
    mean_b = float((w_b * y).sum() / sum_wb)
    diff = mean_a - mean_b

    z = np.where(mask_a, w_a * (y - mean_a) / sum_wa, 0.0) - np.where(
        mask_b, w_b * (y - mean_b) / sum_wb, 0.0
    )
    var_diff, df_design, n_strata, n_psus = _strata_psu_variance(
        z, df[strata_col].to_numpy(), df[psu_col].to_numpy()
    )
    se_diff = float(np.sqrt(var_diff))
    t_stat = float(diff / se_diff) if se_diff > 0 else float("nan")
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_design))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_design))

    return {
        "group_a": str(group_a),
        "group_b": str(group_b),
        "n_a": int(mask_a.sum()),
        "n_b": int(mask_b.sum()),
        "mean_a_weighted": mean_a,
        "mean_b_weighted": mean_b,
        "diff_weighted": float(diff),
        "se_diff": se_diff,
        "t_stat": t_stat,
        "df": df_design,
        "p_value": p_val,
        "ci_low": float(diff - t_crit * se_diff),
        "ci_high": float(diff + t_crit * se_diff),
        "reject_h0": bool(p_val < alpha),
        "alpha": alpha,
    }


def holm_bonferroni(p_values: np.ndarray) -> np.ndarray:
    """Compute Holm–Bonferroni adjusted p-values preserving original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj_sorted[rank] = min(1.0, running_max)
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    return adj


def taylor_linearized_wald_anova(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: list | None = None,
    weight_col: str = "WTMEC2YR",
    strata_col: str = "SDMVSTRA",
    psu_col: str = "SDMVPSU",
    alpha: float = 0.05,
) -> dict:
    """Design-based adjusted Wald F-test for equality of weighted domain means."""
    if groups is None:
        groups = [g for g in AGE_LABELS if g in set(df[group_col].dropna().astype(str))]
    k = len(groups)
    valid_base = df[value_col].notna() & df[weight_col].notna() & (df[weight_col] > 0)
    y = np.where(valid_base, df[value_col].fillna(0.0).to_numpy(dtype=float), 0.0)
    w_all = df[weight_col].fillna(0.0).to_numpy(dtype=float)

    means = np.empty(k, dtype=float)
    z_mat = np.zeros((len(df), k), dtype=float)
    for idx, g in enumerate(groups):
        mask = (valid_base & (df[group_col].astype(str) == str(g))).to_numpy()
        w_g = np.where(mask, w_all, 0.0)
        sum_wg = float(w_g.sum())
        means[idx] = float((w_g * y).sum() / sum_wg)
        z_mat[:, idx] = np.where(mask, w_g * (y - means[idx]) / sum_wg, 0.0)

    z_df = pd.DataFrame(z_mat, columns=[f"z{i}" for i in range(k)])
    z_df["strata"] = df[strata_col].to_numpy()
    z_df["psu"] = df[psu_col].to_numpy()
    psu_totals = z_df.groupby(["strata", "psu"], observed=True).sum().reset_index()

    cov = np.zeros((k, k), dtype=float)
    total_strata = 0
    total_psus = 0
    for _, grp in psu_totals.groupby("strata", observed=True):
        mat = grp[[f"z{i}" for i in range(k)]].to_numpy(dtype=float)
        n_h = mat.shape[0]
        total_strata += 1
        total_psus += n_h
        if n_h < 2:
            continue
        centered = mat - mat.mean(axis=0, keepdims=True)
        cov += (n_h / (n_h - 1.0)) * (centered.T @ centered)

    df_design = total_psus - total_strata
    c_mat = np.zeros((k - 1, k), dtype=float)
    for r in range(k - 1):
        c_mat[r, 0] = -1.0
        c_mat[r, r + 1] = 1.0

    delta = c_mat @ means
    v_delta = c_mat @ cov @ c_mat.T
    wald_chi2 = float(delta.T @ np.linalg.inv(v_delta) @ delta)
    df1 = k - 1
    df2 = df_design - k + 2
    f_adj = ((df_design - k + 2) / (df_design * (k - 1))) * wald_chi2
    p_val = float(stats.f.sf(f_adj, df1, df2))

    pair_rows = []
    for i in range(k):
        for j in range(i + 1, k):
            res = taylor_linearized_domain_diff(
                df, value_col, group_col, groups[j], groups[i],
                weight_col=weight_col, strata_col=strata_col, psu_col=psu_col, alpha=alpha,
            )
            pair_rows.append(res)
    pair_df = pd.DataFrame(pair_rows)
    pair_df["p_holm"] = holm_bonferroni(pair_df["p_value"].to_numpy())
    pair_df["reject_holm"] = pair_df["p_holm"] < alpha

    return {
        "groups": [str(g) for g in groups],
        "weighted_means": {str(g): float(m) for g, m in zip(groups, means)},
        "wald_stat": wald_chi2,
        "f_adjusted": float(f_adj),
        "df1": int(df1),
        "df2": int(df2),
        "df_design": int(df_design),
        "p_value": p_val,
        "reject_h0": bool(p_val < alpha),
        "pairwise": pair_df,
        "alpha": alpha,
    }


def welch_two_sample_comparison(
    values_a: pd.Series,
    values_b: pd.Series,
    label_a: str = "Group A",
    label_b: str = "Group B",
    alpha: float = 0.05,
) -> dict:
    """Independent-group Welch t-test, CI, Cohen's d, Hedges' g, and Mann-Whitney U."""
    a = values_a.dropna().to_numpy(dtype=float)
    b = values_b.dropna().to_numpy(dtype=float)
    n_a, n_b = int(a.size), int(b.size)
    m_a, m_b = float(a.mean()), float(b.mean())
    v_a, v_b = float(a.var(ddof=1)), float(b.var(ddof=1))
    diff = m_a - m_b

    se_diff = float(np.sqrt(v_a / n_a + v_b / n_b))
    df_welch = float(
        (v_a / n_a + v_b / n_b) ** 2
        / (((v_a / n_a) ** 2) / (n_a - 1) + ((v_b / n_b) ** 2) / (n_b - 1))
    )
    t_stat = float(diff / se_diff)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_welch))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_welch))

    s_pooled = np.sqrt(((n_a - 1) * v_a + (n_b - 1) * v_b) / (n_a + n_b - 2))
    cohen_d = float(diff / s_pooled)
    j_corr = 1.0 - 3.0 / (4.0 * (n_a + n_b - 2) - 1.0)
    hedges_g = float(cohen_d * j_corr)
    cohen_d_welch = float(diff / np.sqrt((v_a + v_b) / 2.0))

    u_stat, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rank_biserial = float((2.0 * u_stat) / (n_a * n_b) - 1.0)

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": m_a,
        "mean_b": m_b,
        "sd_a": float(np.sqrt(v_a)),
        "sd_b": float(np.sqrt(v_b)),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "diff": float(diff),
        "se_diff": se_diff,
        "t_stat": t_stat,
        "df_welch": df_welch,
        "p_value": p_val,
        "ci_low": float(diff - t_crit * se_diff),
        "ci_high": float(diff + t_crit * se_diff),
        "cohen_d": cohen_d,
        "cohen_d_welch": cohen_d_welch,
        "hedges_g": hedges_g,
        "mann_whitney_u": float(u_stat),
        "mann_whitney_p": float(mw_p),
        "rank_biserial_r": rank_biserial,
        "reject_h0": bool(p_val < alpha),
        "alpha": alpha,
    }


def two_proportion_comparison(
    event_a: pd.Series,
    event_b: pd.Series,
    label_a: str = "Group A",
    label_b: str = "Group B",
    alpha: float = 0.05,
) -> dict:
    """Two-independent-proportion z-test, CI (Wald & Newcombe-Wilson), RR, OR, Cramér's V."""
    a = event_a.dropna().to_numpy(dtype=float)
    b = event_b.dropna().to_numpy(dtype=float)
    n_a, n_b = int(a.size), int(b.size)
    k_a, k_b = int(a.sum()), int(b.sum())
    p_a, p_b = k_a / n_a, k_b / n_b
    rd = p_a - p_b

    p_pool = (k_a + k_b) / (n_a + n_b)
    se_pool = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b)))
    z_stat = float(rd / se_pool)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))
    se_unpool = float(np.sqrt(p_a * (1.0 - p_a) / n_a + p_b * (1.0 - p_b) / n_b))
    ci_low = float(rd - z_crit * se_unpool)
    ci_high = float(rd + z_crit * se_unpool)

    ci_a = one_sample_proportion_ci(pd.Series(a), alpha=alpha)
    ci_b = one_sample_proportion_ci(pd.Series(b), alpha=alpha)
    nw_low = float(rd - np.sqrt((p_a - ci_a["wilson_low"]) ** 2 + (ci_b["wilson_high"] - p_b) ** 2))
    nw_high = float(rd + np.sqrt((ci_a["wilson_high"] - p_a) ** 2 + (p_b - ci_b["wilson_low"]) ** 2))

    rr = float(p_a / p_b) if p_b > 0 else float("nan")
    odds_a = k_a / (n_a - k_a)
    odds_b = k_b / (n_b - k_b)
    odds_ratio = float(odds_a / odds_b)
    se_log_or = float(np.sqrt(1.0 / k_a + 1.0 / (n_a - k_a) + 1.0 / k_b + 1.0 / (n_b - k_b)))
    or_low = float(np.exp(np.log(odds_ratio) - z_crit * se_log_or))
    or_high = float(np.exp(np.log(odds_ratio) + z_crit * se_log_or))

    cohen_h = float(2.0 * (np.arcsin(np.sqrt(p_a)) - np.arcsin(np.sqrt(p_b))))
    table = np.array([[k_a, n_a - k_a], [k_b, n_b - k_b]])
    chi2, chi2_p, _, _ = stats.chi2_contingency(table, correction=False)
    cramers_v = float(np.sqrt(chi2 / (n_a + n_b)))

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_a": n_a,
        "n_b": n_b,
        "k_a": k_a,
        "k_b": k_b,
        "p_a": float(p_a),
        "p_b": float(p_b),
        "risk_diff": float(rd),
        "se_unpool": se_unpool,
        "se_pool": se_pool,
        "z_stat": z_stat,
        "p_value": p_val,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "newcombe_low": nw_low,
        "newcombe_high": nw_high,
        "relative_risk": rr,
        "odds_ratio": odds_ratio,
        "or_ci_low": or_low,
        "or_ci_high": or_high,
        "cohen_h": cohen_h,
        "chi2_uncorrected": float(chi2),
        "chi2_p": float(chi2_p),
        "cramers_v": cramers_v,
        "reject_h0": bool(p_val < alpha),
        "alpha": alpha,
    }


def chi_square_independence_test(
    x: pd.Series,
    y: pd.Series,
    alpha: float = 0.05,
) -> dict:
    """Chi-square test of independence with expected counts and Cramér's V."""
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    observed = pd.crosstab(frame["x"], frame["y"])
    chi2, p_val, dof, expected = stats.chi2_contingency(observed, correction=False)
    n = int(observed.to_numpy().sum())
    min_dim = min(observed.shape) - 1
    cramers_v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else float("nan")
    expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
    return {
        "n": n,
        "observed": observed,
        "expected": expected_df,
        "min_expected": float(expected.min()),
        "chi2": float(chi2),
        "df": int(dof),
        "p_value": float(p_val),
        "cramers_v": cramers_v,
        "reject_h0": bool(p_val < alpha),
        "alpha": alpha,
    }


def order_statistic_median_ci(values: pd.Series, alpha: float = 0.05) -> dict:
    """Distribution-free binomial order-statistic confidence interval for a median."""
    x = np.sort(values.dropna().to_numpy(dtype=float))
    n = int(x.size)
    k_low = int(stats.binom.ppf(alpha / 2.0, n, 0.5))
    k_high = int(stats.binom.isf(alpha / 2.0, n, 0.5)) + 1
    idx_low = max(0, k_low - 1)
    idx_high = min(n - 1, k_high - 1)
    coverage = float(stats.binom.cdf(idx_high, n, 0.5) - stats.binom.cdf(idx_low - 1, n, 0.5))
    return {
        "n": n,
        "median": float(np.median(x)),
        "ci_low": float(x[idx_low]),
        "ci_high": float(x[idx_high]),
        "coverage_exact": coverage,
        "alpha": alpha,
    }


def bootstrap_ci(
    values: pd.Series,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
    compute_bca: bool = True,
) -> tuple[dict, np.ndarray]:
    """Non-parametric bootstrap Percentile (and optional BCa) confidence interval."""
    x = values.dropna().to_numpy(dtype=float)
    n = int(x.size)
    obs = float(stat_fn(x))
    rng = np.random.default_rng(seed)

    boot = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        sample = x[idx]
        if stat_fn is np.mean:
            boot[start:end] = sample.mean(axis=1)
        elif stat_fn is np.median:
            boot[start:end] = np.median(sample, axis=1)
        else:
            boot[start:end] = np.array([stat_fn(row) for row in sample])

    pct_low = float(np.quantile(boot, alpha / 2.0))
    pct_high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    res = {
        "n": n,
        "n_boot": n_boot,
        "observed": obs,
        "boot_mean": float(boot.mean()),
        "bias": float(boot.mean() - obs),
        "boot_se": float(boot.std(ddof=1)),
        "pct_low": pct_low,
        "pct_high": pct_high,
        "bca_low": float("nan"),
        "bca_high": float("nan"),
        "alpha": alpha,
        "seed": seed,
    }

    if compute_bca and stat_fn is np.mean:
        prop_less = np.mean(boot < obs)
        prop_less = float(np.clip(prop_less, 1.0 / (n_boot + 1), n_boot / (n_boot + 1)))
        z0 = float(stats.norm.ppf(prop_less))

        total = x.sum()
        jack = (total - x) / (n - 1)
        j_mean = jack.mean()
        num = float(np.sum((j_mean - jack) ** 3))
        den = 6.0 * (float(np.sum((j_mean - jack) ** 2)) ** 1.5)
        acc = num / den if den != 0 else 0.0
        z_lo = stats.norm.ppf(alpha / 2.0)
        z_hi = stats.norm.ppf(1.0 - alpha / 2.0)
        a1 = stats.norm.cdf(z0 + (z0 + z_lo) / (1.0 - acc * (z0 + z_lo)))
        a2 = stats.norm.cdf(z0 + (z0 + z_hi) / (1.0 - acc * (z0 + z_hi)))
        res["bca_low"] = float(np.quantile(boot, np.clip(a1, 0.0, 1.0)))
        res["bca_high"] = float(np.quantile(boot, np.clip(a2, 0.0, 1.0)))
        res["z0"] = z0
        res["acceleration"] = float(acc)

    return res, boot


def bootstrap_two_group_diff(
    values_a: pd.Series,
    values_b: pd.Series,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> tuple[dict, np.ndarray]:
    """Independent two-group bootstrap for difference stat(A) - stat(B)."""
    a = values_a.dropna().to_numpy(dtype=float)
    b = values_b.dropna().to_numpy(dtype=float)
    obs = float(stat_fn(a) - stat_fn(b))
    rng = np.random.default_rng(seed)

    boot = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        size = end - start
        idx_a = rng.integers(0, len(a), size=(size, len(a)))
        idx_b = rng.integers(0, len(b), size=(size, len(b)))
        sa, sb = a[idx_a], b[idx_b]
        if stat_fn is np.mean:
            boot[start:end] = sa.mean(axis=1) - sb.mean(axis=1)
        elif stat_fn is np.median:
            boot[start:end] = np.median(sa, axis=1) - np.median(sb, axis=1)
        else:
            boot[start:end] = np.array([stat_fn(ra) - stat_fn(rb) for ra, rb in zip(sa, sb)])

    res = {
        "n_a": int(len(a)),
        "n_b": int(len(b)),
        "n_boot": n_boot,
        "observed_diff": obs,
        "boot_mean": float(boot.mean()),
        "bias": float(boot.mean() - obs),
        "boot_se": float(boot.std(ddof=1)),
        "pct_low": float(np.quantile(boot, alpha / 2.0)),
        "pct_high": float(np.quantile(boot, 1.0 - alpha / 2.0)),
        "alpha": alpha,
        "seed": seed,
    }
    return res, boot


def stratified_psu_bootstrap(
    df: pd.DataFrame,
    value_col: str,
    group_col: str | None = None,
    group_a=None,
    group_b=None,
    weight_col: str = "WTMEC2YR",
    strata_col: str = "SDMVSTRA",
    psu_col: str = "SDMVPSU",
    n_boot: int = 5_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> tuple[dict, np.ndarray]:
    """Rao–Wu stratified PSU bootstrap (m_h = n_h - 1) for 2-PSU-per-stratum designs."""
    valid = df[value_col].notna() & df[weight_col].notna() & (df[weight_col] > 0)
    work = df.loc[valid].copy()

    strata_list = sorted(work[strata_col].unique())
    n_h_map = {s: sorted(work.loc[work[strata_col] == s, psu_col].unique()) for s in strata_list}
    if any(len(psus) != 2 for psus in n_h_map.values()):
        raise ValueError("This implementation assumes 2 PSUs per stratum (NHANES standard).")

    def _psu_sums(mask: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        w_sum = np.zeros((len(strata_list), 2), dtype=float)
        wy_sum = np.zeros((len(strata_list), 2), dtype=float)
        sub = work.loc[mask]
        for s_idx, s in enumerate(strata_list):
            for p_idx, p in enumerate(n_h_map[s]):
                cell = sub.loc[(sub[strata_col] == s) & (sub[psu_col] == p)]
                w_vals = cell[weight_col].to_numpy(dtype=float)
                y_vals = cell[value_col].to_numpy(dtype=float)
                w_sum[s_idx, p_idx] = float(w_vals.sum())
                wy_sum[s_idx, p_idx] = float((w_vals * y_vals).sum())
        return w_sum, wy_sum

    rng = np.random.default_rng(seed)
    choices = rng.integers(0, 2, size=(n_boot, len(strata_list)))
    s_indices = np.arange(len(strata_list))

    if group_col is None:
        w_s, wy_s = _psu_sums(pd.Series(True, index=work.index))
        obs = float(wy_s.sum() / w_s.sum())
        w_boot = w_s[s_indices, choices].sum(axis=1)
        wy_boot = wy_s[s_indices, choices].sum(axis=1)
        boot = wy_boot / w_boot
    else:
        w_a, wy_a = _psu_sums(work[group_col] == group_a)
        w_b, wy_b = _psu_sums(work[group_col] == group_b)
        obs = float(wy_a.sum() / w_a.sum() - wy_b.sum() / w_b.sum())
        est_a = wy_a[s_indices, choices].sum(axis=1) / w_a[s_indices, choices].sum(axis=1)
        est_b = wy_b[s_indices, choices].sum(axis=1) / w_b[s_indices, choices].sum(axis=1)
        boot = est_a - est_b

    res = {
        "n_boot": n_boot,
        "n_strata": len(strata_list),
        "observed": obs,
        "boot_mean": float(boot.mean()),
        "boot_se": float(boot.std(ddof=1)),
        "pct_low": float(np.quantile(boot, alpha / 2.0)),
        "pct_high": float(np.quantile(boot, 1.0 - alpha / 2.0)),
        "alpha": alpha,
        "seed": seed,
    }
    return res, boot


def one_way_anova_analysis(
    df: pd.DataFrame,
    value_col: str = "BMXBMI",
    group_col: str = "AgeGroup",
    groups: list | None = None,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict:
    """One-way ANOVA with assumption checks, Welch ANOVA, Kruskal-Wallis, and effect sizes."""
    work = df[[value_col, group_col]].dropna().copy()
    if groups is None:
        if isinstance(work[group_col].dtype, pd.CategoricalDtype):
            groups = [g for g in work[group_col].cat.categories if (work[group_col] == g).any()]
        else:
            groups = sorted(work[group_col].unique())

    samples = [work.loc[work[group_col] == g, value_col].to_numpy(dtype=float) for g in groups]
    k = len(groups)
    ns = np.array([len(s) for s in samples], dtype=int)
    n_total = int(ns.sum())
    means = np.array([s.mean() for s in samples], dtype=float)
    vars_ = np.array([s.var(ddof=1) for s in samples], dtype=float)
    grand_mean = float(work[value_col].mean())

    ss_between = float(np.sum(ns * (means - grand_mean) ** 2))
    ss_within = float(np.sum((ns - 1) * vars_))
    ss_total = ss_between + ss_within
    df_between = k - 1
    df_within = n_total - k
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    f_stat, p_val = stats.f_oneway(*samples)
    eta_sq = ss_between / ss_total
    omega_sq = (ss_between - df_between * ms_within) / (ss_total + ms_within)

    w_i = ns / vars_
    w_sum = w_i.sum()
    x_bar_w = np.sum(w_i * means) / w_sum
    lambda_val = (3.0 / (k**2 - 1.0)) * np.sum(((1.0 - w_i / w_sum) ** 2) / (ns - 1))
    welch_f = float(
        (np.sum(w_i * (means - x_bar_w) ** 2) / (k - 1))
        / (1.0 + (2.0 * (k - 2) / 3.0) * lambda_val)
    )
    welch_df1 = k - 1
    welch_df2 = float(1.0 / lambda_val)
    welch_p = float(stats.f.sf(welch_f, welch_df1, welch_df2))

    kw_h, kw_p = stats.kruskal(*samples)
    epsilon_sq = float((kw_h - k + 1) / (n_total - k))

    levene_stat, levene_p = stats.levene(*samples, center="median")
    residuals = np.concatenate([s - m for s, m in zip(samples, means)])
    fitted = np.concatenate([np.full(len(s), m) for s, m in zip(samples, means)])
    resid_skew = float(stats.skew(residuals))
    resid_kurt = float(stats.kurtosis(residuals))
    rng = np.random.default_rng(seed)
    resid_sub = rng.choice(residuals, size=min(500, len(residuals)), replace=False)
    shapiro_w, shapiro_p = stats.shapiro(resid_sub)

    group_summary = pd.DataFrame({
        "group": [str(g) for g in groups],
        "n": ns,
        "mean": means,
        "sd": np.sqrt(vars_),
        "median": [float(np.median(s)) for s in samples],
        "iqr": [float(np.quantile(s, 0.75) - np.quantile(s, 0.25)) for s in samples],
    })

    return {
        "groups": [str(g) for g in groups],
        "group_summary": group_summary,
        "n_total": n_total,
        "ss_between": ss_between,
        "ss_within": ss_within,
        "ss_total": ss_total,
        "df_between": df_between,
        "df_within": df_within,
        "ms_between": ms_between,
        "ms_within": ms_within,
        "f_stat": float(f_stat),
        "p_value": float(p_val),
        "eta_squared": float(eta_sq),
        "omega_squared": float(omega_sq),
        "welch_f": welch_f,
        "welch_df1": welch_df1,
        "welch_df2": welch_df2,
        "welch_p": welch_p,
        "kruskal_h": float(kw_h),
        "kruskal_p": float(kw_p),
        "epsilon_squared": epsilon_sq,
        "levene_stat": float(levene_stat),
        "levene_p": float(levene_p),
        "resid_skewness": resid_skew,
        "resid_excess_kurtosis": resid_kurt,
        "shapiro_subsample_n": int(len(resid_sub)),
        "shapiro_w": float(shapiro_w),
        "shapiro_p": float(shapiro_p),
        "residuals": residuals,
        "fitted": fitted,
        "reject_h0": bool(p_val < alpha),
        "alpha": alpha,
    }


def posthoc_pairwise_tests(
    df: pd.DataFrame,
    value_col: str = "BMXBMI",
    group_col: str = "AgeGroup",
    groups: list | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compute Tukey HSD and Games–Howell pairwise comparisons plus Cohen's d."""
    work = df[[value_col, group_col]].dropna().copy()
    if groups is None:
        if isinstance(work[group_col].dtype, pd.CategoricalDtype):
            groups = [g for g in work[group_col].cat.categories if (work[group_col] == g).any()]
        else:
            groups = sorted(work[group_col].unique())

    samples = [work.loc[work[group_col] == g, value_col].to_numpy(dtype=float) for g in groups]
    k = len(groups)
    tukey = stats.tukey_hsd(*samples)
    tukey_ci = tukey.confidence_interval(confidence_level=1.0 - alpha)

    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = samples[j], samples[i]
            n_a, n_b = len(a), len(b)
            m_a, m_b = float(a.mean()), float(b.mean())
            v_a, v_b = float(a.var(ddof=1)), float(b.var(ddof=1))
            diff = m_a - m_b

            se_q = float(np.sqrt(0.5 * (v_a / n_a + v_b / n_b)))
            q_stat = abs(diff) / se_q
            df_gh = float(
                (v_a / n_a + v_b / n_b) ** 2
                / (((v_a / n_a) ** 2) / (n_a - 1) + ((v_b / n_b) ** 2) / (n_b - 1))
            )
            gh_p = float(stats.studentized_range.sf(q_stat, k, df_gh))
            q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_gh))
            gh_half = q_crit * se_q

            s_pool = np.sqrt(((n_a - 1) * v_a + (n_b - 1) * v_b) / (n_a + n_b - 2))
            cohen_d = float(diff / s_pool)

            rows.append({
                "comparison": f"{groups[j]} − {groups[i]}",
                "mean_diff": diff,
                "tukey_ci_low": float(tukey_ci.low[j, i]),
                "tukey_ci_high": float(tukey_ci.high[j, i]),
                "tukey_p": float(tukey.pvalue[j, i]),
                "gh_q": float(q_stat),
                "gh_df": df_gh,
                "gh_ci_low": float(diff - gh_half),
                "gh_ci_high": float(diff + gh_half),
                "gh_p": gh_p,
                "cohen_d": cohen_d,
                "reject_gh": bool(gh_p < alpha),
            })
    return pd.DataFrame(rows)


def two_way_anova_type2(
    df: pd.DataFrame,
    value_col: str = "BMXBMI",
    factor_a: str = "AgeGroup",
    factor_b: str = "Sex",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Supplemental Type II two-way ANOVA using OLS residual sums of squares."""
    work = df[[value_col, factor_a, factor_b]].dropna().copy()
    y = work[value_col].to_numpy(dtype=float)

    def _rss(design: pd.DataFrame) -> tuple[float, int]:
        x_mat = np.column_stack([np.ones(len(design)), design.to_numpy(dtype=float)])
        beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
        resid = y - x_mat @ beta
        return float(np.sum(resid**2)), x_mat.shape[1]

    d_a = pd.get_dummies(work[factor_a], drop_first=True, dtype=float)
    d_b = pd.get_dummies(work[factor_b], drop_first=True, dtype=float)
    inter_cols = {}
    for ca in d_a.columns:
        for cb in d_b.columns:
            inter_cols[f"{ca}:{cb}"] = d_a[ca] * d_b[cb]
    d_ab = pd.DataFrame(inter_cols, index=work.index)

    rss_a, p_a = _rss(d_a)
    rss_b, p_b = _rss(d_b)
    rss_add, p_add = _rss(pd.concat([d_a, d_b], axis=1))
    rss_full, p_full = _rss(pd.concat([d_a, d_b, d_ab], axis=1))

    df_e = len(y) - p_full
    ms_e = rss_full / df_e

    effects = [
        (factor_a, rss_b - rss_add, p_add - p_b),
        (factor_b, rss_a - rss_add, p_add - p_a),
        (f"{factor_a} × {factor_b}", rss_add - rss_full, p_full - p_add),
    ]
    rows = []
    for name, ss, df_eff in effects:
        ms = ss / df_eff
        f_val = ms / ms_e
        p_val = float(stats.f.sf(f_val, df_eff, df_e))
        partial_eta = ss / (ss + rss_full)
        rows.append({
            "source": name,
            "ss_type2": float(ss),
            "df": int(df_eff),
            "ms": float(ms),
            "f_stat": float(f_val),
            "p_value": p_val,
            "partial_eta_sq": float(partial_eta),
            "reject_h0": bool(p_val < alpha),
        })
    rows.append({
        "source": "Residual (Error)",
        "ss_type2": float(rss_full),
        "df": int(df_e),
        "ms": float(ms_e),
        "f_stat": float("nan"),
        "p_value": float("nan"),
        "partial_eta_sq": float("nan"),
        "reject_h0": False,
    })
    return pd.DataFrame(rows)


def stratified_age_sex_analysis(adult_df: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Compare sex differences within each age group and age trends within each sex."""
    sex_within_age = []
    for ag in AGE_LABELS:
        sub = adult_df.loc[adult_df["AgeGroup"] == ag]
        males = sub.loc[sub["Sex"] == "Male", "BMXBMI"]
        females = sub.loc[sub["Sex"] == "Female", "BMXBMI"]
        res = welch_two_sample_comparison(males, females, f"Male ({ag})", f"Female ({ag})", alpha)
        tsl = taylor_linearized_domain_diff(
            adult_df.assign(_cell=adult_df["AgeGroup"].astype(str) + "_" + adult_df["Sex"].astype(str)),
            "BMXBMI", "_cell", f"{ag}_Male", f"{ag}_Female", alpha=alpha,
        )
        sex_within_age.append({
            "AgeGroup": ag,
            "n_male": res["n_a"],
            "n_female": res["n_b"],
            "mean_male": res["mean_a"],
            "mean_female": res["mean_b"],
            "diff_unweighted": res["diff"],
            "ci_low": res["ci_low"],
            "ci_high": res["ci_high"],
            "t_stat": res["t_stat"],
            "df_welch": res["df_welch"],
            "p_value": res["p_value"],
            "cohen_d": res["cohen_d"],
            "diff_weighted": tsl["diff_weighted"],
            "ci_low_w": tsl["ci_low"],
            "ci_high_w": tsl["ci_high"],
            "p_weighted": tsl["p_value"],
        })
    sex_within_age_df = pd.DataFrame(sex_within_age)
    sex_within_age_df["p_holm"] = holm_bonferroni(sex_within_age_df["p_value"].to_numpy())
    sex_within_age_df["p_weighted_holm"] = holm_bonferroni(sex_within_age_df["p_weighted"].to_numpy())

    anova_by_sex = {}
    for sx in ["Male", "Female"]:
        sub = adult_df.loc[adult_df["Sex"] == sx]
        res = one_way_anova_analysis(sub, "BMXBMI", "AgeGroup", groups=AGE_LABELS, alpha=alpha)
        posthoc = posthoc_pairwise_tests(sub, "BMXBMI", "AgeGroup", groups=AGE_LABELS, alpha=alpha)
        anova_by_sex[sx] = {"anova": res, "posthoc": posthoc}

    two_way = two_way_anova_type2(adult_df, "BMXBMI", "AgeGroup", "Sex", alpha=alpha)

    cell_rows = []
    for ag in AGE_LABELS:
        for sx in ["Male", "Female"]:
            mask = (adult_df["AgeGroup"] == ag) & (adult_df["Sex"] == sx)
            ci_u = one_sample_mean_ci(adult_df.loc[mask, "BMXBMI"], alpha=alpha)
            ci_w = taylor_linearized_estimate(adult_df, "BMXBMI", domain_mask=mask, alpha=alpha)
            cell_rows.append({
                "AgeGroup": ag,
                "Sex": sx,
                "n": ci_u["n"],
                "mean_unweighted": ci_u["mean"],
                "ci_low_u": ci_u["ci_low"],
                "ci_high_u": ci_u["ci_high"],
                "mean_weighted": ci_w["estimate_weighted"],
                "se_weighted": ci_w["se_weighted_tsl"],
                "ci_low_w": ci_w["ci_low"],
                "ci_high_w": ci_w["ci_high"],
                "deff": ci_w["deff"],
            })
    return {
        "sex_within_age": sex_within_age_df,
        "anova_by_sex": anova_by_sex,
        "two_way_anova": two_way,
        "cell_estimates": pd.DataFrame(cell_rows),
    }


def missing_bmi_comparison(adult_df: pd.DataFrame, alpha: float = 0.05) -> dict:
    """Assess whether the 94 adults missing BMI differ in age or sex from valid cases."""
    work = adult_df.copy()
    work["bmi_missing"] = work["BMXBMI"].isna()
    age_cmp = welch_two_sample_comparison(
        work.loc[work["bmi_missing"], "RIDAGEYR"],
        work.loc[~work["bmi_missing"], "RIDAGEYR"],
        label_a="Missing BMI",
        label_b="Valid BMI",
        alpha=alpha,
    )
    sex_chi = chi_square_independence_test(work["bmi_missing"], work["Sex"], alpha=alpha)
    return {"age_comparison": age_cmp, "sex_chi2": sex_chi}
