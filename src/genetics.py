"""Segregation-distortion and inter-locus independence tests for the F2."""
import numpy as np
import pandas as pd
from scipy import stats


def dominant_test(present: int, absent: int):
    """3:1 test for a dominant marker (chi-square, 1 df, and exact binomial)."""
    n = present + absent
    exp = np.array([0.75, 0.25]) * n
    chi = stats.chisquare([present, absent], exp)
    binom = stats.binomtest(present, n, 0.75)
    return {"n": n, "obs": f"{present}:{absent}", "expected": f"{exp[0]:.1f}:{exp[1]:.1f}",
            "ratio": "3:1", "chi2": chi.statistic, "df": 1, "p": chi.pvalue,
            "p_exact": binom.pvalue}


def codominant_test(n_i: int, n_h: int, n_s: int):
    """1:2:1 test plus allele frequency, heterozygosity and fixation index.

    F = 1 - H_obs / H_exp where H_exp = 2 p q from the observed allele
    frequencies; the 1-df HWE chi-square tests H_obs against H_exp.
    """
    n = n_i + n_h + n_s
    obs = np.array([n_i, n_h, n_s])
    exp = np.array([0.25, 0.5, 0.25]) * n
    chi = stats.chisquare(obs, exp)
    p_i = (2 * n_i + n_h) / (2 * n)
    q = 1 - p_i
    h_obs = n_h / n
    h_exp = 2 * p_i * q
    exp_hwe = np.array([p_i ** 2, 2 * p_i * q, q ** 2]) * n
    chi_hwe = ((obs - exp_hwe) ** 2 / exp_hwe).sum()
    return {"n": n, "obs": f"{n_i}:{n_h}:{n_s}", "expected": ":".join(f"{e:.1f}" for e in exp),
            "ratio": "1:2:1", "chi2": chi.statistic, "df": 2, "p": chi.pvalue,
            "freq_IR64": p_i, "H_obs": h_obs, "H_exp": h_exp, "F": 1 - h_obs / h_exp,
            "chi2_HWE": chi_hwe, "p_HWE": stats.chi2.sf(chi_hwe, 1)}


def pairwise_independence(df: pd.DataFrame, a: str, b: str):
    tab = pd.crosstab(df[a], df[b])
    chi2, p, dof, _ = stats.chi2_contingency(tab, correction=False)
    n = tab.values.sum()
    v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    return {"pair": f"{a} x {b}", "chi2": chi2, "df": dof, "p": p, "cramers_v": v}


def mutual_independence_g(df: pd.DataFrame, cols):
    """Likelihood-ratio (G) test that the joint genotype table equals the
    product of its one-locus margins (log-linear mutual independence)."""
    n = len(df)
    joint = df.groupby(cols).size()
    margins = [df[c].value_counts() / n for c in cols]
    exp = np.array([n * np.prod([m[k] for m, k in zip(margins, idx)]) for idx in joint.index])
    obs = joint.values
    # include structurally possible but empty cells
    full = pd.MultiIndex.from_product([sorted(df[c].unique()) for c in cols])
    n_cells = len(full)
    g = 2 * np.sum(obs * np.log(obs / exp))
    dof = n_cells - 1 - sum(df[c].nunique() - 1 for c in cols)
    return {"G": g, "df": dof, "p": stats.chi2.sf(g, dof), "n_cells": n_cells,
            "n_nonempty": int((obs > 0).sum())}
