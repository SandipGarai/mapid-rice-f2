"""Multi-locus genetic models for the three target QTLs.

Models (fitted by OLS; inference with HC3 heteroscedasticity-consistent SEs):
  M1  additive-dominance   y = mu + b_P*P + a2*A2 + d2*D2 + a4*A4 + d4*D4 + e
  ME  M1 + pairwise additive epistasis on centred codes:
        + i_PA2*(P~)(A2~) + i_PA4*(P~)(A4~) + i_A2A4*(A2~)(A4~)
  MS  saturated cell-means model on the 18 three-locus genotype classes.
The epistasis block test compares MS with M1 (12 df), i.e. *all* departures
from additivity, not only the three pairwise additive-by-additive terms.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

M1 = "y ~ Pup1 + a22 + d22 + a41 + d41"
ME = M1 + " + PxA22 + PxA41 + A22xA41"
MS = "y ~ C(group)"
TERMS_ME = ["Pup1", "a22", "d22", "a41", "d41", "PxA22", "PxA41", "A22xA41"]
BLOCKS = {"Pup1": ["Pup1"], "qDTY2.2": ["a22", "d22"], "qDTY4.1": ["a41", "d41"]}


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pc = out.Pup1 - out.Pup1.mean()
    a2 = out.a22 - out.a22.mean()
    a4 = out.a41 - out.a41.mean()
    out["PxA22"], out["PxA41"], out["A22xA41"] = pc * a2, pc * a4, a2 * a4
    return out


def fit(df: pd.DataFrame, y: str, formula: str, robust: bool = True):
    d = df.assign(y=df[y])
    m = smf.ols(formula, data=d).fit()
    return m.get_robustcov_results("HC3") if robust else m


def block_tests(df: pd.DataFrame, y: str) -> dict:
    """Wald F-tests (HC3) for each locus in M1, partial eta^2 for each block,
    and the classical F-test of all non-additive variation (MS vs M1)."""
    d = df.assign(y=df[y])
    m1 = smf.ols(M1, data=d).fit()
    m1r = m1.get_robustcov_results("HC3")
    ms = smf.ols(MS, data=d).fit()
    names = list(m1.params.index)
    out = {"R2_M1": m1.rsquared, "R2_MS": ms.rsquared}
    for blk, terms in BLOCKS.items():
        R = np.zeros((len(terms), len(names)))
        for i, t in enumerate(terms):
            R[i, names.index(t)] = 1
        w = m1r.f_test(R)
        out[f"F_{blk}"] = float(np.squeeze(w.fvalue))
        out[f"p_{blk}"] = float(w.pvalue)
        # partial eta^2 from nested (classical) sums of squares
        reduced = " + ".join(t for t in ["Pup1", "a22", "d22", "a41", "d41"] if t not in terms)
        mr = smf.ols("y ~ " + reduced, data=d).fit()
        ss_eff = mr.ssr - m1.ssr
        out[f"eta2_{blk}"] = ss_eff / (ss_eff + m1.ssr)
    # epistasis: MS vs M1
    df_num = m1.df_resid - ms.df_resid
    f_epi = ((m1.ssr - ms.ssr) / df_num) / (ms.ssr / ms.df_resid)
    out["F_epistasis"] = f_epi
    out["df_epistasis"] = df_num
    out["p_epistasis"] = stats.f.sf(f_epi, df_num, ms.df_resid)
    out["eta2_epistasis"] = (m1.ssr - ms.ssr) / m1.ssr
    return out


def standardized_effects(df: pd.DataFrame, y: str) -> pd.DataFrame:
    """ME coefficients for a z-scored trait (effects in phenotypic SD units)."""
    d = df.copy()
    d["_z"] = (d[y] - d[y].mean()) / d[y].std(ddof=1)
    m = fit(d, "_z", ME)
    names = list(m.model.exog_names)
    rows = []
    for t in TERMS_ME:
        i = names.index(t)
        rows.append({"trait": y, "term": t, "beta": m.params[i], "se": m.bse[i], "p": m.pvalues[i]})
    return pd.DataFrame(rows)


def group_bootstrap(df: pd.DataFrame, y: str, n_boot: int, rng: np.random.Generator):
    """Stratified bootstrap of the 18 class means; returns CI and rank probabilities."""
    groups = sorted(df.group.unique())
    vals = {g: df.loc[df.group == g, y].to_numpy() for g in groups}
    boot = np.empty((n_boot, len(groups)))
    for b in range(n_boot):
        boot[b] = [rng.choice(vals[g], vals[g].size).mean() for g in groups]
    ranks = (-boot).argsort(axis=1).argsort(axis=1) + 1
    return pd.DataFrame({
        "group": groups, "n": [vals[g].size for g in groups],
        "mean": [vals[g].mean() for g in groups],
        "lo": np.quantile(boot, 0.025, axis=0), "hi": np.quantile(boot, 0.975, axis=0),
        "p_best": (ranks == 1).mean(axis=0), "p_top3": (ranks <= 3).mean(axis=0)})
