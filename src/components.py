"""Exact log-scale decomposition of grain yield into its multiplicative components.

Because GYP = ETN * GPP * HGW / 100 holds exactly for every plant,
    ln GYP = ln ETN + ln GPP + ln HGW - ln 100,
and therefore
    Var(ln GYP) = sum_k Cov(ln X_k, ln GYP).
The share s_k = Cov(ln X_k, ln GYP) / Var(ln GYP) sums to one exactly and
measures how much of the yield variation is carried by component k
(its own variance plus half of its covariances with the other components).
"""
import numpy as np
import pandas as pd

COMPONENTS = ["ETN", "GPP", "HGW"]


def shares(df: pd.DataFrame) -> pd.Series:
    ly = np.log(df["GYP"].to_numpy())
    v = ly.var(ddof=1)
    out = {}
    for c in COMPONENTS:
        lx = np.log(df[c].to_numpy())
        out[c] = np.cov(lx, ly, ddof=1)[0, 1] / v
    return pd.Series(out)


def variance_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Variance-covariance matrix of the log components scaled by Var(ln GYP)."""
    L = np.log(df[COMPONENTS])
    v = np.log(df["GYP"]).var(ddof=1)
    return L.cov() / v


def bootstrap_shares(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    res = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        res.append(shares(df.iloc[idx]))
    return pd.DataFrame(res)


def construction_null_r(df: pd.DataFrame, target: str, n_perm: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Pearson r between GYP and `target` when the three components are
    permuted independently (so they are mutually unrelated): the correlation
    that arises purely because GYP is built from them."""
    out = np.empty(n_perm)
    e, g, w = (df[c].to_numpy() for c in COMPONENTS)
    for b in range(n_perm):
        ep, gp, wp = rng.permutation(e), rng.permutation(g), rng.permutation(w)
        y = ep * gp * wp / 100
        comp = {"ETN": ep, "GPP": gp, "HGW": wp, "TGN": ep * gp}[target]
        out[b] = np.corrcoef(comp, y)[0, 1]
    return out
