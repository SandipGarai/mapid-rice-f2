"""Stochastic simulation of F2 populations parameterised from the observed data.

Genetic model on the MAP-ID analysis scale (ln ETN, ln GPP, ln HGW, PL, DFF):
    y_i = x_i' B + g_i + e_i,   g ~ MVN(0, h R),   e ~ MVN(0, (1 - h) R)
where B are the fitted additive-dominance effects of Pup1, qDTY2.2 and qDTY4.1, R is the
residual covariance of that fit, and h is the (unknown) genetic share of the residual
(background polygenes). Genotypes are drawn from the observed three-locus class frequencies.

The selection target is the expected genetic value of each plant's selfed F3 progeny:
dominance deviations at the qDTY loci are halved, a dominant-marker Pup1 carrier transmits
the Pup1 effect with expectation 5/6 (1/3 PP + 2/3 Pp x 3/4), and background polygenic
values are treated as additive.
"""
import numpy as np
import pandas as pd

from src.mapid import design

COLS = ["lnETN", "lnGPP", "lnHGW", "PL", "DFF"]
SIGNS = {"lnETN": 1, "lnGPP": 1, "lnHGW": 1, "PL": 1, "DFF": -1}
GENO = ["Pup1", "a22", "d22", "a41", "d41"]


def fit_parameters(f2: pd.DataFrame):
    X = design(f2[GENO].to_numpy(float))
    Y = f2[COLS].to_numpy(float)
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    R = np.cov((Y - X @ B).T, ddof=X.shape[1])
    classes = f2.groupby("group")[GENO].first()
    freq = f2.group.value_counts(normalize=True).reindex(classes.index).to_numpy()
    return {"B": B, "R": R, "classes": classes.to_numpy(float), "freq": freq,
            "class_names": list(classes.index)}


def split_cov(R, h):
    """Genetic and environmental covariance for scalar or trait-specific h (same correlations as R)."""
    h = np.broadcast_to(np.asarray(h, float), (R.shape[0],))
    dg, de = np.diag(np.sqrt(h)), np.diag(np.sqrt(1 - h))
    return dg @ R @ dg, de @ R @ de


def simulate(par, n, h, rng):
    k = rng.choice(len(par["freq"]), size=n, p=par["freq"])
    G = par["classes"][k]
    X = design(G)
    p = par["R"].shape[0]
    Gc, Ec = split_cov(par["R"], h)
    g = rng.multivariate_normal(np.zeros(p), Gc, size=n)
    e = rng.multivariate_normal(np.zeros(p), Ec, size=n)
    Y = X @ par["B"] + g + e
    # expected F3 progeny genetic value
    XF3 = X.copy()
    XF3[:, 1] *= 5 / 6          # Pup1 (dominant marker)
    XF3[:, 3] *= 0.5            # d qDTY2.2
    XF3[:, 5] *= 0.5            # d qDTY4.1
    GF3 = XF3 @ par["B"] + g
    return X, Y, GF3, G


def estimate_lambda(X, Y, R, h, df, rng, return_ve=False):
    """lambda estimated as a breeder would: V_E from replicated parental plants (chi-square noise
    with the parental df) and V_res from the simulated population's marker-model residual."""
    h = np.broadcast_to(np.asarray(h, float), (R.shape[0],))
    ve_true = (1 - h) * np.diag(R)
    ve_hat = ve_true * rng.chisquare(df) / df
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    v_res = (Y - X @ B).var(axis=0, ddof=X.shape[1])
    lam = np.clip(1 - ve_hat / v_res, 0, 1)
    return (lam, ve_hat) if return_ve else lam


def phenotype_frame(Y):
    """Original-scale traits needed by MGIDI and yield truncation."""
    d = pd.DataFrame(Y, columns=COLS)
    out = pd.DataFrame({"ETN": np.exp(d.lnETN), "GPP": np.exp(d.lnGPP), "HGW": np.exp(d.lnHGW),
                        "PL": d.PL, "DFF": d.DFF})
    out["GYP"] = out.ETN * out.GPP * out.HGW / 100
    return out
