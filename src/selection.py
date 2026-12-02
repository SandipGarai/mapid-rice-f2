"""Multi-trait genotype-ideotype distance index (MGIDI; Olivoto & Nardino 2021)."""
import numpy as np
import pandas as pd


def _varimax(L, gamma=1.0, q=100, tol=1e-8):
    p, k = L.shape
    R = np.eye(k)
    d = 0
    for _ in range(q):
        Lr = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lr ** 3 - (gamma / p) * Lr @ np.diag((Lr ** 2).sum(axis=0))))
        R = u @ vt
        d_new = s.sum()
        if d_new < d * (1 + tol):
            break
        d = d_new
    return L @ R


def mgidi(df: pd.DataFrame, ideotype: dict):
    """Return (index Series, factor loadings DataFrame, contributions DataFrame).

    1. each trait is rescaled to 0-100 so that 100 is the desirable end;
    2. principal-component factor analysis on the correlation matrix,
       factors with eigenvalue > 1 retained, varimax rotation;
    3. factor scores of plants and of the ideotype (all traits = 100);
    4. MGIDI = Euclidean distance between plant and ideotype scores.
    """
    traits = list(ideotype)
    X = df[traits].astype(float)
    R = pd.DataFrame(index=X.index)
    for t, direction in ideotype.items():
        x = X[t]
        r = (x - x.min()) / (x.max() - x.min()) * 100
        R[t] = r if direction == "max" else 100 - r
    mu, sd = R.mean(), R.std(ddof=1)
    Z = (R - mu) / sd
    C = np.corrcoef(Z.T)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = max(1, int((vals > 1).sum()))
    L = vecs[:, :k] * np.sqrt(vals[:k])
    A = _varimax(L)
    W = np.linalg.solve(C, A)                      # regression factor-score weights
    F = Z.to_numpy() @ W
    z_ideo = ((100 - mu) / sd).to_numpy()
    F_ideo = z_ideo @ W
    D2 = (F - F_ideo) ** 2
    idx = pd.Series(np.sqrt(D2.sum(axis=1)), index=df.index, name="MGIDI")
    loadings = pd.DataFrame(A, index=traits, columns=[f"FA{i+1}" for i in range(k)])
    contrib = pd.DataFrame(D2 / D2.sum(axis=1, keepdims=True), index=df.index, columns=loadings.columns)
    return idx, loadings, contrib, vals
