"""MAP-ID: Marker-Augmented Probabilistic Ideotype Distance.

A selection index for early segregating generations in which each plant is measured once.
For plant i and index trait j (analysis scale: log for the multiplicative yield components,
original scale otherwise):

1. Marker prediction   yhat_ij = x_i' b_j             (additive-dominance marker model, OLS)
2. Shrinkage           ytil_ij = yhat_ij + lam_j (y_ij - yhat_ij)
   lam_j = share of the marker-model residual that is genetic (background polygenes);
   lam = 0 gives pure marker-assisted selection, lam = 1 pure phenotypic selection.
3. Desirability        z_ij = s_j (ytil_ij - mean_j) / sd_j      (s_j = +1 maximise, -1 minimise)
4. Distance            D_i = sqrt( sum_j w_j (max_i z_ij - z_ij)^2 )
   Yield enters through its exact log components ln ETN + ln GPP + ln HGW (no double
   counting of yield and its own components); the yield block weight W_Y is split among the
   components in proportion to their exact share of Var(ln GYP).
5. Probability         P_i = Pr(genetic merit of plant i ranks in the top q) over B replicates that
   refit steps 1-4 on bootstrap samples, redraw lambda from its parental sampling distribution and
   draw each plant's genetic residual from N(lam r, lam (1 - lam) V_res).
Plants are selected by P_i (ties broken by D_i).
"""
import numpy as np

COMPONENTS = ["lnETN", "lnGPP", "lnHGW"]


def design(geno: np.ndarray) -> np.ndarray:
    """geno columns: Pup1, a22, d22, a41, d41 -> design with intercept."""
    return np.column_stack([np.ones(len(geno)), geno])


def fit_marker_model(X, Y):
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return B


def component_shares(Y, cols):
    """Exact share of Var(ln GYP) carried by each log component (columns named in cols)."""
    idx = [cols.index(c) for c in COMPONENTS]
    L = Y[:, idx]
    ly = L.sum(axis=1)
    v = ly.var(ddof=1)
    return np.array([np.cov(L[:, k], ly, ddof=1)[0, 1] / v for k in range(3)])


def weights(Y, cols, w_yield, w_other):
    """Yield block weight split by component shares; other traits get their own weight."""
    sh = np.clip(component_shares(Y, cols), 0, None)
    sh = sh / sh.sum()
    w = np.array([w_other.get(c, 1.0) for c in cols], float)
    for k, c in enumerate(COMPONENTS):
        w[cols.index(c)] = w_yield * sh[k]
    return w


def scores(Y, X, cols, signs, lam, w_yield=2.0, w_other=None, ref=None):
    """MAP-ID distance (lower = closer to the ideotype).

    Y (n x p) traits on the analysis scale; X (n x k) marker design; lam scalar or (p,) array.
    ref = (Yref, Xref): data used to fit the model and the scaling (defaults to Y, X).
    """
    w_other = w_other or {}
    Yr, Xr = ref if ref is not None else (Y, X)
    B = fit_marker_model(Xr, Yr)
    lam = np.broadcast_to(np.asarray(lam, float), (Y.shape[1],))
    til_r = Xr @ B + lam * (Yr - Xr @ B)
    til = X @ B + lam * (Y - X @ B)
    mu, sd = til_r.mean(axis=0), til_r.std(axis=0, ddof=1)
    sgn = np.array([signs[c] for c in cols], float)
    Z = sgn * (til - mu) / sd
    Zr = sgn * (til_r - mu) / sd
    ideo = Zr.max(axis=0)
    w = weights(Yr, cols, w_yield, w_other)
    return np.sqrt(((ideo - Z) ** 2 * w).sum(axis=1))


def top_probability(Y, X, cols, signs, lam, q, B, rng, w_yield=2.0, w_other=None,
                    ve=None, df=None, posterior=True):
    """Probability that each plant's genetic merit ranks within the top fraction q.

    Each of the B replicates propagates three sources of uncertainty:
    (1) estimation of the marker model and of the desirability scale (bootstrap of plants);
    (2) estimation of lambda from the replicated parents: V_E* = V_E df / chi2_df and
        lambda* = 1 - V_E*/V_res (only where ve is given);
    (3) the plant's own non-genetic deviation: the genetic part of the marker-model residual r
        is drawn from N(lambda r, lambda (1 - lambda) V_res), the normal-theory posterior that
        underlies the shrinkage of step 2 (posterior=True).
    With posterior=False and ve=None this reduces to the plain bootstrap of steps 1-4.
    """
    w_other = w_other or {}
    n, p = Y.shape
    k = int(round(q * n))
    lam0 = np.broadcast_to(np.asarray(lam, float), (p,)).copy()
    ve = None if ve is None else np.asarray(ve, float)
    sgn = np.array([signs[c] for c in cols], float)
    hits = np.zeros(n)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        Yr, Xr = Y[idx], X[idx]
        Bm = fit_marker_model(Xr, Yr)
        Rr = Yr - Xr @ Bm
        v_res = Rr.var(axis=0, ddof=Xr.shape[1])
        lam_b = lam0.copy()
        if ve is not None:
            ok = np.isfinite(ve)
            ve_b = ve[ok] * df[ok] / rng.chisquare(df[ok])
            lam_b[ok] = np.clip(1 - ve_b / v_res[ok], 0, 1)
        til_r = Xr @ Bm + lam_b * Rr
        R = Y - X @ Bm
        til = X @ Bm + lam_b * R
        if posterior:
            til = til + np.sqrt(lam_b * (1 - lam_b) * v_res) * rng.standard_normal((n, p))
        mu, sd = til_r.mean(axis=0), til_r.std(axis=0, ddof=1)
        Z, Zr = sgn * (til - mu) / sd, sgn * (til_r - mu) / sd
        w = weights(Yr, cols, w_yield, w_other)
        d = np.sqrt(((Zr.max(axis=0) - Z) ** 2 * w).sum(axis=1))
        hits[np.argsort(d)[:k]] += 1
    return hits / B


def select(prob, dist, k):
    """Indices of the k plants with the highest probability (ties: smaller distance)."""
    order = np.lexsort((dist, -prob))
    return order[:k]
