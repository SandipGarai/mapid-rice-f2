"""Environmental variance from replicated parental plants and the MAP-ID shrinkage factor.

data/raw/parents_replicates.csv holds several single plants of each parent grown in the same field
(column 'parent' plus the trait columns of data_csv.csv). For every trait
    V_E   = pooled within-parent variance  (sum of within-parent SS / pooled df)
    H2    = (V_F2 - V_E) / V_F2           (broad-sense heritability in the F2)
    lam_j = 1 - V_E / V_res,j             (genetic share of the marker-model residual)
with V_res,j the residual variance of the additive-dominance marker model. 95% intervals use
V_E * df / chi2(df) (V_F2 and V_res treated as fixed). Quantities are on the MAP-ID scale
(log for ETN, GPP and HGW).

Data rules: a value of 0 is treated as missing (e.g. grain traits not recorded on Swarna);
a trait whose pooled within-parent variance is exactly 0 is flagged as not estimable, because
identical values indicate recording at coarser resolution than in the F2, not zero noise.
"""
import numpy as np
import pandas as pd
from scipy import stats

RAW_TO_CODE = {"FLG": "FLL", "L/B": "LB", "100GW": "HGW"}


def load_parent_replicates(path):
    if not path.exists():
        return None
    p = pd.read_csv(path)
    p.columns = p.columns.str.strip()
    p = p.rename(columns=RAW_TO_CODE)
    p["parent"] = p["parent"].astype(str).str.strip()
    traits = [c for c in p.columns if c not in ("parent", "plant")]
    p[traits] = p[traits].apply(pd.to_numeric, errors="coerce").where(lambda d: d > 0)
    return p


def env_variance(par: pd.DataFrame, trait: str, log: bool):
    """Pooled within-parent variance, its df and the parents that contributed."""
    ss, df, used = 0.0, 0, []
    for name, g in par.groupby("parent"):
        x = g[trait].dropna().astype(float)
        if log:
            x = np.log(x)
        if len(x) >= 2:
            ss += ((x - x.mean()) ** 2).sum()
            df += len(x) - 1
            used.append(name)
    if df == 0:
        return np.nan, 0, used
    return ss / df, df, used


def ve_interval(ve, df, level=0.95):
    a = (1 - level) / 2
    return ve * df / stats.chi2.ppf(1 - a, df), ve * df / stats.chi2.ppf(a, df)
