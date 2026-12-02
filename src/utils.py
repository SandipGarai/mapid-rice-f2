"""Small helpers shared by analysis scripts."""
import json

import numpy as np
import pandas as pd

import config as C


def save_stats(name: str, obj: dict):
    """Write scalar results (used in the paper text) to results/stats/<name>.json."""
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(C.STATS / f"{name}.json", "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)


def load_stats(name: str) -> dict:
    with open(C.STATS / f"{name}.json") as fh:
        return json.load(fh)


def bh_fdr(p):
    """Benjamini-Hochberg adjusted p-values (NaNs are kept)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def save_table(df: pd.DataFrame, name: str):
    df.to_csv(C.TABDATA / f"{name}.csv", index=False)


def save_figdata(df: pd.DataFrame, name: str):
    df.to_csv(C.FIGDATA / f"{name}.csv", index=False)
