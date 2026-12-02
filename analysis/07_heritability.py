# %% [markdown]
# # 07 Environmental variance, heritability and the MAP-ID shrinkage factor
# Uses data/raw/parents_replicates.csv when it exists (replicated single plants of both
# parents); otherwise MAP-ID uses config.MAPID_LAMBDA_DEFAULT and step 09 reports a
# sensitivity analysis over LAMBDA_GRID.

# %% bootstrap
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

# %%
import numpy as np
import pandas as pd

import config as C
from src.heritability import env_variance, load_parent_replicates, ve_interval
from src.mapid import design
from src.simulate import COLS, GENO
from src.utils import save_stats, save_table

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")
par = load_parent_replicates(C.PARENT_REPLICATES_CSV)

X = design(f2[GENO].to_numpy(float))
Y = f2[COLS].to_numpy(float)
B, *_ = np.linalg.lstsq(X, Y, rcond=None)
v_res = (Y - X @ B).var(axis=0, ddof=X.shape[1])

# %%
TRAITS = ["DFF", "PH", "FLL", "FLW", "TN", "ETN", "PL", "SL", "SB", "LB", "GPP", "TGN", "HGW", "GYP"]
if par is None:
    lam = {c: C.MAPID_LAMBDA_DEFAULT for c in COLS}
    save_stats("heritability", {"available": False, "lambda": lam, "n_parent_plants": 0})
    print("No replicated parental data found -> lambda =", C.MAPID_LAMBDA_DEFAULT)
else:
    rows = []
    for t in TRAITS:
        if t not in par.columns:
            continue
        ve, df, used = env_variance(par, t, log=False)
        vf2 = f2[t].var(ddof=1)
        ok = np.isfinite(ve) and ve > 0
        lo, hi = ve_interval(ve, df) if ok else (np.nan, np.nan)
        rows.append({"trait": t, "V_F2": vf2, "V_E": ve if ok else np.nan, "df_E": df,
                     "parents": "+".join(used), "H2": (vf2 - ve) / vf2 if ok else np.nan,
                     "H2_lo": (vf2 - hi) / vf2 if ok else np.nan, "H2_hi": (vf2 - lo) / vf2 if ok else np.nan,
                     "note": "" if ok else ("identical parental values (coarser recording)" if df else "not recorded")})
    h2 = pd.DataFrame(rows)
    lam, lrows = {}, []
    for j, c in enumerate(COLS):
        raw = c[2:] if c.startswith("ln") else c
        ve, df, used = env_variance(par, raw, log=c.startswith("ln"))
        ok = np.isfinite(ve) and ve > 0
        if ok:
            lo, hi = ve_interval(ve, df)
            lam[c] = float(np.clip(1 - ve / v_res[j], 0, 1))
            lrows.append({"trait": c, "V_res": v_res[j], "V_E": ve, "df_E": df, "parents": "+".join(used),
                          "lambda": lam[c], "lambda_lo": float(np.clip(1 - hi / v_res[j], 0, 1)),
                          "lambda_hi": float(np.clip(1 - lo / v_res[j], 0, 1))})
        else:
            lam[c] = C.MAPID_LAMBDA_DEFAULT
            lrows.append({"trait": c, "V_res": v_res[j], "V_E": np.nan, "df_E": df, "parents": "+".join(used),
                          "lambda": lam[c], "lambda_lo": np.nan, "lambda_hi": np.nan})
    lt = pd.DataFrame(lrows)
    save_table(h2, "tableS6_heritability")
    save_table(lt, "tableS7_lambda")
    save_stats("heritability", {"available": True, "lambda": lam, "H2": h2.set_index("trait").H2.to_dict(),
                                "n_parent_plants": par.groupby("parent").size().to_dict(),
                                "lambda_table": lt.to_dict(orient="records"),
                                "h2_table": h2.to_dict(orient="records")})
    print(h2.round(3).to_string()); print(lt.round(4).to_string())
