# %% [markdown]
# # 01 Prepare data
# Cleans the raw F2 table, checks the yield-component identities and writes
# `data/processed/f2_clean.csv` plus descriptive statistics (Table S1).

# %% bootstrap: make the repository importable from a script or the VS Code interactive window
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

# %%
import numpy as np
import pandas as pd
from scipy import stats

import config as C
from src.data_io import load_f2, load_parents
from src.utils import save_stats, save_table

f2 = load_f2()
par = load_parents()
f2.to_csv(C.PROCESSED / "f2_clean.csv", index=False)
print(f2.shape)

# %% identities: TGN = ETN*GPP ; GYP = TGN*HGW/100 ; LB ~ SL/SB
res_tgn = (f2.TGN - f2.ETN * f2.GPP).abs().max()
res_gyp = (f2.GYP - f2.TGN * f2.HGW / 100).abs().max()
res_lb = (f2.LB - f2.SL / f2.SB).abs().max()
print(res_tgn, res_gyp, res_lb)

# %% descriptive statistics (Table S1)
rows = []
for t in C.TRAIT_ORDER:
    x = f2[t].astype(float)
    sw = stats.shapiro(x)
    rows.append({"Trait": C.TRAITS[t][0], "Code": t, "Unit": C.TRAITS[t][1].replace("$^{-1}$", "-1"),
                 "Mean": x.mean(), "SD": x.std(ddof=1), "CV (%)": 100 * x.std(ddof=1) / x.mean(),
                 "Min": x.min(), "Max": x.max(), "Skewness": stats.skew(x, bias=False),
                 "Excess kurtosis": stats.kurtosis(x, bias=False), "Shapiro-Wilk W": sw.statistic,
                 "Shapiro-Wilk p": sw.pvalue})
tabS1 = pd.DataFrame(rows)
save_table(tabS1, "tableS1_descriptives")

# %% scalars for the text
save_stats("data", {
    "n_f2": len(f2), "n_groups": f2.group.nunique(),
    "group_n_min": int(f2.group.value_counts().min()),
    "group_n_max": int(f2.group.value_counts().max()),
    "max_abs_resid_TGN": res_tgn, "max_abs_resid_GYP": res_gyp, "max_abs_resid_LB": res_lb,
    "gyp_mean": f2.GYP.mean(), "gyp_sd": f2.GYP.std(), "gyp_min": f2.GYP.min(), "gyp_max": f2.GYP.max(),
    "cv_gyp": 100 * f2.GYP.std() / f2.GYP.mean(),
    "cv_etn": 100 * f2.ETN.std() / f2.ETN.mean(),
    "cv_gpp": 100 * f2.GPP.std() / f2.GPP.mean(),
    "cv_hgw": 100 * f2.HGW.std() / f2.HGW.mean(),
    "parent_IR64Drt1_GYP": float(par.loc[par.Number.str.contains("IR"), "GYP"].iloc[0]),
    "recode_o": C.RECODE_LETTER_O_AS_ZERO,
})
print(tabS1.round(2).to_string())
