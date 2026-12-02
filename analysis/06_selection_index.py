# %% [markdown]
# # 06 Multi-trait ideotype selection (MGIDI)
# Ranks F2 plants against a drought/low-P upland ideotype, reports selection
# differentials and the genotype composition of the selected fraction (Fig. 6)
# and lists the elite plants (Table S2).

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
from scipy import stats

import config as C
from src.selection import mgidi
from src.utils import save_figdata, save_stats, save_table

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")
idx, load, contrib, eig = mgidi(f2, C.IDEOTYPE)
f2["MGIDI"] = idx
n_sel = int(round(C.SELECTION_INTENSITY * len(f2)))
sel = f2.nsmallest(n_sel, "MGIDI")
f2["selected"] = f2.index.isin(sel.index)
print(load.round(2)); print(eig.round(3))

# %% Fig. 6a: selection differentials (%) for all 14 traits
sd_rows = []
for t in C.TRAIT_ORDER:
    m0, m1 = f2[t].mean(), sel[t].mean()
    goal = C.IDEOTYPE.get(t, "-")
    sd_rows.append({"trait": t, "pop_mean": m0, "sel_mean": m1, "SD_pct": 100 * (m1 - m0) / m0,
                    "in_index": t in C.IDEOTYPE, "goal": goal})
fig6a = pd.DataFrame(sd_rows)
save_figdata(fig6a, "mgidi_selection_differentials")

# %% Fig. 6b: genotype composition of selected vs unselected plants
classes = {"Pup1 present": f2.Pup1 == 1,
           "qDTY2.2 i/i": f2["qDTY2.2"] == "i",
           "qDTY4.1 i/i": f2["qDTY4.1"] == "i",
           "Pup1 + >=3 IR64Drt1 qDTY alleles": (f2.Pup1 == 1) & (f2.DTY_dose >= 3)}
comp_rows = []
for name, mask in classes.items():
    a = int((mask & f2.selected).sum()); b = int((~mask & f2.selected).sum())
    c = int((mask & ~f2.selected).sum()); d = int((~mask & ~f2.selected).sum())
    orr, p = stats.fisher_exact([[a, b], [c, d]])
    comp_rows.append({"class": name, "pct_selected": 100 * a / (a + b), "pct_population": 100 * mask.mean(),
                      "odds_ratio": orr, "p": p, "n_sel_with": a})
fig6b = pd.DataFrame(comp_rows)
save_figdata(fig6b, "mgidi_genotype_enrichment")
print(fig6b.round(3))

# %% Table S2: elite plants
tabS2 = sel.sort_values("MGIDI")[["Number", "group", "MGIDI", "GYP", "ETN", "GPP", "HGW", "PL", "DFF", "PH"]]
tabS2 = tabS2.join(contrib.loc[tabS2.index].round(3))
save_table(tabS2, "tableS2_elite_plants")
load.reset_index().rename(columns={"index": "trait"}).to_csv(C.TABDATA / "tableS3_mgidi_loadings.csv", index=False)

# overlap with truncation selection on yield alone
top_y = set(f2.nlargest(n_sel, "GYP").index)
overlap = len(top_y & set(sel.index))
save_stats("selection", {
    "n_sel": n_sel, "n_factors": int(load.shape[1]), "eig": eig.tolist(),
    "var_explained_pct": float(100 * eig[:load.shape[1]].sum() / eig.sum()),
    "overlap_with_yield_only": overlap,
    "sd": fig6a.set_index("trait").SD_pct.to_dict(),
    "enrich": fig6b.set_index("class")[["pct_selected", "pct_population", "odds_ratio", "p"]].to_dict(orient="index"),
    "sel_groups": sel.group.value_counts().to_dict(),
    "sel_mean_GYP": sel.GYP.mean(), "sel_mean_DFF": sel.DFF.mean(), "pop_mean_DFF": f2.DFF.mean(),
    "yield_only_mean_DFF": f2.loc[list(top_y), "DFF"].mean(), "yield_only_mean_GYP": f2.loc[list(top_y), "GYP"].mean(),
})
print(tabS2.head(10).to_string())
