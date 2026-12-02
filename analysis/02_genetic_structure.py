# %% [markdown]
# # 02 Genetic structure of the F2
# Segregation ratios, heterozygote deficit and inter-locus independence (Table 1).

# %% bootstrap
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

# %%
import pandas as pd

import config as C
from src.genetics import (codominant_test, dominant_test, mutual_independence_g,
                          pairwise_independence)
from src.utils import save_stats, save_table

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")

# %% one-locus segregation
rows = []
pres, absn = int((f2.Pup1 == 1).sum()), int((f2.Pup1 == 0).sum())
r = dominant_test(pres, absn)
rows.append({"Locus": "Pup1 (K46-1, dominant)", **r})
for loc, mk in (("qDTY2.2", "RM555"), ("qDTY4.1", "RM518")):
    vc = f2[loc].value_counts()
    r = codominant_test(int(vc.get("i", 0)), int(vc.get("h", 0)), int(vc.get("s", 0)))
    rows.append({"Locus": f"{loc} ({mk}, codominant)", **r})
seg = pd.DataFrame(rows)
print(seg.round(4).to_string())

# %% inter-locus independence
pairs = [pairwise_independence(f2, "Pup1", "qDTY2.2"),
         pairwise_independence(f2, "Pup1", "qDTY4.1"),
         pairwise_independence(f2, "qDTY2.2", "qDTY4.1")]
ind = pd.DataFrame(pairs)
g = mutual_independence_g(f2, ["Pup1", "qDTY2.2", "qDTY4.1"])
print(ind.round(4).to_string()); print(g)

# %% Table 1 (two blocks stacked in one CSV; the table builder formats them)
t1a = seg[["Locus", "obs", "expected", "chi2", "df", "p", "freq_IR64", "H_obs", "H_exp", "F", "p_HWE"]].copy()
t1a.insert(0, "Block", "Segregation")
t1b = ind.rename(columns={"pair": "Locus"})[["Locus", "chi2", "df", "p", "cramers_v"]].copy()
t1b.insert(0, "Block", "Independence")
t1b = pd.concat([t1b, pd.DataFrame([{"Block": "Independence", "Locus": "All three loci (G-test)",
                                      "chi2": g["G"], "df": g["df"], "p": g["p"]}])])
save_table(pd.concat([t1a, t1b], ignore_index=True), "table1_genetic_structure")

save_stats("genetics", {
    "pup1_present": pres, "pup1_absent": absn, "pup1_frac": pres / (pres + absn),
    "pup1_chi2": seg.chi2[0], "pup1_p": seg.p[0],
    "q22_obs": seg.obs[1], "q22_chi2": seg.chi2[1], "q22_p": seg.p[1], "q22_F": seg.F[1],
    "q22_freqIR": seg.freq_IR64[1], "q22_pHWE": seg.p_HWE[1], "q22_Hobs": seg.H_obs[1], "q22_Hexp": seg.H_exp[1],
    "q41_obs": seg.obs[2], "q41_chi2": seg.chi2[2], "q41_p": seg.p[2], "q41_F": seg.F[2],
    "q41_freqIR": seg.freq_IR64[2], "q41_pHWE": seg.p_HWE[2], "q41_Hobs": seg.H_obs[2], "q41_Hexp": seg.H_exp[2],
    "ind_min_p": ind.p.min(), "ind_max_v": ind.cramers_v.max(),
    "G": g["G"], "G_df": g["df"], "G_p": g["p"], "n_cells_nonempty": g["n_nonempty"],
})
