# %% [markdown]
# # 09 MAP-ID applied to the 326 F2 plants
# Point index, bootstrap probability of being in the top 10% (MAPID_BOOT refits), comparison
# with MGIDI, phenotypic-yield and marker-only selection, and robustness to lambda.

# %% bootstrap
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

# %%
import json

import numpy as np
import pandas as pd
from scipy import stats

import config as C
from src.mapid import design, scores, select, top_probability, weights
from src.selection import mgidi
from src.simulate import COLS, GENO, SIGNS
from src.utils import save_figdata, save_stats, save_table

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")
H = json.load(open(C.STATS / "heritability.json"))
lam = np.array([H["lambda"][c] for c in COLS])
X = design(f2[GENO].to_numpy(float))
Y = f2[COLS].to_numpy(float)
N = len(f2)
K = int(round(C.SELECTION_INTENSITY * N))
kw = dict(w_yield=C.MAPID_W_YIELD, w_other=C.MAPID_W_OTHER)
rng = np.random.default_rng(C.SEED)

# %% index, probabilities and selection
d = scores(Y, X, COLS, SIGNS, lam, **kw)
LT = {r["trait"]: r for r in H["lambda_table"]}
VE = np.array([LT[c]["V_E"] if c in LT else np.nan for c in COLS], float)
DFE = np.array([max(LT[c]["df_E"], 1) if c in LT else 1 for c in COLS], float)
prob = top_probability(Y, X, COLS, SIGNS, lam, C.SELECTION_INTENSITY, C.MAPID_BOOT, rng, ve=VE, df=DFE, **kw)
# plain bootstrap (model-estimation uncertainty only), kept for comparison
prob_boot = top_probability(Y, X, COLS, SIGNS, lam, C.SELECTION_INTENSITY, C.MAPID_BOOT,
                            np.random.default_rng(C.SEED + 1), posterior=False, **kw)
sel = select(prob, d, K)
f2["MAPID"] = d
f2["P_top10"] = prob
f2["P_top10_bootonly"] = prob_boot
f2["sel_MAPID"] = f2.index.isin(sel)
w = weights(Y, COLS, C.MAPID_W_YIELD, C.MAPID_W_OTHER)

# competing selections
mg, *_ = mgidi(f2, C.IDEOTYPE)
sel_sets = {
    "MAP-ID": set(sel),
    "MGIDI": set(np.argsort(mg.to_numpy())[:K]),
    "Phenotypic yield": set(np.argsort(-f2.GYP.to_numpy())[:K]),
    "Marker-only (MAS)": set(np.argsort(scores(Y, X, COLS, SIGNS, 0.0, **kw) + rng.random(N) * 1e-9)[:K]),
    "Phenotypic ideotype distance": set(np.argsort(scores(Y, X, COLS, SIGNS, 1.0, **kw))[:K]),
}

# %% Fig. 6a: probability profile of the best-ranked plants
rank = f2.sort_values(["P_top10", "MAPID"], ascending=[False, True]).reset_index()
rank["rank"] = np.arange(1, N + 1)
save_figdata(rank.head(60)[["rank", "Number", "group", "Pup1", "DTY_dose", "P_top10", "MAPID", "sel_MAPID"]],
             "fig6a_probability_profile")

# %% Fig. 6b: selection differentials (%) of each strategy for key traits
traits = ["GYP", "ETN", "GPP", "HGW", "PL", "DFF", "PH"]
rows = []
for name, s in sel_sets.items():
    idx = sorted(s)
    for t in traits:
        rows.append({"strategy": name, "trait": t,
                     "SD_pct": 100 * (f2.loc[idx, t].mean() - f2[t].mean()) / f2[t].mean()})
diffs = pd.DataFrame(rows)
save_figdata(diffs, "fig6b_selection_differentials")

# %% Fig. 6c: overlap among strategies (Jaccard)
names = list(sel_sets)
jac = pd.DataFrame([[len(sel_sets[a] & sel_sets[b]) / len(sel_sets[a] | sel_sets[b]) for b in names] for a in names],
                   index=names, columns=names)
save_figdata(jac.reset_index().rename(columns={"index": "strategy"}), "fig6c_overlap")

# %% robustness to lambda
rob = []
for lv in C.LAMBDA_GRID:
    dl = scores(Y, X, COLS, SIGNS, lv, **kw)
    top = set(np.argsort(dl)[:K])
    rob.append({"lambda": lv, "spearman_vs_default": stats.spearmanr(dl, d).statistic,
                "overlap_with_selected": len(top & set(sel)) / K})
rob = pd.DataFrame(rob)
save_table(rob, "tableS4_lambda_robustness")

# %% tables
top = rank.head(15)
t4 = top[["rank", "Number", "group", "P_top10", "MAPID", "GYP", "ETN", "GPP", "HGW", "PL", "DFF"]]
save_table(t4, "table4_mapid_top")
save_table(rank[["rank", "Number", "group", "P_top10", "MAPID", "sel_MAPID", "GYP", "ETN", "GPP", "HGW", "PL", "DFF"]],
           "tableS3_mapid_ranking")

s_df = f2.loc[sorted(sel)]
enr = {"Pup1": 100 * s_df.Pup1.mean(), "q22_i": 100 * (s_df["qDTY2.2"] == "i").mean(),
       "q41_i": 100 * (s_df["qDTY4.1"] == "i").mean(),
       "pup1_dose3": 100 * ((s_df.Pup1 == 1) & (s_df.DTY_dose >= 3)).mean()}
save_stats("mapid_app", {
    "lambda": H["lambda"], "lambda_source": "parents" if H["available"] else "default",
    "weights": dict(zip(COLS, w)), "k": K, "boot": C.MAPID_BOOT,
    "n_p90": int((prob >= 0.9).sum()), "n_p50": int((prob >= 0.5).sum()),
    "n_sel_p90": int((prob[sel] >= 0.9).sum()), "min_p_sel": float(prob[sel].min()),
    "sd": diffs.pivot(index="trait", columns="strategy", values="SD_pct").to_dict(),
    "jaccard": jac.to_dict(), "overlap_MGIDI": len(sel_sets["MAP-ID"] & sel_sets["MGIDI"]),
    "overlap_yield": len(sel_sets["MAP-ID"] & sel_sets["Phenotypic yield"]),
    "enrich": enr, "pop_pup1": 100 * f2.Pup1.mean(),
    "sel_groups": s_df.group.value_counts().to_dict(),
    "robust_min_overlap": float(rob[rob["lambda"] >= 0.5].overlap_with_selected.min()),
    "robust_min_rho": float(rob[rob["lambda"] >= 0.5].spearman_vs_default.min()),
})
print(t4.round(3).to_string()); print(rob.round(3)); print(jac.round(2)); print(diffs.pivot(index="trait", columns="strategy", values="SD_pct").round(1))
