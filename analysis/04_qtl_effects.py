# %% [markdown]
# # 04 Genetic effects of Pup1, qDTY2.2 and qDTY4.1
# Locus block tests (Table 2), standardized effects (Fig. 2), component-wise
# partition of the yield effects (Fig. 3) and pyramid classes (Fig. 4).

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
import statsmodels.formula.api as smf
from statsmodels.multivariate.manova import MANOVA

import config as C
from src.qtl import (M1, add_interactions, block_tests, fit, group_bootstrap,
                     standardized_effects)
from src.utils import bh_fdr, save_figdata, save_stats, save_table

f2 = add_interactions(pd.read_csv(C.PROCESSED / "f2_clean.csv"))
rng = np.random.default_rng(C.SEED)

# %% Table 2: locus block tests for every trait
LOG_ROWS = ["lnETN", "lnGPP", "lnHGW", "lnGYP"]   # same tests on the log scale
rows = [{"trait": t, **block_tests(f2, t)} for t in C.TRAIT_ORDER + LOG_ROWS]
t2 = pd.DataFrame(rows)
# FDR across the 14 original-scale traits; log-scale rows adjusted as their own family
for blk in ["Pup1", "qDTY2.2", "qDTY4.1", "epistasis"]:
    raw = t2.trait.isin(C.TRAIT_ORDER)
    t2.loc[raw, f"q_{blk}"] = bh_fdr(t2.loc[raw, f"p_{blk}"])
    t2.loc[~raw, f"q_{blk}"] = bh_fdr(t2.loc[~raw, f"p_{blk}"])

# multivariate test on the 11 primary (non-derived) traits, z-scored
Z = f2[C.PRIMARY].apply(lambda x: (x - x.mean()) / x.std())
Z.columns = [f"z{i}" for i in range(len(C.PRIMARY))]
mdat = pd.concat([Z, f2[["Pup1", "a22", "d22", "a41", "d41"]]], axis=1)
man = MANOVA.from_formula(" + ".join(Z.columns) + " ~ Pup1 + a22 + d22 + a41 + d41", data=mdat)
hyp = [("Pup1", np.array([[0, 1, 0, 0, 0, 0]])),
       ("qDTY2.2", np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]])),
       ("qDTY4.1", np.array([[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]))]
mv = man.mv_test(hypotheses=hyp)
pillai = {}
for name, _ in hyp:
    st = mv.results[name]["stat"]
    pillai[name] = (float(st.loc["Pillai's trace", "Value"]), float(st.loc["Pillai's trace", "F Value"]),
                    float(st.loc["Pillai's trace", "Pr > F"]))
print(pillai)
save_table(t2, "table2_locus_tests")
pd.DataFrame([{"locus": k, "pillai": v[0], "F": v[1], "p": v[2]} for k, v in pillai.items()]).to_csv(
    C.TABDATA / "table2b_manova.csv", index=False)
print(t2.round(3).to_string())

# %% Fig. 2: standardized effects (ME model) for all traits
eff = pd.concat([standardized_effects(f2, t) for t in C.TRAIT_ORDER], ignore_index=True)
eff["q"] = bh_fdr(eff.p)
save_figdata(eff, "figS1_standardized_effects")

# %% Fig. 3: exact partition of locus effects on ln(GYP) into ln components
comp_rows = []
for y in ["lnETN", "lnGPP", "lnHGW", "lnGYP"]:
    m = fit(f2, y, M1)
    ci = m.conf_int()
    for i, t in enumerate(m.model.exog_names):
        if t == "Intercept":
            continue
        comp_rows.append({"response": y, "term": t, "beta": m.params[i],
                          "lo": ci[i, 0], "hi": ci[i, 1], "p": m.pvalues[i]})
comp = pd.DataFrame(comp_rows)
chk = comp.pivot(index="term", columns="response", values="beta")
assert np.allclose(chk[["lnETN", "lnGPP", "lnHGW"]].sum(axis=1), chk["lnGYP"]), "partition must be exact"
comp["pct_effect"] = 100 * (np.exp(comp.beta) - 1)
save_figdata(comp, "fig2c_component_partition")
print(chk.round(3))

# %% Fig. 4a/c: class means, bootstrap CI, rank probabilities and two genetic predictions
gb = group_bootstrap(f2, "GYP", 5000, rng)
ref = f2.drop_duplicates("group").set_index("group")


def additive_pred(d, groups):
    """Additive-dominance model on the gram scale."""
    m = smf.ols(M1.replace("y", "GYP", 1), data=d).fit()
    return m.predict(ref.loc[groups]).to_numpy(), m


def multiplicative_pred(d, groups):
    """Additive-dominance model on ln(GYP), back-transformed with Duan's smearing factor."""
    m = smf.ols(M1.replace("y", "lnGYP", 1), data=d).fit()
    smear = np.mean(np.exp(m.resid))
    return np.exp(m.predict(ref.loc[groups]).to_numpy()) * smear, m


gb["pred_add"], m_add = additive_pred(f2, gb.group)
gb["pred_mult"], m_mult = multiplicative_pred(f2, gb.group)
save_figdata(gb.sort_values("mean"), "fig3a_group_means")
rmse_add = float(np.sqrt(np.average((gb["mean"] - gb.pred_add) ** 2, weights=gb.n)))
rmse_mult = float(np.sqrt(np.average((gb["mean"] - gb.pred_mult) ** 2, weights=gb.n)))

# departure of the full pyramid (1ii) from each prediction, stratified bootstrap CI
def departures(d):
    obs = d.loc[d.group == "1ii", "GYP"].mean()
    return obs - additive_pred(d, ["1ii"])[0][0], obs - multiplicative_pred(d, ["1ii"])[0][0]

dep_obs = departures(f2)
dep_bs = []
strata = [np.where(f2.group == g)[0] for g in f2.group.unique()]
N_BOOT_DEP = 1000
for _ in range(N_BOOT_DEP):
    idx = np.concatenate([rng.choice(s_, s_.size) for s_ in strata])
    dep_bs.append(departures(f2.iloc[idx]))
dep_bs = np.array(dep_bs)
dep_ci = np.quantile(dep_bs, [0.025, 0.975], axis=0)

# %% Fig. 4b: yield vs number of IR64Drt1 qDTY alleles (0-4), by Pup1
dose = (f2.groupby(["Pup1", "DTY_dose"]).GYP.agg(["mean", "std", "count"]).reset_index())
dose["se"] = dose["std"] / np.sqrt(dose["count"])
md_raw = smf.ols("GYP ~ Pup1 * DTY_dose", data=f2).fit(cov_type="HC3")
md_log = smf.ols("lnGYP ~ Pup1 * DTY_dose", data=f2).fit(cov_type="HC3")
fit_add = smf.ols("GYP ~ Pup1 + DTY_dose", data=f2).fit()
fit_mult = smf.ols("lnGYP ~ Pup1 + DTY_dose", data=f2).fit()
grid = pd.DataFrame([(p, x) for p in (0, 1) for x in np.linspace(0, 4, 81)], columns=["Pup1", "DTY_dose"])
grid["additive"] = fit_add.predict(grid)
grid["multiplicative"] = np.exp(fit_mult.predict(grid)) * np.mean(np.exp(fit_mult.resid))
save_figdata(dose, "fig3b_dose_means")
save_figdata(grid, "fig3b_dose_fit")
print(md_raw.summary().tables[1]); print(md_log.summary().tables[1])

# %% scalars
g = gb.set_index("group")
best = gb.sort_values("mean", ascending=False).iloc[0]
pct = comp[comp.response == "lnGYP"].set_index("term")
pc = comp.pivot(index="term", columns="response", values="beta")
save_stats("qtl", {
    "t2": t2.set_index("trait").to_dict(orient="index"),
    "pillai": pillai,
    "n_sig_cells_q05": int((eff.q < 0.05).sum()), "n_cells": len(eff),
    "pct_lnGYP": pct.pct_effect.to_dict(), "p_lnGYP": pct.p.to_dict(),
    "lo_lnGYP": (100 * (np.exp(pct.lo) - 1)).to_dict(), "hi_lnGYP": (100 * (np.exp(pct.hi) - 1)).to_dict(),
    "partition_share": {t: (pc.loc[t, ["lnETN", "lnGPP", "lnHGW"]] / pc.loc[t, "lnGYP"]).to_dict()
                        for t in pc.index},
    "comp_beta": pc.to_dict(orient="index"),
    "best_group": best.group, "best_mean": best["mean"], "best_p_best": best.p_best,
    "group_stats": g[["n", "mean", "lo", "hi", "p_best", "p_top3", "pred_add", "pred_mult"]].to_dict(orient="index"),
    "dep_add_1ii": dep_obs[0], "dep_add_lo": dep_ci[0, 0], "dep_add_hi": dep_ci[1, 0],
    "dep_mult_1ii": dep_obs[1], "dep_mult_lo": dep_ci[0, 1], "dep_mult_hi": dep_ci[1, 1],
    "rmse_class_add": rmse_add, "rmse_class_mult": rmse_mult,
    "gain_1ii_vs_0ss_pct": 100 * (g.loc["1ii", "mean"] / g.loc["0ss", "mean"] - 1),
    "fold_1ii_vs_0ss": g.loc["1ii", "mean"] / g.loc["0ss", "mean"],
    "raw_int": md_raw.params["Pup1:DTY_dose"], "raw_int_lo": md_raw.conf_int().loc["Pup1:DTY_dose", 0],
    "raw_int_hi": md_raw.conf_int().loc["Pup1:DTY_dose", 1], "raw_int_p": md_raw.pvalues["Pup1:DTY_dose"],
    "raw_slope0": md_raw.params["DTY_dose"], "raw_slope1": md_raw.params["DTY_dose"] + md_raw.params["Pup1:DTY_dose"],
    "log_int": md_log.params["Pup1:DTY_dose"], "log_int_lo": md_log.conf_int().loc["Pup1:DTY_dose", 0],
    "log_int_hi": md_log.conf_int().loc["Pup1:DTY_dose", 1], "log_int_p": md_log.pvalues["Pup1:DTY_dose"],
    "log_slope_pct": 100 * (np.exp(fit_mult.params["DTY_dose"]) - 1),
    "log_pup1_pct": 100 * (np.exp(fit_mult.params["Pup1"]) - 1),
    "R2_M1_GYP": m_add.rsquared, "R2_M1_lnGYP": m_mult.rsquared,
})
print(gb.sort_values("mean", ascending=False).round(3).to_string())
print("departures", dep_obs, dep_ci, rmse_add, rmse_mult)
