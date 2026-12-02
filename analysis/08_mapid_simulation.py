# %% [markdown]
# # 08 Simulation study: MAP-ID versus established selection strategies
# SIM_REPS F2 populations (n = 326) per scenario, parameterised from the observed data
# (src/simulate.py). Scenarios: background heritability h = SIM_H for all traits, plus - when
# replicated parental plants are available - the trait-specific heritabilities estimated from them.
# In every population lambda is re-estimated from simulated parental plants with the same
# degrees of freedom as the real ones, so estimation error is included.
# Runtime ~1-3 min on a 4-8 core desktop; cached in results/stats/sim_runs.csv.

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
from joblib import Parallel, delayed
from scipy import stats

import config as C
from src.mapid import scores, select, top_probability
from src.selection import mgidi
from src.simulate import COLS, SIGNS, estimate_lambda, fit_parameters, phenotype_frame, simulate
from src.utils import save_figdata, save_stats, save_table

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")
PAR = fit_parameters(f2)
N = len(f2)
K = int(round(C.SELECTION_INTENSITY * N))
CACHE = C.STATS / "sim_runs.csv"
HER = json.load(open(C.STATS / "heritability.json"))

SCEN = [(f"{h:.1f}", np.full(len(COLS), h)) for h in C.SIM_H]
if HER["available"]:
    lam_hat = np.array([HER["lambda"][c] for c in COLS])
    DF = np.array([max(r["df_E"], 1) for r in HER["lambda_table"]], float)
    SCEN.append(("Estimated", lam_hat))
else:
    DF = np.full(len(COLS), 8.0)
SCEN_ORDER = [s for s, _ in SCEN]
KW = dict(w_yield=C.MAPID_W_YIELD, w_other=C.MAPID_W_OTHER)


def truth_ideotype(GF3):
    """Breeding objective: MAP-ID ideotype distance of the true expected F3 genetic values."""
    return scores(GF3, np.ones((len(GF3), 1)), COLS, SIGNS, 1.0, **KW)


def evaluate(sel, GF3, dI, top_I, top_M):
    lny = GF3[:, :3].sum(axis=1) - np.log(100)
    return {"resp_I_sd": (dI.mean() - dI[sel].mean()) / dI.std(ddof=1),
            "hit_I": len(set(sel) & set(top_I)) / K,
            "hit_M": len(set(sel) & set(top_M)) / K,
            "resp_yield_pct": 100 * (np.exp(lny[sel].mean() - lny.mean()) - 1),
            "resp_DFF_d": GF3[sel, 4].mean() - GF3[:, 4].mean()}


def one_rep(scen, h, rep):
    rng = np.random.default_rng([C.SEED, SCEN_ORDER.index(scen), rep])
    X, Y, GF3, _ = simulate(PAR, N, h, rng)
    dI = truth_ideotype(GF3)
    top_I = np.argsort(dI)[:K]
    tM, *_ = mgidi(phenotype_frame(GF3), C.IDEOTYPE)
    top_M = np.argsort(tM.to_numpy())[:K]
    ph = phenotype_frame(Y)
    tie = rng.random(N) * 1e-9
    lam_e, ve_e = estimate_lambda(X, Y, PAR["R"], h, DF, rng, return_ve=True)       # from 5 simulated plants per parent
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    out = []

    def add(name, crit, sel=None):            # crit: larger = better
        s_ = sel if sel is not None else np.argsort(-(crit + tie))[:K]
        out.append({"scenario": scen, "rep": rep, "strategy": name,
                    "acc_I": stats.spearmanr(crit, -dI).statistic, **evaluate(s_, GF3, dI, top_I, top_M)})

    add("Phenotypic yield", ph.GYP.to_numpy())
    mg, *_ = mgidi(ph, C.IDEOTYPE)
    add("MGIDI", -mg.to_numpy())
    mgd, *_ = mgidi(phenotype_frame(X @ B + lam_e * (Y - X @ B)), C.IDEOTYPE)
    add("MGIDI + marker shrinkage", -mgd.to_numpy())
    add("Marker-only (MAS)", -scores(Y, X, COLS, SIGNS, 0.0, **KW))
    add("Phenotypic ideotype distance", -scores(Y, X, COLS, SIGNS, 1.0, **KW))
    add("MAP-ID (lambda = 0.5)", -scores(Y, X, COLS, SIGNS, C.MAPID_LAMBDA_DEFAULT, **KW))
    d_e = scores(Y, X, COLS, SIGNS, lam_e, **KW)
    add("MAP-ID", -d_e)
    prob = top_probability(Y, X, COLS, SIGNS, lam_e, C.SELECTION_INTENSITY, C.SIM_BOOT, rng, ve=ve_e, df=DF, **KW)
    add("MAP-ID probabilistic", prob - 1e-6 * d_e, sel=select(prob, d_e, K))
    add("MAP-ID (oracle lambda = h)", -scores(Y, X, COLS, SIGNS, h, **KW))
    if scen != "Estimated":
        for lv in C.LAMBDA_GRID:
            add(f"grid_{lv}", -scores(Y, X, COLS, SIGNS, lv, **KW))
    return out


# %%
if CACHE.exists() and "scenario" in pd.read_csv(CACHE, nrows=1).columns:
    runs = pd.read_csv(CACHE, dtype={"scenario": str})
else:
    jobs = [(s, h, r) for s, h in SCEN for r in range(C.SIM_REPS)]
    res = Parallel(n_jobs=C.N_JOBS, verbose=2)(delayed(one_rep)(*j) for j in jobs)
    runs = pd.DataFrame([row for rep in res for row in rep])
    runs.to_csv(CACHE, index=False)

# %% summaries
MAIN = ["Phenotypic yield", "MGIDI", "MGIDI + marker shrinkage", "Marker-only (MAS)",
        "Phenotypic ideotype distance", "MAP-ID (lambda = 0.5)", "MAP-ID", "MAP-ID probabilistic",
        "MAP-ID (oracle lambda = h)"]
main = runs[runs.strategy.isin(MAIN)].copy()
agg = {}
for m in ["resp_I_sd", "hit_I", "hit_M", "resp_yield_pct", "resp_DFF_d", "acc_I"]:
    agg[m] = (m, "mean")
    agg[m + "_sd"] = (m, "std")
summ = main.groupby(["scenario", "strategy"]).agg(**agg).reset_index()
REF = "MAP-ID probabilistic"
pv = []
for sc, sub in main.groupby("scenario"):
    W = {m: sub.pivot(index="rep", columns="strategy", values=m) for m in ["resp_I_sd", "hit_M"]}
    row = {"scenario": sc}
    for comp in ["Phenotypic ideotype distance", "Marker-only (MAS)", "MGIDI", "MAP-ID (lambda = 0.5)"]:
        row[f"p_resp_I_vs_{comp}"] = stats.wilcoxon(W["resp_I_sd"][REF], W["resp_I_sd"][comp]).pvalue
        row[f"gain_pct_vs_{comp}"] = 100 * (W["resp_I_sd"][REF].mean() / W["resp_I_sd"][comp].mean() - 1)
        row[f"win_vs_{comp}"] = float((W["resp_I_sd"][REF] > W["resp_I_sd"][comp]).mean())
    row["p_hitM_shrunkMGIDI_vs_MGIDI"] = stats.wilcoxon(W["hit_M"]["MGIDI + marker shrinkage"], W["hit_M"]["MGIDI"]).pvalue
    row["hitM_gain_shrunkMGIDI"] = W["hit_M"]["MGIDI + marker shrinkage"].mean() - W["hit_M"]["MGIDI"].mean()
    pv.append(row)
pv = pd.DataFrame(pv)
summ["scenario"] = pd.Categorical(summ.scenario, SCEN_ORDER, ordered=True)
summ["strategy"] = pd.Categorical(summ.strategy, MAIN, ordered=True)
summ = summ.sort_values(["scenario", "strategy"])
pv["scenario"] = pd.Categorical(pv.scenario, SCEN_ORDER, ordered=True)
pv = pv.sort_values("scenario")
save_table(summ, "table3_simulation")
save_table(pv, "table3b_simulation_tests")
save_figdata(main, "fig5ab_simulation_runs")
grid = runs[runs.strategy.str.startswith("grid_")].copy()
grid["h"] = grid.scenario.astype(float)
grid["lambda"] = grid.strategy.str.replace("grid_", "").astype(float)
gsum = grid.groupby(["h", "lambda"]).agg(resp_I=("resp_I_sd", "mean"),
                                          se=("resp_I_sd", lambda s: s.std() / np.sqrt(len(s)))).reset_index()
save_figdata(gsum, "fig5c_lambda_sensitivity")
best_lam = gsum.loc[gsum.groupby("h").resp_I.idxmax()][["h", "lambda"]]
print(summ[["scenario", "strategy", "resp_I_sd", "hit_I", "hit_M", "resp_yield_pct"]].round(3).to_string())
print(pv.round(4).T); print(best_lam)
save_stats("simulation", {
    "reps": C.SIM_REPS, "H": C.SIM_H, "boot": C.SIM_BOOT, "k": K, "scenarios": SCEN_ORDER,
    "estimated_h": dict(zip(COLS, SCEN[-1][1].tolist())) if HER["available"] else None,
    "summary": summ.assign(scenario=summ.scenario.astype(str), strategy=summ.strategy.astype(str)).to_dict(orient="records"),
    "tests": pv.assign(scenario=pv.scenario.astype(str)).to_dict(orient="records"),
    "best_lambda": {f"{h:.1f}": lv for h, lv in zip(best_lam.h, best_lam["lambda"])},
})
