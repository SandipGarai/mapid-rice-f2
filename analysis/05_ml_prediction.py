# %% [markdown]
# # 05 Predicting grain yield with machine learning
# Nested repeated cross-validation of six learners on three predictor sets
# (Table 3), out-of-fold predictions and SHAP explanations (Fig. 5).
# Runtime: ~3-6 min on a 4-8 core desktop. Results are cached; delete
# results/stats/ml_cache.parquet to force a rerun.

# %% bootstrap
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

# %%
import time

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold

import config as C
from src.ml import corrected_ttest, model_zoo, nested_cv
from src.utils import save_figdata, save_stats, save_table

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")
y = f2["GYP"].to_numpy()
CACHE_M = C.STATS / "ml_fold_metrics.csv"
CACHE_O = C.STATS / "ml_oof.npz"

# %% nested CV for every feature set x model
if CACHE_M.exists() and CACHE_O.exists():
    metrics = pd.read_csv(CACHE_M)
    oof_all = dict(np.load(CACHE_O))
else:
    t0 = time.time()
    out, oof_all = [], {}
    for fs, cols in C.FEATURE_SETS.items():
        for name, (est, grid) in model_zoo(C.SEED).items():
            m, oof = nested_cv(f2[cols], y, name, est, grid, C.CV_OUTER_SPLITS, C.CV_OUTER_REPEATS,
                               C.CV_INNER_SPLITS, C.SEED, C.N_JOBS)
            m["feature_set"] = fs
            out.append(m)
            oof_all[f"{fs}|{name}"] = oof
            print(f"{fs:20s} {name:18s} R2={m.R2.mean():.3f}  ({time.time()-t0:.0f}s)")
    metrics = pd.concat(out, ignore_index=True)
    metrics.to_csv(CACHE_M, index=False)
    np.savez(CACHE_O, **oof_all)

# %% Table 3: mean +- SD across outer folds and corrected tests against the best model per set
n_test = len(y) // C.CV_OUTER_SPLITS
n_train = len(y) - n_test
summ = (metrics.groupby(["feature_set", "model"])
        .agg(R2_mean=("R2", "mean"), R2_sd=("R2", "std"), RMSE_mean=("RMSE", "mean"),
             RMSE_sd=("RMSE", "std"), MAE_mean=("MAE", "mean"), MAE_sd=("MAE", "std")).reset_index())
summ["p_vs_best"] = np.nan
for fs, sub in summ.groupby("feature_set"):
    best = sub.sort_values("RMSE_mean").iloc[0].model
    a = metrics[(metrics.feature_set == fs) & (metrics.model == best)].sort_values("fold").RMSE.to_numpy()
    for i, r in sub.iterrows():
        if r.model == best:
            continue
        b = metrics[(metrics.feature_set == fs) & (metrics.model == r.model)].sort_values("fold").RMSE.to_numpy()
        summ.loc[i, "p_vs_best"] = corrected_ttest(b, a, n_train, n_test)[1]
summ["is_best"] = summ.groupby("feature_set").RMSE_mean.transform("min") == summ.RMSE_mean
order = {k: i for i, k in enumerate(C.FEATURE_SETS)}
summ = summ.sort_values(["feature_set", "RMSE_mean"], key=lambda s: s.map(order) if s.name == "feature_set" else s)
save_table(summ, "table3_ml_performance")
print(summ.round(3).to_string())

# %% best overall configuration and its out-of-fold predictions (Fig. 5a)
best_row = summ.sort_values("RMSE_mean").iloc[0]
key = f"{best_row.feature_set}|{best_row.model}"
oof = oof_all[key]
fig5a = pd.DataFrame({"observed": y, "predicted": np.nanmean(oof, axis=0),
                      "pred_sd": np.nanstd(oof, axis=0), "Pup1": f2.Pup1, "group": f2.group})
save_figdata(fig5a, "fig4a_oof_predictions")
geno_best = summ[summ.feature_set == "Genotype"].sort_values("RMSE_mean").iloc[0]

# %% SHAP on the best tree model for Genotype+Phenotype refitted on all plants
fs_cols = C.FEATURE_SETS["Genotype+Phenotype"]
sub = summ[summ.feature_set == "Genotype+Phenotype"]
tree_models = ["Random forest", "Extra trees", "Gradient boosting"]
shap_model = sub[sub.model.isin(tree_models)].sort_values("RMSE_mean").iloc[0].model
est, grid = model_zoo(C.SEED)[shap_model]
gs = GridSearchCV(clone(est), grid, cv=KFold(C.CV_INNER_SPLITS, shuffle=True, random_state=C.SEED),
                  scoring="neg_root_mean_squared_error", n_jobs=C.N_JOBS).fit(f2[fs_cols], y)
explainer = shap.TreeExplainer(gs.best_estimator_)
sv = explainer.shap_values(f2[fs_cols])
shap_long = pd.DataFrame(sv, columns=fs_cols).melt(var_name="feature", value_name="shap")
shap_long["value"] = f2[fs_cols].melt()["value"].to_numpy()
# feature value scaled to 0-1 within feature (for colouring)
shap_long["value_scaled"] = shap_long.groupby("feature")["value"].transform(
    lambda v: (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else 0.5)
imp = shap_long.groupby("feature").shap.apply(lambda s: s.abs().mean()).sort_values(ascending=False)
shap_long["rank"] = shap_long.feature.map({f: i for i, f in enumerate(imp.index)})
save_figdata(shap_long, "fig4b_shap_values")
# dependence: TN with Pup1 colour
dep = pd.DataFrame({"TN": f2.TN, "shap_TN": sv[:, fs_cols.index("TN")], "Pup1": f2.Pup1,
                    "shap_Pup1": sv[:, fs_cols.index("Pup1")]})
save_figdata(dep, "fig4c_shap_dependence")
print(imp)

save_stats("ml", {
    "best_feature_set": best_row.feature_set, "best_model": best_row.model,
    "best_R2": best_row.R2_mean, "best_R2_sd": best_row.R2_sd, "best_RMSE": best_row.RMSE_mean,
    "best_RMSE_sd": best_row.RMSE_sd,
    "geno_best_model": geno_best.model, "geno_best_R2": geno_best.R2_mean, "geno_best_RMSE": geno_best.RMSE_mean,
    "pheno_best_R2": summ[summ.feature_set == "Phenotype"].R2_mean.max(),
    "geno_ridge_R2": float(summ[(summ.feature_set == "Genotype") & (summ.model == "Ridge")].R2_mean.iloc[0]),
    "shap_model": shap_model, "shap_params": str(gs.best_params_),
    "shap_importance": imp.to_dict(), "shap_rank": list(imp.index),
    "n_folds": int(C.CV_OUTER_SPLITS * C.CV_OUTER_REPEATS),
    "oof_r_best": float(np.corrcoef(fig5a.observed, fig5a.predicted)[0, 1]),
})
