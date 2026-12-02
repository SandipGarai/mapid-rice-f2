# %% Figure 4. Machine-learning prediction of grain yield
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
# a: observed vs out-of-fold predicted yield for the best model (mean over CV repeats)
# b: SHAP values of the gradient-boosting model (genotype + pre-harvest phenotype)
# c: SHAP dependence of tiller number, coloured by Pup1 status
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import config as C
from src.plotting import DOUBLE, FEATURE_LABEL, MM, panel, save, setup

setup()
a = pd.read_csv(C.FIGDATA / "fig4a_oof_predictions.csv")
b = pd.read_csv(C.FIGDATA / "fig4b_shap_values.csv")
c = pd.read_csv(C.FIGDATA / "fig4c_shap_dependence.csv")
ml = json.load(open(C.STATS / "ml.json"))
COL = {0: C.C_ORANGE, 1: C.C_BLUE}
seq = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])

fig = plt.figure(figsize=(DOUBLE, 68 * MM))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1], wspace=0.5)
ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

# ---- a
for p in (0, 1):
    s = a[a.Pup1 == p]
    ax1.scatter(s.observed, s.predicted, s=9, color=COL[p], alpha=0.75, lw=0,
                label="Pup1 present" if p else "Pup1 absent")
lim = [0, 42]
ax1.plot(lim, lim, color=C.C_TEXT2, lw=0.8, ls="--")
ax1.set_xlim(lim); ax1.set_ylim(lim)
ax1.set_xlabel("Observed GYP (g)")
ax1.set_ylabel("Out-of-fold predicted GYP (g)")
ax1.text(0.04, 0.96, f"{ml['best_model']}\n$R^2$ = {ml['best_R2']:.2f} ± {ml['best_R2_sd']:.2f}",
         transform=ax1.transAxes, va="top", fontsize=7)
ax1.legend(loc="lower right", handletextpad=0.2)
panel(ax1, "a", x=-0.3)

# ---- b (beeswarm-style strip, jittered by local density)
rng = np.random.default_rng(1)
order = b.groupby("feature")["rank"].first().sort_values().index
for k, f in enumerate(order):
    s = b[b.feature == f]
    yy = len(order) - 1 - k + rng.uniform(-0.28, 0.28, len(s))
    sc = ax2.scatter(s.shap, yy, c=s.value_scaled, cmap=seq, s=4, lw=0, vmin=0, vmax=1)
ax2.set_yticks(range(len(order)), [FEATURE_LABEL[f] for f in order][::-1])
ax2.axvline(0, color=C.C_TEXT2, lw=0.6)
ax2.set_xlabel("SHAP value (g plant$^{\\mathrm{-1}}$)")
cax = ax2.inset_axes([0.58, 0.10, 0.36, 0.035])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal", ticks=[0, 1])
cb.ax.set_xticklabels(["Low", "High"])
cb.ax.tick_params(labelsize=6.5, length=0)
cb.set_label("Feature value", fontsize=7, labelpad=1)
cb.ax.xaxis.set_label_position("top")
cb.outline.set_visible(False)
panel(ax2, "b", x=-0.42)

# ---- c
for p in (0, 1):
    s = c[c.Pup1 == p]
    ax3.scatter(s.TN + rng.uniform(-0.2, 0.2, len(s)), s.shap_TN, s=9, color=COL[p], alpha=0.75, lw=0,
                label="Pup1 present" if p else "Pup1 absent")
ax3.axhline(0, color=C.C_TEXT2, lw=0.6)
ax3.set_xlabel("Tiller number (TN)")
ax3.set_ylabel("SHAP value for TN (g plant$^{\\mathrm{-1}}$)")
ax3.legend(loc="lower right", handletextpad=0.2)
panel(ax3, "c", x=-0.33)
save(fig, "Fig4_machine_learning")
