# %% Figure 3. Grain yield of the 18 three-locus classes and its dose-response
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
# a: class means (95% stratified-bootstrap CI) with additive and multiplicative genetic predictions;
#    numbers give the bootstrap probability that a class ranks first
# b: mean yield (+-SE) by number of IR64Drt1 alleles at qDTY2.2 + qDTY4.1, split by Pup1,
#    with additive (gram-scale) and multiplicative (log-scale) no-interaction fits
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import config as C
from src.plotting import DOUBLE, MM, panel, save, setup

setup()
g = pd.read_csv(C.FIGDATA / "fig3a_group_means.csv").sort_values("mean").reset_index(drop=True)
dm = pd.read_csv(C.FIGDATA / "fig3b_dose_means.csv")
df = pd.read_csv(C.FIGDATA / "fig3b_dose_fit.csv")
COL = {0: C.C_ORANGE, 1: C.C_BLUE}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE, 92 * MM), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.32})

# ---- a
y = np.arange(len(g))
pup = g.group.str[0].astype(int)
for i, r in g.iterrows():
    ax1.hlines(i, r.lo, r.hi, color=COL[int(r.group[0])], lw=1.2)
ax1.scatter(g["mean"], y, c=[COL[p] for p in pup], s=22, zorder=3)
ax1.scatter(g.pred_add, y, marker="|", s=60, color=C.C_TEXT2, zorder=4, linewidths=1.2)
ax1.scatter(g.pred_mult, y, marker="x", s=18, color=C.C_TEXT, zorder=4, linewidths=0.9)
ax1.set_yticks(y, [f"{grp}  (n={n})" for grp, n in zip(g.group, g.n)], fontsize=7)
for i, r in g.iterrows():
    if r.p_best >= 0.005:
        ax1.text(r.hi + 0.6, i, f"P(best)={r.p_best:.2f}", va="center", fontsize=7)
ax1.set_xlabel("Grain yield per plant (g)")
ax1.set_xlim(0, 33)
h = [Line2D([], [], marker="o", ls="-", color=COL[1], ms=4, label="Pup1 present: mean, 95% CI"),
     Line2D([], [], marker="o", ls="-", color=COL[0], ms=4, label="Pup1 absent: mean, 95% CI"),
     Line2D([], [], marker="|", ls="", color=C.C_TEXT2, ms=7, mew=1.2, label="Additive prediction"),
     Line2D([], [], marker="x", ls="", color=C.C_TEXT, ms=5, label="Multiplicative prediction")]
ax1.legend(handles=h, loc="lower right", handlelength=1.6)
panel(ax1, "a", x=-0.27, y=1.01)

# ---- b
for p in (0, 1):
    s = dm[dm.Pup1 == p]
    off = -0.06 if p == 0 else 0.06
    ax2.errorbar(s.DTY_dose + off, s["mean"], yerr=s["se"], fmt="o", color=COL[p], ms=4, elinewidth=0.9, capsize=2)
    f = df[df.Pup1 == p]
    ax2.plot(f.DTY_dose, f.multiplicative, color=COL[p], lw=1.6)
    ax2.plot(f.DTY_dose, f.additive, color=COL[p], lw=1.0, ls="--")
ax2.set_xticks(range(5))
ax2.set_xlabel("IR64Drt1 alleles at qDTY2.2 + qDTY4.1")
ax2.set_ylabel("Grain yield per plant (g)")
h2 = [Line2D([], [], marker="o", ls="", color=COL[1], ms=4, label="Pup1 present (mean ± SE)"),
      Line2D([], [], marker="o", ls="", color=COL[0], ms=4, label="Pup1 absent (mean ± SE)"),
      Line2D([], [], color=C.C_TEXT2, lw=1.6, label="Multiplicative fit"),
      Line2D([], [], color=C.C_TEXT2, lw=1.0, ls="--", label="Additive fit")]
ax2.legend(handles=h2, loc="upper left", handlelength=1.8)
ax2.set_ylim(0, 30)
panel(ax2, "b", x=-0.2, y=1.01)
save(fig, "Fig3_pyramid_classes")
