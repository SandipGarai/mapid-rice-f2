# %% Figure S1. Standardized genetic effects of the three loci on 14 traits (model ME, HC3 SEs)
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import config as C
from src.plotting import MM, ONEHALF, TERM_LABEL, save, setup

setup()
e = pd.read_csv(C.FIGDATA / "figS1_standardized_effects.csv")
terms = ["Pup1", "a22", "d22", "a41", "d41", "PxA22", "PxA41", "A22xA41"]
B = e.pivot(index="trait", columns="term", values="beta").loc[C.TRAIT_ORDER, terms]
Q = e.pivot(index="trait", columns="term", values="q").loc[C.TRAIT_ORDER, terms]

# diverging blue <-> red with neutral grey midpoint
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#b8292a"])
lim = np.ceil(np.abs(B.values).max() * 10) / 10
fig, ax = plt.subplots(figsize=(ONEHALF, 112 * MM))
im = ax.imshow(B.values, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
for i in range(B.shape[0]):
    for j in range(B.shape[1]):
        v, q = B.values[i, j], Q.values[i, j]
        star = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
        col = "white" if abs(v) > 0.6 * lim else C.C_TEXT
        ax.text(j, i, f"{v:.2f}{star}", ha="center", va="center", fontsize=7, color=col)
labels = [f"{C.TRAITS[t][0]} ({t if t != 'LB' else 'L:B'})" for t in C.TRAIT_ORDER]
ax.set_yticks(range(len(labels)), labels)
ax.set_xticks(range(len(terms)), [TERM_LABEL[t] for t in terms], rotation=40, ha="right")
ax.axvline(4.5, color="white", lw=2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Standardized effect (phenotypic SD)")
cb.outline.set_visible(False)
save(fig, "FigS1_genetic_effects")
