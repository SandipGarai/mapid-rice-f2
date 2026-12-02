# %% Figure 6. MAP-ID applied to the 326 F2 plants
# a: bootstrap probability of ranking in the top 10% for the 60 best-ranked plants (selected plants left of the line)
# b: selection differentials of MAP-ID, MGIDI and phenotypic-yield selection for key traits
# c: overlap (Jaccard index) between the plant sets chosen by five strategies
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

import config as C
from src.plotting import DOUBLE, MM, panel, save, setup

setup()
a = pd.read_csv(C.FIGDATA / "fig6a_probability_profile.csv")
b = pd.read_csv(C.FIGDATA / "fig6b_selection_differentials.csv")
c = pd.read_csv(C.FIGDATA / "fig6c_overlap.csv").set_index("strategy")
K = int(a.sel_MAPID.sum())

fig = plt.figure(figsize=(DOUBLE, 128 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.35, 1], hspace=0.55, wspace=0.55)
ax1 = fig.add_subplot(gs[0, :])
ax2, ax3 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

# ---- a
cls = np.where((a.Pup1 == 1) & (a.DTY_dose >= 3), 0, np.where(a.Pup1 == 1, 1, 2))
cols = np.array([C.C_BLUE, "#9ec5f4", C.C_ORANGE])[cls]
ax1.bar(a["rank"], a.P_top10, color=cols, width=0.8, edgecolor="white", linewidth=0.3)
ax1.axvline(K + 0.5, color=C.C_TEXT2, lw=0.8, ls="--")
ax1.text(K + 1, 1.02, f"selected (top {K})", fontsize=7.5, va="bottom", color=C.C_TEXT2)
ax1.set_xlim(0.3, len(a) + 0.7)
ax1.set_ylim(0, 1.12)
ax1.set_xlabel("MAP-ID rank")
ax1.set_ylabel("P(top 10%)")
ax1.legend(handles=[Patch(color=C.C_BLUE, label="Pup1 + ≥3 IR64Drt1 qDTY alleles"),
                    Patch(color="#9ec5f4", label="Pup1, fewer qDTY alleles"),
                    Patch(color=C.C_ORANGE, label="Pup1 absent")],
           loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, handlelength=1.0)
panel(ax1, "a", x=-0.08, y=1.12)

# ---- b
strats = ["MAP-ID", "MGIDI", "Phenotypic yield"]
scol = {"MAP-ID": C.C_BLUE, "MGIDI": C.C_ORANGE, "Phenotypic yield": C.C_GREY}
traits = ["GYP", "ETN", "GPP", "HGW", "PL", "PH", "DFF"]
x = np.arange(len(traits))
wd = 0.26
for k, s in enumerate(strats):
    v = b[b.strategy == s].set_index("trait").loc[traits, "SD_pct"]
    ax2.bar(x + (k - 1) * wd, v, width=wd * 0.92, color=scol[s], label=s)
ax2.axhline(0, color=C.C_TEXT2, lw=0.6)
ax2.set_xticks(x, traits)
ax2.set_ylabel("Selection differential (%)")
ax2.legend(loc="upper right", handlelength=1.0)
panel(ax2, "b", x=-0.2, y=1.02)

# ---- c
names = ["MAP-ID", "MGIDI", "Phenotypic yield", "Marker-only (MAS)", "Phenotypic ideotype distance"]
short = ["MAP-ID", "MGIDI", "Pheno. yield", "MAS", "Pheno. ideotype"]
M = c.loc[names, names].to_numpy()
# lower triangle without the diagonal (the matrix is symmetric and the diagonal is 1)
L = M[1:, :-1].copy()
L[np.triu_indices_from(L, k=1)] = np.nan
seq = LinearSegmentedColormap.from_list("seq", ["#f2f7fe", "#9ec5f4", "#2a76d2", "#0e3d7e"])
seq.set_bad("white")
im = ax3.imshow(np.ma.masked_invalid(L), cmap=seq, vmin=0, vmax=1)
for i in range(L.shape[0]):
    for j in range(i + 1):
        ax3.text(j, i, f"{L[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                 color="white" if L[i, j] > 0.55 else C.C_TEXT)
ax3.set_xticks(range(L.shape[1]), short[:-1], rotation=40, ha="right")
ax3.set_yticks(range(L.shape[0]), short[1:])
ax3.tick_params(length=0)
for s_ in ax3.spines.values():
    s_.set_visible(False)
cb = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)
cb.set_label("Jaccard overlap")
cb.outline.set_visible(False)
panel(ax3, "c", x=-0.55, y=1.02)
save(fig, "Fig6_mapid_application")
