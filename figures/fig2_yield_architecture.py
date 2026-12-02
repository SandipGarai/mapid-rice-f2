# %% Figure 2. Multiplicative yield architecture that MAP-ID builds on
# a: share of Var(ln GYP) carried by each component (own variance + covariance part; 95% bootstrap CI)
# b: observed correlation with GYP vs the correlation expected from the product construction alone
# c: exact partition of each locus effect on ln GYP into ln ETN, ln GPP and ln HGW
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from src.plotting import DOUBLE, MM, TERM_LABEL, panel, save, setup

setup()
a = pd.read_csv(C.FIGDATA / "fig2a_logvariance_shares.csv")
b = pd.read_csv(C.FIGDATA / "fig2b_construction_null.csv")
c = pd.read_csv(C.FIGDATA / "fig2c_component_partition.csv")
LAB = {"ETN": "Effective tillers\n(ETN)", "GPP": "Grains per panicle\n(GPP)",
       "HGW": "100-grain weight\n(HGW)", "TGN": "Grains per plant\n(TGN)"}

fig = plt.figure(figsize=(DOUBLE, 125 * MM))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.62, wspace=0.62)
ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

# ---- a
yy = np.arange(len(a))[::-1]
ax1.barh(yy, a.own_variance, color=C.C_BLUE, height=0.55, edgecolor="white", linewidth=0.8, label="Own variance")
ax1.barh(yy, a.covariance_part, left=a.own_variance, color=C.C_ORANGE, height=0.55, edgecolor="white",
         linewidth=0.8, label="Covariance")
ax1.errorbar(a.share, yy, xerr=[a.share - a.lo, a.hi - a.share], fmt="none", ecolor=C.C_TEXT, elinewidth=0.8, capsize=2)
for yi, s, h in zip(yy, a.share, a.hi):
    ax1.text(h + 0.03, yi, f"{100*s:.1f}%", va="center", fontsize=7.5)
ax1.set_yticks(yy, [LAB[k] for k in a.component])
ax1.set_xlim(0, 0.95)
ax1.set_xlabel("Share of Var(ln GYP)")
ax1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, columnspacing=1.0)
panel(ax1, "a", x=-0.5, y=1.12)

# ---- b
yy = np.arange(len(b))[::-1]
ax2.hlines(yy, b.r_null_lo, b.r_null_hi, color=C.C_GREY, lw=4, label="Construction only")
ax2.plot(b.r_null_mean, yy, "|", color=C.C_TEXT2, ms=8)
ax2.plot(b.r_obs, yy, "o", color=C.C_BLUE, ms=5, label="Observed")
ax2.set_yticks(yy, [LAB[t] for t in b.trait])
ax2.set_xlim(0, 1.02)
ax2.set_xlabel("Pearson $r$ with grain yield per plant")
ax2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, columnspacing=1.0)
panel(ax2, "b", x=-0.5, y=1.12)

# ---- c
terms = ["Pup1", "a22", "d22", "a41", "d41"]
comp = {"lnETN": ("Effective tillers", C.C_BLUE), "lnGPP": ("Grains per panicle", C.C_ORANGE),
        "lnHGW": ("100-grain weight", C.C_AQUA)}
B = c.pivot(index="term", columns="response", values="beta").loc[terms]
tot = c[c.response == "lnGYP"].set_index("term").loc[terms]
y = np.arange(len(terms))[::-1]
pos, neg = np.zeros(len(terms)), np.zeros(len(terms))
for r, (lab, col) in comp.items():
    v = B[r].to_numpy()
    ax3.barh(y, v, left=np.where(v >= 0, pos, neg), color=col, height=0.6, edgecolor="white", linewidth=0.8, label=lab)
    pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
ax3.errorbar(tot.beta, y, xerr=[tot.beta - tot.lo, tot.hi - tot.beta], fmt="D", color=C.C_TEXT, ms=4,
             elinewidth=0.8, capsize=2, label="Total effect on ln GYP (95% CI)")
for yi, bb, hh in zip(y, tot.beta, tot.hi):
    ax3.text(hh + 0.015, yi, f"{100*(np.exp(bb)-1):+.0f}%", va="center", fontsize=7.5)
ax3.axvline(0, color=C.C_TEXT2, lw=0.6)
ax3.set_yticks(y, [TERM_LABEL[t] for t in terms])
ax3.set_xlabel("Effect on the natural-log scale")
ax3.set_xlim(-0.05, 0.75)
ax3.legend(loc="lower right", handlelength=1.2)
panel(ax3, "c", x=-0.2, y=1.02)
save(fig, "Fig2_yield_architecture")
