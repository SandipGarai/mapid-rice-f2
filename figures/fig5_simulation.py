# %% Figure 5. Simulation study (SIM_REPS F2 populations per scenario)
# a: response of the breeding objective (true expected F3 genetic merit, SD units) by strategy and scenario
#    (background heritability h = 0.2, 0.4, 0.6 for all traits, or the trait-specific estimates from the parents)
# b: agreement with MGIDI's own objective (share of the true MGIDI top 10% recovered)
# c: response vs a fixed shrinkage factor lambda; dotted lines mark lambda = h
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
from src.plotting import DOUBLE, MM, panel, save, setup

setup()
runs = pd.read_csv(C.FIGDATA / "fig5ab_simulation_runs.csv")
grid = pd.read_csv(C.FIGDATA / "fig5c_lambda_sensitivity.csv")
# colour follows the strategy (fixed), never its rank
STY = {"Phenotypic yield": (C.C_GREY, "o", "-"),
       "MGIDI": (C.C_ORANGE, "s", "-"),
       "MGIDI + marker shrinkage": (C.C_YELLOW, "s", "--"),
       "Marker-only (MAS)": (C.C_VIOLET, "^", "-"),
       "Phenotypic ideotype distance": (C.C_AQUA, "D", "-"),
       "MAP-ID probabilistic": (C.C_BLUE, "o", "-"),
       "MAP-ID (oracle lambda = h)": (C.C_BLUE, "o", ":")}
LABEL = {"MAP-ID probabilistic": "MAP-ID (estimated λ)", "MAP-ID (oracle lambda = h)": "MAP-ID (λ = h, oracle)"}
runs["scenario"] = runs.scenario.astype(str)
SC = [s for s in ["0.2", "0.4", "0.6", "Estimated"] if s in set(runs.scenario)]
XS = np.arange(len(SC))
XL = [s if s != "Estimated" else "Estimated\n(parents)" for s in SC]
H = sorted(grid.h.unique())

fig = plt.figure(figsize=(DOUBLE, 72 * MM))
gs = fig.add_gridspec(1, 3, wspace=0.42)
ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

# ---- a: objective response (mean +- 95% CI of the mean)
off = np.linspace(-0.18, 0.18, len(STY))
for k, (s, (col, mk, ls)) in enumerate(STY.items()):
    sub = runs[runs.strategy == s].groupby("scenario").resp_I_sd
    m, se = sub.mean().reindex(SC), (sub.std() / np.sqrt(sub.count())).reindex(SC)
    ax1.errorbar(XS + off[k], m.values, yerr=1.96 * se.values, color=col, marker=mk, ms=4,
                 ls=ls, lw=1.0, capsize=1.5, elinewidth=0.8, label=LABEL.get(s, s))
ax1.set_xticks(XS, XL)
ax1.set_xlabel("Heritability scenario $h$")
ax1.set_ylabel("Response of breeding objective (SD)")
panel(ax1, "a", x=-0.3)

# ---- b: recovery of the true MGIDI top 10%
show = ["MGIDI", "MGIDI + marker shrinkage", "Phenotypic ideotype distance", "MAP-ID probabilistic"]
wbar = 0.2
for k, s in enumerate(show):
    sub = runs[runs.strategy == s].groupby("scenario").hit_M
    m, se = sub.mean().reindex(SC), (sub.std() / np.sqrt(sub.count())).reindex(SC)
    ax2.bar(XS + (k - 1.5) * wbar, 100 * m.values, width=wbar * 0.92, color=STY[s][0],
            yerr=196 * se.values, error_kw=dict(elinewidth=0.7, capsize=1.2), label=LABEL.get(s, s))
ax2.set_xticks(XS, XL)
ax2.set_xlabel("Heritability scenario $h$")
ax2.set_ylabel("True MGIDI top 10% recovered (%)")
ax2.set_ylim(30, 90)
panel(ax2, "b", x=-0.3)

# ---- c: lambda sensitivity
seq = {0.2: "#9ec5f4", 0.4: "#4b8fe2", 0.6: "#174f9c"}
for h in H:
    g = grid[grid.h == h]
    ax3.errorbar(g["lambda"], g.resp_I, yerr=1.96 * g.se, color=seq[h], marker="o", ms=3.5, lw=1.3,
                 capsize=1.5, elinewidth=0.7, label=f"$h$ = {h}")
    ax3.axvline(h, color=seq[h], lw=0.8, ls=":")
ax3.set_xlabel("Fixed shrinkage factor λ")
ax3.set_ylabel("Response of breeding objective (SD)")
ax3.legend(loc="lower right", handlelength=1.4)
panel(ax3, "c", x=-0.3)

h1, l1 = ax1.get_legend_handles_labels()
fig.legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, handlelength=2.2, columnspacing=1.2)
save(fig, "Fig5_simulation")
