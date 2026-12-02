# %% Figure 1. MAP-ID workflow (schematic; no data file)
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as C
from src.plotting import DOUBLE, MM, save, setup

setup()
fig = plt.figure(figsize=(DOUBLE, 80 * MM))
ax = fig.add_axes([0, 0, 1, 1])   # 1 axis unit = 1 mm
ax.set_xlim(0, 174); ax.set_ylim(0, 80); ax.axis("off")

FILL = {"data": "#eef4fd", "step": "#ffffff", "out": "#e6f7f2", "val": "#fdf1e9"}
EDGE = {"data": C.C_BLUE, "step": C.C_BLUE, "out": C.C_AQUA, "val": C.C_ORANGE}


def box(x, y, w, h, title, body, kind="step"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.0))
    ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=8, fontweight="bold", color=C.C_TEXT)
    ax.text(x + w / 2, y + h - 9.0, body, ha="center", va="top", fontsize=6.8, color=C.C_TEXT, linespacing=1.4)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=1.0, color=C.C_TEXT2))


# row 1 (top): inputs and steps 1-2
box(2, 50, 36, 28, "F$_2$ field data", "single plants, measured once\nmarkers: Pup1, qDTY2.2,\nqDTY4.1\ntraits: ETN, GPP, HGW, PL, DFF", "data")
box(46, 50, 38, 28, "1  Marker model", "additive–dominance OLS\n$\\hat y_{ij}=\\mathbf{x}_i^{\\top}\\hat{\\mathbf{b}}_j$\nlog scale for the\nyield components")
box(92, 50, 38, 28, "2  Shrinkage", "$\\tilde y_{ij}=\\hat y_{ij}+\\lambda_j\\,(y_{ij}-\\hat y_{ij})$\nλ = genetic share of the\nmarker-model residual\nλ = 0: MAS; λ = 1: phenotype")
box(138, 50, 34, 28, "λ source", "replicated parents:\nλ = 1 − V$_E$ / V$_{res}$\nelse default λ = 0.5\n(+ sensitivity analysis)", "data")
# row 2 (bottom): steps 3-5 and output
box(2, 7, 40, 34, "3  Architecture-aware\ndesirability",
    "\nyield enters only via\nln ETN + ln GPP + ln HGW\nweighted by exact shares\nof Var(ln GYP); plus PL, DFF")
box(48, 7, 36, 34, "4  Ideotype distance", "\n$D_i=\\sqrt{\\sum_j w_j\\,(z_j^{*}-z_{ij})^2}$\n\nlower = closer to\nthe ideotype")
box(90, 7, 36, 34, "5  Bootstrap", "\nrefit steps 1–4 on\nB resamples of plants\n\n$P_i=\\Pr(\\mathrm{rank}_i\\leq 10\\%)$")
box(132, 7, 40, 34, "Decision", "\nselect plants with\nthe highest $P_i$\n\nreport reliability\n($P_i \\geq 0.9$)", "out")

arrow(38.6, 64, 45.4, 64)
arrow(84.6, 64, 91.4, 64)
arrow(137.4, 64, 130.6, 64)
arrow(111, 49.4, 22, 41.6)
arrow(42.6, 24, 47.4, 24)
arrow(84.6, 24, 89.4, 24)
arrow(126.6, 24, 131.4, 24)
ax.text(87, 1.0, "Validated by simulation of F$_2$ populations parameterised from the observed data (Fig. 5)",
        ha="center", va="bottom", fontsize=7, color=C.C_ORANGE, style="italic")
save(fig, "Fig1_workflow")
