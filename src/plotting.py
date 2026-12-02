"""Shared figure style. Every figure script imports `setup()` and `panel()`.

Sizes follow Springer (Theoretical and Applied Genetics) column widths: single 84 mm, 1.5 column 129 mm,
double 174 mm (maximum height 234 mm). Lettering is Arial/Helvetica, 7-10 pt.
No figure titles or suptitles are used; panels are labelled a, b, c.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

import config as C

MM = 1 / 25.4
SINGLE, ONEHALF, DOUBLE = 84 * MM, 129 * MM, 174 * MM

TRAIT_SHORT = {"DFF": "DFF", "PH": "PH", "FLL": "FLL", "FLW": "FLW", "TN": "TN", "ETN": "ETN",
               "PL": "PL", "SL": "SL", "SB": "SB", "LB": "L:B", "GPP": "GPP", "TGN": "TGN",
               "HGW": "HGW", "GYP": "GYP"}
TERM_LABEL = {"Pup1": "$Pup1$", "a22": "$a$ $qDTY2.2$", "d22": "$d$ $qDTY2.2$",
              "a41": "$a$ $qDTY4.1$", "d41": "$d$ $qDTY4.1$",
              "PxA22": "$Pup1$ × $a_{2.2}$", "PxA41": "$Pup1$ × $a_{4.1}$", "A22xA41": "$a_{2.2}$ × $a_{4.1}$"}
FEATURE_LABEL = {"Pup1": "Pup1", "a22": "qDTY2.2 (a)", "d22": "qDTY2.2 (d)", "a41": "qDTY4.1 (a)",
                 "d41": "qDTY4.1 (d)", "DFF": "DFF", "PH": "PH", "FLL": "FLL", "FLW": "FLW",
                 "TN": "TN", "PL": "PL"}


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": C.C_TEXT2, "axes.labelcolor": C.C_TEXT,
        "xtick.color": C.C_TEXT2, "ytick.color": C.C_TEXT2, "text.color": C.C_TEXT,
        "legend.frameon": False, "savefig.dpi": 600, "figure.dpi": 150,
        "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.default": "it",
    })


def panel(ax, letter, x=-0.14, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left", color=C.C_TEXT)


def _fit_width(fig, max_w=DOUBLE - 0.2, tries=8):  # 0.2 in = savefig padding (2 x 0.1 in)
    """Shrink the canvas until the tight bounding box (incl. outside labels) fits max_w."""
    for _ in range(tries):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        if bb.width <= max_w + 1e-3:
            return
        w, h = fig.get_size_inches()
        fig.set_size_inches(w - (bb.width - max_w) - 0.02, h)


def save(fig, name):
    _fit_width(fig)
    out = C.FIGOUT / f"{name}.tif"            # TIFF only (600 dpi, LZW), as required for submission
    fig.savefig(out, bbox_inches="tight", dpi=600, format="tiff",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("saved", out)
