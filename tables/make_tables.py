# %% [markdown]
# # Build formatted tables
# Reads the raw table CSVs in results/tables/ and writes publication-formatted
# versions to outputs/tables/ (CSV and Markdown), so numbers in tables always
# equal the code output.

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

import config as C

T = C.TABDATA


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def p_str(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def to_md(df: pd.DataFrame, name: str, align=None):
    """Pandoc pipe table; first column left aligned, others right aligned."""
    cols = list(df.columns)
    align = align or (["l"] + ["r"] * (len(cols) - 1))
    # dash counts set relative column widths in pandoc pipe tables
    width = [max(len(str(c)), *(len(str(v)) for v in df[c])) for c in cols]
    sep = [("|:" + "-" * max(9, w) if a == "l" else "|" + "-" * max(9, w) + ":") for a, w in zip(align, width)]
    lines = ["| " + " | ".join(cols) + " |", "".join(sep) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    (C.TABOUT / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(C.TABOUT / f"{name}.csv", index=False)
    return df


LOCUS = {"Pup1 (K46-1, dominant)": "*Pup1* (K46-1, dominant)",
         "qDTY2.2 (RM555, codominant)": "*qDTY2.2* (RM555, codominant)",
         "qDTY4.1 (RM518, codominant)": "*qDTY4.1* (RM518, codominant)",
         "Pup1 x qDTY2.2": "*Pup1* × *qDTY2.2*", "Pup1 x qDTY4.1": "*Pup1* × *qDTY4.1*",
         "qDTY2.2 x qDTY4.1": "*qDTY2.2* × *qDTY4.1*", "All three loci (G-test)": "All three loci (G-test)"}

# %% Table S1 genetic structure (segregation and independence)
t1 = pd.read_csv(T / "table1_genetic_structure.csv")
rows = []
for _, r in t1.iterrows():
    seg = r.Block == "Segregation"
    rows.append({
        "Test": LOCUS[r.Locus],
        "Observed": r.obs if seg else "",
        "χ² (df)": f"{r.chi2:.2f} ({int(r.df)})",
        "*P*": p_str(r.p),
        "*p*~IR~": f"{r.freq_IR64:.3f}" if seg and pd.notna(r.freq_IR64) else "",
        "*H*~obs~/*H*~exp~": f"{r.H_obs:.3f} / {r.H_exp:.3f}" if seg and pd.notna(r.H_obs) else "",
        "*F*": f"{r.F:.3f}" if seg and pd.notna(r.F) else "",
        "*V*": f"{r.cramers_v:.3f}" if (not seg and pd.notna(r.cramers_v)) else "",
    })
to_md(pd.DataFrame(rows), "TableS1")

# %% Table 1 locus block tests
t2 = pd.read_csv(T / "table2_locus_tests.csv")
name = {t: f"{C.TRAITS[t][0]} ({'L:B' if t == 'LB' else t})" for t in C.TRAIT_ORDER}
name.update({"lnETN": "ln ETN", "lnGPP": "ln GPP", "lnHGW": "ln HGW", "lnGYP": "ln GYP"})
rows = []
for _, r in t2.iterrows():
    def cell(blk):
        return f"{r[f'F_{blk}']:.1f}{stars(r[f'q_{blk}'])} ({100 * r[f'eta2_{blk}']:.1f})"
    rows.append({"Trait": name[r.trait], "*R*²~add~": f"{r.R2_M1:.3f}", "*R*²~sat~": f"{r.R2_MS:.3f}",
                 "*Pup1*": cell("Pup1"), "*qDTY2.2*": cell("qDTY2.2"), "*qDTY4.1*": cell("qDTY4.1"),
                 "Non-additive": cell("epistasis")})
to_md(pd.DataFrame(rows), "Table1")

# %% Table 2 ML
t3 = pd.read_csv(T / "table3_ml_performance.csv")
rows = []
for _, r in t3.iterrows():
    rows.append({"Predictor set": r.feature_set, "Model": r.model + (" †" if r.is_best else ""),
                 "R²": f"{r.R2_mean:.3f} ± {r.R2_sd:.3f}", "RMSE (g)": f"{r.RMSE_mean:.2f} ± {r.RMSE_sd:.2f}",
                 "MAE (g)": f"{r.MAE_mean:.2f} ± {r.MAE_sd:.2f}",
                 "P vs best": "—" if r.is_best else p_str(r.p_vs_best)})
to_md(pd.DataFrame(rows), "Table2")

# %% Supplementary tables
s1 = pd.read_csv(T / "tableS1_descriptives.csv")
s1f = pd.DataFrame({"Trait": [f"{a} ({'L:B' if b == 'LB' else b})" for a, b in zip(s1.Trait, s1.Code)],
                    "Unit": s1.Unit, "Mean": s1.Mean.map(lambda v: f"{v:.2f}"), "SD": s1.SD.map(lambda v: f"{v:.2f}"),
                    "CV (%)": s1["CV (%)"].map(lambda v: f"{v:.1f}"),
                    "Range": [f"{a:g}–{b:g}" for a, b in zip(s1.Min.round(2), s1.Max.round(2))],
                    "Skewness": s1.Skewness.map(lambda v: f"{v:.2f}"),
                    "Kurtosis": s1["Excess kurtosis"].map(lambda v: f"{v:.2f}"),
                    "Shapiro–Wilk P": s1["Shapiro-Wilk p"].map(p_str)})
to_md(s1f, "TableS2")

s3 = pd.read_csv(T / "tableS3_mgidi_loadings.csv")
s3f = s3.copy()
s3f["trait"] = s3f.trait.map(lambda t: f"{C.TRAITS[t][0]} ({t}) – {C.IDEOTYPE[t]}")
for c in s3f.columns[1:]:
    s3f[c] = s3f[c].map(lambda v: f"{v:.3f}")
s3f = s3f.rename(columns={"trait": "Trait – desired direction"})
to_md(s3f, "TableS5")

# %% Table 3 simulation summary (mean +- SD over replicate populations)
t3 = pd.read_csv(T / "table3_simulation.csv", dtype={"scenario": str})
lab = {"MAP-ID probabilistic": "MAP-ID, probabilistic (estimated λ)", "MAP-ID": "MAP-ID, point (estimated λ)",
       "MAP-ID (lambda = 0.5)": "MAP-ID, point (λ = 0.5)", "MAP-ID (oracle lambda = h)": "MAP-ID, oracle (λ = h)"}
rows = []
for _, r in t3.iterrows():
    rows.append({"*h*": str(r.scenario), "Strategy": lab.get(r.strategy, r.strategy),
                 "Response (SD)": f"{r.resp_I_sd:.2f} ± {r.resp_I_sd_sd:.2f}",
                 "Top 10% (%)": f"{100*r.hit_I:.1f} ± {100*r.hit_I_sd:.1f}",
                 "MGIDI top 10% (%)": f"{100*r.hit_M:.1f} ± {100*r.hit_M_sd:.1f}",
                 "Yield gain (%)": f"{r.resp_yield_pct:.1f} ± {r.resp_yield_pct_sd:.1f}"})
to_md(pd.DataFrame(rows), "Table3", align=["l", "l"] + ["r"] * 4)

# %% Table 4 best-ranked plants and Table S3 full ranking
t4 = pd.read_csv(T / "table4_mapid_top.csv")
fmt = lambda d: pd.DataFrame({"Rank": d["rank"], "Plant": d.Number, "Class": d.group,
                              "P(top 10%)": d.P_top10.map(lambda v: f"{v:.3f}"), "MAP-ID": d.MAPID.map(lambda v: f"{v:.2f}"),
                              "GYP (g)": d.GYP.map(lambda v: f"{v:.1f}"), "ETN": d.ETN, "GPP": d.GPP.map(lambda v: f"{v:.1f}"),
                              "HGW (g)": d.HGW.map(lambda v: f"{v:.2f}"), "PL (cm)": d.PL.map(lambda v: f"{v:.1f}"), "DFF (d)": d.DFF})
to_md(fmt(t4), "Table4")
s3 = pd.read_csv(T / "tableS3_mapid_ranking.csv")
to_md(fmt(s3).assign(Selected=s3.sel_MAPID.map({True: "yes", False: ""})), "TableS3")

# %% Table S4 robustness to lambda; Table S5 heritability (only with replicated parental data)
s4 = pd.read_csv(T / "tableS4_lambda_robustness.csv")
to_md(pd.DataFrame({"λ": s4["lambda"], "Spearman ρ with the selected ranking": s4.spearman_vs_default.map(lambda v: f"{v:.3f}"),
                    "Overlap with selected plants (%)": (100 * s4.overlap_with_selected).map(lambda v: f"{v:.1f}")}), "TableS4")
def num(v, d=3):
    return "–" if pd.isna(v) else f"{v:.{d}g}" if abs(v) >= 1000 else f"{v:.{d}f}"


if (T / "tableS6_heritability.csv").exists():
    s6 = pd.read_csv(T / "tableS6_heritability.csv").fillna({"note": ""})
    to_md(pd.DataFrame({"Trait": [f"{C.TRAITS[t][0]} ({'L:B' if t == 'LB' else t})" + ("\\*" if nt else "")
                                  for t, nt in zip(s6.trait, s6.note)],
                        "*V*~F2~": s6.V_F2.map(num), "*V*~E~": s6.V_E.map(num), "df": s6.df_E, "Parents": s6.parents,
                        "*H*² (95% CI)": [("–" if pd.isna(h) else f"{h:.2f} ({max(lo, 0):.2f}–{hi:.2f})")
                                         for h, lo, hi in zip(s6.H2, s6.H2_lo, s6.H2_hi)]}),
          "TableS6", align=["l"] + ["r"] * 5)
if (T / "tableS7_lambda.csv").exists():
    s7 = pd.read_csv(T / "tableS7_lambda.csv")
    to_md(pd.DataFrame({"Index trait": s7.trait.str.replace("ln", "ln "), "*V*~res~": s7.V_res.map(lambda v: f"{v:.4f}"),
                        "*V*~E~": s7.V_E.map(lambda v: f"{v:.4f}"), "df": s7.df_E,
                        "λ (95% CI)": [f"{l:.2f} ({a:.2f}–{b:.2f})" for l, a, b in zip(s7["lambda"], s7.lambda_lo, s7.lambda_hi)]}),
          "TableS7")
print("tables written to", C.TABOUT)
