"""Run the whole pipeline in order: analysis -> figures -> tables -> manuscript (Smart Agricultural Technology).

    python run_all.py

Cached results (delete to recompute): results/stats/ml_fold_metrics.csv and ml_oof.npz (step 05, ~3-5 min),
results/stats/sim_runs.csv (step 08, ~1 min).
    python run_all.py --no-manuscript   # analysis, figures and tables only
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "analysis/01_prepare_data.py",
    "analysis/02_genetic_structure.py",
    "analysis/03_yield_components.py",
    "analysis/04_qtl_effects.py",
    "analysis/05_ml_prediction.py",
    "analysis/06_selection_index.py",
    "analysis/07_heritability.py",
    "analysis/08_mapid_simulation.py",
    "analysis/09_mapid_application.py",
    "figures/fig1_workflow.py",
    "figures/fig2_yield_architecture.py",
    "figures/fig3_pyramids.py",
    "figures/fig4_ml.py",
    "figures/fig5_simulation.py",
    "figures/fig6_mapid_application.py",
    "figures/figS1_effects_heatmap.py",
    "tables/make_tables.py",
    "manuscript_sat/build_sat.py",
]

if __name__ == "__main__":
    skip_ms = "--no-manuscript" in sys.argv
    for step in STEPS:
        if step.startswith("manuscript") and (skip_ms or not (ROOT / step).exists()):
            continue   # manuscript folder is not part of the public repository
        t0 = time.time()
        print(f"\n=== {step}")
        subprocess.run([sys.executable, str(ROOT / step)], check=True, cwd=ROOT)
        print(f"    done in {time.time() - t0:.0f} s")
