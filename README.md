# MAP-ID: a marker-augmented probabilistic ideotype index for early-generation selection

Code and data for _"MAP-ID: a marker-augmented probabilistic ideotype index for early-generation
selection, demonstrated on a rice F2 population pyramiding Pup1, qDTY2.2 and qDTY4.1"_ (submitted to
**Smart Agricultural Technology**). One command regenerates every number, table and figure of the article.

Authors: Bellary Nunna HariVijayaTeja, Sandip Garai, Sudhir Kumar, Avinash Pandey, Naresh Kumar Bainsala, Vijai Pal Bhadana.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739488.svg)](https://doi.org/10.5281/zenodo.24739488)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](data/LICENSE-data.txt)

## What MAP-ID does

For each F2 plant (measured once) and each index trait, MAP-ID

1. predicts the trait from the marker genotype (additive-dominance model),
2. shrinks the phenotype towards that prediction, `y~ = y^ + lambda (y - y^)`, where `lambda` is the genetic share of
   the marker-model residual (estimated from replicated parental plants, or 0.5 by default),
3. represents grain yield only through its exact log components (ln ETN + ln GPP + ln HGW), weighted by their exact
   shares of yield variance, plus panicle length (max) and days to flowering (min),
4. computes the distance to the ideotype, and
5. gives each plant the probability that its genetic merit ranks in the top 10%: steps 1-4 are refitted on bootstrap
   resamples of plants, lambda is redrawn from its parental sampling distribution, and each plant's non-genetic
   deviation is redrawn from its normal-theory conditional distribution.

The method is in `src/mapid.py` (about 100 lines, NumPy only).

## Quick start (Windows, Anaconda, CPU only)

```bat
git clone https://github.com/SandipGarai/mapid-rice-f2.git
cd mapid-rice-f2
conda create -n mapid python=3.11 -y
conda activate mapid
pip install -r requirements.txt
python run_all.py
```

About 1-2 min with the cached results supplied in `results/stats/`; about 5-8 min from scratch on a 4-8 core,
16 GB desktop (delete `results/stats/ml_fold_metrics.csv`, `ml_oof.npz` and `sim_runs.csv`).
All random processes use `config.SEED`.

**VS Code:** open this folder, select the `mapid` interpreter and run any script cell by cell (`# %%`).
Keep the `# %% bootstrap` cell at the top of each script; `.vscode/settings.json` makes cells start in the
repository root and stops "organize imports" from moving imports above it.

## Pipeline

| Step | Script                                                                                    | Output                        |
| ---- | ----------------------------------------------------------------------------------------- | ----------------------------- |
| 01   | `analysis/01_prepare_data.py` – cleaning, yield identities                                | Table S2                      |
| 02   | `analysis/02_genetic_structure.py` – segregation and independence                         | Table S1                      |
| 03   | `analysis/03_yield_components.py` – exact log-variance partition                          | Fig. 2a, b                    |
| 04   | `analysis/04_qtl_effects.py` – additive-dominance and non-additive effects, class ranking | Table 1, Figs 2c, 3, S1       |
| 05   | `analysis/05_ml_prediction.py` – six learners, nested CV, SHAP                            | Table 2, Fig. 4               |
| 06   | `analysis/06_selection_index.py` – MGIDI (comparator)                                     | Table S5                      |
| 07   | `analysis/07_heritability.py` – V_E, H2 and lambda from the replicated parents            | Tables S6, S7                 |
| 08   | `analysis/08_mapid_simulation.py` – simulation study (4 scenarios x 200 F2 populations)   | Table 3, Fig. 5               |
| 09   | `analysis/09_mapid_application.py` – MAP-ID on the 326 plants                             | Table 4, Fig. 6, Tables S3-S4 |
| –    | `figures/*.py` – one script per figure, reading only `results/figdata/*.csv`              | `outputs/figures/`            |
| –    | `tables/make_tables.py`                                                                   | `outputs/tables/`             |

## Settings to change (all in `config.py`)

`MAPID_LAMBDA_DEFAULT`, `MAPID_W_YIELD`, `MAPID_W_OTHER`, `IDEOTYPE`, `SELECTION_INTENSITY`, `MAPID_BOOT`,
`SIM_H`, `SIM_REPS`, `LAMBDA_GRID`, CV settings and colours.

## Replicated parental plants

`data/raw/parents_replicates.csv` holds five single plants of each parent (Swarna grain traits were not recorded because
the crop did not flower under low temperature; zeros are treated as missing). Step 07 uses them to estimate the
environmental variance, broad-sense heritability (Table S6) and the trait-specific shrinkage factors lambda (Table S7),
which steps 08-09 use. To add more plants, append rows in the same format (see `parents_replicates_TEMPLATE.csv`)
and rerun `python run_all.py`.

## Repository layout

```
config.py, run_all.py, requirements.txt, CITATION.cff, LICENSE
data/            raw data, codebook, parent template (data licence CC BY 4.0)
src/             data_io, genetics, components, qtl, ml, selection (MGIDI), mapid, heritability, simulate, plotting, utils
analysis/        steps 01-09
figures/         Fig1-Fig6, FigS1 scripts
tables/          table formatting
results/         stats (JSON), figdata (CSV behind every panel), tables (raw)
outputs/         figures (TIFF, 600 dpi, LZW) and formatted tables (Markdown)
```

## Data

326 F2 plants of Swarna (MTU 7029, _Pup1_) × IR64Drt1 (IET 22836, _qDTY2.2_ + _qDTY4.1_), _kharif_ 2021, direct-seeded
rainfed upland, ICAR-IIAB Experimental Farm, Ranchi, India (23°27′23″ N, 85°34′30″ E, 650 m; Alfisol, pH 5.0–5.5).
Markers: K46-1 (_Pup1_, dominant), RM555 (_qDTY2.2_), RM518 (_qDTY4.1_). Fourteen traits; see `data/raw/codebook.csv`.

## Licence and citation

Code MIT; data CC BY 4.0. Please cite the article and the archived data and code:

HariVijayaTeja, B. N., Garai, S., Kumar, S., Pandey, A., Bainsala, N. K., & Bhadana, V. P. (2026). MAP-ID:
marker-augmented probabilistic ideotype index — data and code for a Pup1 × qDTY rice F2 population (v1.0.0) [Software].
Zenodo. https://doi.org/10.5281/zenodo.24739488

The DOI above always resolves to the latest version; version 1.0.0 is https://doi.org/10.5281/zenodo.24739489.
GitHub's "Cite this repository" button (from `CITATION.cff`) gives the same citation in APA and BibTeX.

Contact: Sandip Garai (sandipnicksandy@gmail.com) and Vijai Pal Bhadana (bhadanavijai@gmail.com),
ICAR–Indian Institute of Agricultural Biotechnology, Ranchi 834003, Jharkhand, India.
