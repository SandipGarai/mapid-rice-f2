"""Central configuration: paths, trait metadata, seeds and run budgets.

Edit this file (not the analysis scripts) to change budgets, seeds or labels.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "data_csv.csv"
PROCESSED = ROOT / "data" / "processed"
RES = ROOT / "results"
FIGDATA = RES / "figdata"          # data behind every figure (one CSV per panel)
TABDATA = RES / "tables"           # raw table CSVs (formatted versions in outputs/tables)
STATS = RES / "stats"              # scalar results used in the text (JSON)
FIGOUT = ROOT / "outputs" / "figures"
TABOUT = ROOT / "outputs" / "tables"

for _p in (PROCESSED, FIGDATA, TABDATA, STATS, FIGOUT, TABOUT):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 20260717

# One plant (T182) has Pup1 scored as the letter "o". It is treated as a
# typing error for "0" (absent). Set to False to drop that plant instead.
RECODE_LETTER_O_AS_ZERO = True

# Trait codes as used in the code (left) -> label used in figures/tables.
TRAITS = {
    "DFF": ("Days to 50% flowering", "d"),
    "PH": ("Plant height", "cm"),
    "FLL": ("Flag-leaf length", "cm"),
    "FLW": ("Flag-leaf width", "cm"),
    "TN": ("Tiller number", "no. plant$^{-1}$"),
    "ETN": ("Effective tiller number", "no. plant$^{-1}$"),
    "PL": ("Panicle length", "cm"),
    "SL": ("Seed length", "mm"),
    "SB": ("Seed breadth", "mm"),
    "LB": ("Length:breadth ratio", "-"),
    "GPP": ("Grains per panicle", "no."),
    "TGN": ("Grain number per plant", "no."),
    "HGW": ("100-grain weight", "g"),
    "GYP": ("Grain yield per plant", "g"),
}
TRAIT_ORDER = list(TRAITS)
# Traits that are exact functions of other traits (excluded from multivariate
# tests and from predictor sets to avoid definitional leakage).
DERIVED = {"TGN": "ETN x GPP", "GYP": "ETN x GPP x HGW / 100", "LB": "SL / SB"}
PRIMARY = [t for t in TRAIT_ORDER if t not in DERIVED]

# Predictor sets for machine learning (target = GYP)
FS_GENO = ["Pup1", "a22", "d22", "a41", "d41"]
FS_PHENO = ["DFF", "PH", "FLL", "FLW", "TN", "PL"]   # observable before harvest
FEATURE_SETS = {"Genotype": FS_GENO, "Phenotype": FS_PHENO,
                "Genotype+Phenotype": FS_GENO + FS_PHENO}

# Machine-learning cross-validation (kept small for a 16 GB CPU desktop)
CV_OUTER_SPLITS = 5
CV_OUTER_REPEATS = 5
CV_INNER_SPLITS = 3
N_JOBS = -1          # use all CPU cores


# Selection index
SELECTION_INTENSITY = 0.10
IDEOTYPE = {"GYP": "max", "ETN": "max", "GPP": "max", "HGW": "max",
            "PL": "max", "DFF": "min"}

# Colours (validated categorical slots; light mode)
C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
C_MAGENTA, C_GREEN, C_VIOLET, C_RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
C_GREY, C_TEXT, C_TEXT2 = "#bdbdbd", "#191919", "#666666"

# MAP-ID (marker-augmented probabilistic ideotype distance)
PARENT_REPLICATES_CSV = ROOT / "data" / "raw" / "parents_replicates.csv"   # optional, see data/README
MAPID_LAMBDA_DEFAULT = 0.5      # used only when replicated parental data are not available
MAPID_W_YIELD = 4.0             # yield block weight (split among ln ETN, ln GPP, ln HGW); 4 of 6, as in the MGIDI ideotype
MAPID_W_OTHER = {"PL": 1.0, "DFF": 1.0}
MAPID_BOOT = 1000               # bootstrap refits for P(top 10%) on the real data
LAMBDA_GRID = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]

# Simulation study
SIM_H = [0.2, 0.4, 0.6]         # genetic share of the marker-model residual (background polygenes)
SIM_REPS = 200                  # simulated F2 populations per scenario
SIM_BOOT = 100                  # bootstrap refits for probabilistic MAP-ID inside the simulation
