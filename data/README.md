# Data

| File | Content |
|---|---|
| `raw/data_csv.csv` | 326 F2 plants and one record per parent, exactly as recorded (column names as in the field book) |
| `raw/codebook.csv` | meaning, unit and coding of every column |
| `raw/parents_replicates.csv` | replicated parental plants (5 each of Swarna and IR64Drt1; Swarna grain traits not recorded, entered as 0 = missing) |
| `processed/f2_clean.csv` | cleaned F2 table written by `analysis/01_prepare_data.py` |

## Adding the replicated parental plants (recommended)

1. Fill `raw/parents_replicates_TEMPLATE.csv` with the single-plant records of the parents grown in the
   middle rows (one row per plant; same units as `data_csv.csv`; leave a cell empty if not measured).
2. Save it as `raw/parents_replicates.csv`.
3. Run `python run_all.py`. Step 07 then estimates the environmental variance V_E, broad-sense heritability
   H2 = (V_F2 - V_E) / V_F2 (Table S6) and the trait-specific MAP-ID shrinkage factors
   lambda_j = 1 - V_E / V_res,j. Steps 08-09 and all tables and figures update automatically.

Without this file MAP-ID uses lambda = 0.5 for every trait and reports a sensitivity analysis (Table S4).
