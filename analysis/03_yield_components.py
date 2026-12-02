# %% [markdown]
# # 03 Yield-component architecture
# Exact log-variance partition of grain yield (Fig. 1a) and the correlation
# that arises from the multiplicative construction alone (Fig. 1b).

# %% bootstrap
# isort: skip_file   (keep imports below the path setup; do not let "organize imports" move them)
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "config.py").exists())
sys.path.insert(0, str(ROOT))

# %%
import numpy as np
import pandas as pd

import config as C
from src.components import (COMPONENTS, bootstrap_shares, construction_null_r, shares,
                            variance_matrix)
from src.utils import save_figdata, save_stats

f2 = pd.read_csv(C.PROCESSED / "f2_clean.csv")
rng = np.random.default_rng(C.SEED)
N_BOOT, N_PERM = 2000, 2000

# %% shares with bootstrap CI
s = shares(f2)
bs = bootstrap_shares(f2, N_BOOT, rng)
fig1a = pd.DataFrame({"component": COMPONENTS, "share": s.values,
                      "lo": bs.quantile(0.025).values, "hi": bs.quantile(0.975).values})
vm = variance_matrix(f2)
fig1a["own_variance"] = np.diag(vm)
fig1a["covariance_part"] = fig1a.share - fig1a.own_variance
save_figdata(fig1a, "fig2a_logvariance_shares")
print(fig1a.round(3)); print(vm.round(3))

# %% observed vs construction-only correlation with GYP
rows = []
for t in ["ETN", "GPP", "HGW", "TGN"]:
    null = construction_null_r(f2, t, N_PERM, rng)
    rows.append({"trait": t, "r_obs": np.corrcoef(f2[t], f2.GYP)[0, 1],
                 "r_null_mean": null.mean(), "r_null_lo": np.quantile(null, 0.025),
                 "r_null_hi": np.quantile(null, 0.975)})
fig1b = pd.DataFrame(rows)
save_figdata(fig1b, "fig2b_construction_null")
print(fig1b.round(3))

# %% log-scale correlations among components
lc = np.log(f2[COMPONENTS]).corr()
print(lc.round(3))
save_stats("components", {
    **{f"share_{c}": float(s[c]) for c in COMPONENTS},
    **{f"share_{c}_lo": float(fig1a.lo[i]) for i, c in enumerate(COMPONENTS)},
    **{f"share_{c}_hi": float(fig1a.hi[i]) for i, c in enumerate(COMPONENTS)},
    "r_lnETN_lnGPP": lc.loc["ETN", "GPP"], "r_lnETN_lnHGW": lc.loc["ETN", "HGW"],
    "r_lnGPP_lnHGW": lc.loc["GPP", "HGW"],
    **{f"r_obs_{t}": r for t, r in zip(fig1b.trait, fig1b.r_obs)},
    **{f"r_null_{t}": r for t, r in zip(fig1b.trait, fig1b.r_null_mean)},
    "sum_cov_part": float(fig1a.covariance_part.sum()),
})
