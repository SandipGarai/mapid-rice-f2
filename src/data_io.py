"""Load the raw F2 data, clean it and add genetic codings."""
import numpy as np
import pandas as pd

import config as C

RENAME = {"PUp1": "Pup1_raw", "DTY2.2": "qDTY2.2", "DTY4.1": "qDTY4.1",
          "FLG": "FLL", "L/B": "LB", "100GW": "HGW", "TGN": "TGN"}


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(C.RAW_CSV)
    df.columns = df.columns.str.strip()
    return df.rename(columns=RENAME)


def split_parents(df: pd.DataFrame):
    is_f2 = df["Number"].str.match(r"^T\d+$")
    return df[is_f2].copy(), df[~is_f2].copy()


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Add numeric genotype codes.

    Pup1 (dominant K46-1 marker): 1 = allele present (PP or Pp), 0 = absent.
    qDTY loci (codominant SSR): s = Swarna homozygote, h = heterozygote,
    i = IR64Drt1 homozygote.  Functional (F-infinity) coding:
        a = -1, 0, +1  for s, h, i  (number of IR64Drt1 alleles minus one)
        d =  0, 1,  0  for s, h, i  (heterozygote indicator)
    so that 'a' is half the homozygote difference and 'd' is the
    heterozygote deviation from the mid-homozygote value.
    """
    out = df.copy()
    p = out["Pup1_raw"].astype(str).str.strip()
    if C.RECODE_LETTER_O_AS_ZERO:
        p = p.replace({"o": "0", "O": "0"})
    else:
        out = out[~p.isin(["o", "O"])]
        p = p[out.index]
    out["Pup1"] = p.astype(int)
    amap, dmap = {"s": -1, "h": 0, "i": 1}, {"s": 0, "h": 1, "i": 0}
    for loc, tag in (("qDTY2.2", "22"), ("qDTY4.1", "41")):
        g = out[loc].str.strip().str.lower()
        out[loc] = g
        out["a" + tag] = g.map(amap)
        out["d" + tag] = g.map(dmap)
    out["group"] = out["Pup1"].astype(str) + out["qDTY2.2"] + out["qDTY4.1"]
    # number of IR64Drt1 alleles across both qDTY loci (0-4)
    out["DTY_dose"] = out["a22"] + out["a41"] + 2
    return out


def load_f2() -> pd.DataFrame:
    """Cleaned F2 table (parents removed) with genetic codes and log traits."""
    f2, _ = split_parents(load_raw())
    f2 = encode(f2)
    for t in ("ETN", "GPP", "HGW", "GYP", "TGN"):
        f2["ln" + t] = np.log(f2[t])
    return f2.reset_index(drop=True)


def load_parents() -> pd.DataFrame:
    _, par = split_parents(load_raw())
    return par
