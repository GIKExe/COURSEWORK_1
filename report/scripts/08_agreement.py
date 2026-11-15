"""Phase 3.2-3.3 — agreement of program length/width with manual reference.

Outputs
  report/data/agreement_per_photo.csv
  report/data/agreement_overall.csv
  report/data/errors_per_observation.csv
  report/data/agreement_by_p.csv
  report/tables/tex_numbers.tex   (macros used by both reports)
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from common import (DATA, TABLES, agreement, ccc, fmt, load_base_long, save_numbers)

df = load_base_long()
pair = df[df.has_manual == 1].copy()
seed = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
seed = seed[seed.man_length_mm.notna()].copy()

PARAMS = [("length", "length_mm", "man_length_mm"), ("width", "width_mm", "man_width_mm")]

# ---- per photo -------------------------------------------------------------
rows = []
for photo, g in pair.groupby("photo"):
    for name, prog, man in PARAMS:
        r = agreement(g[prog], g[man], label=f"{photo}|{name}")
        r.update({"photo": photo, "parameter": name})
        rows.append(r)
per_photo = pd.DataFrame(rows)
cols = ["photo", "parameter", "n", "bias", "sd_diff", "mae", "rmse", "mape_pct",
        "pearson", "spearman", "ccc", "slope", "intercept", "loa_low", "loa_high"]
per_photo = per_photo[cols]
per_photo.to_csv(os.path.join(DATA, "agreement_per_photo.csv"), index=False, encoding="utf-8-sig")

# ---- overall: three aggregation levels -------------------------------------
rows = []
for name, prog, man in PARAMS:
    r = agreement(seed[prog], seed[man], label=f"seed_mean|{name}")
    r.update({"aggregation": "seed_mean", "parameter": name})
    rows.append(r)
    r = agreement(pair[prog], pair[man], label=f"all_obs|{name}")
    r.update({"aggregation": "all_observations", "parameter": name})
    rows.append(r)
    # mean of the eight per-photo biases, and mean absolute per-photo MAE
    sub = per_photo[per_photo.parameter == name]
    rows.append({
        "label": f"photo_mean|{name}", "aggregation": "photo_mean", "parameter": name,
        "n": int(sub.n.sum()), "bias": float(sub.bias.mean()), "sd_diff": float(sub.sd_diff.mean()),
        "mae": float(sub.mae.mean()), "rmse": float(sub.rmse.mean()),
        "mape_pct": float(sub.mape_pct.mean()), "pearson": float(sub.pearson.mean()),
        "spearman": float(sub.spearman.mean()), "ccc": float(sub.ccc.mean()),
        "slope": np.nan, "intercept": np.nan,
        "loa_low": float(sub.loa_low.mean()), "loa_high": float(sub.loa_high.mean()),
    })
overall = pd.DataFrame(rows)
overall.to_csv(os.path.join(DATA, "agreement_overall.csv"), index=False, encoding="utf-8-sig")

# ---- by groove-up / groove-down -------------------------------------------
rows = []
for grp, g in pair.groupby("is_p"):
    for name, prog, man in PARAMS:
        r = agreement(g[prog], g[man], label=f"{'p' if grp else 'flat'}|{name}")
        r.update({"group": "p" if grp else "flat", "parameter": name})
        rows.append(r)
by_p = pd.DataFrame(rows)
by_p.to_csv(os.path.join(DATA, "agreement_by_p.csv"), index=False, encoding="utf-8-sig")

# ---- per-observation errors -----------------------------------------------
err = pair[["seed_id", "photo", "is_p", "status", "length_mm", "man_length_mm",
            "width_mm", "man_width_mm", "d_length", "d_width", "edge_width_px",
            "area_mm2", "angle_deg"]].copy()
err.to_csv(os.path.join(DATA, "errors_per_observation.csv"), index=False, encoding="utf-8-sig")


def get(param, agg="seed_mean", col="bias"):
    return float(overall[(overall.parameter == param) & (overall.aggregation == agg)][col].iloc[0])


NUMCOLS = ["n", "bias", "sd_diff", "mae", "rmse", "mape_pct", "pearson", "spearman",
           "ccc", "slope", "intercept", "loa_low", "loa_high"]
L = {c: get("length", "seed_mean", c) for c in NUMCOLS}
W = {c: get("width", "seed_mean", c) for c in NUMCOLS}
Lo = {c: get("length", "all_observations", c) for c in NUMCOLS}
Wo = {c: get("width", "all_observations", c) for c in NUMCOLS}

lp = per_photo[per_photo.parameter == "length"]
wp = per_photo[per_photo.parameter == "width"]
numbers = {
    "NBiasL": fmt(L["bias"], 3), "NMAEL": fmt(L["mae"], 3), "NRMSEL": fmt(L["rmse"], 3),
    "NMapEL": fmt(L["mape_pct"], 2), "NRL": fmt(L["pearson"], 3),
    "NRhoL": fmt(L["spearman"], 3), "NCCCL": fmt(L["ccc"], 3),
    "NLoALow": fmt(L["loa_low"], 3), "NLoAHigh": fmt(L["loa_high"], 3),
    "NSdL": fmt(L["sd_diff"], 3), "NSlopeL": fmt(L["slope"], 3), "NIntL": fmt(L["intercept"], 3),
    "NBiasW": fmt(W["bias"], 3), "NMAEW": fmt(W["mae"], 3), "NRMSEW": fmt(W["rmse"], 3),
    "NMapEW": fmt(W["mape_pct"], 2), "NRW": fmt(W["pearson"], 3),
    "NRhoW": fmt(W["spearman"], 3), "NCCCW": fmt(W["ccc"], 3),
    "NLoAWLow": fmt(W["loa_low"], 3), "NLoAWHigh": fmt(W["loa_high"], 3),
    "NSdW": fmt(W["sd_diff"], 3), "NSlopeW": fmt(W["slope"], 3), "NIntW": fmt(W["intercept"], 3),
    "NBiasLAll": fmt(Lo["bias"], 3), "NMAELAll": fmt(Lo["mae"], 3), "NRLAll": fmt(Lo["pearson"], 3),
    "NBiasWAll": fmt(Wo["bias"], 3), "NMAEWAll": fmt(Wo["mae"], 3), "NRWAll": fmt(Wo["pearson"], 3),
    "NBiasLMin": fmt(lp.bias.min(), 3), "NBiasLMax": fmt(lp.bias.max(), 3),
    "NBiasWMin": fmt(wp.bias.min(), 3), "NBiasWMax": fmt(wp.bias.max(), 3),
    "NMAELMin": fmt(lp.mae.min(), 3), "NMAELMax": fmt(lp.mae.max(), 3),
    "NMAEWMin": fmt(wp.mae.min(), 3), "NMAEWMax": fmt(wp.mae.max(), 3),
    "NRLMin": fmt(lp.pearson.min(), 3), "NRLMax": fmt(lp.pearson.max(), 3),
    "NRWMin": fmt(wp.pearson.min(), 3), "NRWMax": fmt(wp.pearson.max(), 3),
    "NSeedN": str(len(seed)),
    "NObsN": str(len(pair)),
}
save_numbers(os.path.join(TABLES, "tex_numbers.tex"), numbers)

print(overall.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nper photo:")
print(per_photo.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nby group:")
print(by_p.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
