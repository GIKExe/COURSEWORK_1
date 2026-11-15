"""Phase 3.5 — repeatability across the 8 photographs and the groove-up effect.

Outputs
  report/data/repeatability_seed.csv
  report/data/repeatability_summary.csv
  report/data/flip_effect.csv
  report/data/variance_decomposition.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, TABLES, fmt, icc_2_1, load_base_long, save_numbers

df = load_base_long()
PARAMS = {"length_mm": "length", "width_mm": "width", "area_mm2": "area", "angle_deg": "angle"}
per_seed = df.groupby("seed_id").agg(
    n=("photo", "nunique"),
    length_mean=("length_mm", "mean"), length_sd=("length_mm", "std"),
    width_mean=("width_mm", "mean"), width_sd=("width_mm", "std"),
    area_mean=("area_mm2", "mean"), area_sd=("area_mm2", "std"),
    angle_mean=("angle_deg", "mean"), angle_sd=("angle_deg", "std"),
    edge_mean=("edge_mm", "mean"), edge_sd=("edge_mm", "std"),
).reset_index()

# circular SD of the axis angle (period 180 degrees)
circ = []
for sid, g in df.groupby("seed_id"):
    a = np.deg2rad(g.angle_deg.to_numpy() * 2.0)
    R = np.hypot(np.cos(a).mean(), np.sin(a).mean())
    circ.append({"seed_id": sid, "angle_circ_sd_deg": np.degrees(np.sqrt(-2 * np.log(max(R, 1e-9)))) / 2})
per_seed = per_seed.merge(pd.DataFrame(circ), on="seed_id", how="left")
per_seed.to_csv(os.path.join(DATA, "repeatability_seed.csv"), index=False, encoding="utf-8-sig")

# ICC(2,1) with photos as raters
matrices = {}
for col in PARAMS:
    m = df.pivot_table(index="seed_id", columns="photo", values=col).to_numpy()
    matrices[col] = m
rows = []
for col, name in PARAMS.items():
    m = matrices[col]
    icc, lo, hi = icc_2_1(m, n_boot=400)
    # variance decomposition (one-way, seed as factor)
    grand = m.mean()
    ss_between = m.shape[1] * ((m.mean(axis=1) - grand) ** 2).sum()
    ss_within = ((m - m.mean(axis=1, keepdims=True)) ** 2).sum()
    rows.append({"parameter": name, "icc": icc, "icc_low": lo, "icc_high": hi,
                 "between_var": ss_between / (m.shape[0] - 1),
                 "within_var": ss_within / (m.shape[0] * (m.shape[1] - 1)),
                 "share_between": ss_between / (ss_between + ss_within)})
rep = pd.DataFrame(rows)
rep.to_csv(os.path.join(DATA, "repeatability_summary.csv"), index=False, encoding="utf-8-sig")

# flip effect: p vs flat per seed
piv = {}
for col, name in [("length_mm", "L"), ("width_mm", "W"), ("area_mm2", "A"), ("edge_mm", "E")]:
    p = df[df.is_p == 1].groupby("seed_id")[col].mean()
    f = df[df.is_p == 0].groupby("seed_id")[col].mean()
    piv[name] = pd.DataFrame({"p": p, "flat": f})
flip_rows = []
for name, d in piv.items():
    diff = d.p - d.flat
    w = stats.wilcoxon(diff)
    t = stats.ttest_rel(d.p, d.flat)
    flip_rows.append({"parameter": name, "mean_p": d.p.mean(), "mean_flat": d.flat.mean(),
                      "mean_diff": diff.mean(), "sd_diff": diff.std(),
                      "median_diff": diff.median(), "wilcoxon_p": w.pvalue, "ttest_p": t.pvalue,
                      "cohen_dz": diff.mean() / diff.std() if diff.std() > 0 else np.nan})
flip = pd.DataFrame(flip_rows)
flip.to_csv(os.path.join(DATA, "flip_effect.csv"), index=False, encoding="utf-8-sig")

numbers = {
    "NRepICCL": fmt(rep.loc[rep.parameter == "length", "icc"].iloc[0], 3),
    "NRepICCW": fmt(rep.loc[rep.parameter == "width", "icc"].iloc[0], 3),
    "NRepICCA": fmt(rep.loc[rep.parameter == "area", "icc"].iloc[0], 3),
    "NRepICCAng": fmt(rep.loc[rep.parameter == "angle", "icc"].iloc[0], 3),
    "NRepSdL": fmt(per_seed.length_sd.median(), 3),
    "NRepSdW": fmt(per_seed.width_sd.median(), 3),
    "NRepSdA": fmt(per_seed.area_sd.median(), 2),
    "NRepSdAng": fmt(per_seed.angle_sd.median(), 2),
    "NRepCircSdAng": fmt(per_seed.angle_circ_sd_deg.median(), 2),
    "NFlipL": fmt(flip.loc[flip.parameter == "L", "mean_diff"].iloc[0], 3),
    "NFlipLEffect": fmt(flip.loc[flip.parameter == "L", "cohen_dz"].iloc[0], 2),
    "NFlipLP": fmt(flip.loc[flip.parameter == "L", "wilcoxon_p"].iloc[0], 4),
    "NFlipW": fmt(flip.loc[flip.parameter == "W", "mean_diff"].iloc[0], 3),
    "NFlipWP": fmt(flip.loc[flip.parameter == "W", "wilcoxon_p"].iloc[0], 4),
    "NShareBetweenL": fmt(100 * rep.loc[rep.parameter == "length", "share_between"].iloc[0], 1),
    "NShareBetweenW": fmt(100 * rep.loc[rep.parameter == "width", "share_between"].iloc[0], 1),
}
save_numbers(os.path.join(TABLES, "tex_repeat_numbers.tex"), numbers)

print(rep.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nper-seed SD quantiles:")
print(per_seed[["length_sd", "width_sd", "area_sd", "angle_sd", "angle_circ_sd_deg"]]
      .quantile([0.1, 0.5, 0.9]).to_string(float_format=lambda v: f"{v:.3f}"))
print("\nflip effect:")
print(flip.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nangle SD > 30 deg seeds:", int((per_seed.angle_sd > 30).sum()))
