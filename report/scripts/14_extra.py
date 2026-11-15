"""Phase 3.11 — exploratory relations: mass vs area/width, thickness vs width/area.

No reference values exist for thickness (the program measures 2D only) and mass
is not exported by the program; these are correlations of manual variables with
program geometry, useful as context only.

Outputs
  report/data/extra_correlations.csv
  report/data/extra_regressions.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, TABLES, fmt, load_base_long, save_numbers

df = load_base_long()
seed = pd.read_csv(os.path.join(DATA, "dataset_seed.csv")).dropna(
    subset=["man_mass_g", "man_thickness_mm", "man_length_mm", "man_width_mm"])
seed["volume_proxy"] = seed.man_length_mm * seed.man_width_mm * seed.man_thickness_mm

pairs = [
    ("man_mass_g", "area_mm2", "масса vs площадь (программа)"),
    ("man_mass_g", "width_mm", "масса vs ширина (программа)"),
    ("man_mass_g", "length_mm", "масса vs длина (программа)"),
    ("man_mass_g", "volume_proxy", "масса vs L*W*T (ручные)"),
    ("man_thickness_mm", "width_mm", "толщина vs ширина (программа)"),
    ("man_thickness_mm", "area_mm2", "толщина vs площадь (программа)"),
    ("man_width_mm", "width_mm", "ручная ширина vs ширина (программа)"),
    ("man_length_mm", "length_mm", "ручная длина vs длина (программа)"),
]
rows = []
for x, y, label in pairs:
    d = seed[[x, y]].dropna()
    pr = stats.pearsonr(d[x], d[y])
    sr = stats.spearmanr(d[x], d[y])
    lr = stats.linregress(d[x], d[y])
    rows.append({"pair": label, "x": x, "y": y, "n": len(d),
                 "pearson": pr.statistic, "pearson_p": pr.pvalue,
                 "spearman": sr.statistic, "slope": lr.slope, "intercept": lr.intercept,
                 "r2": lr.rvalue ** 2})
corr = pd.DataFrame(rows)
corr.to_csv(os.path.join(DATA, "extra_correlations.csv"), index=False, encoding="utf-8-sig")

# mass per 1000 grains, with and without decimal-shift typos
m = seed.man_mass_g
tgw_all = m.mean() * 1000
clean = m[m < 0.15]
tgw_clean = clean.mean() * 1000
reg = pd.DataFrame([
    {"model": "mass ~ area", "slope": corr.loc[0, "slope"], "intercept": corr.loc[0, "intercept"], "r2": corr.loc[0, "r2"]},
    {"model": "mass ~ width", "slope": corr.loc[1, "slope"], "intercept": corr.loc[1, "intercept"], "r2": corr.loc[1, "r2"]},
    {"model": "mass ~ L*W*T", "slope": corr.loc[3, "slope"], "intercept": corr.loc[3, "intercept"], "r2": corr.loc[3, "r2"]},
])
reg.to_csv(os.path.join(DATA, "extra_regressions.csv"), index=False, encoding="utf-8-sig")

numbers = {
    "NMassAreaR": fmt(corr.loc[0, "pearson"], 3),
    "NMassAreaRSq": fmt(corr.loc[0, "r2"], 3),
    "NMassWidthR": fmt(corr.loc[1, "pearson"], 3),
    "NMassVolumeR": fmt(corr.loc[3, "pearson"], 3),
    "NMassVolumeRSq": fmt(corr.loc[3, "r2"], 3),
    "NThkWidthR": fmt(corr.loc[4, "pearson"], 3),
    "NThkAreaR": fmt(corr.loc[5, "pearson"], 3),
    "NTGW": fmt(tgw_all, 2),
    "NTGWClean": fmt(tgw_clean, 2),
}
save_numbers(os.path.join(TABLES, "tex_extra_numbers.tex"), numbers)
print(corr.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("TGW all %.3f g, clean %.3f g (n=%d)" % (tgw_all, tgw_clean, len(clean)))
