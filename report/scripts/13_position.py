"""Phase 3.7 — position in the frame, seed size and orientation vs error.

Errors are averaged per seed over the 8 photographs (removes photo-level scale
bias), then mapped back onto the 13x25 tray grid.

Outputs
  report/data/grid_error.csv          (row, col, mean dL, dW, abs errors)
  report/data/position_summary.csv
  report/data/error_vs_covariates.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, TABLES, fmt, load_base_long, save_numbers

df = load_base_long()
seed = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
seed["abs_dL"] = seed.d_length.abs()
seed["abs_dW"] = seed.d_width.abs()
seed["cx"] = (seed.grid_col - 13.0) / 12.0      # -1..1 across columns
seed["cy"] = (seed.grid_row - 7.0) / 6.0        # -1..1 across rows
seed["radius"] = np.hypot(seed.cx, seed.cy)

grid = seed.groupby(["grid_row", "grid_col"]).agg(
    dL=("d_length", "mean"), dW=("d_width", "mean"),
    abs_dL=("abs_dL", "mean"), abs_dW=("abs_dW", "mean"), n=("seed_id", "size")
).reset_index()
grid.to_csv(os.path.join(DATA, "grid_error.csv"), index=False, encoding="utf-8-sig")

# center vs edge: inner 50 % of the radius distribution vs outer 25 %
r_inner = seed.radius.quantile(0.5)
inner = seed[seed.radius <= r_inner]
outer = seed[seed.radius >= seed.radius.quantile(0.75)]
rows = []
for label, sub in [("inner 50%", inner), ("outer 25%", outer)]:
    rows.append({"subset": label, "n": len(sub),
                 "abs_dL": sub.abs_dL.mean(), "bias_dL": sub.d_length.mean(),
                 "abs_dW": sub.abs_dW.mean(), "bias_dW": sub.d_width.mean()})
pos = pd.DataFrame(rows)
pos.to_csv(os.path.join(DATA, "position_summary.csv"), index=False, encoding="utf-8-sig")

# row/column effects and covariates
def sp(x, y):
    d = pd.DataFrame({"x": seed[x], "y": seed[y]}).dropna()
    return stats.spearmanr(d.x, d.y)

tests = []
for key, label in [("grid_row", "row"), ("grid_col", "column")]:
    kw = stats.kruskal(*[g.abs_dL.dropna().to_numpy() for _, g in seed.groupby(key)])
    tests.append({"test": f"abs dL across {label}s (Kruskal-Wallis)", "stat": kw.statistic, "p": kw.pvalue})
for x, y, label in [
    ("radius", "abs_dL", "radius vs abs dL"),
    ("radius", "abs_dW", "radius vs abs dW"),
    ("cx", "d_length", "horizontal position vs bias dL"),
    ("cy", "d_length", "vertical position vs bias dL"),
    ("man_length_mm", "abs_dL", "seed length vs abs error L"),
    ("man_width_mm", "abs_dW", "seed width vs abs error W"),
    ("man_length_mm", "d_length", "seed length vs bias dL"),
    ("man_width_mm", "d_width", "seed width vs bias dW"),
]:
    r = sp(x, y)
    tests.append({"test": label, "stat": r.statistic, "p": r.pvalue})
# orientation: angle averaged over photos
for y in ["abs_dL", "abs_dW"]:
    r = sp("angle_mean", y)
    tests.append({"test": f"seed angle vs {y}", "stat": r.statistic, "p": r.pvalue})
cov = pd.DataFrame(tests)
cov.to_csv(os.path.join(DATA, "error_vs_covariates.csv"), index=False, encoding="utf-8-sig")

numbers = {
    "NPosInnerAbsL": fmt(inner.abs_dL.mean(), 3),
    "NPosOuterAbsL": fmt(outer.abs_dL.mean(), 3),
    "NPosInnerAbsW": fmt(inner.abs_dW.mean(), 3),
    "NPosOuterAbsW": fmt(outer.abs_dW.mean(), 3),
    "NPosRowP": fmt(cov.loc[cov.test.str.startswith("abs dL across rows"), "p"].iloc[0], 4),
    "NPosColP": fmt(cov.loc[cov.test.str.startswith("abs dL across columns"), "p"].iloc[0], 4),
    "NPosRadiusRhoL": fmt(cov.loc[cov.test == "radius vs abs dL", "stat"].iloc[0], 3),
    "NPosRadiusRhoW": fmt(cov.loc[cov.test == "radius vs abs dW", "stat"].iloc[0], 3),
    "NPosSizeRhoL": fmt(cov.loc[cov.test == "seed length vs abs error L", "stat"].iloc[0], 3),
    "NPosAngleRhoL": fmt(cov.loc[cov.test == "seed angle vs abs_dL", "stat"].iloc[0], 3),
    "NPosAngleRhoW": fmt(cov.loc[cov.test == "seed angle vs abs_dW", "stat"].iloc[0], 3),
}
save_numbers(os.path.join(TABLES, "tex_position_numbers.tex"), numbers)

print(pos.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\n" + cov.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\ngrid bias range: dL %.3f..%.3f, dW %.3f..%.3f" %
      (grid.dL.min(), grid.dL.max(), grid.dW.min(), grid.dW.max()))
print("angle mean range", round(float(seed.angle_mean.min()), 1), round(float(seed.angle_mean.max()), 1))
