"""Phase 3.6 — focus: image sharpness, program statuses and actual error.

Outputs
  report/data/photo_focus.csv
  report/data/error_by_status.csv
  report/data/focus_correlations.csv
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, TABLES, fmt, load_base_long, save_numbers

df = load_base_long()
photos = sorted(df.photo.unique())
rows = []
for p in photos:
    img = cv2.imdecode(np.fromfile(os.path.join("images", p + ".jpg"), dtype=np.uint8),
                       cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(small, cv2.CV_64F).var()
    g = df[df.photo == p]
    pair = g[g.has_manual == 1]
    rows.append({
        "photo": p, "is_p": int(g.is_p.iloc[0]), "laplacian_var": lap,
        "focused_share": (g.status == "focused").mean(),
        "transition_share": (g.status == "transition").mean(),
        "blurry_share": (g.status == "blurry").mean(),
        "edge_mean_px": g.edge_width_px.mean(),
        "mae_L": (pair.length_mm - pair.man_length_mm).abs().mean(),
        "mae_W": (pair.width_mm - pair.man_width_mm).abs().mean(),
        "bias_L": (pair.length_mm - pair.man_length_mm).mean(),
        "bias_W": (pair.width_mm - pair.man_width_mm).mean(),
    })
focus = pd.DataFrame(rows)
focus.to_csv(os.path.join(DATA, "photo_focus.csv"), index=False, encoding="utf-8-sig")

# error by program status (all paired observations)
pair = df[df.has_manual == 1].copy()
pair["abs_dL"] = pair.d_length.abs()
pair["abs_dW"] = pair.d_width.abs()
by_status = (pair.groupby("status")
             .agg(n=("abs_dL", "size"), edge_px=("edge_width_px", "mean"),
                  abs_dL=("abs_dL", "mean"), bias_L=("d_length", "mean"),
                  abs_dW=("abs_dW", "mean"), bias_W=("d_width", "mean"),
                  scale_mm_px=("mm_per_px", "mean"))
             .reset_index())
by_status.to_csv(os.path.join(DATA, "error_by_status.csv"), index=False, encoding="utf-8-sig")

# does the status separate large errors?
foc = pair[pair.status == "focused"].abs_dL
blur = pair[pair.status != "focused"].abs_dL
mw = stats.mannwhitneyu(foc, blur)
kw = stats.kruskal(*[g.abs_dL.to_numpy() for _, g in pair.groupby("status")])
corr_rows = []
for x, y, label in [
    ("laplacian_var", "mae_L", "photo sharpness vs length MAE"),
    ("laplacian_var", "mae_W", "photo sharpness vs width MAE"),
    ("edge_mean_px", "mae_L", "mean edge width vs length MAE"),
    ("focused_share", "mae_L", "focused share vs length MAE"),
    ("blurry_share", "mae_L", "blurry share vs length MAE"),
]:
    r = stats.spearmanr(focus[x], focus[y])
    corr_rows.append({"pair": label, "spearman": r.statistic, "p": r.pvalue, "n_photos": len(focus)})
corr_rows.append({"pair": "focused vs non-focused |dL| (Mann-Whitney)",
                  "spearman": float(mw.statistic), "p": float(mw.pvalue), "n_photos": len(pair)})
corr_rows.append({"pair": "status groups |dL| (Kruskal-Wallis)",
                  "spearman": float(kw.statistic), "p": float(kw.pvalue), "n_photos": len(pair)})

# per-seed: share of non-focused observations vs absolute mean error
seed = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
share = (df.groupby("seed_id")
         .apply(lambda g: (g.status != "focused").mean(), include_groups=False)
         .rename("nonfocused_share").reset_index())
seed = seed.merge(share, on="seed_id", how="left")
seed["abs_dL"] = seed.d_length.abs()
r_seed = stats.spearmanr(seed.dropna(subset=["nonfocused_share", "abs_dL"]).nonfocused_share,
                         seed.dropna(subset=["nonfocused_share", "abs_dL"]).abs_dL)

# within-photo analysis: remove the photo-level scale bias, then compare statuses
pair["dL_centered"] = pair.d_length - pair.groupby("photo").d_length.transform("median")
pair["dW_centered"] = pair.d_width - pair.groupby("photo").d_width.transform("median")
by_status["abs_dL_centered"] = pair.groupby("status").dL_centered.apply(lambda s: s.abs().mean()).values
by_status["abs_dW_centered"] = pair.groupby("status").dW_centered.apply(lambda s: s.abs().mean()).values
by_status.to_csv(os.path.join(DATA, "error_by_status.csv"), index=False, encoding="utf-8-sig")
kw_c = stats.kruskal(*[g.dL_centered.abs().to_numpy() for _, g in pair.groupby("status")])
corr_rows.append({"pair": "status groups |dL| within photo (Kruskal-Wallis)",
                  "spearman": float(kw_c.statistic), "p": float(kw_c.pvalue), "n_photos": len(pair)})
corr = pd.DataFrame(corr_rows)
corr.to_csv(os.path.join(DATA, "focus_correlations.csv"), index=False, encoding="utf-8-sig")

numbers = {
    "NFocusMinVar": fmt(focus.laplacian_var.min(), 1),
    "NFocusMaxVar": fmt(focus.laplacian_var.max(), 1),
    "NFocusWorst": str(focus.sort_values("laplacian_var").photo.iloc[0]).replace("_", "\\_"),
    "NFocusBest": str(focus.sort_values("laplacian_var").photo.iloc[-1]).replace("_", "\\_"),
    "NFocusWorstMaeL": fmt(focus.sort_values("laplacian_var").mae_L.iloc[0], 3),
    "NFocusBestMaeL": fmt(focus.sort_values("laplacian_var").mae_L.iloc[-1], 3),
    "NFocusMwP": fmt(float(mw.pvalue), 4),
    "NFocusKwP": fmt(float(kw.pvalue), 4),
    "NFocusSeedRho": fmt(float(r_seed.statistic), 3),
    "NFocusSeedP": fmt(float(r_seed.pvalue), 4),
}
save_numbers(os.path.join(TABLES, "tex_focus_numbers.tex"), numbers)

print(focus.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\n" + by_status.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\n" + corr.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nper-seed nonfocused share vs |dL|: rho=%.3f p=%.4f" % r_seed)
