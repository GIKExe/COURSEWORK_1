"""Phase 1.3 — flag contours whose area/width exceed the seed's own reference.

The same seed appears on 8 photographs, so a two-way multiplicative model
(seed effect x photo effect) gives a clean within-seed, within-photo residual.
A contour that captured a bright halo, a burr or debris has a positive area
residual; a burr can also inflate the measured width.

Flag: area residual > 4*MAD or width residual > 4*MAD (robust, ~0.5 % of obs).
Output: report/data/debris_candidates.csv, report/data/debris_impact.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "report", "data")
df = pd.read_csv(os.path.join(DATA, "dataset_base_long.csv"))


def two_way_residual(values: pd.Series) -> pd.Series:
    piv = df.assign(v=values).pivot_table(index="seed_id", columns="photo", values="v")
    lg = np.log(piv)
    row = lg.sub(lg.median(axis=1), axis=0)
    res = row.sub(row.median(axis=0), axis=1)
    return res.stack().rename("residual")


res_a = two_way_residual(df.area_px)
res_w = two_way_residual(df.width_px)
res_l = two_way_residual(df.length_px)
res = pd.concat([res_a.rename("area_res"), res_w.rename("width_res"), res_l.rename("length_res")], axis=1)
mad_a = 1.4826 * np.median(np.abs(res.area_res - np.median(res.area_res)))
mad_w = 1.4826 * np.median(np.abs(res.width_res - np.median(res.width_res)))
print(f"MAD area={mad_a:.4f} width={mad_w:.4f}")

df = df.set_index(["seed_id", "photo"]).join(res).reset_index()
df["area_ratio_seed"] = df.groupby("seed_id").area_px.transform(lambda s: s / s.median())
df["width_ratio_seed"] = df.groupby("seed_id").width_px.transform(lambda s: s / s.median())
df["flag_debris"] = ((df.area_res > 4 * mad_a) | (df.width_res > 4 * mad_w)).astype(int)
df["crop_path"] = "out/base/" + df.file_index + ".jpg"
cols = ["seed_id", "photo", "file_index", "crop_path", "area_px", "area_ratio_seed", "area_res",
        "width_px", "width_ratio_seed", "width_res", "length_px", "length_res",
        "edge_width_px", "status", "flag_debris"]
out = df[cols].sort_values("area_res", ascending=False)
out.to_csv(os.path.join(DATA, "debris_candidates.csv"), index=False, encoding="utf-8-sig")

flag = df[df.flag_debris == 1]
print("flagged observations:", len(flag), "seeds:", flag.seed_id.nunique())
print("by photo:", flag.photo.value_counts().sort_index().to_dict())
print("\nflagged excess (median): area %+.1f%%, width %+.1f%%, length %+.1f%%" % (
    100 * (np.exp(flag.area_res.median()) - 1),
    100 * (np.exp(flag.width_res.median()) - 1),
    100 * (np.exp(flag.length_res.median()) - 1)))
print(flag[["seed_id", "photo", "area_ratio_seed", "width_ratio_seed", "length_ratio_seed" if "length_ratio_seed" in flag else "length_res"]].head(20).to_string(index=False))

# Impact on the paired statistics: with and without flagged observations.
pair = df[df.has_manual == 1].copy()
rows = []
for label, sub in [("all observations", pair),
                   ("flagged removed", pair[pair.flag_debris == 0])]:
    for param, prog, man in [("length", "length_mm", "man_length_mm"),
                             ("width", "width_mm", "man_width_mm")]:
        d = sub[prog] - sub[man]
        rows.append(dict(subset=label, parameter=param, n=len(sub),
                         bias=d.mean(), mae=d.abs().mean(), rmse=np.sqrt((d ** 2).mean()),
                         sd=d.std()))
imp = pd.DataFrame(rows)
imp.to_csv(os.path.join(DATA, "debris_impact.csv"), index=False, encoding="utf-8-sig")
print("\n" + imp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
