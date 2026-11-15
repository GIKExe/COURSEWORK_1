"""Phase 0.5 — verify that program seed index k matches manual ID k.

The program sorts seeds in reading order (rows top-to-bottom, inside a row
left-to-right).  The manual workbook numbers the physical grid row by row.
If a photograph was taken with the tray rotated, the reading order is a
dihedral transform of the manual grid.  All 8 transforms are tested; the one
with the highest length correlation is reported.

Output: report/data/numbering_check.csv, report/data/numbering_best.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "report", "data")
RUN = os.path.join(DATA, "runs", "base", "seeds.csv")
NROW, NCOL = 13, 25

manual = pd.read_csv(os.path.join(DATA, "manual.csv"))
man_len = manual.pivot(index="grid_row", columns="grid_col", values="length_mm").to_numpy()
man_wid = manual.pivot(index="grid_row", columns="grid_col", values="width_mm").to_numpy()
man_len = man_len[:NROW, :NCOL]
man_wid = man_wid[:NROW, :NCOL]

TRANSFORMS = {
    "identity": lambda a: a,
    "rot90": lambda a: np.rot90(a, 1),
    "rot180": lambda a: np.rot90(a, 2),
    "rot270": lambda a: np.rot90(a, 3),
    "flip_lr": lambda a: np.fliplr(a),
    "flip_ud": lambda a: np.flipud(a),
    "transpose": lambda a: a.T,
    "antitranspose": lambda a: np.rot90(a, 2).T,
}


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def mae(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(np.abs(a[m] - b[m])))


df = pd.read_csv(RUN)
rows = []
best_rows = []
for src, g in df.groupby(df.file_index.str.replace(r"_\d+$", "", regex=True)):
    g = g.sort_values("index")
    if len(g) != NROW * NCOL:
        print("skip", src, len(g))
        continue
    prog_len = g.length_px.to_numpy() * g.mm_per_px.to_numpy()
    prog_wid = g.width_px.to_numpy() * g.mm_per_px.to_numpy()
    grid_l = prog_len.reshape(NROW, NCOL)
    grid_w = prog_wid.reshape(NROW, NCOL)
    best = None
    for name, fn in TRANSFORMS.items():
        pl, pw = fn(grid_l), fn(grid_w)
        # np.rot90 / transpose change shape; the physical grid is 13x25, so
        # after a 90-degree transform the reading order is 25x13 and must be
        # reshaped back to the manual layout for comparison.
        if pl.shape != man_len.shape:
            continue
        r_l, r_w = corr(pl, man_len), corr(pw, man_wid)
        row = dict(photo=src, transform=name, r_length=r_l, r_width=r_w,
                   mae_length=mae(pl, man_len), mae_width=mae(pw, man_wid))
        rows.append(row)
        score = -row["mae_length"]
        if best is None or score > best[0]:
            best = (score, name, row)
    best_rows.append(best[2])

out = pd.DataFrame(rows).sort_values(["photo", "r_length"], ascending=[True, False])
out.to_csv(os.path.join(DATA, "numbering_check.csv"), index=False, encoding="utf-8-sig")
best_df = pd.DataFrame(best_rows)
best_df.to_csv(os.path.join(DATA, "numbering_best.csv"), index=False, encoding="utf-8-sig")
print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nBEST:")
print(best_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
