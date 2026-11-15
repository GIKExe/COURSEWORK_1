"""Determinism check: re-run of photo 1_2 vs the base run."""
import hashlib
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
base = pd.read_csv(os.path.join(ROOT, "report/data/runs/base/seeds.csv"))
rep = pd.read_csv(os.path.join(ROOT, "out/repeat/seeds.csv"))
b = base[base.file_index.str.startswith("1_2_")].sort_values("index").reset_index(drop=True)
r = rep.sort_values("index").reset_index(drop=True)
num = ["edge_width_px", "length_px", "width_px", "angle_deg", "area_px"]
diff = {c: float((b[c] - r[c]).abs().max()) for c in num}
print("rows", len(b), len(r), "same file_index:", bool((b.file_index == r.file_index).all()))
print("max abs diff:", diff)
print("status identical:", bool((b.status == r.status).all()))
print("groove identical:", bool((b.has_groove == r.has_groove).all()))
print("shape identical:", bool((b["shape"] == r["shape"]).all()))
print("dataframe shape:", b.shape, r.shape)


def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


print("csv sha base", h(os.path.join(ROOT, "report/data/runs/base/seeds.csv")))
print("csv sha rep ", h(os.path.join(ROOT, "out/repeat/seeds.csv")))
