"""Phase 2 — run the program's own augmentation pipeline on all seed crops.

Uses ``pipeline.run_augmentation`` (the program's function, default n_aug=11,
scale = 1.0, rotations over 360 degrees, random horizontal flip, photometric
transforms).  The only wrapper logic is path bookkeeping and logging.

Output: out/aug/ (2600 originals + 28600 augmented crops)
        report/data/runs/aug/manifest.csv (copy of the pipeline CSV)
"""
from __future__ import annotations

import os
import shutil
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "out", "base")
DST = os.path.join(ROOT, "out", "aug")
N_AUG = 11

sys.path.insert(0, os.path.join(ROOT, "src"))
from pipeline import run_augmentation  # noqa: E402

if os.path.isdir(DST):
    shutil.rmtree(DST)
t0 = time.time()
run_augmentation(src=SRC, csv_name="seeds.csv", dst=DST, n_aug=N_AUG)
elapsed = time.time() - t0
n_jpg = len([f for f in os.listdir(DST) if f.lower().endswith(".jpg")])
man = pd.read_csv(os.path.join(DST, "seeds.csv"))
outdir = os.path.join(ROOT, "report", "data", "runs", "aug")
os.makedirs(outdir, exist_ok=True)
man.to_csv(os.path.join(outdir, "manifest.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(outdir, "aug_info.txt"), "w", encoding="utf-8") as fh:
    fh.write(f"n_aug={N_AUG}\nseed=42\nelapsed_s={elapsed:.1f}\nimages={n_jpg}\nrows={len(man)}\n")
print(f"augmented images: {n_jpg}, rows: {len(man)}, elapsed: {elapsed:.1f} s")
print(man.groupby("is_aug").size().to_string())
print(man.columns.tolist())
