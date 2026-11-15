"""Archive a finished program run: CSV, per-photo crops index, calibration summary.

Usage: python report/scripts/02_archive_run.py RUN_NAME OUT_SUBDIR
Copies <out>/seeds.csv to report/data/runs/<RUN_NAME>/seeds.csv and writes
calibration.csv (one row per source photo) and crops_index.csv (all crops).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "report", "data")


def main() -> None:
    name = sys.argv[1]
    out_sub = sys.argv[2]
    src_dir = os.path.join(ROOT, out_sub)
    dst = os.path.join(DATA, "runs", name)
    os.makedirs(dst, exist_ok=True)
    csv_src = os.path.join(src_dir, "seeds.csv")
    df = pd.read_csv(csv_src)
    shutil.copy2(csv_src, os.path.join(dst, "seeds.csv"))
    df["source"] = df["file_index"].str.replace(r"_\d+$", "", regex=True)
    cal = (df.groupby("source", as_index=False)
             .agg(n=("index", "size"), mm_per_px=("mm_per_px", "first"),
                  len_px_mean=("length_px", "mean"), wid_px_mean=("width_px", "mean"),
                  edge_mean=("edge_width_px", "mean")))
    cal.to_csv(os.path.join(dst, "calibration.csv"), index=False, encoding="utf-8-sig")
    crops = df[["file_index", "source", "index", "status"]].copy()
    crops["crop_path"] = out_sub.replace("\\", "/") + "/" + crops["file_index"] + ".jpg"
    crops.to_csv(os.path.join(dst, "crops_index.csv"), index=False, encoding="utf-8-sig")
    with open(csv_src, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    with open(os.path.join(dst, "run_info.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"run={name}\nout_dir={out_sub}\nrows={len(df)}\nsha256_16={digest}\n")
    print(f"archived {len(df)} rows -> {dst}")
    print(cal.to_string(index=False))


if __name__ == "__main__":
    main()
