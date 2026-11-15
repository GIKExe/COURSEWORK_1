"""Archive the augmented measurement run: merge per-photo CSVs into one file.

Each photo was measured in its own process (A13), so the parts are merged here
and accompanied by a per-part summary. The raw part files stay in out/aug_parts.
"""
from __future__ import annotations

import glob
import hashlib
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "report", "data")
PARTS = os.path.join(ROOT, "out", "aug_parts")
DST = os.path.join(DATA, "runs", "aug")


def main() -> None:
    os.makedirs(DST, exist_ok=True)
    frames = []
    info = []
    for path in sorted(glob.glob(os.path.join(PARTS, "*", "seeds.csv"))):
        if os.path.getsize(path) == 0:
            continue
        part = os.path.basename(os.path.dirname(path))
        df = pd.read_csv(path)
        df["part"] = part
        frames.append(df)
        info.append({"part": part, "rows": len(df),
                     "aug_rows": int(df["file_index"].astype(str).str.contains("_aug").sum()),
                     "mm_per_px": df["mm_per_px"].iloc[0] if len(df) else None})
    merged = pd.concat(frames, ignore_index=True)
    out_csv = os.path.join(DST, "seeds.csv")
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
    per_part = pd.DataFrame(info)
    per_part.to_csv(os.path.join(DST, "parts_summary.csv"), index=False, encoding="utf-8-sig")
    with open(out_csv, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:16]
    with open(os.path.join(DST, "run_info.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"run=aug\nsource=out/aug_parts/<photo>/seeds.csv (8 processes)\n")
        fh.write(f"rows={len(merged)}\nsha256_16={digest}\n")
        fh.write("parts=" + ", ".join(per_part["part"]) + "\n")
    print(per_part.to_string(index=False))
    print(f"archived {len(merged)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
