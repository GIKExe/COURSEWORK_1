"""Resumable augmented-batch driver (external wrapper, does not modify src/).

Each original photo is processed into its own sub-directory
``OUT_ROOT/<photo>/`` so that an interrupted process can only ever affect the
photo that is currently being written.  Completed photos are skipped on
restart (their ``seeds.csv`` already holds rows for every image).

Usage:
    python report/scripts/run_aug_batch.py OUT_ROOT [PHOTO ...]
"""
from __future__ import annotations

import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cli.batch import batch_main  # noqa: E402

AUG_DIR = os.path.join(ROOT, "out", "aug")


def photo_prefixes() -> list[str]:
    prefixes: set[str] = set()
    for name in os.listdir(AUG_DIR):
        if not name.lower().endswith((".jpg", ".jpeg")):
            continue
        stem = os.path.splitext(name)[0]
        prefixes.add("_".join(stem.split("_")[:2]))
    return sorted(prefixes)


def done_image_stems(csv_path: str) -> set[str]:
    stems: set[str] = set()
    if not os.path.isfile(csv_path):
        return stems
    try:
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                fi = str(row.get("file_index", ""))
                if "_" in fi:
                    stems.add(fi.rsplit("_", 1)[0])
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[WARN] cannot read {csv_path}: {exc}")
    return stems


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    out_root = os.path.abspath(sys.argv[1])
    wanted = sys.argv[2:]
    os.makedirs(out_root, exist_ok=True)

    all_prefixes = photo_prefixes()
    photos = [p for p in all_prefixes if not wanted or p in wanted]
    if wanted:
        missing = sorted(set(wanted) - set(all_prefixes))
        if missing:
            print(f"[WARN] unknown photo prefixes: {missing}")

    for photo in photos:
        files = sorted(
            os.path.join(AUG_DIR, n)
            for n in os.listdir(AUG_DIR)
            if n.lower().endswith((".jpg", ".jpeg"))
            and "_".join(os.path.splitext(n)[0].split("_")[:2]) == photo
        )
        photo_dir = os.path.join(out_root, photo)
        os.makedirs(photo_dir, exist_ok=True)
        done = done_image_stems(os.path.join(photo_dir, "seeds.csv"))
        missing = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in done]
        if not missing:
            print(f"=== {photo}: already done ({len(files)}/{len(files)}), skip")
            continue
        print(f"=== {photo}: processing {len(missing)} of {len(files)} images -> {photo_dir}")
        t0 = time.time()
        batch_main(missing, photo_dir)
        print(f"=== {photo}: done in {time.time() - t0:.1f}s")

    print("ALL REQUESTED PHOTOS FINISHED")


if __name__ == "__main__":
    main()
