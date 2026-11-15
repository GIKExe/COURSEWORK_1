"""External batch runner (does not modify src/).

Usage:
    python report/scripts/run_batch.py OUT_DIR IMAGE_OR_DIR [IMAGE_OR_DIR ...]

Calls the program's own ``cli.batch.batch_main`` with a chosen output directory
so that every research run keeps its own crops, contour JSONs and seeds.csv.
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cli.batch import batch_main  # noqa: E402


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(2)
    out_dir = os.path.abspath(sys.argv[1])
    paths = [os.path.abspath(p) for p in sys.argv[2:]]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    print(f"RUN_START {time.strftime('%Y-%m-%d %H:%M:%S')} out={out_dir}")
    batch_main(paths, out_dir)
    print(f"RUN_END elapsed_s={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()
