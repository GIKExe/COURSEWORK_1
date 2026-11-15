"""Phase 3.4 — has_groove validation and score diagnostics.

The program exports only the binary flag.  To describe the detector we
recompute its score from the same crop and contour (identical inputs, the
function is shift-invariant), which is an external diagnostic, not a change of
the program.

Outputs
  report/data/groove_scores.csv
  report/data/groove_confusion.csv
  report/data/groove_metrics.csv
  report/data/groove_examples.csv
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

from common import DATA, ROOT

sys.path.insert(0, os.path.join(ROOT, "src"))
from core.seed_geometry import groove_score  # noqa: E402

df = pd.read_csv(os.path.join(DATA, "dataset_base_long.csv"))
rows = []
for _, r in df.iterrows():
    fi = r.file_index
    img = cv2.imdecode(np.fromfile(os.path.join(ROOT, "out", "base", fi + ".jpg"), dtype=np.uint8),
                       cv2.IMREAD_COLOR)
    with open(os.path.join(ROOT, "out", "base", fi + "_contour.json"), encoding="utf-8") as fh:
        pts = np.array(json.load(fh)["points"], dtype=np.int32).reshape(-1, 1, 2)
    rows.append(groove_score(img, pts))
df["groove_score"] = rows
df.to_csv(os.path.join(DATA, "groove_scores.csv"), index=False, encoding="utf-8-sig")

# confusion by photo and group
recs = []
for photo, g in df.groupby("photo"):
    gt = g.is_p.to_numpy()
    pred = g.has_groove.to_numpy()
    tp = int(((gt == 1) & (pred == 1)).sum())
    fn = int(((gt == 1) & (pred == 0)).sum())
    fp = int(((gt == 0) & (pred == 1)).sum())
    tn = int(((gt == 0) & (pred == 0)).sum())
    recs.append({"photo": photo, "gt_p": int(gt.sum()), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                 "accuracy": (tp + tn) / len(g),
                 "recall": tp / (tp + fn) if tp + fn else np.nan,
                 "precision": tp / (tp + fp) if tp + fp else np.nan,
                 "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
                 "specificity": tn / (tn + fp) if tn + fp else np.nan,
                 "score_mean_p": g.loc[g.is_p == 1, "groove_score"].mean(),
                 "score_mean_flat": g.loc[g.is_p == 0, "groove_score"].mean()})
conf = pd.DataFrame(recs)
conf.to_csv(os.path.join(DATA, "groove_confusion.csv"), index=False, encoding="utf-8-sig")

for grp, g in [("p", df[df.is_p == 1]), ("flat", df[df.is_p == 0]), ("all", df)]:
    gt, pred = g.is_p.to_numpy(), g.has_groove.to_numpy()
    tp = int(((gt == 1) & (pred == 1)).sum()); fn = int(((gt == 1) & (pred == 0)).sum())
    fp = int(((gt == 0) & (pred == 1)).sum()); tn = int(((gt == 0) & (pred == 0)).sum())
    recs2 = {"group": grp, "n": len(g), "tp": tp, "fn": fn, "fp": fp, "tn": tn,
             "accuracy": (tp + tn) / len(g),
             "recall": tp / (tp + fn) if tp + fn else np.nan,
             "precision": tp / (tp + fp) if tp + fp else np.nan,
             "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan}
    if grp == "all":
        metrics = pd.DataFrame([recs2])
metrics_all = pd.DataFrame([{**{"group": grp}, **{
    "n": len(g), "tp": int(((g.is_p == 1) & (g.has_groove == 1)).sum()),
    "fn": int(((g.is_p == 1) & (g.has_groove == 0)).sum()),
    "fp": int(((g.is_p == 0) & (g.has_groove == 1)).sum()),
    "tn": int(((g.is_p == 0) & (g.has_groove == 0)).sum())}}
    for grp, g in [("p", df[df.is_p == 1]), ("flat", df[df.is_p == 0]), ("all", df)]])
gt, pred = metrics_all.is_p.to_numpy() if "is_p" in metrics_all else None, None
ma = metrics_all.copy()
ma["accuracy"] = (ma.tp + ma.tn) / ma.n
ma["recall"] = ma.tp / (ma.tp + ma.fn)
ma["precision"] = ma.tp / (ma.tp + ma.fp)
ma["f1"] = 2 * ma.tp / (2 * ma.tp + ma.fp + ma.fn)
ma.to_csv(os.path.join(DATA, "groove_metrics.csv"), index=False, encoding="utf-8-sig")

# examples: strongest false positives / false negatives
df["crop_path"] = "out/base/" + df.file_index + ".jpg"
ex = pd.concat([
    df[(df.is_p == 0) & (df.has_groove == 1)].nlargest(12, "groove_score").assign(kind="FP"),
    df[(df.is_p == 1) & (df.has_groove == 0)].nsmallest(12, "groove_score").assign(kind="FN"),
])
ex[["kind", "seed_id", "photo", "file_index", "crop_path", "groove_score", "has_groove",
    "status", "edge_width_px"]].to_csv(os.path.join(DATA, "groove_examples.csv"),
                                       index=False, encoding="utf-8-sig")

# threshold sweep (diagnostic only)
ths = np.arange(4, 20.01, 0.5)
sweep = []
gt = df.is_p.to_numpy(); sc = df.groove_score.to_numpy()
for t in ths:
    pred = (sc >= t).astype(int)
    tp = int(((gt == 1) & (pred == 1)).sum()); fn = int(((gt == 1) & (pred == 0)).sum())
    fp = int(((gt == 0) & (pred == 1)).sum()); tn = int(((gt == 0) & (pred == 0)).sum())
    sweep.append({"threshold": t, "accuracy": (tp + tn) / len(df),
                  "recall": tp / (tp + fn), "precision": tp / (tp + fp),
                  "f1": 2 * tp / (2 * tp + fp + fn)})
pd.DataFrame(sweep).to_csv(os.path.join(DATA, "groove_threshold_sweep.csv"),
                           index=False, encoding="utf-8-sig")

print(conf.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\n" + ma.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\nscore stats by GT:")
print(df.groupby("is_p").groove_score.describe().to_string(float_format=lambda v: f"{v:.2f}"))
print("\nbest threshold by accuracy:", pd.DataFrame(sweep).sort_values("accuracy", ascending=False).head(3).to_string(index=False))
print("\nexamples:")
print(ex[["kind", "seed_id", "photo", "groove_score", "status"]].head(12).to_string(index=False))
