"""Phase 3.2 — QC of the manual reference (as-is), flag list and sensitivity.

The reference is never corrected: flags are only used for a sensitivity run.

Outputs
  report/data/manual_qc_flags.csv
  report/data/manual_qc_summary.csv
  report/data/agreement_sensitivity.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from common import DATA, TABLES, agreement, fmt, load_base_long, load_manual, save_numbers

man = load_manual()
vars_ = ["length_mm", "width_mm", "thickness_mm", "mass_g"]
summary = []
for v in vars_:
    s = man[v].dropna()
    med = s.median()
    mad = 1.4826 * np.median(np.abs(s - med))
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    summary.append({
        "variable": v, "n": len(s), "min": s.min(), "q1": q1, "median": med, "q3": q3,
        "max": s.max(), "mean": s.mean(), "sd": s.std(),
        "mad": mad, "low_3mad": med - 3 * mad, "high_3mad": med + 3 * mad,
        "low_iqr": q1 - 1.5 * iqr, "high_iqr": q3 + 1.5 * iqr,
        "n_out_3mad": int(((s < med - 3 * mad) | (s > med + 3 * mad)).sum()),
        "n_out_iqr": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
    })
summ = pd.DataFrame(summary)
summ.to_csv(os.path.join(DATA, "manual_qc_summary.csv"), index=False, encoding="utf-8-sig")

flags = man[["id", "grid_row", "grid_col"] + vars_].copy()
flags["flag_missing"] = flags[vars_].isna().any(axis=1)
for v in vars_:
    s = man[v]
    med = s.median()
    mad = 1.4826 * np.nanmedian(np.abs(s - med))
    flags[f"out3mad_{v}"] = ((s - med).abs() > 3 * mad).fillna(False)
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    flags[f"outiqr_{v}"] = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).fillna(False)

# A mass value an order of magnitude above the median is a decimal-shift typo.
flags["decimal_shift_mass"] = (flags.mass_g > 0.15)
flags["decimal_shift_any"] = flags.decimal_shift_mass
flags["flag_any"] = (flags[[c for c in flags if c.startswith(("out3mad", "outiqr"))]]
                     .any(axis=1) | flags.decimal_shift_any)

# quantization: how far is each value from the nearest 0.05 mm step
for v in ["length_mm", "width_mm", "thickness_mm"]:
    r = (man[v] / 0.05).round() * 0.05
    dev = (man[v] - r).abs()
    flags[f"step_dev_{v}"] = dev
flags.to_csv(os.path.join(DATA, "manual_qc_flags.csv"), index=False, encoding="utf-8-sig")

print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nmissing:", int(flags.flag_missing.sum()), "any flag:", int(flags.flag_any.sum()))
print("\nflagged rows:")
print(flags[flags.flag_any][["id", "grid_row", "grid_col"] + vars_ +
                           [c for c in flags if c.startswith("out3mad") or c == "decimal_shift_mass"]]
      .to_string(index=False))
print("\nstep deviations > 0.008 mm:")
for v in ["length_mm", "width_mm", "thickness_mm"]:
    d = flags[f"step_dev_{v}"]
    print(v, int((d > 0.008).sum()), "max", round(float(d.max()), 4))

# sensitivity: paired agreement without flagged seeds
df = load_base_long()
seed = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
pair = df[df.has_manual == 1].merge(flags[["id", "flag_any"]], left_on="seed_id", right_on="id", how="left")
rows = []
for label, sub in [("all", pair), ("flagged_removed", pair[~pair.flag_any.astype(bool)])]:
    for name, prog, mancol in [("length", "length_mm", "man_length_mm"),
                               ("width", "width_mm", "man_width_mm")]:
        r = agreement(sub[prog], sub[mancol], label=f"{label}|{name}")
        r.update({"subset": label, "parameter": name})
        rows.append(r)
sens = pd.DataFrame(rows)
sens.to_csv(os.path.join(DATA, "agreement_sensitivity.csv"), index=False, encoding="utf-8-sig")
print("\nsensitivity:")
print(sens[["subset", "parameter", "n", "bias", "mae", "rmse", "pearson", "ccc"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# numbers for the reports
sg = summ.set_index("variable")
numbers = {
    "NManN": str(int(sg.loc["length_mm", "n"])),
    "NManLenMin": fmt(sg.loc["length_mm", "min"], 2),
    "NManLenMax": fmt(sg.loc["length_mm", "max"], 2),
    "NManWidMin": fmt(sg.loc["width_mm", "min"], 2),
    "NManWidMax": fmt(sg.loc["width_mm", "max"], 2),
    "NManThkMin": fmt(sg.loc["thickness_mm", "min"], 2),
    "NManThkMax": fmt(sg.loc["thickness_mm", "max"], 2),
    "NManMassMin": fmt(sg.loc["mass_g", "min"], 4),
    "NManMassMax": fmt(sg.loc["mass_g", "max"], 4),
    "NManFlags": str(int(flags.flag_any.sum())),
    "NManMissing": str(int(flags.flag_missing.sum())),
}
save_numbers(os.path.join(TABLES, "tex_manual_numbers.tex"), numbers)
