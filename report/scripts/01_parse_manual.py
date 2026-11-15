"""Phase 0.3 — parse the manual reference workbook into a clean CSV.

Input : other/Ruchnye_zamery_zerna_po_ryadam.xlsx  (read-only, copied first)
Output: report/data/manual.csv
"""
from __future__ import annotations

import os
import shutil

import openpyxl
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "other", "Ruchnye_zamery_zerna_po_ryadam.xlsx")
DATA = os.path.join(ROOT, "report", "data")
os.makedirs(DATA, exist_ok=True)
COPY = os.path.join(DATA, "manual_source.xlsx")
if not os.path.exists(COPY):
    shutil.copy2(SRC, COPY)


def num(v):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, str):
        v = v.strip().replace(",", ".")
    return float(v)


wb = openpyxl.load_workbook(COPY, data_only=True)
ws = wb["Ручные замеры"]
rows = []
grid_row = None
for r in range(2, ws.max_row + 1):
    a = ws.cell(r, 1).value
    if isinstance(a, str) and a.strip():
        grid_row = int("".join(ch for ch in a if ch.isdigit()))
    idx = ws.cell(r, 6).value
    rows.append({
        "id": int(idx) if idx is not None else None,
        "grid_row": grid_row,
        "length_mm": num(ws.cell(r, 2).value),
        "width_mm": num(ws.cell(r, 3).value),
        "thickness_mm": num(ws.cell(r, 4).value),
        "mass_g": num(ws.cell(r, 5).value),
    })
df = pd.DataFrame(rows)
df["grid_col"] = df.groupby("grid_row").cumcount() + 1
df.to_csv(os.path.join(DATA, "manual.csv"), index=False, encoding="utf-8-sig")

print("rows:", len(df))
print("id range:", df.id.min(), df.id.max(), "unique:", df.id.nunique())
print("id sequential:", (df.id.tolist() == list(range(1, len(df) + 1))))
print("grid rows:", sorted(df.grid_row.dropna().unique().tolist()))
print("counts per grid row:", df.grid_row.value_counts().sort_index().to_dict())
print("missing per column:", df.isna().sum().to_dict())
print("empty rows:")
print(df[df[["length_mm", "width_mm", "thickness_mm", "mass_g"]].isna().all(axis=1)].to_string())
print("describe:")
print(df[["length_mm", "width_mm", "thickness_mm", "mass_g"]].describe().to_string())
print("decimal-step check (first diffs of sorted length):")
