"""Build the analysis dataset for the base run.

Output: report/data/dataset_base_long.csv  (one row = seed x photo)
        report/data/dataset_seed.csv       (one row = seed, mean over photos)
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "report", "data")
RUN = os.path.join(DATA, "runs", "base", "seeds.csv")

df = pd.read_csv(RUN)
df["photo"] = df["file_index"].str.replace(r"_\d+$", "", regex=True)
df = df.rename(columns={"index": "seed_id"})
manual = pd.read_csv(os.path.join(DATA, "manual.csv"))
manual = manual.rename(columns={
    "length_mm": "man_length_mm", "width_mm": "man_width_mm",
    "thickness_mm": "man_thickness_mm", "mass_g": "man_mass_g",
})
df = df.merge(manual, left_on="seed_id", right_on="id", how="left").drop(columns=["id"])

k = df["mm_per_px"]
df["length_mm"] = df["length_px"] * k
df["width_mm"] = df["width_px"] * k
df["area_mm2"] = df["area_px"] * k * k
df["edge_mm"] = df["edge_width_px"] * k
df["is_p"] = df["photo"].str.endswith("p").astype(int)
df["d_length"] = df["length_mm"] - df["man_length_mm"]
df["d_width"] = df["width_mm"] - df["man_width_mm"]
df["has_manual"] = df["man_length_mm"].notna().astype(int)
df.to_csv(os.path.join(DATA, "dataset_base_long.csv"), index=False, encoding="utf-8-sig")

seed = (df.groupby("seed_id")
          .agg(photo_n=("photo", "nunique"),
               length_mm=("length_mm", "mean"), length_sd=("length_mm", "std"),
               width_mm=("width_mm", "mean"), width_sd=("width_mm", "std"),
               area_mm2=("area_mm2", "mean"), area_sd=("area_mm2", "std"),
               angle_mean=("angle_deg", "mean"), angle_sd=("angle_deg", "std"),
               edge_mm=("edge_mm", "mean"),
               groove_mean=("has_groove", "mean"),
               man_length_mm=("man_length_mm", "first"),
               man_width_mm=("man_width_mm", "first"),
               man_thickness_mm=("man_thickness_mm", "first"),
               man_mass_g=("man_mass_g", "first"),
               grid_row=("grid_row", "first"), grid_col=("grid_col", "first"))
          .reset_index())
seed["d_length"] = seed["length_mm"] - seed["man_length_mm"]
seed["d_width"] = seed["width_mm"] - seed["man_width_mm"]
seed.to_csv(os.path.join(DATA, "dataset_seed.csv"), index=False, encoding="utf-8-sig")

print("long:", df.shape, "seed:", seed.shape)
print(df.groupby("photo").agg(n=("seed_id", "size"),
                              len_mm=("length_mm", "mean"),
                              wid_mm=("width_mm", "mean"),
                              len_px=("length_px", "mean"),
                              scale=("mm_per_px", "first")).to_string(float_format=lambda v: f"{v:.3f}"))
print("\npaired summary (324 seeds):")
print(seed[["length_mm", "man_length_mm", "d_length", "width_mm", "man_width_mm", "d_width"]]
      .describe().to_string(float_format=lambda v: f"{v:.3f}"))
