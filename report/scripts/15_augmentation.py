"""Phase 3: analyse measurements of augmented seed crops.

Inputs
------
out/aug_parts/<photo>/seeds.csv   program output, one directory per photo
out/aug/<stem>_contour.json       augmentation parameters (rot, flip, jpeg q)
report/data/dataset_base_long.csv base (un-augmented) measurements
report/data/dataset_seed.csv      per-seed means + manual values

Outputs (report/data)
---------------------
aug_measured.csv        merged measurements with params, mm values, base joins
aug_params.csv          cached augmentation parameters
aug_summary.csv         overall counts and error metrics
aug_by_rotation.csv     error by rotation bin
aug_by_flip.csv         error by horizontal flip
aug_by_jpeg.csv         error by JPEG quality
aug_seed_stability.csv  per-seed spread across the 11 variants
aug_agreement.csv       agreement of augmented means with caliper values
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, ROOT, agreement, ccc, fmt, save_numbers, write_table  # noqa: E402

AUG_ROOT = os.path.join(ROOT, "out", "aug")
PARTS = os.path.join(ROOT, "out", "aug_parts")
PATTERN = re.compile(r"^(?P<photo>\d+_\d+p?)_(?P<seed>\d+)(?P<aug>_aug\d+)?$")
PHOTOS = ["1_1", "1_2", "1_3", "2_1", "2_1p", "2_2", "2_2p", "2_3p"]
N_AUG = 11


def build_params() -> pd.DataFrame:
    """Read augmentation parameters from contour JSONs (cached)."""
    cache = os.path.join(DATA, "aug_params.csv")
    if os.path.isfile(cache):
        cached = pd.read_csv(cache)
        n_aug_files = sum(1 for n in os.listdir(AUG_ROOT) if "_aug" in n and n.endswith("_contour.json"))
        if len(cached) == n_aug_files:
            return cached
    rows = []
    for name in os.listdir(AUG_ROOT):
        if not (name.endswith("_contour.json") and "_aug" in name):
            continue
        stem = name[: -len("_contour.json")]
        try:
            with open(os.path.join(AUG_ROOT, name), "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception:
            continue
        aug = payload.get("aug") or {}
        rows.append({
            "stem": stem,
            "rot_angle_deg": aug.get("rot_angle_deg"),
            "flip_h": aug.get("flip_h"),
            "jpeg_q": aug.get("jpeg_q"),
        })
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df


def parse_stem(stem: str) -> tuple[str, int, str | None]:
    m = PATTERN.match(stem)
    if not m:
        raise ValueError(f"cannot parse file stem: {stem}")
    aug = m.group("aug")
    return m.group("photo"), int(m.group("seed")), (aug[1:] if aug else None)


def expected_angle(base_deg: float, rot_deg: float, flip: bool) -> float:
    """Angle of the long axis after rotation by *rot_deg* and optional h-flip."""
    rad = np.radians(rot_deg)
    A = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])
    if flip:
        A = np.diag([-1.0, 1.0]) @ A
    a = np.radians(base_deg)
    d = A @ np.array([np.cos(a), np.sin(a)])
    return float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)


def circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(np.asarray(a, float) - np.asarray(b, float)) % 180.0
    return np.minimum(d, 180.0 - d)


def main() -> None:
    allow_partial = "--allow-partial" in sys.argv
    csvs = sorted(glob.glob(os.path.join(PARTS, "*", "seeds.csv")))
    if not csvs:
        raise SystemExit("no augmented parts found")
    frames = []
    for p in csvs:
        if os.path.getsize(p) == 0:
            print(f"skip empty: {p}")
            continue
        df = pd.read_csv(p)
        df["part"] = os.path.basename(os.path.dirname(p))
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["stem"] = raw["file_index"].astype(str).str.replace(r"_\d+$", "", regex=True)
    parsed = raw["stem"].map(parse_stem)
    raw["photo"] = [p[0] for p in parsed]
    raw["seed_id"] = [p[1] for p in parsed]
    raw["aug_tag"] = [p[2] for p in parsed]
    raw["is_aug"] = raw["aug_tag"].notna()
    raw["base_stem"] = np.where(raw["is_aug"], raw["stem"].str.replace(r"_aug\d+$", "", regex=True), raw["stem"])

    present_photos = sorted(raw["photo"].unique())
    missing_photos = [p for p in PHOTOS if p not in present_photos]
    print(f"parts: {len(csvs)}  rows: {len(raw)}  photos: {present_photos}")
    if missing_photos:
        print(f"WARNING missing photos: {missing_photos}")
        if not allow_partial:
            raise SystemExit("incomplete photo set; pass --allow-partial to analyse anyway")

    params = build_params()
    print(f"augmentation parameter rows: {len(params)}")
    aug = raw[raw["is_aug"]].merge(params, on="stem", how="left")
    orig = raw[~raw["is_aug"]].copy()

    # Base measurements (same photo + seed + object index) ------------------
    base = pd.read_csv(os.path.join(DATA, "dataset_base_long.csv"))
    base = base[["file_index", "seed_id", "photo", "length_mm", "width_mm", "area_mm2",
                 "has_groove", "angle_deg", "status", "edge_width_px"]].rename(columns={
                     "file_index": "base_stem", "length_mm": "base_length_mm",
                     "width_mm": "base_width_mm", "area_mm2": "base_area_mm2",
                     "has_groove": "base_has_groove", "angle_deg": "base_angle_deg",
                     "status": "base_status", "edge_width_px": "base_edge_px"})
    base["object_index"] = 1
    aug["object_index"] = 1
    aug = aug.merge(base, on="base_stem", how="left",
                    suffixes=("", "_base_row"))
    if aug["base_length_mm"].isna().any():
        print(f"WARNING {int(aug['base_length_mm'].isna().sum())} aug rows without base join")

    # Per-photo scale from the base run ------------------------------------
    scale_map = (pd.read_csv(os.path.join(DATA, "dataset_base_long.csv"))
                 .groupby("photo")["mm_per_px"].first().to_dict())
    aug["mm_per_px"] = aug["photo"].map(scale_map)
    aug["length_mm"] = aug["length_px"] * aug["mm_per_px"]
    aug["width_mm"] = aug["width_px"] * aug["mm_per_px"]
    aug["area_mm2"] = aug["area_px"] * aug["mm_per_px"] ** 2
    aug["d_length"] = aug["length_mm"] - aug["base_length_mm"]
    aug["d_width"] = aug["width_mm"] - aug["base_width_mm"]

    keep = ["file_index", "stem", "photo", "seed_id", "aug_tag", "rot_angle_deg", "flip_h",
            "jpeg_q", "status", "edge_width_px", "length_px", "width_px", "angle_deg",
            "area_px", "has_groove", "mm_per_px", "length_mm", "width_mm", "area_mm2",
            "base_length_mm", "base_width_mm", "base_area_mm2", "base_angle_deg",
            "base_has_groove", "base_status", "base_edge_px", "d_length", "d_width"]
    aug["d_edge_px"] = aug["edge_width_px"] - aug["base_edge_px"]
    keep.append("d_edge_px")
    aug[keep].to_csv(os.path.join(DATA, "aug_measured.csv"), index=False)

    # Control: the un-augmented crops re-measured from the same crop files --
    orig = orig.merge(base, on="base_stem", how="left", suffixes=("", "_base_row"))
    orig["mm_per_px"] = orig["photo"].map(scale_map)
    orig["length_mm"] = orig["length_px"] * orig["mm_per_px"]
    orig["width_mm"] = orig["width_px"] * orig["mm_per_px"]
    orig["d_length"] = orig["length_mm"] - orig["base_length_mm"]
    orig["d_width"] = orig["width_mm"] - orig["base_width_mm"]
    ctrl = pd.DataFrame([{
        "n": len(orig),
        "bias_length_mm": orig["d_length"].mean(),
        "median_d_length_mm": orig["d_length"].median(),
        "mae_length_mm": orig["d_length"].abs().mean(),
        "bias_width_mm": orig["d_width"].mean(),
        "median_d_width_mm": orig["d_width"].median(),
        "mae_width_mm": orig["d_width"].abs().mean(),
        "share_within_0_5_mm": float(((orig["d_length"].abs() <= 0.5) &
                                      (orig["d_width"].abs() <= 0.5)).mean()),
        "share_gross_gt_1_mm": float(((orig["d_length"].abs() > 1.0) |
                                      (orig["d_width"].abs() > 1.0)).mean()),
    }])
    ctrl.to_csv(os.path.join(DATA, "aug_crop_control.csv"), index=False)
    print("crop control:")
    print(ctrl.T)

    # Sanity check of expected angle against the archived augmentation plan --
    man = pd.read_csv(os.path.join(DATA, "runs", "aug", "manifest.csv"))
    man_aug = man[man["is_aug"].astype(str).isin(["1", "1.0"])].copy()
    chk = aug.merge(man_aug[["file_index", "angle_deg"]].rename(columns={"angle_deg": "plan_angle"}),
                    on="file_index", how="inner")
    if len(chk):
        exp = [expected_angle(a, r, bool(f)) for a, r, f in
               zip(chk["base_angle_deg"], chk["rot_angle_deg"], chk["flip_h"])]
        chk["expected_angle"] = exp
        print("angle formula check vs plan: mean |diff| =",
              float(circ_diff(chk["expected_angle"], chk["plan_angle"]).mean()))
        print("measured angle vs expected: mean |diff| =",
              float(circ_diff(chk["angle_deg"], chk["expected_angle"]).mean()))

    # ---------------------------------------------------------------- summary
    n_expected = len(present_photos) * 325 * N_AUG
    gross = (aug["d_length"].abs() > 1.0) | (aug["d_width"].abs() > 1.0)
    robust = aug[~gross]
    overall = pd.DataFrame([{
        "n_aug_rows": len(aug),
        "n_expected": n_expected,
        "detection_rate_pct": 100.0 * len(aug) / n_expected if n_expected else np.nan,
        "n_seeds": aug.groupby(["photo", "seed_id"]).ngroups,
        "bias_length_mm": aug["d_length"].mean(),
        "sd_length_mm": aug["d_length"].std(ddof=1),
        "mae_length_mm": aug["d_length"].abs().mean(),
        "median_d_length_mm": aug["d_length"].median(),
        "bias_width_mm": aug["d_width"].mean(),
        "sd_width_mm": aug["d_width"].std(ddof=1),
        "mae_width_mm": aug["d_width"].abs().mean(),
        "median_d_width_mm": aug["d_width"].median(),
        "share_within_0_5_mm": float(((aug["d_length"].abs() <= 0.5) &
                                      (aug["d_width"].abs() <= 0.5)).mean()),
        "share_gross_gt_1_mm": float(gross.mean()),
        "mean_edge_growth_px": aug["d_edge_px"].mean(),
        "mean_variants_per_seed": aug.groupby(["photo", "seed_id"]).size().mean(),
        "seeds_with_failure_pct": 100.0 * aug.assign(g=gross).groupby(["photo", "seed_id"])["g"]
                                     .any().mean(),
    }])
    overall.to_csv(os.path.join(DATA, "aug_summary.csv"), index=False)
    print(overall.T)

    # per-photo augmented detection and drift
    per_photo = (aug.assign(gross=gross)
                 .groupby("photo")
                 .agg(n_aug=("d_length", "size"),
                      median_d_length=("d_length", "median"),
                      mae_length=("d_length", lambda s: float(np.abs(s).mean())),
                      median_d_width=("d_width", "median"),
                      gross_pct=("gross", lambda s: 100.0 * float(np.mean(s))),
                      edge_growth=("d_edge_px", "mean"))
                 .reset_index())
    per_photo["expected"] = 325 * N_AUG
    per_photo["detection_pct"] = 100.0 * per_photo["n_aug"] / per_photo["expected"]
    per_photo.to_csv(os.path.join(DATA, "aug_by_photo.csv"), index=False)
    print(per_photo.to_string(index=False))

    # rotation bins (robust subset excludes gross failures > 1 mm)
    aug["rot_bin"] = pd.cut(aug["rot_angle_deg"] % 360.0,
                            bins=np.arange(0, 405, 45), right=False,
                            labels=["0-45", "45-90", "90-135", "135-180",
                                    "180-225", "225-270", "270-315", "315-360"])
    aug["gross"] = gross
    rot = aug.groupby("rot_bin", observed=True).agg(
        n=("d_length", "size"),
        gross_pct=("gross", lambda s: 100.0 * float(np.mean(s))),
        bias_length=("d_length", "mean"),
        mae_length=("d_length", lambda s: float(np.abs(s).mean())),
        bias_width=("d_width", "mean"),
        mae_width=("d_width", lambda s: float(np.abs(s).mean()))).reset_index()
    rot_rob = robust.assign(rot_bin=pd.cut(robust["rot_angle_deg"] % 360.0,
                                           bins=np.arange(0, 405, 45), right=False,
                                           labels=["0-45", "45-90", "90-135", "135-180",
                                                   "180-225", "225-270", "270-315", "315-360"]))
    rr = rot_rob.groupby("rot_bin", observed=True).agg(
        bias_length=("d_length", "mean"),
        mae_length=("d_length", lambda s: float(np.abs(s).mean())),
        bias_width=("d_width", "mean"),
        mae_width=("d_width", lambda s: float(np.abs(s).mean()))).reset_index()
    rot = rot.drop(columns=["bias_length", "mae_length", "bias_width", "mae_width"]).merge(rr, on="rot_bin")
    rot.to_csv(os.path.join(DATA, "aug_by_rotation.csv"), index=False)

    # flip (robust)
    flip = robust.groupby("flip_h").agg(
        n=("d_length", "size"), bias_length=("d_length", "mean"),
        mae_length=("d_length", lambda s: float(np.abs(s).mean())),
        bias_width=("d_width", "mean"),
        mae_width=("d_width", lambda s: float(np.abs(s).mean()))).reset_index()
    flip.to_csv(os.path.join(DATA, "aug_by_flip.csv"), index=False)

    # jpeg quality (robust)
    robust = robust.assign(jpeg_bin=pd.cut(robust["jpeg_q"].astype(float),
                                           bins=[0, 60, 70, 80, 90, 101],
                                           labels=["<=60", "61-70", "71-80", "81-90", "91-100"]))
    jq = robust.groupby("jpeg_bin", observed=True).agg(
        n=("d_length", "size"), bias_length=("d_length", "mean"),
        mae_length=("d_length", lambda s: float(np.abs(s).mean())),
        bias_width=("d_width", "mean")).reset_index()
    jq.to_csv(os.path.join(DATA, "aug_by_jpeg.csv"), index=False)

    # edge-width mechanism
    edge = pd.DataFrame([{
        "pearson_d_edge_d_length": robust["d_edge_px"].corr(robust["d_length"]),
        "spearman_d_edge_d_length": robust["d_edge_px"].corr(robust["d_length"], method="spearman"),
        "mean_edge_base_px": robust["base_edge_px"].mean(),
        "mean_edge_aug_px": robust["edge_width_px"].mean(),
    }])
    edge.to_csv(os.path.join(DATA, "aug_edge_effect.csv"), index=False)

    # status transitions and groove agreement
    trans = pd.crosstab(aug["base_status"], aug["status"])
    trans.to_csv(os.path.join(DATA, "aug_status_transitions.csv"))
    gpair = aug[["has_groove", "base_has_groove"]].apply(pd.to_numeric, errors="coerce")
    gmask = gpair.notna().all(axis=1)
    groove_ok = float((gpair.loc[gmask, "has_groove"] == gpair.loc[gmask, "base_has_groove"]).mean())
    n_groove_missing = int((~gmask).sum())

    # per-seed stability (robust subset)
    stab = robust.groupby(["photo", "seed_id"]).agg(
        n=("length_mm", "size"),
        mean_length=("length_mm", "mean"), sd_length=("length_mm", "std"),
        mean_width=("width_mm", "mean"), sd_width=("width_mm", "std"),
        base_length=("base_length_mm", "first"), base_width=("base_width_mm", "first"),
        mean_groove=("has_groove", "mean"), base_groove=("base_has_groove", "first")).reset_index()
    stab["d_mean_length"] = stab["mean_length"] - stab["base_length"]
    stab["d_mean_width"] = stab["mean_width"] - stab["base_width"]
    stab.to_csv(os.path.join(DATA, "aug_seed_stability.csv"), index=False)

    # agreement with manual (seed means over all photos and variants)
    seed_manual = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
    manual_cols = [c for c in seed_manual.columns if c.startswith("man_")]
    base_seed = seed_manual[["seed_id"] + manual_cols].copy()
    per_seed = stab.groupby("seed_id").agg(
        aug_length=("mean_length", "mean"), aug_width=("mean_width", "mean")).reset_index()
    per_seed_all = aug.groupby("seed_id").agg(
        aug_length=("length_mm", "mean"), aug_width=("width_mm", "mean")).reset_index()
    rows = []
    for name, col, mancol in [("length", "aug_length", "man_length_mm"),
                              ("width", "aug_width", "man_width_mm")]:
        m = per_seed.merge(base_seed, on="seed_id", how="left")
        m = m[m["seed_id"] != 275]
        a = agreement(m[col], m[mancol], label=f"aug mean (robust) {name}")
        rows.append({"variant": "robust", "variable": name, **a})
        m2 = per_seed_all.merge(base_seed, on="seed_id", how="left")
        m2 = m2[m2["seed_id"] != 275]
        a2 = agreement(m2[col], m2[mancol], label=f"aug mean (all) {name}")
        rows.append({"variant": "all", "variable": name, **a2})
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "aug_agreement.csv"), index=False)
    print(pd.DataFrame(rows)[["variant", "variable", "n", "bias", "mae", "pearson", "ccc"]])

    # ------------------------------------------------------------- LaTeX bits
    def add(key: str, val: str) -> None:
        numbers[key] = val

    numbers: dict[str, str] = {}
    add("AugRows", f"{len(aug)}")
    add("AugExpected", f"{n_expected}")
    add("AugDetectionPct", fmt(100.0 * len(aug) / n_expected, 2))
    add("AugBiasLen", fmt(aug["d_length"].mean(), 3))
    add("AugMedianLen", fmt(aug["d_length"].median(), 3))
    add("AugMaeLen", fmt(aug["d_length"].abs().mean(), 3))
    add("AugSdLen", fmt(aug["d_length"].std(ddof=1), 3))
    add("AugBiasWid", fmt(aug["d_width"].mean(), 3))
    add("AugMedianWid", fmt(aug["d_width"].median(), 3))
    add("AugMaeWid", fmt(aug["d_width"].abs().mean(), 3))
    add("AugVariantsMean", fmt(aug.groupby(["photo", "seed_id"]).size().mean(), 2))
    add("AugSdWithinLen", fmt(stab["sd_length"].mean(), 3))
    add("AugSdWithinWid", fmt(stab["sd_width"].mean(), 3))
    add("AugWithinHalfPct", fmt(100.0 * overall.loc[0, "share_within_0_5_mm"], 1))
    add("AugGrossPct", fmt(100.0 * overall.loc[0, "share_gross_gt_1_mm"], 1))
    add("AugSeedsFailPct", fmt(overall.loc[0, "seeds_with_failure_pct"], 1))
    add("AugEdgeGrowth", fmt(overall.loc[0, "mean_edge_growth_px"], 2))
    add("AugGrooveAgreePct", fmt(100.0 * groove_ok, 1))
    add("AugEdgeRho", fmt(edge.loc[0, "spearman_d_edge_d_length"], 2))
    add("AugGrooveMissing", f"{n_groove_missing}")
    add("CropN", f"{int(ctrl.loc[0, 'n'])}")
    add("CropBiasL", fmt(ctrl.loc[0, "bias_length_mm"], 3))
    add("CropMedianL", fmt(ctrl.loc[0, "median_d_length_mm"], 3))
    add("CropMaeL", fmt(ctrl.loc[0, "mae_length_mm"], 3))
    add("CropBiasW", fmt(ctrl.loc[0, "bias_width_mm"], 3))
    add("CropMedianW", fmt(ctrl.loc[0, "median_d_width_mm"], 3))
    add("CropMaeW", fmt(ctrl.loc[0, "mae_width_mm"], 3))
    add("CropWithinHalfPct", fmt(100.0 * ctrl.loc[0, "share_within_0_5_mm"], 1))
    add("CropGrossPct", fmt(100.0 * ctrl.loc[0, "share_gross_gt_1_mm"], 1))
    add("AugDetMin", fmt(per_photo["detection_pct"].min(), 1))
    add("AugDetMax", fmt(per_photo["detection_pct"].max(), 1))
    add("AugDetWorstPhoto", str(per_photo.sort_values("detection_pct").iloc[0]["photo"]).replace("_", "\\_"))
    add("AugDetBestPhoto", str(per_photo.sort_values("detection_pct").iloc[-1]["photo"]).replace("_", "\\_"))
    add("AugPhotoMedianMin", fmt(per_photo["median_d_length"].min(), 3))
    add("AugPhotoMedianMax", fmt(per_photo["median_d_length"].max(), 3))
    save_numbers(os.path.join(ROOT, "report", "tables", "tex_aug_numbers.tex"), numbers)

    write_table(
        os.path.join(ROOT, "report", "tables", "tab_aug_photos.tex"),
        "Аугментация по фото: обнаружение и дрейф длины",
        "tab:aug-photos",
        ["Фото", "Измерено", "Обнаружено, \\%", "Медиана $\\Delta L$, мм", "MAE $L$, мм",
         "Медиана $\\Delta W$, мм", "Сбои, \\%", "Прирост границы, px"],
        [[str(r.photo).replace("_", "\\_"), f"{int(r.n_aug)} из {int(r.expected)}", fmt(r.detection_pct, 1),
          fmt(r.median_d_length), fmt(r.mae_length), fmt(r.median_d_width),
          fmt(r.gross_pct, 1), fmt(r.edge_growth, 2)] for r in per_photo.itertuples()],
        colspec="lrrrrrrr",
    )

    write_table(
        os.path.join(ROOT, "report", "tables", "tab_aug_overall.tex"),
        "Устойчивость замеров к аугментации кропов",
        "tab:aug-overall",
        ["Показатель", "Значение"],
        [["Измерено вариантов", f"{len(aug)} из {n_expected}"],
         ["Доля обнаружений, \\%", fmt(100.0 * len(aug) / n_expected, 2)],
         ["Смещение длины (среднее), мм", fmt(aug["d_length"].mean())],
         ["Смещение длины (медиана), мм", fmt(aug["d_length"].median())],
         ["MAE длины, мм", fmt(aug["d_length"].abs().mean())],
         ["Доля $|\\Delta L|,|\\Delta W|\\le 0{,}5$ мм, \\%", fmt(100.0 * overall.loc[0, "share_within_0_5_mm"], 1)],
         ["Доля грубых сбоев $>1$ мм, \\%", fmt(100.0 * overall.loc[0, "share_gross_gt_1_mm"], 1)],
         ["Средний прирост $edge\\_width$, px", fmt(overall.loc[0, "mean_edge_growth_px"], 2)],
         ["Согласие по желобку, \\%", fmt(100.0 * groove_ok, 1)]],
        colspec="lr",
    )

    # table: rotation
    write_table(
        os.path.join(ROOT, "report", "tables", "tab_aug_rotation.tex"),
        "Отклонение от базового замера по интервалам угла поворота (без грубых сбоев)",
        "tab:aug-rotation",
        ["Угол, °", "n", "Сбои, \\%", "Смещение L, мм", "MAE L, мм", "Смещение W, мм", "MAE W, мм"],
        [[r.rot_bin, f"{r.n}", fmt(r.gross_pct, 1), fmt(r.bias_length), fmt(r.mae_length),
          fmt(r.bias_width), fmt(r.mae_width)] for r in rot.itertuples()],
        colspec="lrrrrrr",
    )
    write_table(
        os.path.join(ROOT, "report", "tables", "tab_aug_flip.tex"),
        "Влияние горизонтального отражения",
        "tab:aug-flip",
        ["Отражение", "n", "Смещение L, мм", "MAE L, мм", "Смещение W, мм", "MAE W, мм"],
        [["да" if bool(r.flip_h) else "нет", f"{r.n}", fmt(r.bias_length), fmt(r.mae_length),
          fmt(r.bias_width), fmt(r.mae_width)] for r in flip.itertuples()],
        colspec="lrrrrr",
    )


if __name__ == "__main__":
    main()
