"""Saving of intermediate image-processing stages for visual inspection.

The user-facing behaviour is:

* every processing run picks one random 2x2 block of detected seeds;
* the block is cropped as a square with a fixed margin around the seeds;
* all intermediate stages of the main pipeline are written as crops of that
  square (input, gray, CLAHE, blur, Otsu mask, morphology, contours);
* the intermediate stages of the groove search are written for each of the
  four seeds of the block;
* the last image shows the detected seed boundaries on the 2x2 crop.

The module deliberately recomputes only the cheap early stages from the
already available source image; it never keeps several full-size images in
memory at once.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from core.io_utils import imwrite_unicode, sanitize_filename, to_gray
from core.seed_geometry import groove_score
from core.segmentation import (
    fill_external_contours,
    make_mask,
    remove_small_components,
)

STAGE_MARGIN_PX = 20

# Names emitted by ``make_mask`` mapped to stable file names.
_MASK_STAGE_NAMES = {
    "blurred": "04_blurred",
    "otsu": "05_otsu",
    "mask_polarity": "06_mask_polarity",
    "mask_closed": "07_mask_closed",
    "mask_opened": "08_mask_opened",
}

_BLOCK_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 255, 0),      # green
    (255, 128, 0),    # blue-ish
    (0, 0, 255),      # red
    (255, 0, 255),    # magenta
)


def _item_bbox(item: dict[str, Any]) -> tuple[int, int, int, int] | None:
    bbox = item.get("bbox")
    if bbox is None or len(bbox) < 4:
        return None
    try:
        x, y, w, h = (int(v) for v in bbox[:4])
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _item_center(item: dict[str, Any]) -> tuple[float, float]:
    bbox = _item_bbox(item)
    assert bbox is not None
    x, y, w, h = bbox
    cx = float(item.get("center_x", x + w / 2.0))
    cy = float(item.get("center_y", y + h / 2.0))
    return cx, cy


def group_items_into_rows(
    items: list[dict[str, Any]],
    *,
    tol_ratio: float = 0.55,
) -> list[list[dict[str, Any]]]:
    """Group seed items into horizontal rows (top to bottom, left to right)."""
    valid = [it for it in items if _item_bbox(it) is not None]
    if not valid:
        return []

    ordered = sorted(valid, key=lambda it: (_item_center(it)[1], _item_center(it)[0]))
    rows: list[list[dict[str, Any]]] = []
    for item in ordered:
        cy = _item_center(item)[1]
        target: list[dict[str, Any]] | None = None
        for row in rows:
            row_cy = sum(_item_center(r)[1] for r in row) / len(row)
            row_h = float(np.median([float(_item_bbox(r)[3]) for r in row]))  # type: ignore[index]
            tol = max(3.0, row_h * tol_ratio)
            if abs(cy - row_cy) <= tol:
                target = row
                break
        if target is None:
            rows.append([item])
        else:
            target.append(item)

    for row in rows:
        row.sort(key=lambda it: _item_center(it)[0])
    rows.sort(key=lambda row: sum(_item_center(r)[1] for r in row) / len(row))
    return rows


def _aligned_x(top_item: dict[str, Any], bottom_item: dict[str, Any]) -> bool:
    """True when two items from adjacent rows sit in the same column."""
    top_cx, _ = _item_center(top_item)
    bottom_cx, _ = _item_center(bottom_item)
    top_w = float(_item_bbox(top_item)[2])  # type: ignore[index]
    bottom_w = float(_item_bbox(bottom_item)[2])  # type: ignore[index]
    return abs(top_cx - bottom_cx) <= 0.6 * max(top_w, bottom_w)


def find_2x2_blocks(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Return all 2x2 seed blocks (two adjacent rows x two adjacent columns)."""
    rows = group_items_into_rows(items)
    blocks: list[list[dict[str, Any]]] = []
    for top, bottom in zip(rows, rows[1:]):
        for i in range(len(top) - 1):
            for j in range(len(bottom) - 1):
                a, b = top[i], top[i + 1]
                c, d = bottom[j], bottom[j + 1]
                if _aligned_x(a, c) and _aligned_x(b, d):
                    blocks.append([a, b, c, d])

    # Remove duplicates that can appear when rows are slightly slanted.
    unique: list[list[dict[str, Any]]] = []
    seen: set[tuple[int, ...]] = set()
    for block in blocks:
        key = tuple(sorted(id(item) for item in block))
        if key not in seen:
            seen.add(key)
            unique.append(block)
    return unique


def _fits_with_margin(
    items: list[dict[str, Any]],
    image_shape: tuple[int, ...],
    margin: int,
) -> bool:
    """True when the union of *items* plus *margin* lies inside the image."""
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    boxes = [b for b in (_item_bbox(it) for it in items) if b is not None]
    if not boxes:
        return False
    pad = max(0, int(margin))
    return (
        min(b[0] for b in boxes) - pad >= 0
        and min(b[1] for b in boxes) - pad >= 0
        and max(b[0] + b[2] for b in boxes) + pad <= img_w
        and max(b[1] + b[3] for b in boxes) + pad <= img_h
    )


def _square_region(
    items: list[dict[str, Any]],
    image_shape: tuple[int, ...],
    margin: int,
) -> tuple[int, int, int, int] | None:
    """Square crop around the union of *items* expanded by *margin* pixels."""
    img_h, img_w = int(image_shape[0]), int(image_shape[1])
    if img_w <= 0 or img_h <= 0:
        return None
    boxes = [b for b in (_item_bbox(it) for it in items) if b is not None]
    if not boxes:
        return None

    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    side = max(x1 - x0, y1 - y0) + 2 * max(0, int(margin))
    side = max(1, min(side, img_w, img_h))
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    left = max(0, min(left, img_w - side))
    top = max(0, min(top, img_h - side))
    return left, top, left + side, top + side


def choose_random_2x2(
    items: list[dict[str, Any]],
    image_shape: tuple[int, ...],
    *,
    margin: int = STAGE_MARGIN_PX,
    rng: random.Random | None = None,
) -> tuple[tuple[int, int, int, int], list[dict[str, Any]]] | None:
    """Pick a random 2x2 seed block and return its square crop and items."""
    rng = rng or random.Random()
    valid = [it for it in items if _item_bbox(it) is not None]
    if not valid:
        return None

    blocks = find_2x2_blocks(valid)
    if blocks:
        # Prefer blocks where the full 20 px margin fits inside the image.
        fitting = [b for b in blocks if _fits_with_margin(b, image_shape, margin)]
        block = rng.choice(fitting or blocks)
    elif len(valid) >= 4:
        # Fallback for non-grid images: any four seeds.
        block = rng.sample(valid, 4)
    else:
        block = [valid[rng.randrange(len(valid))]]

    region = _square_region(block, image_shape, margin)
    if region is None:
        return None
    return region, block


def _items_in_region(
    items: list[dict[str, Any]],
    region: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    x0, y0, x1, y1 = region
    result: list[dict[str, Any]] = []
    for item in items:
        bbox = _item_bbox(item)
        if bbox is None:
            continue
        x, y, w, h = bbox
        if x < x1 and x + w > x0 and y < y1 and y + h > y0:
            result.append(item)
    return result


def _clear_stage_dir(path: str) -> None:
    """Remove files from a previous run in the dedicated stage directory."""
    try:
        names = os.listdir(path)
    except OSError:
        return
    for name in names:
        target = os.path.join(path, name)
        try:
            if os.path.isdir(target):
                shutil.rmtree(target)
            else:
                os.remove(target)
        except OSError:
            pass


def _draw_groove_axis(
    image: np.ndarray,
    item: dict[str, Any],
    color: tuple[int, int, int],
) -> None:
    bbox = _item_bbox(item)
    if bbox is None:
        return
    _, _, w, h = bbox
    cx, cy = _item_center(item)
    angle = float(item.get("angle_deg", 0.0))
    length = float(item.get("length_px", max(w, h)))
    rad = np.deg2rad(angle)
    dx = np.cos(rad) * length / 2.0
    dy = np.sin(rad) * length / 2.0
    p1 = (int(round(cx - dx)), int(round(cy - dy)))
    p2 = (int(round(cx + dx)), int(round(cy + dy)))
    cv2.line(image, p1, p2, color, 1, cv2.LINE_AA)


def _seed_label(item: dict[str, Any]) -> str:
    label = f"#{item.get('index', '?')}"
    if item.get("groove") is not None:
        label += f" g={item.get('groove')}"
    if item.get("groove_score") is not None:
        try:
            label += f" ({float(item['groove_score']):.1f})"
        except (TypeError, ValueError):
            pass
    return label


def _montage_2x2(
    tiles: list[np.ndarray],
    labels: list[str],
) -> np.ndarray:
    """Compose up to four groove-analysis images into a labelled 2x2 grid."""
    if not tiles:
        return np.zeros((10, 10, 3), dtype=np.uint8)
    tile_h = max(int(t.shape[0]) for t in tiles)
    tile_w = max(int(t.shape[1]) for t in tiles)
    header = 22
    cell_h, cell_w = tile_h + header, tile_w
    canvas = np.zeros((cell_h * 2, cell_w * 2, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles[:4]):
        row, col = divmod(index, 2)
        y0 = row * cell_h + header + (tile_h - int(tile.shape[0])) // 2
        x0 = col * cell_w + (tile_w - int(tile.shape[1])) // 2
        if tile.ndim == 2:
            tile_bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        else:
            tile_bgr = tile
        canvas[y0:y0 + int(tile.shape[0]), x0:x0 + int(tile.shape[1])] = tile_bgr
        label = labels[index] if index < len(labels) else ""
        if label:
            cv2.putText(
                canvas, label, (col * cell_w + 4, row * cell_h + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA,
            )
    return canvas


def save_processing_stages(
    img_bgr: np.ndarray,
    params: dict[str, Any],
    result: dict[str, Any],
    out_dir: str,
    source_name: str,
    *,
    margin: int = STAGE_MARGIN_PX,
    rng: random.Random | None = None,
) -> dict[str, Any] | None:
    """Save all intermediate stages for a random 2x2 seed block.

    Returns a summary with the output directory and the chosen region, or
    ``None`` when there is nothing to save.
    """
    if img_bgr is None:
        return None
    items = [it for it in (result.get("items") or []) if _item_bbox(it) is not None]
    chosen = choose_random_2x2(items, img_bgr.shape, margin=margin, rng=rng)
    if chosen is None:
        return None
    region, block_items = chosen
    x0, y0, x1, y1 = region

    stage_dir = os.path.join(out_dir, "stages", sanitize_filename(source_name))
    os.makedirs(stage_dir, exist_ok=True)
    _clear_stage_dir(stage_dir)

    saved: list[str] = []

    def crop(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image[y0:y1, x0:x1]
        return image[y0:y1, x0:x1].copy()

    def save(name: str, image: np.ndarray) -> None:
        path = os.path.join(stage_dir, f"{name}.png")
        if imwrite_unicode(path, crop(image)):
            saved.append(os.path.basename(path))

    # Full-image context: where the random 2x2 block is located.
    context = img_bgr.copy()
    cv2.rectangle(context, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 3, cv2.LINE_AA)
    context_name = "00_full_input_with_region.jpg"
    if imwrite_unicode(
        os.path.join(stage_dir, context_name), context,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
    ):
        saved.append(context_name)
    del context

    # --- Main segmentation pipeline -------------------------------------
    save("01_input_2x2", img_bgr)

    gray = to_gray(img_bgr, normalize=True)
    save("02_gray", gray)

    gray_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    save("03_clahe", gray_clahe)
    del gray

    def mask_stage(name: str, image: np.ndarray) -> None:
        save(_MASK_STAGE_NAMES.get(name, name), image)

    mask = make_mask(gray_clahe, params, stage_cb=mask_stage)
    del gray_clahe

    min_area = max(1, int(params.get("min_area", 1)))
    clean = remove_small_components(mask, max(20, min_area // 4))
    save("09_mask_components", clean)
    del mask

    filled = fill_external_contours(clean, max(20, min_area // 4))
    save("10_mask_filled", filled)
    del clean

    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    del filled
    all_contours = img_bgr.copy()
    cv2.drawContours(all_contours, contours, -1, (0, 255, 0), 1, cv2.LINE_AA)
    save("11_all_contours", all_contours)
    del all_contours

    accepted = img_bgr.copy()
    for item in items:
        contour = item.get("contour")
        if contour is not None:
            cv2.drawContours(accepted, [contour], -1, (0, 255, 255), 1, cv2.LINE_AA)
    save("12_accepted_contours", accepted)
    del accepted

    # --- Groove search pipeline ------------------------------------------
    groove_dir = os.path.join(stage_dir, "groove")
    os.makedirs(groove_dir, exist_ok=True)
    groove_files: dict[str, list[str]] = {}
    groove_info: list[dict[str, Any]] = []
    analysis_tiles: list[np.ndarray] = []
    analysis_labels: list[str] = []
    for slot, item in enumerate(block_items, 1):
        captured: dict[str, np.ndarray] = {}
        # No angle hint here: process_image also scores the groove from the
        # mask's principal axis, so this reproduces the stored groove_score.
        score = groove_score(
            img_bgr,
            item.get("contour"),
            stage_cb=lambda name, image, captured=captured: captured.__setitem__(name, image),
        )
        seed_dir = os.path.join(groove_dir, f"seed_{slot:02d}")
        os.makedirs(seed_dir, exist_ok=True)
        written: list[str] = []
        for name, image in captured.items():
            path = os.path.join(seed_dir, f"{name}.png")
            if imwrite_unicode(path, image):
                written.append(os.path.basename(path))
        groove_files[f"seed_{slot:02d}"] = written
        groove_info.append({
            "slot": slot,
            "index": item.get("index"),
            "score": None if score is None else round(float(score), 3),
            "has_groove": item.get("groove"),
        })
        tile = captured.get("06_analysis")
        if tile is None:
            tile = captured.get("04_rotated_gray")
        if tile is None:
            tile = captured.get("01_crop")
        if tile is not None:
            analysis_tiles.append(tile)
            score_text = "" if score is None else f" s={float(score):.1f}"
            analysis_labels.append(f"#{item.get('index', '?')}{score_text}")

    groove_montage = ""
    if analysis_tiles:
        groove_montage = os.path.join("groove", "2x2_analysis_montage.png")
        if not imwrite_unicode(
            os.path.join(stage_dir, groove_montage),
            _montage_2x2(analysis_tiles, analysis_labels),
        ):
            groove_montage = ""

    groove_vis = img_bgr.copy()
    for k, item in enumerate(block_items):
        color = _BLOCK_COLORS[k % len(_BLOCK_COLORS)]
        contour = item.get("contour")
        if contour is not None:
            cv2.drawContours(groove_vis, [contour], -1, color, 1, cv2.LINE_AA)
        _draw_groove_axis(groove_vis, item, color)
        bbox = _item_bbox(item)
        if bbox is not None:
            cv2.putText(
                groove_vis, _seed_label(item), (bbox[0], max(12, bbox[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA,
            )
    save("13_groove_2x2", groove_vis)
    del groove_vis

    # --- Final stage: detected boundaries on the 2x2 crop ----------------
    final = img_bgr.copy()
    selected_ids = {id(item) for item in block_items}
    for item in _items_in_region(items, region):
        contour = item.get("contour")
        if contour is None or id(item) in selected_ids:
            continue
        cv2.drawContours(final, [contour], -1, (0, 255, 0), 1, cv2.LINE_AA)
    for k, item in enumerate(block_items):
        color = _BLOCK_COLORS[k % len(_BLOCK_COLORS)]
        contour = item.get("contour")
        if contour is not None:
            cv2.drawContours(final, [contour], -1, color, 2, cv2.LINE_AA)
        bbox = _item_bbox(item)
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(final, (x, y), (x + w, y + h), color, 1)
            cv2.putText(
                final, f"#{item.get('index', '?')}", (x, max(12, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
    save("14_boundaries_final", final)
    del final

    metadata = {
        "source": source_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image_size": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
        "margin": int(margin),
        "region": [int(v) for v in region],
        "region_size": [int(x1 - x0), int(y1 - y0)],
        "seeds": [
            {
                "index": item.get("index"),
                "bbox": list(_item_bbox(item) or ()),
                "center": [round(v, 2) for v in _item_center(item)],
                "groove": item.get("groove"),
                "groove_score": item.get("groove_score"),
            }
            for item in block_items
        ],
        "groove_stages": groove_files,
        "groove_scores": groove_info,
        "groove_montage": groove_montage,
        "files": saved,
    }
    with open(os.path.join(stage_dir, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    return {
        "dir": stage_dir,
        "region": region,
        "seed_indices": [item.get("index") for item in block_items],
        "files": saved,
    }
