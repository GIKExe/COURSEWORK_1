#!/usr/bin/env python3
"""Собирает изображения этапов обработки в сетку 4x2 со стрелками и подписями.

Раскладка "змейкой":
    1 -> 2 -> 3 -> 4
                    |
    8 <- 7 <- 6 <- 5

Использование:
    .venv\\Scripts\\python.exe research\\make_grid.py
    .venv\\Scripts\\python.exe research\\make_grid.py --size 300 --gap 140
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Порядок изображений в сетке (строка за строкой).
LAYOUT = [
    [1, 2, 3, 4],
    [8, 7, 6, 5],
]

# (откуда, куда, подпись над стрелкой)
STEPS = [
    (1, 2, "GRAY"),
    (2, 3, "CLAHE"),
    (3, 4, "BLUR"),
    (4, 5, "OTSU"),
    (5, 6, "Граница"),
    (6, 7, "Хорды"),
    (7, 8, "Рамка"),
]

BACKGROUND = (255, 255, 255)
INK = (32, 32, 32)
MUTED = (90, 90, 90)

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


def load_rgb(path: Path) -> Image.Image:
    """Открывает изображение и убирает прозрачность на белом фоне."""
    image = Image.open(path)
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, BACKGROUND + (255,))
        canvas.alpha_composite(rgba)
        image = canvas.convert("RGB")
    else:
        image = image.convert("RGB")
    return image


def fit_image(image: Image.Image, box: int) -> Image.Image:
    """Вписывает изображение в квадрат box x box с сохранением пропорций."""
    image = image.copy()
    image.thumbnail((box, box), Image.Resampling.LANCZOS)
    return image


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    width: int,
    head_length: int,
    head_width: int,
) -> None:
    """Рисует прямую стрелку с закрашенным наконечником."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = (dx * dx + dy * dy) ** 0.5
    if length == 0:
        return
    ux, uy = dx / length, dy / length

    base = (end[0] - ux * head_length, end[1] - uy * head_length)
    draw.line([start, base], fill=INK, width=width)

    px, py = -uy, ux
    half = head_width / 2
    draw.polygon(
        [
            end,
            (base[0] + px * half, base[1] + py * half),
            (base[0] - px * half, base[1] - py * half),
        ],
        fill=INK,
    )


def draw_number_badge(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    number: int,
    font: ImageFont.ImageFont,
    scale: int,
) -> None:
    """Небольшой номер этапа в левом верхнем углу изображения."""
    x, y = xy
    pad_x, pad_y = 7 * scale, 3 * scale
    left, top, right, bottom = draw.textbbox((0, 0), str(number), font=font)
    w = right - left
    h = bottom - top
    box = [
        x,
        y,
        x + w + 2 * pad_x,
        y + h + 2 * pad_y,
    ]
    draw.rounded_rectangle(box, radius=5 * scale, fill=(255, 255, 255))
    draw.text(
        (x + pad_x - left, y + pad_y - top),
        str(number),
        font=font,
        fill=INK,
    )


def build_grid(
    images_dir: Path,
    output: Path,
    cell_size: int = 260,
    gap: int = 120,
    margin: int = 36,
    font_size: int = 21,
    vertical_gap: int = 80,
    show_numbers: bool = True,
) -> Image.Image:
    scale = 2  # суперсэмплинг для гладких линий и стрелок

    rows, cols = len(LAYOUT), max(len(row) for row in LAYOUT)
    cell = cell_size * scale
    hgap = gap * scale
    vgap = vertical_gap * scale
    m = margin * scale

    width = 2 * m + cols * cell + (cols - 1) * hgap
    height = 2 * m + rows * cell + (rows - 1) * vgap

    canvas = Image.new("RGB", (width, height), BACKGROUND)

    font = load_font(font_size * scale)
    badge_font = load_font(15 * scale)

    # Координаты ячеек и реальных (вписанных) изображений.
    cells: dict[int, tuple[int, int]] = {}
    boxes: dict[int, tuple[int, int, int, int]] = {}

    for row, numbers in enumerate(LAYOUT):
        for col, number in enumerate(numbers):
            x = m + col * (cell + hgap)
            y = m + row * (cell + vgap)
            cells[number] = (x, y)

            source = images_dir / f"{number}.png"
            if not source.exists():
                raise FileNotFoundError(f"Не найдено изображение: {source}")

            image = fit_image(load_rgb(source), cell)
            px = x + (cell - image.width) // 2
            py = y + (cell - image.height) // 2
            canvas.paste(image, (px, py))
            boxes[number] = (px, py, px + image.width, py + image.height)

            if show_numbers:
                draw_number_badge(
                    ImageDraw.Draw(canvas),
                    (px + 9 * scale, py + 9 * scale),
                    number,
                    badge_font,
                    scale,
                )

    draw = ImageDraw.Draw(canvas)
    arrow_width = 3 * scale
    head_length = 13 * scale
    head_width = 13 * scale
    pad = 13 * scale

    for source, target, label in STEPS:
        sx0, sy0, sx1, sy1 = boxes[source]
        tx0, ty0, tx1, ty1 = boxes[target]

        source_cx = (sx0 + sx1) / 2
        source_cy = (sy0 + sy1) / 2
        target_cx = (tx0 + tx1) / 2
        target_cy = (ty0 + ty1) / 2

        horizontal = abs(target_cx - source_cx) > abs(target_cy - source_cy)
        if horizontal:
            if target_cx > source_cx:
                start = (sx1 + pad, (source_cy + target_cy) / 2)
                end = (tx0 - pad, start[1])
            else:
                start = (sx0 - pad, (source_cy + target_cy) / 2)
                end = (tx1 + pad, start[1])

            draw_arrow(draw, start, end, arrow_width, head_length, head_width)
            draw.text(
                ((start[0] + end[0]) / 2, start[1] - 10 * scale),
                label,
                font=font,
                fill=INK,
                anchor="mb",
            )
        else:
            if target_cy > source_cy:
                start = ((source_cx + target_cx) / 2, sy1 + pad)
                end = (start[0], ty0 - pad)
            else:
                start = ((source_cx + target_cx) / 2, sy0 - pad)
                end = (start[0], ty1 + pad)

            draw_arrow(draw, start, end, arrow_width, head_length, head_width)
            # Для вертикальной стрелки подпись ставим справа от неё.
            draw.text(
                (start[0] + 12 * scale, (start[1] + end[1]) / 2),
                label,
                font=font,
                fill=INK,
                anchor="lm",
            )

    canvas = canvas.resize(
        (width // scale, height // scale), Image.Resampling.LANCZOS
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return canvas


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Собирает этапы обработки в сетку 4x2 со стрелками."
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=base / "images",
        help="Папка с изображениями 1.png ... 8.png",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=base / "stages_grid.png",
        help="Путь к итоговому изображению",
    )
    parser.add_argument(
        "--size", type=int, default=260, help="Размер ячейки изображения, px"
    )
    parser.add_argument(
        "--gap", type=int, default=120, help="Горизонтальный зазор, px"
    )
    parser.add_argument(
        "--vertical-gap", type=int, default=80, help="Вертикальный зазор, px"
    )
    parser.add_argument(
        "--font-size", type=int, default=21, help="Размер подписей, px"
    )
    parser.add_argument(
        "--no-numbers",
        action="store_true",
        help="Не рисовать номера этапов на изображениях",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = build_grid(
        images_dir=args.images_dir,
        output=args.output,
        cell_size=args.size,
        gap=args.gap,
        vertical_gap=args.vertical_gap,
        font_size=args.font_size,
        show_numbers=not args.no_numbers,
    )
    print(f"Готово: {args.output} ({result.width}x{result.height})")


if __name__ == "__main__":
    main()
