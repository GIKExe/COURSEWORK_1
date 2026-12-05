#!/usr/bin/env python3
"""Собирает изображения этапов обработки в сетку 4x2 со стрелками и подписями.

Раскладка "змейкой":
    1 -> 2 -> 3 -> 4
                    ╮
    8 <- 7 <- 6 <- 5

Горизонтальные стрелки подстраиваются под самую длинную подпись,
а переход между строками рисуется дугой окружности справа от блоков.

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
    (5, 6, "Контур"),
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


def text_width(font: ImageFont.ImageFont, text: str) -> int:
    left, _, right, _ = font.getbbox(text)
    return right - left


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
    ratio = min(box / image.width, box / image.height)
    size = (round(image.width * ratio), round(image.height * ratio))
    return image.resize(size, Image.Resampling.LANCZOS)


def draw_arrow_head(
    draw: ImageDraw.ImageDraw,
    tip: tuple[float, float],
    direction: tuple[float, float],
    head_length: int,
    head_width: int,
) -> None:
    """Рисует закрашенный наконечник стрелки с остриём в tip."""
    ux, uy = direction
    base = (tip[0] - ux * head_length, tip[1] - uy * head_length)
    px, py = -uy, ux
    half = head_width / 2
    draw.polygon(
        [
            tip,
            (base[0] + px * half, base[1] + py * half),
            (base[0] - px * half, base[1] - py * half),
        ],
        fill=INK,
    )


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
    draw_arrow_head(draw, end, (ux, uy), head_length, head_width)


def draw_arc_arrow(
    draw: ImageDraw.ImageDraw,
    source_box: tuple[int, int, int, int],
    target_box: tuple[int, int, int, int],
    label: str,
    font: ImageFont.ImageFont,
    scale: int,
    inset: int,
    width: int,
    head_length: int,
    head_width: int,
) -> None:
    """Соединяет блоки дугой окружности справа, с наконечником у цели."""
    _, sy0, sx1, sy1 = source_box
    _, ty0, tx1, ty1 = target_box

    # Дуга всегда идёт по правой стороне блоков.
    x = max(sx1, tx1)
    if ty0 >= sy1:  # цель ниже источника
        start_y = sy1 - inset
        end_y = ty0 + inset
    else:  # цель выше источника
        start_y = sy0 + inset
        end_y = ty1 - inset

    radius = abs(end_y - start_y) / 2
    center_y = (start_y + end_y) / 2
    # Правая половина окружности: сверху вниз через точку 3 часов.
    draw.arc(
        [x - radius, center_y - radius, x + radius, center_y + radius],
        start=-90,
        end=90,
        fill=INK,
        width=width,
    )
    # В конечной точке дуги касательная горизонтальна — остриё смотрит в блок.
    draw_arrow_head(draw, (x, end_y), (-1, 0), head_length, head_width)
    draw.text(
        (x + radius + 10 * scale, center_y),
        label,
        font=font,
        fill=INK,
        anchor="lm",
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
    gap: int | None = None,
    margin: int = 20,
    font_size: int = 21,
    vertical_gap: int = 80,
    show_numbers: bool = True,
) -> Image.Image:
    scale = 2  # суперсэмплинг для гладких линий и стрелок

    rows, cols = len(LAYOUT), max(len(row) for row in LAYOUT)
    limit = cell_size * scale
    vgap = vertical_gap * scale
    m = margin * scale

    positions = {
        number: (row, col)
        for row, numbers in enumerate(LAYOUT)
        for col, number in enumerate(numbers)
    }
    horizontal_steps = [
        (source, target, label)
        for source, target, label in STEPS
        if positions[source][0] == positions[target][0]
    ]
    vertical_steps = [
        (source, target, label)
        for source, target, label in STEPS
        if positions[source][0] != positions[target][0]
    ]

    font = load_font(font_size * scale)
    badge_font = load_font(15 * scale)

    # Загружаем изображения заранее: ширина колонок зависит от их пропорций.
    fitted: dict[int, Image.Image] = {}
    for row, numbers in enumerate(LAYOUT):
        for col, number in enumerate(numbers):
            source = images_dir / f"{number}.png"
            if not source.exists():
                raise FileNotFoundError(f"Не найдено изображение: {source}")
            fitted[number] = fit_image(load_rgb(source), limit)

    col_widths = [
        max(fitted[LAYOUT[row][col]].width for row in range(rows))
        for col in range(cols)
    ]
    row_heights = [
        max(fitted[number].height for number in numbers)
        for numbers in LAYOUT
    ]

    # Горизонтальный зазор = самая длинная подпись + небольшой запас.
    longest_label = max(
        (text_width(font, label) for _, _, label in horizontal_steps),
        default=0,
    )
    arrow_extra = 14 * scale
    arrow_pad = 6 * scale
    auto_gap = longest_label + arrow_extra + 2 * arrow_pad
    hgap = auto_gap if gap is None else max(gap * scale, auto_gap)

    # Дуга справа занимает место за пределами последней колонки.
    arc_inset = 18 * scale
    arc_radius = vgap / 2 + arc_inset
    if vertical_steps:
        arc_label_width = max(
            text_width(font, label) for _, _, label in vertical_steps
        )
        arc_space = arc_radius + 10 * scale + arc_label_width + m
    else:
        arc_space = m

    x_offsets: list[int] = []
    x = m
    for col in range(cols):
        x_offsets.append(x)
        x += col_widths[col] + hgap
    y_offsets: list[int] = []
    y = m
    for row in range(rows):
        y_offsets.append(y)
        y += row_heights[row] + vgap

    width = int(x - hgap + max(m, arc_space))
    height = int(y - vgap + m)

    canvas = Image.new("RGB", (width, height), BACKGROUND)

    # Координаты реальных (вписанных) изображений.
    boxes: dict[int, tuple[int, int, int, int]] = {}

    for row, numbers in enumerate(LAYOUT):
        for col, number in enumerate(numbers):
            image = fitted[number]
            px = x_offsets[col] + (col_widths[col] - image.width) // 2
            py = y_offsets[row] + (row_heights[row] - image.height) // 2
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

    for source, target, label in STEPS:
        srow, scol = positions[source]
        trow, tcol = positions[target]
        sx0, sy0, sx1, sy1 = boxes[source]
        tx0, ty0, tx1, ty1 = boxes[target]

        if srow == trow:
            # Центр по вертикали берём из пересечения блоков.
            cy = (max(sy0, ty0) + min(sy1, ty1)) / 2
            if tcol > scol:
                start = (sx1 + arrow_pad, cy)
                end = (tx0 - arrow_pad, cy)
            else:
                start = (sx0 - arrow_pad, cy)
                end = (tx1 + arrow_pad, cy)

            draw_arrow(draw, start, end, arrow_width, head_length, head_width)
            draw.text(
                ((start[0] + end[0]) / 2, cy - 10 * scale),
                label,
                font=font,
                fill=INK,
                anchor="mb",
            )
        else:
            draw_arc_arrow(
                draw,
                boxes[source],
                boxes[target],
                label,
                font,
                scale,
                arc_inset,
                arrow_width,
                head_length,
                head_width,
            )

    canvas = canvas.resize(
        (round(width / scale), round(height / scale)),
        Image.Resampling.LANCZOS,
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
        "--gap",
        type=int,
        default=None,
        help="Минимальный горизонтальный зазор, px (по умолчанию — под самую длинную подпись)",
    )
    parser.add_argument(
        "--vertical-gap", type=int, default=80, help="Вертикальный зазор, px"
    )
    parser.add_argument(
        "--margin", type=int, default=20, help="Поле вокруг сетки, px"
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
        margin=args.margin,
        vertical_gap=args.vertical_gap,
        font_size=args.font_size,
        show_numbers=not args.no_numbers,
    )
    print(f"Готово: {args.output} ({result.width}x{result.height})")


if __name__ == "__main__":
    main()
