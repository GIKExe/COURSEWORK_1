"""Base-analysis figures (all from report/data CSVs and out/base crops)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIGURES, ROOT, setup_matplotlib  # noqa: E402

plt = setup_matplotlib()

PHOTO_ORDER = ["1_1", "1_2", "1_3", "2_1", "2_1p", "2_2", "2_2p", "2_3p"]


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"))
    plt.close(fig)


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, name))


def fig_detection() -> None:
    src = os.path.join(ROOT, "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from core.io_utils import imread_unicode
    from core.params import get_default_params
    from core.segmentation import process_image

    img = imread_unicode(os.path.join(ROOT, "images", "1_1.jpg"))
    res = process_image(img, get_default_params())
    annotated = res["annotated"]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.imshow(annotated[:, :, ::-1])
    ax.set_axis_off()
    ax.set_title(f"Сегментация фото 1.1: найдено {len(res['items'])} объектов")
    fig.tight_layout()
    save(fig, "fig_detection")


def fig_agreement() -> None:
    seed = load("dataset_seed.csv")
    seed = seed[seed.seed_id != 275]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    for ax, pcol, mcol, title in [
            (axes[0], "length_mm", "man_length_mm", "Длина"),
            (axes[1], "width_mm", "man_width_mm", "Ширина")]:
        x, y = seed[mcol].to_numpy(float), seed[pcol].to_numpy(float)
        ax.scatter(x, y, s=11, alpha=0.55, color="#4C72B0", edgecolors="none")
        lo = min(x.min(), y.min()) - 0.3
        hi = max(x.max(), y.max()) + 0.3
        ax.plot([lo, hi], [lo, hi], "--", color="0.3", lw=1.1)
        d = y - x
        ax.set_title(f"{title}: смещение {d.mean():+.3f} мм, MAE {np.abs(d).mean():.3f} мм")
        ax.set_xlabel("Штангенциркуль, мм")
        ax.set_ylabel("Программа, мм")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "fig_agreement")


def fig_bland_altman() -> None:
    seed = load("dataset_seed.csv")
    seed = seed[seed.seed_id != 275]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, pcol, mcol, title in [
            (axes[0], "length_mm", "man_length_mm", "Длина"),
            (axes[1], "width_mm", "man_width_mm", "Ширина")]:
        x, y = seed[mcol].to_numpy(float), seed[pcol].to_numpy(float)
        mean = (x + y) / 2
        diff = y - x
        ax.scatter(mean, diff, s=11, alpha=0.55, color="#4C72B0", edgecolors="none")
        b, sd = diff.mean(), diff.std(ddof=1)
        ax.axhline(b, color="#C44E52", lw=1.3)
        ax.axhline(b + 1.96 * sd, color="#C44E52", ls="--", lw=1.0)
        ax.axhline(b - 1.96 * sd, color="#C44E52", ls="--", lw=1.0)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_title(f"{title}: {b:+.3f} [{b - 1.96 * sd:+.3f}; {b + 1.96 * sd:+.3f}]")
        ax.set_xlabel("Среднее методов, мм")
        ax.set_ylabel("Программа − штангенциркуль, мм")
    fig.tight_layout()
    save(fig, "fig_bland_altman")


def fig_photo_bias() -> None:
    pp = load("agreement_per_photo.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharex=True)
    x = np.arange(len(PHOTO_ORDER))
    for ax, par, title in [(axes[0], "length", "Длина"), (axes[1], "width", "Ширина")]:
        sub = pp[pp.parameter == par].set_index("photo").reindex(PHOTO_ORDER)
        colors = ["#C44E52" if p.endswith("p") else "#55A868" for p in PHOTO_ORDER]
        ax.bar(x - 0.2, sub["bias"], width=0.4, color=colors, alpha=0.9, label="смещение")
        ax.plot(x + 0.2, sub["mae"], "o", color="k", ms=4, label="MAE")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(PHOTO_ORDER, rotation=35, ha="right")
        ax.set_ylabel("мм")
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_photo_bias")


def fig_repeatability() -> None:
    rep = load("repeatability_seed.csv")
    seed = load("dataset_seed.csv")
    flip = load("flip_effect.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax = axes[0]
    ax.hist(rep["length_sd"], bins=40, color="#4C72B0", alpha=0.8, label="длина")
    ax.hist(rep["width_sd"], bins=40, color="#55A868", alpha=0.6, label="ширина")
    ax.axvline(seed["length_mm"].std(ddof=1), color="#4C72B0", ls="--", lw=1.3)
    ax.axvline(seed["width_mm"].std(ddof=1), color="#55A868", ls="--", lw=1.3)
    ax.set_xlabel("Внутризерновое SD по 8 фото, мм")
    ax.set_ylabel("Число зёрен")
    ax.set_title("Повторяемость: SD внутри зерна")
    ax.legend(fontsize=8)
    ax = axes[1]
    data = load("errors_per_observation.csv")
    pairs = [data[~data.is_p.astype(bool)]["length_mm"], data[data.is_p.astype(bool)]["length_mm"]]
    bp = ax.boxplot(pairs, tick_labels=["желобком\nвниз", "желобком\nвверх"],
                    patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], ["#55A868", "#C44E52"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax.set_ylabel("Длина, мм")
    ax.set_title("Эффект переворота зерна")
    fig.tight_layout()
    save(fig, "fig_repeatability")


def fig_groove() -> None:
    gs = load("groove_scores.csv")
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    bins = np.linspace(0, 40, 41)
    ax.hist(gs[~gs.is_p.astype(bool)]["groove_score"], bins=bins, density=True,
            color="#55A868", alpha=0.55, label="желобком вниз (GT = 0)")
    ax.hist(gs[gs.is_p.astype(bool)]["groove_score"], bins=bins, density=True,
            color="#C44E52", alpha=0.55, label="желобком вверх (GT = 1)")
    ax.axvline(11.0, color="k", ls="--", lw=1.2, label="порог 11,0")
    ax.set_xlabel("Оценка детектора желобка")
    ax.set_ylabel("Плотность")
    ax.set_title("Распределение оценки желобка")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "fig_groove")


def fig_status() -> None:
    err = load("errors_per_observation.csv")
    pf = load("photo_focus.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax = axes[0]
    order = ["focused", "transition", "blurry"]
    data = [err[err.status == s]["d_length"].abs().dropna() for s in order]
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, widths=0.55)
    for patch, color in zip(bp["boxes"], ["#55A868", "#DD8452", "#C44E52"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("$|\\Delta L|$, мм")
    ax.set_title("Ошибка по статусам программы")
    ax = axes[1]
    ax.scatter(pf["laplacian_var"], pf["mae_L"], s=38, color="#4C72B0")
    for r in pf.itertuples():
        ax.annotate(r.photo, (r.laplacian_var, r.mae_L), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("Дисперсия лапласиана (резкость)")
    ax.set_ylabel("MAE длины, мм")
    ax.set_title("Резкость фото и ошибка")
    fig.tight_layout()
    save(fig, "fig_status")


def fig_grid() -> None:
    g = load("grid_error.csv")
    grid = g.pivot(index="grid_row", columns="grid_col", values="abs_dL")
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    im = ax.imshow(grid.to_numpy(), cmap="viridis", aspect="auto", origin="upper")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("$|\\Delta L|$, мм")
    ax.set_xlabel("Столбец сетки")
    ax.set_ylabel("Ряд сетки")
    ax.set_title("Средняя абсолютная ошибка длины по сетке 13×25")
    fig.tight_layout()
    save(fig, "fig_grid")


def fig_calibration() -> None:
    bl = load("dataset_base_long.csv")
    pp = load("agreement_per_photo.csv")
    cal = bl.groupby("photo").agg(mm_per_px=("mm_per_px", "first"),
                                  edge=("edge_width_px", "mean")).reset_index()
    bias = pp[pp.parameter == "length"][["photo", "bias"]]
    m = cal.merge(bias, on="photo")
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    ax.scatter(m["mm_per_px"], m["bias"], s=46, color="#4C72B0")
    for r in m.itertuples():
        ax.annotate(r.photo, (r.mm_per_px, r.bias), fontsize=8, xytext=(4, 3),
                    textcoords="offset points")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xlabel("Калибровка, мм/px")
    ax.set_ylabel("Смещение длины, мм")
    ax.set_title("Масштаб фото и смещение замера")
    fig.tight_layout()
    save(fig, "fig_calibration")


def fig_worst() -> None:
    err = load("errors_per_observation.csv")
    worst = err.reindex(err["d_length"].abs().sort_values(ascending=False).index).head(6)
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.4))
    for ax, r in zip(axes.ravel(), worst.itertuples()):
        path = os.path.join(ROOT, "out", "base", f"{r.photo}_{r.seed_id:03d}.jpg")
        if os.path.isfile(path):
            from matplotlib.image import imread
            ax.imshow(imread(path))
        ax.set_axis_off()
        ax.set_title(f"№{r.seed_id} ({r.photo}): {r.length_mm:.2f} vs {r.man_length_mm:.2f} мм",
                     fontsize=8)
    fig.suptitle("Худшие расхождения по длине: кропы зёрен", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_worst")


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(9.4, 3.6))
    ax.set_axis_off()
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    box = dict(boxstyle="round,pad=0.26", facecolor="#EAF0F7", edgecolor="#4C72B0", lw=1.0)
    txt = dict(ha="center", va="center", fontsize=10.5)
    top = [
        "8 фото\n325 зёрен", "Калибровка\nмм/px", "Сегментация", "Фильтры\nкандидатов",
        "Хорды,\nугол", "Статус,\nжелобок", "CSV,\nкроп",
    ]
    xs = [0.95 + i * 1.68 for i in range(len(top))]
    top_texts = [ax.text(x, 2.45, label, bbox=box, **txt) for x, label in zip(xs, top)]
    ax.text(0.1, 3.22, "Пакетный режим: целое фото", fontsize=12, fontweight="bold")

    bot = [
        "Кроп\nбез линейки", "11 вариантов:\nповорот, фон,\nJPEG",
        "Тот же\nизмеритель", "мм/px\nфото", "$\\Delta$ к базе",
    ]
    xs2 = [1.15 + i * 2.42 for i in range(len(bot))]
    bot_texts = [ax.text(x, 0.86, label, bbox=box, **txt) for x, label in zip(xs2, bot)]
    ax.text(0.1, 1.62, "Аугментация: кропы из выхода пакетного режима", fontsize=12,
            fontweight="bold")

    # Draw arrows exactly between the rendered boxes (their widths differ).
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for texts, y in ((top_texts, 2.45), (bot_texts, 0.86)):
        boxes = [t.get_window_extent(fig.canvas.get_renderer()).transformed(inv) for t in texts]
        for left, right in zip(boxes[:-1], boxes[1:]):
            x1, x2 = left.x1 + 0.04, right.x0 - 0.04
            if x2 > x1:
                ax.annotate("", xy=(x2, y), xytext=(x1, y),
                            arrowprops=dict(arrowstyle="->", lw=1.2, color="0.3"))
    fig.tight_layout()
    save(fig, "fig_pipeline_scheme")


def main() -> None:
    fig_pipeline()
    fig_detection()
    fig_agreement()
    fig_bland_altman()
    fig_photo_bias()
    fig_repeatability()
    fig_groove()
    fig_status()
    fig_grid()
    fig_calibration()
    fig_worst()
    print("base figures written")


if __name__ == "__main__":
    main()
