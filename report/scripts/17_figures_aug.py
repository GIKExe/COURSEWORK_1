"""Figures for the augmentation-robustness section."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIGURES, ROOT, setup_matplotlib  # noqa: E402

plt = setup_matplotlib()


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"))
    plt.close(fig)


def fig_failures(aug: pd.DataFrame) -> None:
    """Base crop vs the augmented variant with the largest length error."""
    worst = aug.reindex(aug["d_length"].abs().sort_values(ascending=False).index).head(4)
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 5.2))
    for j, r in enumerate(worst.itertuples()):
        base_path = os.path.join(ROOT, "out", "base", f"{r.photo}_{r.seed_id:03d}.jpg")
        aug_path = os.path.join(ROOT, "out", "aug", f"{r.stem}.jpg")
        for i, path in enumerate((base_path, aug_path)):
            ax = axes[i, j]
            if os.path.isfile(path):
                ax.imshow(plt.imread(path))
            ax.set_axis_off()
        axes[0, j].set_title(f"№{r.seed_id} ({r.photo}), базовый", fontsize=8)
        axes[1, j].set_title(f"$\\Delta L$ = {r.d_length:+.2f} мм, "
                             f"{r.rot_angle_deg:.0f}°, flip={int(bool(r.flip_h))}",
                             fontsize=8)
    axes[0, 0].text(-0.05, 0.5, "база", transform=axes[0, 0].transAxes,
                    rotation=90, va="center", ha="right", fontsize=9)
    axes[1, 0].text(-0.05, 0.5, "аугм.", transform=axes[1, 0].transAxes,
                    rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle("Худшие варианты аугментации по длине: что захватывает контур", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_aug_failures")


def main() -> None:
    aug = pd.read_csv(os.path.join(DATA, "aug_measured.csv"))
    stab = pd.read_csv(os.path.join(DATA, "aug_seed_stability.csv"))
    seed = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
    edge = pd.read_csv(os.path.join(DATA, "aug_edge_effect.csv")).iloc[0]

    # 1. error distributions -------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, col, title, unit in [(axes[0], "d_length", "Длина", "мм"),
                                 (axes[1], "d_width", "Ширина", "мм")]:
        d = aug[col].to_numpy(float)
        inside = d[np.abs(d) <= 1.0]
        ax.hist(inside, bins=60, range=(-1, 1), color="#4C72B0", alpha=0.85)
        n_out = int((np.abs(d) > 1.0).sum())
        ax.set_title(f"{title}: отклонение от базового замера")
        ax.set_xlabel(f"$\\Delta$ = аугмент. − базовый, {unit}")
        ax.set_ylabel("Число наблюдений")
        ax.text(0.02, 0.95, f"вне ±1 мм: {n_out} ({100 * n_out / len(d):.1f} %)",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    fig.tight_layout()
    save(fig, "fig_aug_error_hist")

    # 2. augmented mean vs base per seed -------------------------------------
    per_seed = stab.groupby("seed_id").agg(
        aug_length=("mean_length", "mean"), aug_width=("mean_width", "mean")).reset_index()
    m = per_seed.merge(seed[["seed_id", "length_mm", "width_mm"]], on="seed_id")
    m = m[m.seed_id != 275]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, a_col, b_col, title in [
            (axes[0], "aug_length", "length_mm", "Длина"),
            (axes[1], "aug_width", "width_mm", "Ширина")]:
        ax.scatter(m[b_col], m[a_col], s=9, alpha=0.55, color="#4C72B0", edgecolors="none")
        lo = min(m[b_col].min(), m[a_col].min()) - 0.3
        hi = max(m[b_col].max(), m[a_col].max()) + 0.3
        ax.plot([lo, hi], [lo, hi], "--", color="0.35", lw=1)
        r = np.corrcoef(m[b_col], m[a_col])[0, 1]
        mae = float(np.mean(np.abs(m[a_col] - m[b_col])))
        ax.set_xlabel(f"Базовый замер, мм")
        ax.set_ylabel(f"Среднее по 11 аугментациям, мм")
        ax.set_title(f"{title}: r = {r:.3f}, MAE = {mae:.3f} мм")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "fig_aug_vs_base")

    # 3. within-seed SD vs between-seed SD ----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for ax, col, title, base_col in [
            (axes[0], "sd_length", "Длина", "length_mm"),
            (axes[1], "sd_width", "Ширина", "width_mm")]:
        sd = stab[col].dropna()
        ax.hist(sd, bins=50, color="#55A868", alpha=0.85)
        ax.axvline(seed[base_col].std(ddof=1), color="#C44E52", ls="--", lw=1.6,
                   label=f"межсемянной SD (база) {seed[base_col].std(ddof=1):.3f}")
        ax.axvline(float(sd.median()), color="k", ls=":", lw=1.4,
                   label=f"медиана внутрисем. SD {sd.median():.3f}")
        ax.set_title(f"{title}: разброс по вариантам")
        ax.set_xlabel("SD по 11 вариантам, мм")
        ax.set_ylabel("Число семян")
        ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_aug_within_sd")

    # 4. edge-width mechanism ------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    sub = aug[(aug.d_length.abs() <= 1.0) & aug.d_edge_px.notna()]
    hb = ax.hexbin(sub["d_edge_px"], sub["d_length"], gridsize=40, cmap="viridis", mincnt=1)
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("Число наблюдений")
    ax.set_xlabel("Прирост $edge\\_width$ после аугментации, px")
    ax.set_ylabel("$\\Delta L$, мм")
    ax.set_title(f"Связь утолщения границы и укорочения длины\n"
                 f"$\\rho$ = {edge['spearman_d_edge_d_length']:.2f}")
    ax.set_xlim(-1, 6)
    fig.tight_layout()
    save(fig, "fig_aug_edge")

    # 5. rotation bins -------------------------------------------------------
    rot = pd.read_csv(os.path.join(DATA, "aug_by_rotation.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    x = np.arange(len(rot))
    ax.errorbar(x - 0.08, rot["mae_length"], yerr=None, fmt="o", color="#4C72B0", label="MAE длины")
    ax.errorbar(x + 0.08, rot["mae_width"], fmt="s", color="#C44E52", label="MAE ширины")
    ax.set_xticks(x)
    ax.set_xticklabels(rot["rot_bin"], rotation=30, ha="right")
    ax.set_ylabel("MAE, мм")
    ax.set_xlabel("Интервал угла поворота, °")
    ax.set_title("Ошибка по интервалам угла (без грубых сбоев)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, "fig_aug_rotation")

    fig_failures(aug)

    print("augmentation figures written")


if __name__ == "__main__":
    main()
