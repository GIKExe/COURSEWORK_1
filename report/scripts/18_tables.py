"""Generate the LaTeX tables used by the reports from the analysis CSVs.

All tables are written as ``report/tables/tab_*.tex`` so that they cannot be
confused with the stale ``tex_*.tex`` artifacts of the previous report.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, TABLES, fmt, write_table  # noqa: E402


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, name))


def pct(x: float, nd: int = 1) -> str:
    return fmt(100.0 * x, nd)


def f3(x) -> str:
    return fmt(float(x), 3)


def fp(x: float) -> str:
    if not np.isfinite(x):
        return "--"
    if x < 0.001:
        return r"$<0{,}001$"
    return fmt(float(x), 3)


def ph(name: str) -> str:
    """Escape photo names (1_1) for LaTeX text mode."""
    return str(name).replace("_", "\\_")


def main() -> None:
    # ---------------------------------------------------------- numbering
    nb = read("numbering_best.csv")
    write_table(os.path.join(TABLES, "tab_numbering.tex"),
                "Проверка соответствия нумерации: тождественный порядок обхода",
                "tab:numbering",
                ["Фото", "$r$ длины", "$r$ ширины", "MAE длины, мм", "MAE ширины, мм"],
                [[ph(r.photo), f3(r.r_length), f3(r.r_width), f3(r.mae_length), f3(r.mae_width)]
                 for r in nb.itertuples()],
                colspec="lrrrr")

    # --------------------------------------------------------- manual QC
    qc = read("manual_qc_summary.csv")
    names = {"length_mm": "Длина, мм", "width_mm": "Ширина, мм",
             "thickness_mm": "Толщина, мм", "mass_g": "Масса, г"}
    rows = []
    for r in qc.to_dict("records"):
        rows.append([names.get(r["variable"], r["variable"]), str(r["n"]), f3(r["min"]),
                     f3(r["median"]), f3(r["max"]), f3(r["sd"]), str(int(r["n_out_3mad"]))])
    write_table(os.path.join(TABLES, "tab_manual_qc.tex"),
                "Ручной эталон: описательные статистики и число робастных выбросов",
                "tab:manual-qc",
                ["Переменная", "$n$", "Мин.", "Медиана", "Макс.", "SD", "Выбросов 3·MAD"],
                rows, colspec="lrrrrrr")

    # --------------------------------------------------------- agreement
    ag = read("agreement_overall.csv")
    rows = []
    for r in ag.itertuples():
        pname = "Длина" if r.parameter == "length" else "Ширина"
        agg = {"seed_mean": "среднее по 8 фото", "all_observations": "все наблюдения",
               "photo_mean": "среднее по фото"}.get(r.aggregation, r.aggregation)
        rows.append([pname, agg, str(r.n), f3(r.bias), f3(r.sd_diff), f3(r.mae), f3(r.rmse),
                     fmt(r.mape_pct, 2), f3(r.pearson), f3(r.spearman), f3(r.ccc),
                     f3(r.loa_low), f3(r.loa_high)])
    write_table(os.path.join(TABLES, "tab_agreement.tex"),
                "Согласие программы с ручным эталоном",
                "tab:agreement",
                ["Признак", "Агрегация", "$n$", "Смещение", "SD разн.", "MAE", "RMSE",
                 "MAPE, \\%", "$r$", "$\\rho$", "CCC", "Нижн. предел", "Верхн. предел"],
                rows, colspec="llrrrrrrrrrrr")

    # -------------------------------------------------------- per photo
    pp = read("agreement_per_photo.csv")
    rows = []
    for photo, grp in pp.groupby("photo", sort=True):
        L = grp[grp.parameter == "length"].iloc[0]
        W = grp[grp.parameter == "width"].iloc[0]
        rows.append([ph(photo), f3(L.bias), f3(L.mae), f3(L.pearson),
                     f3(W.bias), f3(W.mae), f3(W.pearson)])
    write_table(os.path.join(TABLES, "tab_per_photo.tex"),
                "Согласие с эталоном по фото (среднее по 325 зёрнам)",
                "tab:per-photo",
                ["Фото", "Смещ. L, мм", "MAE L, мм", "$r$ L",
                 "Смещ. W, мм", "MAE W, мм", "$r$ W"],
                rows, colspec="lrrrrrr")

    # ------------------------------------------------------------- p/flat
    bp = read("agreement_by_p.csv")
    rows = []
    for r in bp.itertuples():
        rows.append(["желобком вверх" if r.group == "p" else "желобком вниз",
                     "Длина" if r.parameter == "length" else "Ширина",
                     str(r.n), f3(r.bias), f3(r.mae), f3(r.pearson), f3(r.loa_low),
                     f3(r.loa_high)])
    write_table(os.path.join(TABLES, "tab_by_p.tex"),
                "Согласие на фото с перевёрнутыми зёрнами и на остальных",
                "tab:by-p",
                ["Группа", "Признак", "$n$", "Смещение", "MAE", "$r$", "Нижн. предел", "Верхн. предел"],
                rows, colspec="llrrrrrr")

    # -------------------------------------------------------- sensitivity
    se = read("agreement_sensitivity.csv")
    rows = [[("как есть" if r.subset == "all" else "без флагованных"),
             "Длина" if r.parameter == "length" else "Ширина",
             str(r.n), f3(r.bias), f3(r.mae), f3(r.pearson)]
            for r in se.itertuples()]
    write_table(os.path.join(TABLES, "tab_sensitivity.tex"),
                "Чувствительность результата к флагованным значениям эталона",
                "tab:sensitivity",
                ["Подвыборка", "Признак", "$n$", "Смещение, мм", "MAE, мм", "$r$"],
                rows, colspec="llrrrr")

    # ------------------------------------------------------------ groove
    gm = read("groove_metrics.csv")
    rows = []
    for r in gm.itertuples():
        rows.append(["$p$-фото" if r.group == "p" else ("не-$p$" if r.group == "flat" else "все"),
                     str(r.n), str(r.tp), str(r.fn), str(r.fp), str(r.tn),
                     pct(r.accuracy), pct(r.recall) if np.isfinite(r.recall) else "--",
                     pct(r.precision) if np.isfinite(r.precision) else "--",
                     f3(r.f1) if np.isfinite(r.f1) else "--"])
    write_table(os.path.join(TABLES, "tab_groove.tex"),
                "Детектор желобка: матрица ошибок",
                "tab:groove",
                ["Группа", "$n$", "TP", "FN", "FP", "TN", "Точность, \\%", "Полнота, \\%",
                 "Точность полож., \\%", "F1"],
                rows, colspec="lrrrrrrrrr")

    gc = read("groove_confusion.csv")
    rows = [[ph(r.photo), "да" if r.gt_p else "нет", str(r.tp), str(r.fn), str(r.fp), str(r.tn),
             pct(r.accuracy), pct(r.recall) if np.isfinite(r.recall) else "--",
             pct(r.specificity) if np.isfinite(r.specificity) else "--"]
            for r in gc.itertuples()]
    write_table(os.path.join(TABLES, "tab_groove_photo.tex"),
                "Детектор желобка по фото",
                "tab:groove-photo",
                ["Фото", "GT: $p$", "TP", "FN", "FP", "TN", "Точность, \\%", "Полнота, \\%",
                 "Специфичность, \\%"],
                rows, colspec="lrrrrrrrr")

    # ------------------------------------------------------ repeatability
    rp = read("repeatability_summary.csv")
    names = {"length": "Длина", "width": "Ширина", "area": "Площадь", "angle": "Угол"}
    rows = [[names.get(r.parameter, r.parameter), f3(r.icc),
             f"[{f3(r.icc_low)}; {f3(r.icc_high)}]", f3(r.between_var), f3(r.within_var)]
            for r in rp.itertuples()]
    write_table(os.path.join(TABLES, "tab_repeatability.tex"),
                "Повторяемость по 8 фото: ICC(2,1) с бутстреп-интервалом",
                "tab:repeatability",
                ["Признак", "ICC", "95\\% ДИ", "Межсем. дисперсия", "Внутрисем. дисперсия"],
                rows, colspec="lrrrr")

    # ------------------------------------------------------- flip effect
    fl = read("flip_effect.csv")
    names = {"L": "Длина, мм", "W": "Ширина, мм", "A": "Площадь, мм$^2$"}
    rows = [[names.get(r.parameter, r.parameter), f3(r.mean_p), f3(r.mean_flat),
             f3(r.mean_diff), f3(r.sd_diff), f3(r.cohen_dz), fp(r.wilcoxon_p)]
            for r in fl.itertuples()]
    write_table(os.path.join(TABLES, "tab_flip.tex"),
                "Эффект переворота зерна (желобком вверх против вниз)",
                "tab:flip",
                ["Признак", "Среднее $p$", "Среднее не-$p$", "Разность", "SD разн.", "$d_z$", "$p$"],
                rows, colspec="lrrrrrr")

    # ------------------------------------------------------------ photos
    pf = read("photo_focus.csv")
    rows = [[ph(r.photo), "да" if r.is_p else "нет", fmt(r.laplacian_var, 1),
             pct(r.focused_share), pct(r.blurry_share), fmt(r.edge_mean_px, 2),
             f3(r.mae_L), f3(r.mae_W)] for r in pf.itertuples()]
    write_table(os.path.join(TABLES, "tab_photos.tex"),
                "Фото: резкость, статусы и ошибка замера",
                "tab:photos",
                ["Фото", "$p$", "Дисп. лапласиана", "Резких, \\%", "Размытых, \\%",
                 "Граница, px", "MAE L, мм", "MAE W, мм"],
                rows, colspec="lrrrrrrr")

    # ------------------------------------------------------------ status
    st = read("error_by_status.csv")
    names = {"focused": "focused", "transition": "transition", "blurry": "blurry"}
    rows = [[names.get(r.status, r.status), str(r.n), fmt(r.edge_px, 2), f3(r.abs_dL),
             f3(r.bias_L), f3(r.abs_dW), f3(r.abs_dL_centered)] for r in st.itertuples()]
    write_table(os.path.join(TABLES, "tab_status.tex"),
                "Ошибка по внутренним статусам программы",
                "tab:status",
                ["Статус", "$n$", "Граница, px", "$|\\Delta L|$, мм", "Смещ. L, мм",
                 "$|\\Delta W|$, мм", "$|\\Delta L|$ центрир., мм"],
                rows, colspec="lrrrrrr")

    # ---------------------------------------------------------- position
    po = read("position_summary.csv")
    pos_label = {"inner 50%": "центр, 50\\,\\%", "outer 25%": "края, 25\\,\\%",
                 "all": "все"}
    rows = [[pos_label.get(r.subset, str(r.subset).replace("%", "\\%")), str(r.n),
             f3(r.abs_dL), f3(r.bias_dL), f3(r.abs_dW), f3(r.bias_dW)]
            for r in po.itertuples()]
    write_table(os.path.join(TABLES, "tab_position.tex"),
                "Ошибка в центре кадра и по краям",
                "tab:position",
                ["Подвыборка", "$n$", "$|\\Delta L|$", "Смещ. L", "$|\\Delta W|$", "Смещ. W"],
                rows, colspec="lrrrrr")

    # ------------------------------------------------------------- debris
    db = read("debris_impact.csv")
    debris_label = {"all observations": "все наблюдения", "flagged removed": "без кандидатов"}
    rows = [[debris_label.get(r.subset, r.subset), "Длина" if r.parameter == "length" else "Ширина", str(r.n),
             f3(r.bias), f3(r.mae), f3(r.rmse)] for r in db.itertuples()]
    write_table(os.path.join(TABLES, "tab_debris.tex"),
                "Влияние кандидатов на захват мусора",
                "tab:debris",
                ["Подвыборка", "Признак", "$n$", "Смещение", "MAE", "RMSE"],
                rows, colspec="llrrrr")

    # -------------------------------------------------------------- extra
    ex = read("extra_correlations.csv")
    rows = [[r.pair, str(r.n), f3(r.pearson), f3(r.spearman), fmt(r.slope, 2), f3(r.r2)]
            for r in ex.itertuples()]
    write_table(os.path.join(TABLES, "tab_extra.tex"),
                "Разведочные корреляции с массой и толщиной",
                "tab:extra",
                ["Пара", "$n$", "$r$", "$\\rho$", "Наклон", "$R^2$"],
                rows, colspec="lrrrrr")

    # -------------------------------------------------------- calibration
    bl = read("dataset_base_long.csv")
    cal = bl.groupby("photo").agg(mm_per_px=("mm_per_px", "first"), n=("file_index", "size"),
                                  edge=("edge_width_px", "mean")).reset_index()
    rows = [[ph(r.photo), fmt(r.mm_per_px, 5), str(r.n), fmt(r.edge, 2)] for r in cal.itertuples()]
    write_table(os.path.join(TABLES, "tab_calibration.tex"),
                "Калибровка по линейке и средняя ширина границы",
                "tab:calibration",
                ["Фото", "мм/px", "$n$", "Средняя граница, px"],
                rows, colspec="lrrr")

    print("tables written")


if __name__ == "__main__":
    main()
