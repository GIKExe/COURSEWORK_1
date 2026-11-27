"""Пакетная обработка изображений и анализ распознавания желобков."""
import os
import sys
import csv
import math
import subprocess
import matplotlib
import matplotlib.patches as mpatches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Путь к корню проекта
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(ROOT, "images")
OUT_DIR = os.path.join(ROOT, "out")
SRC_OUT_DIR = os.path.join(ROOT, "src", "out")
RESEARCH_DIR = os.path.join(ROOT, "research")
SEEDS_CSV = os.path.join(OUT_DIR, "seeds.csv")


def ensure_seeds_csv():
    """Убедимся, что seeds.csv в нужной папке."""
    if os.path.isfile(SEEDS_CSV):
        return True
    # Попробуем из src/out
    alt = os.path.join(SRC_OUT_DIR, "seeds.csv")
    if os.path.isfile(alt):
        os.makedirs(OUT_DIR, exist_ok=True)
        import shutil
        shutil.copy2(alt, SEEDS_CSV)
        # Копируем и изображения
        for name in os.listdir(SRC_OUT_DIR):
            src = os.path.join(SRC_OUT_DIR, name)
            if os.path.isfile(src) and name.endswith('.jpg'):
                dst = os.path.join(OUT_DIR, name)
                if not os.path.isfile(dst):
                    shutil.copy2(src, dst)
        return True
    return False


def run_batch_processing():
    """Запускает пакетную обработку всех изображений."""
    print("=" * 60)
    print("ПАКЕТНАЯ ОБРАБОТКА ИЗОБРАЖЕНИЙ")
    print("=" * 60)

    cmd = [sys.executable, os.path.join(ROOT, "src", "main.py"), IMAGES_DIR]
    print(f"Команда: {' '.join(cmd)}")
    result = subprocess.run(
        cmd, capture_output=True, text=True, encoding="cp1251",
        cwd=os.path.join(ROOT, "src"),
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    print(f"Код возврата: {result.returncode}")
    print("=" * 60)
    return result.returncode == 0


def get_image_info(file_index: str) -> tuple[str, bool]:
    """Определяет имя изображения и наличие желобка по file_index.
    
    file_index: '1_1_001' -> ('1_1', False)
    file_index: '2_1p_001' -> ('2_1p', True)
    """
    parts = file_index.rsplit('_', 1)
    if len(parts) < 2:
        return file_index, False
    group = parts[0]
    # Проверяем, заканчивается ли группа на 'p'
    has_groove = group.endswith('p')
    return group, has_groove


def read_seeds_csv():
    """Читает seeds.csv и возвращает список записей."""
    if not os.path.isfile(SEEDS_CSV):
        print(f"[ОШИБКА] Файл {SEEDS_CSV} не найден!")
        return []

    rows = []
    with open(SEEDS_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def analyze_groove_detection(rows: list[dict]) -> dict:
    """Анализирует точность определения желобков."""
    # Группируем по изображению
    images: dict[str, dict] = {}

    for row in rows:
        file_index = str(row.get("file_index", "")).strip()
        if not file_index:
            continue

        group_name, true_has_groove = get_image_info(file_index)

        if group_name not in images:
            images[group_name] = {
                "true_has_groove": true_has_groove,
                "detected_groove": [],
                "groove_score": [],
                "status": [],
            }

        has_groove = str(row.get("has_groove", "")).strip()
        groove_score = row.get("groove_score", "").strip()
        status = str(row.get("status", "unknown")).strip()

        if has_groove:
            images[group_name]["detected_groove"].append(int(has_groove))
        if groove_score:
            try:
                images[group_name]["groove_score"].append(float(groove_score))
            except ValueError:
                pass
        images[group_name]["status"].append(status)

    # Агрегируем результаты
    results = {
        "total_seeds": 0,
        "total_with_groove_true": 0,
        "total_without_groove_true": 0,
        "correct_with_groove": 0,
        "incorrect_without_groove": 0,
        "incorrect_with_groove": 0,
        "image_results": [],
        "all_groove_scores": [],
        "groove_scores_by_type": {"with": [], "without": []},
    }

    for key, img_data in sorted(images.items()):
        true_groove = img_data["true_has_groove"]
        scores = img_data["groove_score"]
        detected = img_data["detected_groove"]

        avg_score = float(np.mean(scores)) if scores else 0
        min_score = float(np.min(scores)) if scores else 0
        max_score = float(np.max(scores)) if scores else 0
        median_score = float(np.median(scores)) if scores else 0
        std_score = float(np.std(scores)) if scores else 0

        correct_count = 0
        total_count = 0
        for d in detected:
            total_count += 1
            if true_groove:
                if d == 1:
                    correct_count += 1
                    results["correct_with_groove"] += 1
                else:
                    results["incorrect_with_groove"] += 1
            else:
                if d == 0:
                    correct_count += 1
                else:
                    results["incorrect_without_groove"] += 1

        results["total_seeds"] += total_count
        if true_groove:
            results["total_with_groove_true"] += total_count
        else:
            results["total_without_groove_true"] += total_count

        results["image_results"].append({
            "name": key,
            "true_has_groove": true_groove,
            "avg_score": avg_score,
            "min_score": min_score,
            "max_score": max_score,
            "median_score": median_score,
            "std_score": std_score,
            "total_seeds": total_count,
            "correct_seeds": correct_count,
            "accuracy": correct_count / total_count if total_count > 0 else 0,
            "scores": scores,
        })

        for s in scores:
            results["all_groove_scores"].append(s)
            if true_groove:
                results["groove_scores_by_type"]["with"].append(s)
            else:
                results["groove_scores_by_type"]["without"].append(s)

    # Общая точность
    total_correct = (results["correct_with_groove"] +
                     results["total_without_groove_true"] - results["incorrect_without_groove"])
    results["total_correct"] = total_correct
    results["overall_accuracy"] = (
        results["total_correct"] / results["total_seeds"]
        if results["total_seeds"] > 0 else 0
    )
    results["precision_with_groove"] = (
        results["correct_with_groove"] / results["total_with_groove_true"]
        if results["total_with_groove_true"] > 0 else 0
    )
    results["precision_without_groove"] = (
        (results["total_without_groove_true"] - results["incorrect_without_groove"])
        / results["total_without_groove_true"]
        if results["total_without_groove_true"] > 0 else 0
    )
    results["false_positive_rate"] = (
        results["incorrect_without_groove"] / results["total_without_groove_true"]
        if results["total_without_groove_true"] > 0 else 0
    )
    results["false_negative_rate"] = (
        results["incorrect_with_groove"] / results["total_with_groove_true"]
        if results["total_with_groove_true"] > 0 else 0
    )

    return results


def create_chart(analysis: dict):
    """Создаёт график распределения groove_score для двух групп."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("", fontsize=14, fontweight="bold")

    with_groove_scores = analysis["groove_scores_by_type"]["with"]
    without_groove_scores = analysis["groove_scores_by_type"]["without"]

    # 1. Гистограмма groove_score для обеих групп
    # ax1 = axes[0, 0]
    # all_scores = with_groove_scores + without_groove_scores
    # if all_scores:
    #     bins = np.linspace(min(all_scores) - 1, max(all_scores) + 1, 30)
    # else:
    #     bins = 20

    # ax1.hist(with_groove_scores, bins=bins, alpha=0.6, color="green",
    #          label="С желобком (истина)", edgecolor="black", linewidth=0.5)
    # ax1.hist(without_groove_scores, bins=bins, alpha=0.6, color="red",
    #          label="Без желобка (истина)", edgecolor="black", linewidth=0.5)
    # ax1.axvline(x=11.0, color="blue", linestyle="--", linewidth=2, label="Порог (11.0)")
    # ax1.set_xlabel("Groove Score", fontsize=11)
    # ax1.set_ylabel("Количество семян", fontsize=11)
    # ax1.set_title("Распределение groove_score", fontsize=12)
    # ax1.legend(fontsize=9)
    # ax1.grid(True, alpha=0.3)

    # 2. Box plot по изображениям
    # ax2 = axes[0, 1]
    # valid_imgs = [img for img in analysis["image_results"] if img["scores"]]
    # if valid_imgs:
    #     bp = ax2.boxplot(
    #         [img["scores"] for img in valid_imgs],
    #         patch_artist=True,
    #         widths=0.6,
    #         medianprops=dict(color="black", linewidth=1.5),
    #         boxprops=dict(facecolor="white", edgecolor="gray", linewidth=1),
    #         whiskerprops=dict(color="gray", linewidth=1),
    #         capprops=dict(color="gray", linewidth=1),
    #         flierprops=dict(marker="o", markersize=3, color="red"),
    #     )
    #     colors = ["lightgreen" if img["true_has_groove"] else "lightcoral" for img in valid_imgs]
    #     for patch, color in zip(bp["boxes"], colors):
    #         patch.set_facecolor(color)
    #         patch.set_alpha(0.7)

    #     ax2.axhline(y=11.0, color="blue", linestyle="--", linewidth=1.5, label="Порог = 11.0")
    #     ax2.set_ylabel("Groove Score", fontsize=11)
    #     ax2.set_title("Box plot по изображениям", fontsize=12)
    #     ax2.set_xticks(range(1, len(valid_imgs) + 1))
    #     ax2.set_xticklabels([img["name"] for img in valid_imgs], rotation=45, ha="right", fontsize=8)
    #     ax2.legend(fontsize=9)
    #     ax2.grid(True, alpha=0.3, axis="y")

    # 3. Точность по каждому изображению
    ax3 = axes[0]
    
    
    red_patch = mpatches.Patch(color='red', label='Без желобка')
    green_patch = mpatches.Patch(color='green', label='С желобком')
    ax3.legend(handles=[red_patch, green_patch])
        
    img_names = [img["name"] for img in analysis["image_results"]]
    img_accs = [img["accuracy"] for img in analysis["image_results"]]
    img_colors = ["green" if img["true_has_groove"] else "red" for img in analysis["image_results"]]

    bars = ax3.bar(range(len(img_names)), img_accs, color=img_colors, alpha=0.7,
                   edgecolor="black", linewidth=0.5)
    ax3.set_xlabel("Изображение", fontsize=11)
    ax3.set_ylabel("Точность", fontsize=11)
    ax3.set_title("Точность определения желобков по изображениям", fontsize=12)
    ax3.set_xticks(range(len(img_names)))
    ax3.set_xticklabels(img_names, rotation=45, ha="right", fontsize=9)
    ax3.set_ylim(0, 1.1)
    ax3.axhline(y=1.0, color="gray", linestyle="-", alpha=0.3)
    ax3.grid(True, alpha=0.3, axis="y")

    for bar, acc in zip(bars, img_accs):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{acc:.0%}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # 4. ROC-подобная кривая: зависимость TPR/FPR от порога
    ax4 = axes[1]
    thresholds = np.linspace(
        min(analysis["all_groove_scores"]) - 1,
        max(analysis["all_groove_scores"]) + 1,
        100
    )

    true_pos_rates = []
    false_pos_rates = []

    for t in thresholds:
        tp = sum(1 for s in with_groove_scores if s >= t)
        fn = sum(1 for s in with_groove_scores if s < t)
        fp = sum(1 for s in without_groove_scores if s >= t)
        tpr = 1 - fn / len(with_groove_scores) if with_groove_scores else 0
        fpr = fp / len(without_groove_scores) if without_groove_scores else 0
        true_pos_rates.append(tpr)
        false_pos_rates.append(fpr)

    ax4.plot(thresholds, true_pos_rates, "g-", linewidth=2, label="TPR (с желобком)")
    ax4.plot(thresholds, false_pos_rates, "r-", linewidth=2, label="FPR (без желобка)")
    ax4.axvline(x=11.0, color="blue", linestyle="--", linewidth=2, label="Текущий порог = 11.0")

    # Оптимальный порог по F1
    f1_scores = []
    best_threshold = 11.0
    best_f1 = 0
    for t, tpr, fpr in zip(thresholds, true_pos_rates, false_pos_rates):
        precision_t = tpr / (tpr + fpr) if (tpr + fpr) > 0 else 0
        f1 = 2 * precision_t * tpr / (precision_t + tpr) if (precision_t + tpr) > 0 else 0
        f1_scores.append(f1)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    ax4.axvline(x=best_threshold, color="orange", linestyle=":", linewidth=1.5,
                label=f"Оптимальный порог = {best_threshold:.1f} (F1={best_f1:.3f})")
    ax4.set_xlabel("Порог (Groove Score)", fontsize=11)
    ax4.set_ylabel("Доля", fontsize=11)
    ax4.set_title("Зависимость TPR/FPR от порога", fontsize=12)
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    chart_path = os.path.join(RESEARCH_DIR, "groove_analysis_chart.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"График сохранён: {chart_path}")
    return chart_path


def generate_analysis_text(analysis: dict) -> str:
    """Генерирует текстовый анализ."""
    lines = []
    lines.append("=" * 70)
    lines.append("АНАЛИЗ ТОЧНОСТИ РАСПОЗНАВАНИЯ ЖЕЛОБКОВ СЕМЯН ЯЧМЕНЯ")
    lines.append("=" * 70)
    lines.append("")

    # Общая статистика
    lines.append("1. ОБЩАЯ СТАТИСТИКА")
    lines.append("-" * 40)
    lines.append(f"   Всего семян обработано:     {analysis['total_seeds']}")
    lines.append(f"   Семян с желобком (истина):  {analysis['total_with_groove_true']}")
    lines.append(f"   Семян без желобка (истина): {analysis['total_without_groove_true']}")
    lines.append("")

    # Точность
    lines.append("2. ПОКАЗАТЕЛИ ТОЧНОСТИ")
    lines.append("-" * 40)
    lines.append(f"   Общая точность:             {analysis['overall_accuracy']:.1%}")
    lines.append(f"   Точность (с желобком):      {analysis['precision_with_groove']:.1%}")
    lines.append(f"   Точность (без желобка):     {analysis['precision_without_groove']:.1%}")
    lines.append(f"   Ложные срабатывания:        {analysis['false_positive_rate']:.1%}")
    lines.append(f"   Пропуск желобков:           {analysis['false_negative_rate']:.1%}")
    lines.append(f"   Правильно определено (с):   {analysis['correct_with_groove']}")
    lines.append(f"   Ошибочно определено (без):  {analysis['incorrect_without_groove']}")
    lines.append("")

    # Статистика groove_score
    with_scores = analysis["groove_scores_by_type"]["with"]
    without_scores = analysis["groove_scores_by_type"]["without"]

    lines.append("3. СТАТИСТИКА GROOVE SCORE")
    lines.append("-" * 40)
    if with_scores:
        lines.append(f"   С желобком (n={len(with_scores)}):")
        lines.append(f"     Среднее:  {np.mean(with_scores):.2f}")
        lines.append(f"     Медиана:  {np.median(with_scores):.2f}")
        lines.append(f"     Std:      {np.std(with_scores):.2f}")
        lines.append(f"     Мин:      {np.min(with_scores):.2f}")
        lines.append(f"     Макс:     {np.max(with_scores):.2f}")
    if without_scores:
        lines.append(f"   Без желобка (n={len(without_scores)}):")
        lines.append(f"     Среднее:  {np.mean(without_scores):.2f}")
        lines.append(f"     Медиана:  {np.median(without_scores):.2f}")
        lines.append(f"     Std:      {np.std(without_scores):.2f}")
        lines.append(f"     Мин:      {np.min(without_scores):.2f}")
        lines.append(f"     Макс:     {np.max(without_scores):.2f}")
    lines.append("")

    # Разделение по изображениям
    lines.append("4. РЕЗУЛЬТАТЫ ПО ИЗОБРАЖЕНИЯМ")
    lines.append("-" * 40)
    header = f"   {'Изображение':<12} {'Семён':>6} {'Правильно':>9} {'Точность':>9} {'Avg Score':>10} {'Med Score':>10}"
    lines.append(header)
    lines.append(f"   {'─' * 10} {'─' * 5} {'─' * 8} {'─' * 8} {'─' * 9} {'─' * 9}")

    for img in sorted(analysis["image_results"], key=lambda x: (x["name"])):
        status = "с ж." if img["true_has_groove"] else "без ж."
        lines.append(
            f"   {img['name']:<12} {img['total_seeds']:>6} {img['correct_seeds']:>9} "
            f"{img['accuracy']:>9.1%} {img['avg_score']:>10.2f} {img['median_score']:>10.2f}"
        )
    lines.append("")

    # Вывод
    lines.append("5. ВЫВОДЫ")
    lines.append("-" * 40)

    overall = analysis["overall_accuracy"]
    if overall >= 0.95:
        verdict = "Очень высокая"
    elif overall >= 0.90:
        verdict = "Высокая"
    elif overall >= 0.80:
        verdict = "Умеренная"
    elif overall >= 0.70:
        verdict = "Низкая"
    else:
        verdict = "Критически низкая"

    lines.append(f"   Программа распознавания желобков демонстрирует {verdict.lower()} точность ({overall:.1%}).")
    lines.append("")

    if analysis["false_positive_rate"] > 0.05:
        lines.append(f"   ВНИМАНИЕ: уровень ложных срабатываний {analysis['false_positive_rate']:.1%} —")
        lines.append(f"   программа ошибочно определяет желобки там, где их нет.")
        lines.append("")

    if analysis["false_negative_rate"] > 0.05:
        lines.append(f"   ВНИМАНИЕ: уровень пропусков {analysis['false_negative_rate']:.1%} —")
        lines.append(f"   программа не обнаруживает желобки на некоторых зёрнах.")
        lines.append("")

    # Рекомендуемый порог
    lines.append("6. РЕКОМЕНДАЦИИ")
    lines.append("-" * 40)
    lines.append(f"   Текущий порог: 11.0")
    lines.append("")

    if with_scores and without_scores:
        overlap = max(0, min(np.max(with_scores), np.max(without_scores)) -
                       max(np.min(with_scores), np.min(without_scores)))
        separation = abs(np.mean(with_scores) - np.mean(without_scores))
        combined_std = np.sqrt(np.var(with_scores) + np.var(without_scores))

        lines.append(f"   Разделение между группами: {separation:.2f} единиц")
        if combined_std > 0:
            lines.append(f"   Нормализованное разделение (d'): {separation / combined_std:.2f}")

        if separation > 3 * combined_std:
            lines.append("   Группы хорошо разделены — алгоритм работает надёжно.")
        elif separation > 2 * combined_std:
            lines.append("   Группы достаточно разделены — алгоритм работает приемлемо.")
        elif separation > combined_std:
            lines.append("   Группы частично перекрываются — возможны ошибки.")
        else:
            lines.append("   Значительное перекрытие групп — алгоритм нуждается в доработке.")
        lines.append("")

    lines.append("=" * 70)

    return "\n".join(lines)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RESEARCH_DIR, exist_ok=True)

    # Шаг 1: Пакетная обработка
    # if not run_batch_processing():
    #     print("[ОШИБКА] Пакетная обработка не удалась.")
    #     sys.exit(1)

    # Шаг 2: Убедимся, что seeds.csv на месте
    if not ensure_seeds_csv():
        print("[ОШИБКА] seeds.csv не найден!")
        sys.exit(1)

    # Шаг 3: Чтение результатов
    print("\nЧтение seeds.csv...")
    rows = read_seeds_csv()
    if not rows:
        print("[ОШИБКА] seeds.csv пуст или не найден.")
        sys.exit(1)

    print(f"Всего записей в seeds.csv: {len(rows)}")

    # Шаг 4: Анализ
    print("\nАнализ результатов...")
    analysis = analyze_groove_detection(rows)

    # Шаг 5: График
    print("\nСоздание графика...")
    chart_path = create_chart(analysis)

    # Шаг 6: Текстовый анализ
    analysis_text = generate_analysis_text(analysis)
    analysis_path = os.path.join(RESEARCH_DIR, "groove_analysis.txt")
    with open(analysis_path, "w", encoding="utf-8") as f:
        f.write(analysis_text)
    print(f"\nТекстовый анализ сохранён: {analysis_path}")

    # Вывод на экран
    print("\n" + analysis_text)


if __name__ == "__main__":
    main()
