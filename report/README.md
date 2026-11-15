# Отчёт и воспроизводимая база

Исследование программы измерения семян ячменя (`src/`) по 324 ручным замерам
штангенциркулем. Программа не изменялась: все обёртки и анализ — внешние.

## Готовые отчёты

| Файл | Что это |
|---|---|
| `big_report.pdf` | Полный исследовательский отчёт, 30 страниц: код, данные, методика, результаты, обсуждение, вердикт, воспроизводимость, литература |
| `short_report.pdf` | Краткий отчёт ровно на 6 страниц (включая литературу), 12 pt |
| `big_report.tex`, `short_report.tex` | Исходники LaTeX; собираются из каталога `report/` |

`main.tex`, `main.pdf` и `backup/short_report_old.*` — устаревшие отчёты о старой
версии программы (неверная модель измерения). В работе не используются.

## Структура

```
report/
├── big_report.tex / .pdf       полный отчёт
├── short_report.tex / .pdf     краткий отчёт (6 стр.)
├── scripts/                    воспроизводимые скрипты 01…21 + common.py
├── data/                       CSV всех анализов
│   └── runs/
│       ├── base/               архив базового прогона (2600 строк)
│       ├── repeat/             повторный прогон 1_2 (детерминизм)
│       └── aug/                архив аугментаций (30 149 строк)
├── tables/                     tab_*.tex (22 таблицы) и tex_*numbers*.tex (макросы)
├── figures/                    рисунки PNG/PDF
├── backup/                     старые отчёты
├── PROGRESS.md                 статус фаз и журнал
├── JOURNAL.md                  хронология работы, установки, отладка
├── ASSUMPTIONS.md              допущения A1–A16
└── NOTES_code.md               разбор кода программы
```

## Среда

Python 3.14.3, numpy 2.5.4, OpenCV 5.0.0 — версии не менялись. Доустановлены
pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2, openpyxl 3.1.5, pypdf 7.1.0.
Запуск — `.venv\Scripts\python.exe` из корня проекта; для русского вывода
используется `PYTHONIOENCODING=utf-8` (или `-X utf8`).

## Полный цикл

```bat
.venv\Scripts\python.exe report\scripts\01_parse_manual.py
.venv\Scripts\python.exe report\scripts\run_batch.py out\base images
.venv\Scripts\python.exe report\scripts\02_archive_run.py base out\base
.venv\Scripts\python.exe report\scripts\06_determinism.py
.venv\Scripts\python.exe report\scripts\03_numbering_check.py
.venv\Scripts\python.exe report\scripts\04_dataset.py
.venv\Scripts\python.exe report\scripts\05_debris.py
.venv\Scripts\python.exe report\scripts\08_agreement.py
.venv\Scripts\python.exe report\scripts\09_manual_qc.py
.venv\Scripts\python.exe report\scripts\10_groove.py
.venv\Scripts\python.exe report\scripts\11_repeatability.py
.venv\Scripts\python.exe report\scripts\12_focus.py
.venv\Scripts\python.exe report\scripts\13_position.py
.venv\Scripts\python.exe report\scripts\14_extra.py
```

Аугментация (каждое фото — отдельный процесс, чтобы обрыв не терял `seeds.csv`):

```bat
.venv\Scripts\python.exe report\scripts\07_augment.py
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 1_1
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 1_2
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 1_3
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 2_1
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 2_1p
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 2_2
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 2_2p
.venv\Scripts\python.exe report\scripts\run_aug_batch.py out\aug_parts 2_3p
.venv\Scripts\python.exe report\scripts\21_archive_aug.py
.venv\Scripts\python.exe report\scripts\15_augmentation.py
.venv\Scripts\python.exe report\scripts\16_verdict.py
```

Таблицы, макросы и рисунки:

```bat
.venv\Scripts\python.exe report\scripts\17_figures_aug.py
.venv\Scripts\python.exe report\scripts\18_tables.py
.venv\Scripts\python.exe report\scripts\19_numbers.py
.venv\Scripts\python.exe report\scripts\20_figures.py
```

Сборка отчётов (из `report/`, два прохода для ссылок и оглавления):

```bat
cd report
pdflatex -interaction=nonstopmode big_report.tex
pdflatex -interaction=nonstopmode big_report.tex
pdflatex -interaction=nonstopmode short_report.tex
pdflatex -interaction=nonstopmode short_report.tex
```

## Важные методические решения

* Длина и ширина — максимальные внутренние хорды контура, а не стороны
  `minAreaRect`; оба размера уменьшены на `edge_width_px`
  (`EDGE_INSET_FRACTION = 0.5`). Поэтому «ширина» программы — не максимальная
  ширина штангенциркуля.
* Парная единица анализа — зерно (среднее по 8 фото); №275 исключён только из
  парных статистик.
* Масштаб аугментированных кропов — `mm_per_px` исходного фото (линейки в кропе
  нет); аугментация идёт при `scale=1.0`.
* Грубый сбой аугментации — |ΔL| > 1 мм или |ΔW| > 1 мм; такие наблюдения
  исключаются из оценок стабильности, но их доля приводится отдельно.
* Вердикт: длина — условно пригодна, ширина — ограниченно пригодна, желобок —
  пригоден для бинарной сортировки с проверкой, угол — ограниченно, толщина не
  измеряется. Критерии — в `ASSUMPTIONS.md` (A15).

Все числа в отчётах берутся из `tables/tex_*numbers*.tex`, таблицы — из
`tables/tab_*.tex`, рисунки — из `figures/`; ручных чисел в тексте нет.
