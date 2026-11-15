"""Phase 3.12: suitability verdict for each measured parameter.

The verdict is derived from the data, not from an invented norm:
  * |bias| and Bland–Altman limits vs the caliper tolerance (0.1 mm),
  * error vs between-seed SD,
  * ability to order seeds (pairwise concordance),
  * ability to classify seeds into manual size quartiles.

Also checks the "swap" concern: whether width can exceed length under the
program's chord-based definition.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, ROOT, agreement, fmt, save_numbers, write_table  # noqa: E402

TOL = 0.1  # caliper tolerance, mm


def pairwise_concordance(prog: np.ndarray, man: np.ndarray) -> tuple[float, int]:
    p = prog[:, None] - prog[None, :]
    m = man[:, None] - man[None, :]
    iu = np.triu_indices(len(prog), k=1)
    dp, dm = p[iu], m[iu]
    keep = dm != 0
    dp, dm = dp[keep], dm[keep]
    return float(np.mean(np.sign(dp) == np.sign(dm))), int(len(dp))


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    labels = np.unique(np.concatenate([a, b]))
    idx = {v: i for i, v in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        cm[idx[x], idx[y]] += 1
    n = cm.sum()
    po = np.trace(cm) / n
    pe = float((cm.sum(axis=0) * cm.sum(axis=1)).sum() / n ** 2)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def main() -> None:
    base = pd.read_csv(os.path.join(DATA, "dataset_seed.csv"))
    base = base[base["seed_id"] != 275].copy()

    rows = []
    for name, prog_col, man_col in [
        ("Длина", "length_mm", "man_length_mm"),
        ("Ширина", "width_mm", "man_width_mm"),
    ]:
        man = base[man_col].to_numpy(float)
        prog = base[prog_col].to_numpy(float)
        a = agreement(prog, man, label=name)
        share_tol = float(np.mean(np.abs(prog - man) <= TOL))
        loa_width = a["loa_high"] - a["loa_low"]
        conc_all, n_all = pairwise_concordance(prog, man)
        # pairwise concordance restricted to clearly different seeds (> 0.2 mm)
        pp = base[prog_col].to_numpy(float)
        mm = base[man_col].to_numpy(float)
        p = pp[:, None] - pp[None, :]
        m = mm[:, None] - mm[None, :]
        iu = np.triu_indices(len(pp), k=1)
        mask = np.abs(m[iu]) > 0.2
        conc_big = float(np.mean(np.sign(p[iu][mask]) == np.sign(m[iu][mask])))
        # quartile classification
        qman = pd.qcut(base[man_col], 4, labels=False, duplicates="drop")
        qprog = pd.qcut(base[prog_col], 4, labels=False, duplicates="drop")
        acc_q = float(np.mean(qman == qprog))
        kap_q = kappa(qman.to_numpy(), qprog.to_numpy())
        rows.append({
            "parameter": name,
            "n": a["n"], "bias": a["bias"], "sd_diff": a["sd_diff"], "mae": a["mae"],
            "loa_low": a["loa_low"], "loa_high": a["loa_high"], "loa_width": loa_width,
            "share_within_tol": share_tol,
            "between_sd": float(np.std(man, ddof=1)),
            "mae_over_sd": a["mae"] / float(np.std(man, ddof=1)),
            "pairwise_all": conc_all, "pairwise_n": n_all,
            "pairwise_gt_0_2": conc_big,
            "quartile_accuracy": acc_q, "quartile_kappa": kap_q,
        })

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DATA, "verdict.csv"), index=False)
    print(res.T)

    # Swap check: chord definition cannot exchange length and width ----------
    long = pd.read_csv(os.path.join(DATA, "dataset_base_long.csv"))
    n_swap = int((long["width_mm"] > long["length_mm"]).sum())
    ratio = (long["width_mm"] / long["length_mm"]).max()
    aug_path = os.path.join(DATA, "aug_measured.csv")
    n_swap_aug = ratio_aug = np.nan
    if os.path.isfile(aug_path):
        aug = pd.read_csv(aug_path)
        n_swap_aug = int((aug["width_mm"] > aug["length_mm"]).sum())
        ratio_aug = float((aug["width_mm"] / aug["length_mm"]).max())
    pd.DataFrame([{"n_base": len(long), "n_width_gt_length_base": n_swap,
                   "max_width_length_ratio_base": ratio,
                   "n_aug": np.nan if np.isnan(n_swap_aug) else int(len(aug)),
                   "n_width_gt_length_aug": n_swap_aug,
                   "max_width_length_ratio_aug": ratio_aug}]).to_csv(
        os.path.join(DATA, "swap_check.csv"), index=False)

    # Verdict text derived from the numbers --------------------------------
    verdicts = {}
    for r in res.itertuples():
        bias_ok = abs(r.bias) <= TOL
        loa_ok = r.loa_width <= 2 * TOL
        rank_ok = r.pairwise_gt_0_2 >= 0.9
        if bias_ok and loa_ok and rank_ok:
            v = "пригоден"
        elif bias_ok and rank_ok:
            v = "условно пригоден"
        else:
            v = "ограниченно пригоден"
        verdicts[r.parameter] = v
    res["verdict"] = res["parameter"].map(verdicts)
    res.to_csv(os.path.join(DATA, "verdict.csv"), index=False)

    numbers: dict[str, str] = {}
    for key, r in zip(["Len", "Wid"], res.itertuples()):
        numbers[f"Ver{key}Bias"] = fmt(r.bias)
        numbers[f"Ver{key}Mae"] = fmt(r.mae)
        numbers[f"Ver{key}LoaLow"] = fmt(r.loa_low)
        numbers[f"Ver{key}LoaHigh"] = fmt(r.loa_high)
        numbers[f"Ver{key}LoaWidth"] = fmt(r.loa_width)
        numbers[f"Ver{key}ShareTol"] = fmt(100 * r.share_within_tol, 1)
        numbers[f"Ver{key}MaeOverSd"] = fmt(r.mae_over_sd, 2)
        numbers[f"Ver{key}Pairwise"] = fmt(100 * r.pairwise_gt_0_2, 1)
        numbers[f"Ver{key}QuartAcc"] = fmt(100 * r.quartile_accuracy, 1)
        numbers[f"Ver{key}Kappa"] = fmt(r.quartile_kappa, 2)
    numbers["VerSwapBase"] = str(n_swap)
    numbers["VerSwapAug"] = "--" if (isinstance(n_swap_aug, float) and np.isnan(n_swap_aug)) else str(n_swap_aug)
    save_numbers(os.path.join(ROOT, "report", "tables", "tex_verdict_numbers.tex"), numbers)

    rl, rw = res[res.parameter == "Длина"].iloc[0], res[res.parameter == "Ширина"].iloc[0]
    rows = [
        ["Смещение, мм", fmt(rl.bias), fmt(rw.bias)],
        ["MAE, мм", fmt(rl.mae), fmt(rw.mae)],
        ["Пределы согласия, мм", f"{fmt(rl.loa_low)} … {fmt(rl.loa_high)}",
         f"{fmt(rw.loa_low)} … {fmt(rw.loa_high)}"],
        ["Ширина пределов, мм", fmt(rl.loa_width), fmt(rw.loa_width)],
        ["Доля в допуске $\\pm0{,}1$ мм, \\%", fmt(100 * rl.share_within_tol, 1),
         fmt(100 * rw.share_within_tol, 1)],
        ["MAE / межсем. SD", fmt(rl.mae_over_sd, 2), fmt(rw.mae_over_sd, 2)],
        ["Согласованность порядка пар, \\%", fmt(100 * rl.pairwise_gt_0_2, 1),
         fmt(100 * rw.pairwise_gt_0_2, 1)],
        ["Квартильная точность, \\%", fmt(100 * rl.quartile_accuracy, 1),
         fmt(100 * rw.quartile_accuracy, 1)],
        ["Каппа квартильной классификации", fmt(rl.quartile_kappa, 2), fmt(rw.quartile_kappa, 2)],
        ["Вердикт", rl.verdict, rw.verdict],
    ]
    write_table(
        os.path.join(ROOT, "report", "tables", "tab_verdict.tex"),
        "Пригодность замеров: ошибка против допуска штангенциркуля и межсемянного разброса",
        "tab:verdict",
        ["Критерий", "Длина", "Ширина"],
        rows, colspec="lrr",
    )
    write_table(
        os.path.join(ROOT, "report", "tables", "tab_verdict_short.tex"),
        "Пригодность замеров",
        "tab:verdict",
        ["Критерий", "Длина", "Ширина"],
        rows, colspec="lrr", float_wrap=False,
    )


if __name__ == "__main__":
    main()
