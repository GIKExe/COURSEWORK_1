"""Extra inline numbers for the reports, generated from data/*.csv."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, TABLES, fmt, save_numbers  # noqa: E402


def main() -> None:
    bl = pd.read_csv(os.path.join(DATA, "dataset_base_long.csv"))
    bp = pd.read_csv(os.path.join(DATA, "agreement_by_p.csv"))
    gm = pd.read_csv(os.path.join(DATA, "groove_metrics.csv"))
    gc = pd.read_csv(os.path.join(DATA, "groove_confusion.csv"))
    db = pd.read_csv(os.path.join(DATA, "debris_candidates.csv"))
    di = pd.read_csv(os.path.join(DATA, "debris_impact.csv"))
    nb = pd.read_csv(os.path.join(DATA, "numbering_best.csv"))
    ag = pd.read_csv(os.path.join(DATA, "agreement_per_photo.csv"))
    aa = pd.read_csv(os.path.join(DATA, "aug_agreement.csv")) if os.path.isfile(
        os.path.join(DATA, "aug_agreement.csv")) else pd.DataFrame()

    cal = bl.groupby("photo")["mm_per_px"].first()
    n = {}
    n["NPhotos"] = str(bl["photo"].nunique())
    n["NObsAll"] = str(len(bl))
    n["NSeedsGrid"] = "325"
    n["NMissingSeed"] = "275"
    n["NCalMin"] = fmt(cal.min(), 4)
    n["NCalMax"] = fmt(cal.max(), 4)
    n["NCalSpreadPct"] = fmt(100 * (cal.max() / cal.min() - 1), 1)

    for grp, tag in [("p", "P"), ("flat", "Flat")]:
        for par, ptag in [("length", "L"), ("width", "W")]:
            row = bp[(bp.group == grp) & (bp.parameter == par)].iloc[0]
            n[f"N{tag}Bias{ptag}"] = fmt(row.bias, 3)
            n[f"N{tag}Mae{ptag}"] = fmt(row.mae, 3)
            n[f"N{tag}R{ptag}"] = fmt(row.pearson, 3)
            n[f"N{tag}LoaLow{ptag}"] = fmt(row.loa_low, 3)
            n[f"N{tag}LoaHigh{ptag}"] = fmt(row.loa_high, 3)

    allrow = gm[gm.group == "all"].iloc[0]
    prow = gm[gm.group == "p"].iloc[0]
    frow = gm[gm.group == "flat"].iloc[0]
    n["NGrooveAcc"] = fmt(100 * allrow.accuracy, 1)
    n["NGrooveRecP"] = fmt(100 * prow.recall, 1)
    n["NGrooveSpecFlat"] = fmt(100 * frow.accuracy, 1)
    n["NGrooveTP"] = str(int(allrow.tp))
    n["NGrooveFN"] = str(int(allrow.fn))
    n["NGrooveFP"] = str(int(allrow.fp))
    n["NGrooveTN"] = str(int(allrow.tn))
    n["NGrooveWorstPhoto"] = str(gc.sort_values("accuracy").iloc[0]["photo"]).replace("_", "\\_")
    n["NGrooveBestPhoto"] = str(gc.sort_values("accuracy").iloc[-1]["photo"]).replace("_", "\\_")

    flagged = db[db["flag_debris"].astype(int) == 1]
    n["NDebrisObs"] = str(len(flagged))
    n["NDebrisSeeds"] = str(flagged["seed_id"].nunique())
    n["NDebrisPhotos"] = str(flagged["photo"].nunique())
    m_all = di[(di.subset == "all observations") & (di.parameter == "length")].iloc[0]
    m_cln = di[(di.subset == "flagged removed") & (di.parameter == "length")].iloc[0]
    n["NDebrisMaeAll"] = fmt(m_all.mae, 4)
    n["NDebrisMaeClean"] = fmt(m_cln.mae, 4)

    sens = pd.read_csv(os.path.join(DATA, "agreement_sensitivity.csv"))
    for subset, tag in [("all", "All"), ("flagged_removed", "Clean")]:
        for par, ptag in [("length", "L"), ("width", "W")]:
            row = sens[(sens.subset == subset) & (sens.parameter == par)].iloc[0]
            n[f"NSensMae{ptag}{tag}"] = fmt(row.mae, 4)
    n["NSensN"] = str(int(sens[sens.subset == "flagged_removed"].iloc[0].n))
    n["NSensDrop"] = str(int(sens[sens.subset == "all"].iloc[0].n)
                          - int(sens[sens.subset == "flagged_removed"].iloc[0].n))

    n["NNumbPhotos"] = str(len(nb))
    n["NNumbIdentityWins"] = str(int((nb["transform"] == "identity").sum()))
    n["NNumbRLMin"] = fmt(nb.r_length.min(), 3)
    n["NNumbRLMax"] = fmt(nb.r_length.max(), 3)

    L = ag[ag.parameter == "length"]
    W = ag[ag.parameter == "width"]
    n["NPhotoBiasLMin"] = fmt(L.bias.min(), 3)
    n["NPhotoBiasLMax"] = fmt(L.bias.max(), 3)
    n["NPhotoBiasWMin"] = fmt(W.bias.min(), 3)
    n["NPhotoBiasWMax"] = fmt(W.bias.max(), 3)
    n["NPhotoWorstL"] = str(L.sort_values("mae").iloc[-1]["photo"]).replace("_", "\\_")
    n["NPhotoBestL"] = str(L.sort_values("mae").iloc[0]["photo"]).replace("_", "\\_")

    if len(aa):
        rob = aa[aa.get("variant") == "robust"] if "variant" in aa.columns else aa
        for par, ptag in [("length", "L"), ("width", "W")]:
            row = rob[rob.variable == par].iloc[0]
            n[f"NAugAgreeBias{ptag}"] = fmt(row.bias, 3)
            n[f"NAugAgreeMae{ptag}"] = fmt(row.mae, 3)
            n[f"NAugAgreeR{ptag}"] = fmt(row.pearson, 3)

    save_numbers(os.path.join(TABLES, "tex_numbers2.tex"), n)
    print(f"written {len(n)} macros")


if __name__ == "__main__":
    main()
