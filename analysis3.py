import sys, json
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from pipeline import *

df, FEATS = load()
y = df["pathology"].values
cen = df["center"].values
R = {}
seq = {"M1 Ultrasound": US, "M2 +Demographic/history": US + DEMO, "M3 +Metabolic": US + DEMO + METAB,
       "M4 Full": FEATS, "ET+age": ["Endometrial thickness", "Age"]}
CONT_LAB = METAB + COAGHAEM

def iecv(pool, models, centre_std=False, select=True):
    out = {}
    d = df.copy(); d[CONT_LAB] = d[CONT_LAB].astype(float)
    if centre_std:  # standardise laboratory variables within each centre (uses only predictor values, no outcomes)
        for c in (0, 1):
            m = d["center"] == c
            d.loc[m, CONT_LAB] = (d.loc[m, CONT_LAB] - d.loc[m, CONT_LAB].mean()) / d.loc[m, CONT_LAB].std()
    for trc, tec, lab in ((0, 1, "A->B"), (1, 0, "B->A")):
        tr = np.where(cen == trc)[0]; te = np.where(cen == tec)[0]
        sel = l1_select(d.iloc[tr][pool].values, y[tr], pool, seed=7)[0] if select else list(pool)
        for m in models:
            _, _, p = fit_predict(m, d.iloc[tr][sel].values, y[tr], d.iloc[te][sel].values)
            ci, sl = cal_int_slope(y[te], p)
            out[f"{lab}|{m}"] = dict(auc=roc_auc_score(y[te], p), ci=boot_ci(y[te], p, roc_auc_score, B=1000),
                                     brier=brier_score_loss(y[te], p), citl=ci, slope=sl, n_sel=len(sel))
    return out

for name, pool in seq.items():
    R[name] = iecv(pool, ["LR", "LightGBM"], select=(name != "ET+age"))
    print(name, {k: round(v["auc"], 3) for k, v in R[name].items()}, flush=True)
R["M4 Full, centre-standardised labs"] = iecv(FEATS, ["LR", "LightGBM"], centre_std=True)
print("centre-std", {k: round(v["auc"], 3) for k, v in R["M4 Full, centre-standardised labs"].items()}, flush=True)
R["M3, centre-standardised labs"] = iecv(US + DEMO + METAB, ["LR", "LightGBM"], centre_std=True)
print("M3 centre-std", {k: round(v["auc"], 3) for k, v in R["M3, centre-standardised labs"].items()}, flush=True)
json.dump(R, open("res3.json", "w"), indent=1, default=float)
