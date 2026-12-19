import sys, json, pickle, time
import numpy as np
from collections import Counter
from sklearn.metrics import roc_auc_score, brier_score_loss, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold
from pipeline import *

t0 = time.time()
df, FEATS = load()
y = df["pathology"].values
R = {}

# ---- 1. primary nested 10-fold CV, five models ----
prim = run_cv(df, FEATS, keep=True)
pickle.dump(prim, open("prim.pkl", "wb"))
skf = StratifiedKFold(10, shuffle=True, random_state=42)
folds = list(skf.split(df, y))
R["primary"] = {}
for m in MODELS:
    p = prim[m]["oof"]
    fa = np.array(prim[m]["fold_auc"])
    t50 = thr_metrics(y, p, 0.5)
    f1s = [f1_score(y[te], (p[te] >= .5).astype(int)) for _, te in folds]
    mccs = [matthews_corrcoef(y[te], (p[te] >= .5).astype(int)) for _, te in folds]
    citl, slope = cal_int_slope(y, p)
    R["primary"][m] = dict(
        auc_fold_mean=float(fa.mean()), auc_fold_sd=float(fa.std()),
        auc_pooled=float(roc_auc_score(y, p)), auc_ci=boot_ci(y, p, roc_auc_score),
        brier=float(brier_score_loss(y, p)), brier_ci=boot_ci(y, p, brier_score_loss),
        citl=citl, citl_ci=boot_ci(y, p, lambda a, b: cal_int_slope(a, b)[0], B=1000),
        slope=slope, slope_ci=boot_ci(y, p, lambda a, b: cal_int_slope(a, b)[1], B=1000),
        t50=t50, f1=float(np.mean(f1s)), mcc=float(np.mean(mccs)),
        sens_ci=boot_ci(y, p, lambda a, b: thr_metrics(a, b, .5)["sens"]),
        spec_ci=boot_ci(y, p, lambda a, b: thr_metrics(a, b, .5)["spec"]),
    )
    print(m, round(fa.mean(), 3), round(fa.std(), 3), round(roc_auc_score(y, p), 3), R["primary"][m]["auc_ci"], round(citl, 3), round(slope, 3), round(R["primary"][m]["brier"], 3), flush=True)

# selection frequency
cnt = Counter(f for s in prim["LR"]["sel"] for f in s)
R["sel_freq_primary"] = {f: cnt.get(f, 0) for f in FEATS}
R["n_selected_per_fold"] = [len(s) for s in prim["LR"]["sel"]]
print("n selected per fold", R["n_selected_per_fold"], flush=True)
print(sorted(R["sel_freq_primary"].items(), key=lambda x: -x[1])[:16], flush=True)

# ---- 2. repeated CV (10 x 10) for stability, all models ----
rep = {m: [] for m in MODELS}
rep_cnt = Counter()
sel_rep = {}
for r in range(10):
    o = run_cv(df, FEATS, seed=100 + r)
    sel_rep[f"repeat_{r + 1}_seed_{100 + r}"] = [[LABEL[f] for f in s] for s in o["LR"]["sel"]]
    for m in MODELS:
        rep[m].append(roc_auc_score(y, o[m]["oof"]))
    for s in o["LR"]["sel"]:
        rep_cnt.update(s)
    print("repeat", r, round(time.time() - t0), flush=True)
R["repeated"] = {m: dict(mean=float(np.mean(v)), sd=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v))) for m, v in rep.items()}
R["sel_freq_repeated"] = {f: rep_cnt.get(f, 0) for f in FEATS}  # out of 100

json.dump(R, open("res1.json", "w"), indent=1, default=float)
# predictors selected in every training fold (no patient-level data)
json.dump({"primary_10fold_seed_42": [[LABEL[f] for f in s] for s in prim["LR"]["sel"]], "repeated_10x10": sel_rep},
          open("selected_features_per_fold.json", "w"), indent=1, ensure_ascii=False)
print("done", round(time.time() - t0), flush=True)
