import sys, json, pickle, time
import numpy as np, pandas as pd, shap
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, chi2_contingency, fisher_exact
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from pipeline import *

t0 = time.time()
df, FEATS = load()
y = df["pathology"].values
prim = pickle.load(open("prim.pkl", "rb"))
R = {}
skf = StratifiedKFold(10, shuffle=True, random_state=42)
folds = list(skf.split(df, y))
pL = prim["LightGBM"]["oof"]

# ---- thresholds: fixed + nested sensitivity-targeted (LightGBM) ----
R["fixed_thr"] = {str(t): thr_metrics(y, pL, t) for t in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]}
nested = {0.90: np.zeros(len(y), int), 0.95: np.zeros(len(y), int)}
thr_used = {0.90: [], 0.95: []}
pLc = np.zeros(len(y))  # LightGBM recalibrated within each training fold (logistic recalibration on inner-CV predictions)
for k, (tr, te) in enumerate(folds):
    sel = prim["LightGBM"]["sel"][k]
    inner = StratifiedKFold(5, shuffle=True, random_state=200 + k)
    ytr = y[tr]; Xtr = df.iloc[tr][sel].values
    io = np.zeros(len(tr))
    for a, b in inner.split(Xtr, ytr):
        _, _, pp = fit_predict("LightGBM", Xtr[a], ytr[a], Xtr[b]); io[b] = pp
    rc = sm.GLM(ytr, sm.add_constant(logit(io)), family=sm.families.Binomial()).fit()
    pLc[te] = rc.predict(sm.add_constant(logit(pL[te]), has_constant="add"))
    for target in (0.90, 0.95):
        cands = np.unique(io)[::-1]
        t = min(cands)
        for c in cands:
            if ((io >= c) & (ytr == 1)).sum() / ytr.sum() >= target:
                t = c; break
        thr_used[target].append(float(t))
        nested[target][te] = (pL[te] >= t).astype(int)
R["nested_thr"] = {}
for target, pred in nested.items():
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    R["nested_thr"][str(target)] = dict(thr_median=float(np.median(thr_used[target])), thr_range=[float(min(thr_used[target])), float(max(thr_used[target]))],
        tp=tp, fn=fn, tn=tn, fp=fp, sens=tp / (tp + fn), spec=tn / (tn + fp), ppv=tp / (tp + fp), npv=tn / (tn + fn),
        bacc=(tp / (tp + fn) + tn / (tn + fp)) / 2, neg_frac=(tn + fn) / len(y))
print("thresholds", R["nested_thr"], flush=True)
ci_, sl_ = cal_int_slope(y, pLc)
R["recal"] = dict(auc=roc_auc_score(y, pLc), ci=boot_ci(y, pLc, roc_auc_score), brier=brier_score_loss(y, pLc),
                  brier_ci=boot_ci(y, pLc, brier_score_loss), citl=ci_, slope=sl_,
                  citl_ci=boot_ci(y, pLc, lambda a, b: cal_int_slope(a, b)[0], B=1000),
                  slope_ci=boot_ci(y, pLc, lambda a, b: cal_int_slope(a, b)[1], B=1000))
R["fixed_thr_recal"] = {str(t): thr_metrics(y, pLc, t) for t in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]}
np.save("pLc.npy", pLc)
print("recal", R["recal"], flush=True)

# ---- reference models ----
ET, AGE = "Endometrial thickness", "Age"
ref_eta = run_cv(df, [ET, AGE], models=["LR", "LightGBM"], select=False)
ref_et = run_cv(df, [ET], models=["LR"], select=False)
pR = ref_eta["LR"]["oof"]; pE = ref_et["LR"]["oof"]
R["reference"] = {
    "ET+age LR": dict(auc=roc_auc_score(y, pR), ci=boot_ci(y, pR, roc_auc_score), brier=brier_score_loss(y, pR),
                      fold_mean=float(np.mean(ref_eta["LR"]["fold_auc"])), fold_sd=float(np.std(ref_eta["LR"]["fold_auc"]))),
    "ET LR": dict(auc=roc_auc_score(y, pE), ci=boot_ci(y, pE, roc_auc_score)),
    "ET+age LightGBM": dict(auc=roc_auc_score(y, ref_eta["LightGBM"]["oof"])),
    "delta_LGBM_vs_ETage": boot_diff_auc(y, pL, pR),
    "delta_LR_vs_ETage": boot_diff_auc(y, prim["LR"]["oof"], pR),
}
etv = df[ET].values
R["et_cutoffs"] = {}
for c in (4, 5):
    pred = (etv >= c).astype(float)
    R["et_cutoffs"][str(c)] = thr_metrics(y, pred, 0.5)
# reference model nested 90% threshold for comparison
R["ref_fixed_thr"] = {str(t): thr_metrics(y, pR, t) for t in [0.05, 0.10, 0.15, 0.20, 0.50]}
print("reference", R["reference"], flush=True)

# ---- DCA ----
thr = np.round(np.arange(0.01, 0.61, 0.01), 2)
prev = y.mean()
R["dca"] = dict(thr=thr.tolist(), LightGBM=net_benefit(y, pL, thr).tolist(), LightGBM_recal=net_benefit(y, pLc, thr).tolist(), ETage=net_benefit(y, pR, thr).tolist(),
                ET=net_benefit(y, pE, thr).tolist(), LR=net_benefit(y, prim["LR"]["oof"], thr).tolist(),
                all=(prev - (1 - prev) * thr / (1 - thr)).tolist())

# ---- sequential and single-domain models (same folds, nested selection) ----
seq = {"M1 Ultrasound": US, "M2 +Demographic/history": US + DEMO, "M3 +Metabolic": US + DEMO + METAB,
       "M4 +Coagulation/haematological (full)": FEATS}
R["sequential"] = {}; seq_oof = {}
for name, pool in seq.items():
    o = run_cv(df, pool, models=["LR", "LightGBM"])
    for m in ("LR", "LightGBM"):
        p = o[m]["oof"]; seq_oof[(name, m)] = p
        R["sequential"][f"{name}|{m}"] = dict(auc=roc_auc_score(y, p), ci=boot_ci(y, p, roc_auc_score),
            fold_mean=float(np.mean(o[m]["fold_auc"])), fold_sd=float(np.std(o[m]["fold_auc"])),
            brier=brier_score_loss(y, p), n_pool=len(pool), nb20=float(net_benefit(y, p, [0.2])[0]),
            nb10=float(net_benefit(y, p, [0.1])[0]))
    print(name, round(roc_auc_score(y, o["LightGBM"]["oof"]), 3), round(time.time() - t0), flush=True)
names = list(seq)
R["sequential_delta"] = {}
for m in ("LR", "LightGBM"):
    prevp = pR
    R["sequential_delta"][f"M1 vs ET+age|{m}"] = boot_diff_auc(y, seq_oof[(names[0], m)], pR)
    for a, b in zip(names[:-1], names[1:]):
        R["sequential_delta"][f"{b} vs {a}|{m}"] = boot_diff_auc(y, seq_oof[(b, m)], seq_oof[(a, m)])
R["dca"]["M1"] = net_benefit(y, seq_oof[(names[0], "LightGBM")], thr).tolist()
R["dca"]["M2"] = net_benefit(y, seq_oof[(names[1], "LightGBM")], thr).tolist()
R["single"] = {}
for dn, pool in DOMAINS.items():
    o = run_cv(df, pool, models=["LR", "LightGBM"])
    for m in ("LR", "LightGBM"):
        p = o[m]["oof"]
        R["single"][f"{dn}|{m}"] = dict(auc=roc_auc_score(y, p), ci=boot_ci(y, p, roc_auc_score),
            fold_mean=float(np.mean(o[m]["fold_auc"])), fold_sd=float(np.std(o[m]["fold_auc"])), n_pool=len(pool))
    print(dn, round(roc_auc_score(y, o["LightGBM"]["oof"]), 3), flush=True)
pickle.dump({"seq_oof": seq_oof, "pR": pR, "pE": pE}, open("seq.pkl", "wb"))

# ---- centre analyses ----
cen = df["center"].values
key = [ET, "Non-uniform echogenicity ", "intrauterine occupying", AGE, "years since menopause", "Diabetes", "Hypertension",
       "HDL", "TCHO", "TG", "LDL", "glucose", "FIB", "APTT", "PT", "WBC"]
tab = []
for f in key:
    a = df.loc[cen == 0, f]; b = df.loc[cen == 1, f]
    if set(df[f].unique()) <= {0, 1}:
        ct = pd.crosstab(cen, df[f]); pv = chi2_contingency(ct, correction=False)[1]
        tab.append(dict(var=f, A=f"{int(a.sum())} ({a.mean()*100:.1f})", B=f"{int(b.sum())} ({b.mean()*100:.1f})", p=pv))
    else:
        pv = mannwhitneyu(a, b).pvalue
        tab.append(dict(var=f, A=f"{a.median():.2f} ({a.quantile(.25):.2f}–{a.quantile(.75):.2f})",
                        B=f"{b.median():.2f} ({b.quantile(.25):.2f}–{b.quantile(.75):.2f})", p=pv))
R["center_table"] = tab
R["center_events"] = {"A": [int((cen == 0).sum()), int(y[cen == 0].sum())], "B": [int((cen == 1).sum()), int(y[cen == 1].sum())]}
R["center_only_auc"] = float(roc_auc_score(y, 1 - cen))
# pooled-CV performance within each centre
R["pooled_by_center"] = {c: dict(auc=roc_auc_score(y[cen == i], pL[cen == i]), ci=boot_ci(y[cen == i], pL[cen == i], roc_auc_score),
                                 citl_slope=cal_int_slope(y[cen == i], pL[cen == i]),
                                 mean_pred=float(pL[cen == i].mean()), obs=float(y[cen == i].mean()))
                         for c, i in (("A", 0), ("B", 1))}
# internal-external
R["iecv"] = {}; iecv_pred = {}
for trc, tec, lab in ((0, 1, "A->B"), (1, 0, "B->A")):
    tr = np.where(cen == trc)[0]; te = np.where(cen == tec)[0]
    sel, _, _ = l1_select(df.iloc[tr][FEATS].values, y[tr], FEATS, seed=7)
    R["iecv"][lab] = {"selected": sel}
    for m in MODELS:
        _, _, p = fit_predict(m, df.iloc[tr][sel].values, y[tr], df.iloc[te][sel].values)
        yt = y[te]; iecv_pred[(lab, m)] = p
        ci, sl = cal_int_slope(yt, p)
        R["iecv"][lab][m] = dict(auc=roc_auc_score(yt, p), ci=boot_ci(yt, p, roc_auc_score), brier=brier_score_loss(yt, p),
                                 citl=ci, slope=sl, t50=thr_metrics(yt, p, 0.5), mean_pred=float(p.mean()), obs=float(yt.mean()))
    # training-centre threshold for 90% sensitivity (LightGBM, inner CV in training centre)
    inner = StratifiedKFold(5, shuffle=True, random_state=11)
    Xtr = df.iloc[tr][sel].values; ytr = y[tr]; io = np.zeros(len(tr))
    for a, b in inner.split(Xtr, ytr):
        _, _, pp = fit_predict("LightGBM", Xtr[a], ytr[a], Xtr[b]); io[b] = pp
    for target in (0.90, 0.95):
        t = min(io)
        for c in np.unique(io)[::-1]:
            if ((io >= c) & (ytr == 1)).sum() / ytr.sum() >= target:
                t = c; break
        R["iecv"][lab][f"thr{int(target*100)}"] = thr_metrics(y[te], iecv_pred[(lab, "LightGBM")], float(t))
    # reference ET+age in the other direction
    _, _, pr = fit_predict("LR", df.iloc[tr][[ET, AGE]].values, y[tr], df.iloc[te][[ET, AGE]].values)
    R["iecv"][lab]["ETage"] = dict(auc=roc_auc_score(y[te], pr), ci=boot_ci(y[te], pr, roc_auc_score))
    R["iecv"][lab]["delta_LGBM_vs_ETage"] = boot_diff_auc(y[te], iecv_pred[(lab, "LightGBM")], pr)
    print(lab, {m: round(R["iecv"][lab][m]["auc"], 3) for m in MODELS}, round(R["iecv"][lab]["ETage"]["auc"], 3), flush=True)
pickle.dump({k: v for k, v in iecv_pred.items()}, open("iecv.pkl", "wb"))

# centre as covariate
cc = run_cv(df, FEATS + ["center"], models=["LR", "LightGBM"], forced=("center",), keep=True)
R["center_cov"] = {m: dict(auc=roc_auc_score(y, cc[m]["oof"]), ci=boot_ci(y, cc[m]["oof"], roc_auc_score)) for m in ("LR", "LightGBM")}

# ---- OOF SHAP (LightGBM, log-odds scale), primary and with centre ----
def oof_shap(fits, cols):
    S = np.zeros((len(y), len(cols)))
    I = {}
    for tr, te, sel, mod, sc in fits:
        Z = sc.transform(df.iloc[te][sel].values)
        ex = shap.TreeExplainer(mod)
        sv = ex.shap_values(Z)
        if isinstance(sv, list): sv = sv[1]
        if sv.ndim == 3: sv = sv[:, :, 1]
        for j, f in enumerate(sel):
            S[te, cols.index(f)] = sv[:, j]
        iv = ex.shap_interaction_values(Z)
        if isinstance(iv, list): iv = iv[1]
        for a in range(len(sel)):
            for b in range(a + 1, len(sel)):
                k = tuple(sorted((sel[a], sel[b])))
                I.setdefault(k, np.full(len(y), np.nan))[te] = 2 * iv[:, a, b]
    return S, I

S, I = oof_shap(prim["LightGBM"]["fits"], FEATS)
ma = np.abs(S).mean(0)
R["shap_mean_abs"] = {f: float(v) for f, v in zip(FEATS, ma)}
dom_share = {d: float(sum(ma[FEATS.index(f)] for f in fs) / ma.sum()) for d, fs in DOMAINS.items()}
R["shap_domain_share"] = dom_share
inter = {f"{a}|{b}": float(np.nanmean(np.abs(v))) for (a, b), v in I.items() if np.isfinite(v).sum() > len(y) * 0.5}
R["shap_interactions_top"] = sorted(inter.items(), key=lambda x: -x[1])[:8]
pickle.dump({"S": S, "I": I}, open("shap_oof.pkl", "wb"))
S2, _ = oof_shap(cc["LightGBM"]["fits"], FEATS + ["center"])
ma2 = np.abs(S2).mean(0); cols2 = FEATS + ["center"]
R["shap_center_cov"] = {f: float(v) for f, v in zip(cols2, ma2)}
R["shap_domain_share_center_cov"] = {d: float(sum(ma2[cols2.index(f)] for f in fs) / ma2.sum()) for d, fs in DOMAINS.items()}
R["shap_domain_share_center_cov"]["Center"] = float(ma2[-1] / ma2.sum())
print("domain shares", dom_share, R["shap_domain_share_center_cov"], flush=True)

# ---- full-data L1-logistic (descriptive Table 3), with and without centre ----
sel_full, coef_full, C_full = l1_select(df[FEATS].values, y, FEATS, seed=42)
R["full_l1"] = dict(C=float(C_full), coef={f: float(coef_full[f]) for f in FEATS if abs(coef_full[f]) > 1e-10})
_, coef_c, _ = l1_select(df[FEATS + ["center"]].values, y, FEATS + ["center"], seed=42)
R["full_l1_center"] = {f: float(v) for f, v in coef_c.items() if abs(v) > 1e-10}

# ---- sample size (Riley criteria) ----
def riley(p, r2, phi=y.mean(), S=0.9, delta=0.05, moe=0.05):
    lnl0 = phi * np.log(phi) + (1 - phi) * np.log(1 - phi)
    maxr2 = 1 - np.exp(2 * lnl0)
    n1 = p / ((S - 1) * np.log(1 - r2 / S))
    Svh = r2 / (r2 + delta * maxr2)
    n2 = p / ((Svh - 1) * np.log(1 - r2 / Svh))
    n3 = (1.96 / moe) ** 2 * phi * (1 - phi)
    return dict(n1=float(np.ceil(n1)), n2=float(np.ceil(n2)), n3=float(np.ceil(n3)), maxr2=float(maxr2), n=float(np.ceil(max(n1, n2, n3))))
obs_r2 = float(cox_snell_r2(y, prim["LR"]["oof"]))
R["sample_size"] = {"p35_r2_0.15": riley(35, 0.15), "p10_r2_0.15": riley(10, 0.15), "obs_cs_r2_LR_oof": obs_r2,
                    "p35_obs_r2": riley(35, obs_r2), "EPV": float(y.sum() / 35)}
print("sample size", R["sample_size"], flush=True)

json.dump(R, open("res2.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0), flush=True)
