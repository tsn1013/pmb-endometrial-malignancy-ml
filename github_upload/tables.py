"""Builds all table contents (main + supplementary) from the result files."""
import sys, json, pickle
import numpy as np
from sklearn.metrics import brier_score_loss
from pipeline import load, DOMAINS, LABEL, cal_int_slope, boot_ci

R1 = json.load(open("res1.json")); R2 = json.load(open("res2.json"))
R3 = json.load(open("res3.json"))
df, FEATS = load(); y = df["pathology"].values
seqp = pickle.load(open("seq.pkl", "rb"))
dom_of = {f: d for d, fs in DOMAINS.items() for f in fs}
DOMN = {"Ultrasound": "Ultrasound", "Demographic/history": "Demographic/history", "Metabolic": "Metabolic",
        "Coagulation/haematological": "Coagulation/haematological"}
NAME = {"LR": "Logistic regression", "SVM": "Support vector machine", "RF": "Random forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
f3 = lambda v: f"{v:.3f}"
ci3 = lambda v, c: f"{v:.3f} ({c[0]:.3f}–{c[1]:.3f})"
ci2 = lambda v, c: f"{v:.2f} ({c[0]:.2f} to {c[1]:.2f})"
def lab(f): return LABEL.get(f, f.strip())
T = {}

# Table 3
sf10 = R1["sel_freq_primary"]; sf100 = R1["sel_freq_repeated"]; coef = R2["full_l1"]["coef"]
rows = []
for f in sorted(FEATS, key=lambda f: (-sf100[f], -abs(coef.get(f, 0)))):
    if sf100[f] < 50: continue
    c = coef.get(f)
    rows.append([lab(f), DOMN[dom_of[f]], str(sf10[f]), str(sf100[f]), f"{c:+.3f}" if c is not None else "–"])
T["t3"] = (["Predictor", "Domain", "Selected (of 10 primary folds)", "Selected (of 100 repeated folds)", "Full-data coefficient"], rows)
rows = []
for f in sorted(FEATS, key=lambda f: (-sf100[f], -abs(coef.get(f, 0)))):
    c = coef.get(f)
    rows.append([lab(f), DOMN[dom_of[f]], str(sf10[f]), str(sf100[f]), f"{c:+.3f}" if c is not None else "0 (not retained)"])
T["s3"] = (T["t3"][0], rows)

# Table 4
rows = []
for m in ["LR", "SVM", "RF", "XGBoost", "LightGBM"]:
    x = R1["primary"][m]; r = R1["repeated"][m]
    rows.append([NAME[m], f"{x['auc_fold_mean']:.3f} ± {x['auc_fold_sd']:.3f}", ci3(x["auc_pooled"], x["auc_ci"]),
                 f"{r['mean']:.3f} ({r['min']:.3f}–{r['max']:.3f})", ci3(x["brier"], x["brier_ci"]),
                 ci2(x["citl"], x["citl_ci"]), ci2(x["slope"], x["slope_ci"])])
rc = R2["recal"]
rows.append(["LightGBM, recalibrated within training folds", "–", ci3(rc["auc"], rc["ci"]), "–", ci3(rc["brier"], rc["brier_ci"]),
             ci2(rc["citl"], rc["citl_ci"]), ci2(rc["slope"], rc["slope_ci"])])
pR = seqp["pR"]; ref = R2["reference"]["ET+age LR"]
c_i, c_s = cal_int_slope(y, pR)
rows.append(["Reference: logistic regression, endometrial thickness + age", f"{ref['fold_mean']:.3f} ± {ref['fold_sd']:.3f}",
             ci3(ref["auc"], ref["ci"]), "–", ci3(brier_score_loss(y, pR), boot_ci(y, pR, brier_score_loss)),
             ci2(c_i, boot_ci(y, pR, lambda a, b: cal_int_slope(a, b)[0], B=1000)),
             ci2(c_s, boot_ci(y, pR, lambda a, b: cal_int_slope(a, b)[1], B=1000))])
T["t4"] = (["Model", "AUC, fold mean ± SD", "Pooled AUC (95% CI)", "Repeated CV AUC, mean (range)", "Brier score (95% CI)",
            "Calibration intercept (95% CI)", "Calibration slope (95% CI)"], rows)

# Table 5
from statsmodels.stats.proportion import proportion_confint
def wci(k, n):  # proportion with 95% Wilson score interval
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return f"{k / n:.3f} ({lo:.3f}–{hi:.3f})"
def trow(name, d):
    tp, fn, tn, fp = d["tp"], d["fn"], d["tn"], d["fp"]
    return [name, wci(tp, tp + fn), wci(tn, tn + fp), wci(tp, tp + fp), wci(tn, tn + fn), f3(d["bacc"]), str(fn),
            f"{d['neg_frac']*100:.1f}"]
rows = [trow("LightGBM, threshold 0.50", R2["fixed_thr"]["0.5"])]
for t in ["0.05", "0.1", "0.15", "0.2"]:
    rows.append(trow(f"LightGBM recalibrated, threshold {float(t):.2f}", R2["fixed_thr_recal"][t]))
for t, nm in (("0.9", "90%"), ("0.95", "95%")):
    rows.append(trow(f"LightGBM, threshold targeting {nm} sensitivity (chosen in training folds)", R2["nested_thr"][t]))
for t in ["0.1", "0.15"]:
    rows.append(trow(f"Reference (ET + age), threshold {float(t):.2f}", R2["ref_fixed_thr"][t]))
for c in ["4", "5"]:
    rows.append(trow(f"Endometrial thickness ≥ {c} mm", R2["et_cutoffs"][c]))
T["t5"] = (["Model and threshold", "Sensitivity (95% CI)", "Specificity (95% CI)", "PPV (95% CI)", "NPV (95% CI)", "Balanced accuracy", "Missed malignancies (n)", "Classified low risk (%)"], rows)

# Table 6
pk = {"M1": "M1 Ultrasound", "M2": "M2 +Demographic/history", "M3": "M3 +Metabolic", "M4": "M4 +Coagulation/haematological (full)"}
rk = {"M1": "M1 Ultrasound", "M2": "M2 +Demographic/history", "M3": "M3 +Metabolic", "M4": "M4 Full"}
desc = {"M1": "M1: ultrasound (3)", "M2": "M2: M1 + demographic/history (17)", "M3": "M2 + metabolic (22)", "M4": "M3 + coagulation/haematological (35)"}
desc["M3"] = "M3: M2 + metabolic (22)"; desc["M4"] = "M4: M3 + coagulation/haematological (35)"
prev = {"M2": "M1", "M3": "M2", "M4": "M3"}
def iec(key, lab_, m):
    if key == "M4 Full": d = R2["iecv"][lab_][m]
    elif key == "ET+age" and m == "LR": d = R2["iecv"][lab_]["ETage"]
    else: d = R3[key][f"{lab_}|{m}"]
    return ci3(d["auc"], d["ci"])
rows = [["Reference: ET + age (2)", ci3(ref["auc"], ref["ci"]), f"{R2['reference']['ET+age LightGBM']['auc']:.3f}", "–",
         iec("ET+age", "A->B", "LR"), iec("ET+age", "A->B", "LightGBM"), iec("ET+age", "B->A", "LR"), iec("ET+age", "B->A", "LightGBM")]]
for k in ["M1", "M2", "M3", "M4"]:
    a = R2["sequential"][f"{pk[k]}|LR"]; b = R2["sequential"][f"{pk[k]}|LightGBM"]
    if k == "M1":
        d = R2["sequential_delta"]["M1 vs ET+age|LightGBM"]; dtxt = f"{d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f}) vs reference"
    else:
        d = R2["sequential_delta"][f"{pk[k]} vs {pk[prev[k]]}|LightGBM"]; dtxt = f"{d[0]:+.3f} ({d[1]:+.3f} to {d[2]:+.3f})"
    rows.append([desc[k], ci3(a["auc"], a["ci"]), ci3(b["auc"], b["ci"]), dtxt,
                 iec(rk[k], "A->B", "LR"), iec(rk[k], "A->B", "LightGBM"), iec(rk[k], "B->A", "LR"), iec(rk[k], "B->A", "LightGBM")])
T["t6"] = (["Model (candidate predictors, n)", "Pooled CV: LR", "Pooled CV: LightGBM", "Δ AUC, LightGBM vs previous model (95% CI)",
            "A → B: LR", "A → B: LightGBM", "B → A: LR", "B → A: LightGBM"], rows)
T["t6_lr_deltas"] = {k: R2["sequential_delta"][k] for k in R2["sequential_delta"] if k.endswith("|LR")}

# S2 centre table
VN = {"Endometrial thickness": "Endometrial thickness (mm)", "Non-uniform echogenicity ": "Non-uniform echogenicity, n (%)",
      "intrauterine occupying": "Intracavitary lesion, n (%)", "Age": "Age (years)", "years since menopause": "Years since menopause",
      "Diabetes": "Diabetes mellitus, n (%)", "Hypertension": "Hypertension, n (%)", "HDL": "HDL-C (mmol/L)", "TCHO": "TC (mmol/L)",
      "TG": "TG (mmol/L)", "LDL": "LDL-C (mmol/L)", "glucose": "Fasting glucose (mmol/L)", "FIB": "Fibrinogen (g/L)",
      "APTT": "APTT (s)", "PT": "PT (s)", "WBC": "WBC (×10⁹/L)"}
ev = R2["center_events"]
rows = [["Women, n", str(ev["A"][0]), str(ev["B"][0]), ""],
        ["Endometrial malignancy, n (%)", f"{ev['A'][1]} ({ev['A'][1]/ev['A'][0]*100:.1f})", f"{ev['B'][1]} ({ev['B'][1]/ev['B'][0]*100:.1f})", "<0.001" if False else "0.001"]]
from scipy.stats import chi2_contingency
import pandas as pd
pv = chi2_contingency(pd.crosstab(df["center"], df["pathology"]), correction=False)[1]
rows[1][3] = "<0.001" if pv < 0.001 else f"{pv:.3f}"
for r in R2["center_table"]:
    p = r["p"]; rows.append([VN[r["var"]], r["A"], r["B"], "<0.001" if p < 0.001 else f"{p:.3f}"])
T["s2"] = (["Characteristic", "Center A (Hohhot)", "Center B (Jinan)", "P value"], rows)

# S4 internal-external validation, all models
rows = []
for labd, nm in (("A->B", "Train A → test B"), ("B->A", "Train B → test A")):
    d = R2["iecv"][labd]
    for m in ["LR", "SVM", "RF", "XGBoost", "LightGBM"]:
        x = d[m]
        rows.append([nm, NAME[m], ci3(x["auc"], x["ci"]), f3(x["brier"]), f"{x['citl']:.2f}", f"{x['slope']:.2f}",
                     f"{x['mean_pred']:.3f} / {x['obs']:.3f}", f"{x['t50']['sens']:.3f} / {x['t50']['spec']:.3f}"])
    rows.append([nm, "Reference (ET + age)", ci3(d["ETage"]["auc"], d["ETage"]["ci"]), "–", "–", "–", "–", "–"])
    t9 = d["thr90"]
    rows.append([nm, "LightGBM, threshold targeting 90% sensitivity in training center", "–", "–", "–", "–", "–",
                 f"{t9['sens']:.3f} / {t9['spec']:.3f} (NPV {t9['npv']:.3f}; missed {t9['fn']})"])
T["s4"] = (["Direction", "Model", "AUC (95% CI)", "Brier", "Calibration intercept", "Calibration slope", "Mean predicted / observed risk", "Sensitivity / specificity at 0.50"], rows)

# S6 single-domain
rows = []
for dn in DOMAINS:
    a = R2["single"][f"{dn}|LR"]; b = R2["single"][f"{dn}|LightGBM"]
    rows.append([dn, str(a["n_pool"]), ci3(a["auc"], a["ci"]), ci3(b["auc"], b["ci"])])
T["s6"] = (["Domain", "Candidate predictors (n)", "Logistic regression AUC (95% CI)", "LightGBM AUC (95% CI)"], rows)

# S7 sample size
ss = R2["sample_size"]
rows = [["35 parameters, anticipated Cox–Snell R² 0.15", f"{ss['p35_r2_0.15']['n1']:.0f}", f"{ss['p35_r2_0.15']['n2']:.0f}", f"{ss['p35_r2_0.15']['n3']:.0f}", f"{ss['p35_r2_0.15']['n']:.0f}"],
        [f"35 parameters, Cox–Snell R² {ss['obs_cs_r2_LR_oof']:.2f} (cross-validated logistic regression)", f"{ss['p35_obs_r2']['n1']:.0f}", f"{ss['p35_obs_r2']['n2']:.0f}", f"{ss['p35_obs_r2']['n3']:.0f}", f"{ss['p35_obs_r2']['n']:.0f}"],
        ["10 parameters, anticipated Cox–Snell R² 0.15", f"{ss['p10_r2_0.15']['n1']:.0f}", f"{ss['p10_r2_0.15']['n2']:.0f}", f"{ss['p10_r2_0.15']['n3']:.0f}", f"{ss['p10_r2_0.15']['n']:.0f}"]]
T["s7"] = (["Scenario", "Criterion 1 (shrinkage ≥ 0.90)", "Criterion 2 (optimism in R²N ≤ 0.05)", "Criterion 3 (overall risk ± 0.05)", "Required n"], rows)

json.dump(T, open("tables.json", "w"), indent=1, ensure_ascii=False)
for k, v in T.items():
    if k.startswith("t6_"): continue
    h, r = v
    print(k, h); [print("   ", x) for x in r[:20]]
