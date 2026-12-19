"""Nested-selection pipeline for the PMB endometrial malignancy revision.

Feature selection (L1-penalised logistic regression, penalty chosen by inner CV)
and z-scaling are fitted inside each training fold only.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import statsmodels.api as sm

warnings.filterwarnings("ignore")

import os
# Path to the analysis spreadsheet; override with the environment variable PMB_DATA.
DATA = os.environ.get("PMB_DATA", "data/analysis_data.xlsx")
EXCLUDE = ["Patient ID", "pathology", "Group", "Doctor1", "Doctor2", "Clinical Confidence Score"]

US = ["Endometrial thickness", "intrauterine occupying", "Non-uniform echogenicity "]
DEMO = ["Age", "Gravidity", "Parity", "menarche age", "menopause age", "years since menopause",
        "tumor history 1", "tamoxifen use", "tumor history 2", "Fibroids", "IUD",
        "Hypertension", "Diabetes", "coronary heart disease"]
METAB = ["glucose", "TCHO", "TG", "LDL", "HDL"]
COAGHAEM = ["PT", "Ptper", "INR", "APTT", "TT", "FIB", "WBC", "neutrophil", "lymphocyte",
            "monocyte", "RBC", "HGB", "PLT"]
DOMAINS = {"Ultrasound": US, "Demographic/history": DEMO, "Metabolic": METAB,
           "Coagulation/haematological": COAGHAEM}

LABEL = {"Endometrial thickness": "Endometrial thickness", "intrauterine occupying": "Intracavitary lesion",
         "Non-uniform echogenicity ": "Non-uniform echogenicity", "Age": "Age", "Gravidity": "Gravidity",
         "Parity": "Parity", "menarche age": "Age at menarche", "menopause age": "Age at menopause",
         "years since menopause": "Years since menopause", "tumor history 1": "History of other malignancy",
         "tamoxifen use": "Tamoxifen use", "tumor history 2": "Family history of malignancy",
         "Fibroids": "Uterine fibroids", "IUD": "Intrauterine device", "Hypertension": "Hypertension",
         "Diabetes": "Diabetes mellitus", "coronary heart disease": "Coronary heart disease",
         "PT": "PT", "Ptper": "PT%", "INR": "INR", "APTT": "APTT", "TT": "TT", "FIB": "Fibrinogen",
         "WBC": "WBC", "neutrophil": "Neutrophils", "lymphocyte": "Lymphocytes", "monocyte": "Monocytes",
         "RBC": "RBC", "HGB": "Haemoglobin", "PLT": "Platelets", "glucose": "Fasting glucose",
         "TCHO": "TC", "TG": "TG", "LDL": "LDL-C", "HDL": "HDL-C", "center": "Center"}


def load():
    df = pd.read_excel(DATA)
    feats = [c for c in df.columns if c not in EXCLUDE]
    assert set(feats) == set(US + DEMO + METAB + COAGHAEM), "domain map mismatch"
    feats = US + DEMO + METAB + COAGHAEM
    df["center"] = df["Group"].astype(int)
    return df, feats


def make_model(name):
    if name == "LR":
        return LogisticRegression(C=1.0, penalty="l2", max_iter=5000, random_state=42)
    if name == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42)
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss",
                             verbosity=0, random_state=42, n_jobs=1)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, num_leaves=31,
                              verbose=-1, random_state=42, n_jobs=1)
    raise ValueError(name)


MODELS = ["LR", "SVM", "RF", "XGBoost", "LightGBM"]


def l1_select(Xtr, ytr, cols, forced=(), seed=42):
    """Fit scaler + L1-logistic with inner 5-fold CV on training data; return selected column names."""
    sc = StandardScaler().fit(Xtr)
    Z = sc.transform(Xtr)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    lr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 25), penalty="l1", solver="liblinear",
                              cv=inner, scoring="neg_log_loss", max_iter=5000, random_state=seed)
    lr.fit(Z, ytr)
    coef = lr.coef_.ravel()
    sel = [c for c, b in zip(cols, coef) if abs(b) > 1e-10]
    for f in forced:
        if f not in sel:
            sel.append(f)
    if not sel:
        sel = [cols[int(np.argmax(np.abs(coef)))]]
    return sel, dict(zip(cols, coef)), lr.C_[0]


def fit_predict(name, Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    m = make_model(name)
    m.fit(sc.transform(Xtr), ytr)
    return m, sc, m.predict_proba(sc.transform(Xte))[:, 1]


def run_cv(df, pool, models=MODELS, n_splits=10, seed=42, select=True, forced=(), keep=False):
    """Stratified K-fold with fold-nested selection. Returns dict per model."""
    y = df["pathology"].values
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    out = {m: {"oof": np.zeros(len(y)), "fold_auc": [], "fits": []} for m in models}
    sel_log = []
    for k, (tr, te) in enumerate(skf.split(df, y)):
        if select:
            sel, _, _ = l1_select(df.iloc[tr][pool].values, y[tr], pool, forced=forced, seed=seed + k)
        else:
            sel = list(pool)
        sel_log.append(sel)
        for m in models:
            mod, sc, p = fit_predict(m, df.iloc[tr][sel].values, y[tr], df.iloc[te][sel].values)
            out[m]["oof"][te] = p
            out[m]["fold_auc"].append(roc_auc_score(y[te], p))
            if keep:
                out[m]["fits"].append((tr, te, sel, mod, sc))
    for m in models:
        out[m]["sel"] = sel_log
    return out


# ---------- metrics ----------

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cal_int_slope(y, p):
    lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(citl), float(slope)


def thr_metrics(y, p, t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn); spec = tn / (tn + fp)
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return dict(thr=t, tp=tp, fn=fn, tn=tn, fp=fp, sens=sens, spec=spec, ppv=ppv, npv=npv,
                bacc=(sens + spec) / 2, neg_frac=(tn + fn) / len(y))


def boot_ci(y, p, fn, B=2000, seed=1):
    rng = np.random.default_rng(seed)
    n = len(y); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    vals = np.array(vals)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_diff_auc(y, p1, p0, B=2000, seed=2):
    rng = np.random.default_rng(seed)
    n = len(y); d = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i]))
    d = np.array(d)
    return float(roc_auc_score(y, p1) - roc_auc_score(y, p0)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def net_benefit(y, p, thr):
    n = len(y); out = []
    for t in thr:
        pred = p >= t
        tp = ((pred) & (y == 1)).sum(); fp = ((pred) & (y == 0)).sum()
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def cox_snell_r2(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    phi = y.mean()
    ll0 = len(y) * (phi * np.log(phi) + (1 - phi) * np.log(1 - phi))
    return 1 - np.exp(2 * (ll0 - ll) / len(y))
