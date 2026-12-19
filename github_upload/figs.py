import sys, json, pickle, math
import numpy as np, pandas as pd, shap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.calibration import calibration_curve
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from scipy.stats import pointbiserialr
from pipeline import *

OUT = "fig/"
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 7.8, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06, "axes.edgecolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
    "axes.labelcolor": "#191919", "text.color": "#191919"})
COL = {"LightGBM": "#257de0", "XGBoost": "#f47230", "RF": "#00b894", "SVM": "#f2a600", "LR": "#ee7fac"}
LS = {"LightGBM": "-", "XGBoost": "--", "RF": "-.", "SVM": ":", "LR": (0, (5, 1, 1, 1))}
MK = {"LightGBM": "o", "XGBoost": "s", "RF": "^", "SVM": "D", "LR": "v"}
NAME = {"LR": "Logistic regression", "SVM": "SVM", "RF": "Random forest", "XGBoost": "XGBoost", "LightGBM": "LightGBM"}
DCOL = {"Ultrasound": "#257de0", "Demographic/history": "#f47230", "Metabolic": "#00b894", "Coagulation/haematological": "#f2a600"}
GREY = "#7a7a7a"

df, FEATS = load(); y = df["pathology"].values
prim = pickle.load(open("prim.pkl", "rb"))
R1 = json.load(open("res1.json")); R2 = json.load(open("res2.json"))
R3 = json.load(open("res3.json"))
seqp = pickle.load(open("seq.pkl", "rb"))
pLc = np.load("pLc.npy")
SH = pickle.load(open("shap_oof.pkl", "rb"))
iecv = pickle.load(open("iecv.pkl", "rb"))
def lab(f): return LABEL.get(f, f.strip())
def tag(ax, t): ax.text(-0.13, 1.04, t, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")

# ---------- Figure 2 ----------
fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1, 1, 0.85], "wspace": 0.32})
ax = axs[0]
for m in ["LightGBM", "XGBoost", "RF", "SVM", "LR"]:
    p = prim[m]["oof"]; f, t, _ = roc_curve(y, p); x = R1["primary"][m]
    ax.plot(f, t, color=COL[m], ls=LS[m], lw=1.8 if m == "LightGBM" else 1.4,
            label=f"{NAME[m]}  {x['auc_pooled']:.3f} ({x['auc_ci'][0]:.3f}–{x['auc_ci'][1]:.3f})")
pR = seqp["pR"]; f, t, _ = roc_curve(y, pR)
ax.plot(f, t, color=GREY, lw=1.2, ls="--", label=f"ET + age (reference)  {R2['reference']['ET+age LR']['auc']:.3f}")
ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7, ls=":")
ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity"); ax.set_aspect("equal")
ax.legend(loc="lower right", title="AUC (95% CI)", title_fontsize=7.8, handlelength=2.4); tag(ax, "A")
ax = axs[1]
for m in ["LightGBM", "XGBoost", "RF", "SVM", "LR"]:
    pt, pp = calibration_curve(y, prim[m]["oof"], n_bins=10, strategy="quantile")
    ax.plot(pp, pt, color=COL[m], ls=LS[m], marker=MK[m], ms=4, lw=1.2, label=NAME[m])
pt, pp = calibration_curve(y, pLc, n_bins=10, strategy="quantile")
ax.plot(pp, pt, color=COL["LightGBM"], marker="o", mfc="white", ms=5, lw=1.8, ls="-",
        label="LightGBM, recalibrated in training folds")
ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls=":")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
ax.set_xlabel("Predicted probability (decile means)"); ax.set_ylabel("Observed proportion malignant")
ax.legend(loc="upper left", handlelength=2.2, fontsize=7.2, bbox_to_anchor=(0.0, 1.0)); ax.set_ylim(-0.02, 1.25); ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0]); tag(ax, "B")
ax = axs[2]
names = ["LightGBM", "XGBoost", "RF", "SVM", "LR"]; vals = [R1["primary"][m]["brier"] for m in names]
cis = [R1["primary"][m]["brier_ci"] for m in names]
vals.append(R2["recal"]["brier"]); cis.append(R2["recal"]["brier_ci"])
xl = ["Light-\nGBM", "XG-\nBoost", "RF", "SVM", "LR", "Light-\nGBM\nrecal."]
cols = [COL[m] for m in names] + [COL["LightGBM"]]
for i, (v, c, cc) in enumerate(zip(vals, cis, cols)):
    ax.bar(i, v, width=0.62, color=cc, alpha=1 if i < 5 else 0.45, edgecolor="white", linewidth=2)
    ax.errorbar(i, v, yerr=[[v - c[0]], [c[1] - v]], color="#333333", lw=0.8, capsize=2.5)
    ax.text(i, c[1] + 0.004, f"{v:.3f}", ha="center", fontsize=7.6, color="#191919")
ax.axhline(0.171, color=GREY, ls="--", lw=0.9)
ax.text(5.4, 0.1735, "No-information Brier\n(prevalence 21.9%) = 0.171", ha="right", va="bottom", fontsize=7.2, color="#555555")
ax.set_xticks(range(6)); ax.set_xticklabels(xl, fontsize=7.8); ax.set_ylim(0, 0.2)
ax.set_ylabel("Brier score (95% CI; lower is better)"); tag(ax, "C")
plt.savefig(OUT + "Figure2.png", dpi=400); plt.close()

# ---------- Figure 5: OOF SHAP ----------
S = SH["S"]; ma = np.abs(S).mean(0); order = np.argsort(ma)[::-1][:15]
fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [0.8, 1.2], "wspace": 0.55})
ax = axs[0]
dom_of = {f: d for d, fs in DOMAINS.items() for f in fs}
yy = np.arange(len(order))[::-1]
for yi, j in zip(yy, order):
    ax.barh(yi, ma[j], color=DCOL[dom_of[FEATS[j]]], height=0.65, edgecolor="white")
    ax.text(ma[j] + 0.03, yi, f"{ma[j]:.2f}", va="center", fontsize=7.4)
ax.set_yticks(yy); ax.set_yticklabels([lab(FEATS[j]) for j in order])
ax.set_xlabel("Mean |SHAP value| (log-odds)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in DCOL.values()], labels=list(DCOL.keys()),
          loc="lower right", title="Domain", title_fontsize=7.8)
tag(ax, "A")
ax = axs[1]; rng = np.random.default_rng(0)
for yi, j in zip(yy, order):
    v = df[FEATS[j]].values.astype(float); r = pd.Series(v).rank(pct=True).values
    nz = S[:, j] != 0
    jit = rng.normal(0, 0.11, nz.sum())
    sc = ax.scatter(S[nz, j], yi + jit, c=r[nz], cmap="coolwarm", s=5, alpha=0.75, vmin=0, vmax=1, linewidths=0, rasterized=True)
ax.axvline(0, color="#999999", lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels([lab(FEATS[j]) for j in order])
ax.set_xlabel("SHAP value (log-odds of malignancy; out-of-fold)")
cb = plt.colorbar(sc, ax=ax, shrink=0.5, aspect=20, pad=0.02); cb.set_ticks([0, 1]); cb.set_ticklabels(["Low", "High"])
cb.set_label("Predictor value (within-predictor rank)", fontsize=8)
tag(ax, "B")
plt.savefig(OUT + "Figure5.png", dpi=400); plt.close()  # SHAP summary (Figure 5)

# ---------- Figure 4: sequential domain models, pooled CV vs internal-external ----------
steps = ["ET+age", "M1 Ultrasound", "M2 +Demographic/history", "M3 +Metabolic", "M4 Full"]
xlab = ["Ref.\nET+age", "M1\nUS", "M2\n+Demo.", "M3\n+Metab.", "M4\n+Coag./\nhaem."]
pooled_key = {"M1 Ultrasound": "M1 Ultrasound", "M2 +Demographic/history": "M2 +Demographic/history",
              "M3 +Metabolic": "M3 +Metabolic", "M4 Full": "M4 +Coagulation/haematological (full)"}
fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, gridspec_kw={"wspace": 0.12})
for k, (ax, title) in enumerate(zip(axs, ["Pooled 10-fold cross-validation", "Train Center A → test Center B", "Train Center B → test Center A"])):
    for m, dx in (("LR", -0.1), ("LightGBM", 0.1)):
        xs, ys, lo, hi = [], [], [], []
        for i, s in enumerate(steps):
            if k == 0:
                if s == "ET+age":
                    if m == "LR":
                        d = R2["reference"]["ET+age LR"]; a, c = d["auc"], d["ci"]
                    else:
                        a = R2["reference"]["ET+age LightGBM"]["auc"]; c = [a, a]
                else:
                    d = R2["sequential"][f"{pooled_key[s]}|{m}"]; a, c = d["auc"], d["ci"]
            else:
                d = R3[s][f"{'A->B' if k == 1 else 'B->A'}|{m}"]; a, c = d["auc"], d["ci"]
            xs.append(i + dx); ys.append(a); lo.append(a - c[0]); hi.append(c[1] - a)
        ax.errorbar(xs, ys, yerr=[lo, hi], color=COL[m], marker=MK[m], ms=6, lw=1.4, capsize=2.5,
                    mec="white", mew=0.8, label=NAME[m])
    ax.set_xticks(range(len(steps))); ax.set_xticklabels(xlab, fontsize=8)
    ax.set_title(title, fontsize=9.5, loc="left"); ax.set_xlim(-0.5, len(steps) - 0.3)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel("AUC (95% bootstrap CI)"); axs[0].set_ylim(0.55, 0.97)
axs[0].legend(loc="lower right"); tag(axs[0], "A"); tag(axs[1], "B"); tag(axs[2], "C")
plt.savefig(OUT + "Figure4.png", dpi=400); plt.close()

# ---------- Figure 6: interactions in original units ----------
I = SH["I"]
pairs = [("Endometrial thickness", "Non-uniform echogenicity "), ("HDL", "TCHO"), ("Endometrial thickness", "HDL"), ("APTT", "Endometrial thickness")]
units = {"Endometrial thickness": "mm", "HDL": "mmol/L", "TCHO": "mmol/L", "APTT": "s"}
fig, axs = plt.subplots(2, 2, figsize=(10, 8), gridspec_kw={"hspace": 0.38, "wspace": 0.3})
for ax, (a, b), t in zip(axs.ravel(), pairs, "ABCD"):
    key = tuple(sorted((a, b))); v = I[key]; ok = np.isfinite(v)
    xa = df[a].values.astype(float); cb_ = df[b].values.astype(float)
    if set(np.unique(cb_)) <= {0, 1}:
        for val, c, nm in ((0, "#257de0", "Absent"), (1, "#f47230", "Present")):
            s = ok & (cb_ == val)
            ax.scatter(xa[s], v[s], s=9, color=c, alpha=0.7, linewidths=0, label=f"{lab(b)}: {nm}")
        ax.legend(loc="best")
    else:
        sc = ax.scatter(xa[ok], v[ok], c=cb_[ok], cmap="coolwarm", s=9, alpha=0.75, linewidths=0,
                        vmin=np.percentile(cb_, 5), vmax=np.percentile(cb_, 95))
        cbar = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.02); cbar.set_label(f"{lab(b)} ({units.get(b, '')})", fontsize=8)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xlabel(f"{lab(a)} ({units.get(a, '')})"); ax.set_ylabel("SHAP interaction value (log-odds)")
    ax.set_title(f"{lab(a)} × {lab(b)}", fontsize=9.5, loc="left"); tag(ax, t)
    if a == "Endometrial thickness": ax.set_xlim(0, np.percentile(xa, 99.5))
plt.savefig(OUT + "Figure6.png", dpi=400); plt.close()  # SHAP interactions (Figure 6)

# ---------- Figure 3: decision curve ----------
d = R2["dca"]; thr = np.array(d["thr"]); m = thr <= 0.40
fig, ax = plt.subplots(figsize=(6.6, 4.3))
ax.plot(thr[m], np.array(d["LightGBM_recal"])[m], color=COL["LightGBM"], lw=1.9, label="LightGBM (recalibrated), all domains")
ax.plot(thr[m], np.array(d["LR"])[m], color=COL["LR"], lw=1.4, ls=LS["LR"], label="Logistic regression, all domains")
ax.plot(thr[m], np.array(d["ETage"])[m], color=GREY, lw=1.4, ls="--", label="ET + age (reference)")
ax.plot(thr[m], np.array(d["all"])[m], color="#333333", lw=0.9, ls=":", label="Sample all")
ax.axhline(0, color="#333333", lw=0.9, label="Sample none")
ax.set_ylim(-0.03, 0.23); ax.set_xlim(0, 0.40)
ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
ax.grid(color="#eeeeee", lw=0.6); ax.set_axisbelow(True); ax.legend(loc="upper right")
plt.savefig(OUT + "Figure3.png", dpi=400); plt.close()  # decision curves (Figure 3)
print("main figures done", flush=True)
if os.environ.get("MAIN_ONLY"): sys.exit(0)

# ================= Supplementary =================
X = df[FEATS].values.astype(float); Z = StandardScaler().fit_transform(X)
# S1 point-biserial
r = np.array([pointbiserialr(y, df[f].astype(float))[0] for f in FEATS])
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(range(len(FEATS)), r, color=[DCOL[dom_of[f]] for f in FEATS], edgecolor="white")
ax.axhline(0, color="#333", lw=0.6)
ax.set_xticks(range(len(FEATS))); ax.set_xticklabels([lab(f) for f in FEATS], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("Point-biserial r with malignancy")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in DCOL.values()], labels=list(DCOL.keys()), ncol=4, loc="upper right")
plt.savefig(OUT + "FigureS1.png", dpi=600); plt.close()
# S2 Spearman heatmap
C = df[FEATS].astype(float).corr(method="spearman").values
fig, ax = plt.subplots(figsize=(10, 9))
mask = np.triu(np.ones_like(C, bool), 1); Cm = np.ma.array(C, mask=mask)
im = ax.imshow(Cm, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATS))); ax.set_xticklabels([lab(f) for f in FEATS], rotation=70, ha="right", fontsize=7.5)
ax.set_yticks(range(len(FEATS))); ax.set_yticklabels([lab(f) for f in FEATS], fontsize=7.5)
ax.spines[:].set_visible(False)
cb = plt.colorbar(im, ax=ax, shrink=0.6); cb.set_label("Spearman ρ")
plt.savefig(OUT + "FigureS2.png", dpi=600); plt.close()
# S3/S4 ANOVA
F, _ = f_classif(Z, y); o = np.argsort(F)[::-1]
fig, ax = plt.subplots(figsize=(6, 4))
top = o[:10][::-1]
ax.barh(range(10), F[top], color=[DCOL[dom_of[FEATS[j]]] for j in top], edgecolor="white")
for i, j in enumerate(top): ax.text(F[j] + 3, i, f"{F[j]:.1f}", va="center", fontsize=7.5)
ax.set_yticks(range(10)); ax.set_yticklabels([lab(FEATS[j]) for j in top]); ax.set_xlabel("ANOVA F value")
plt.savefig(OUT + "FigureS3.png", dpi=600); plt.close()
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(range(len(FEATS)), F, color=[DCOL[dom_of[f]] for f in FEATS], edgecolor="white")
ax.set_xticks(range(len(FEATS))); ax.set_xticklabels([lab(f) for f in FEATS], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("ANOVA F value")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in DCOL.values()], labels=list(DCOL.keys()), ncol=4, loc="upper right")
plt.savefig(OUT + "FigureS4.png", dpi=600); plt.close()
# S6 confusion matrices at 0.5 (nested OOF)
fig, axs = plt.subplots(1, 5, figsize=(14, 3.2))
for ax, mm in zip(axs, ["LR", "SVM", "RF", "XGBoost", "LightGBM"]):
    cm = confusion_matrix(y, (prim[mm]["oof"] >= 0.5).astype(int))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=500)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12, color="white" if cm[i, j] > 250 else "#191919")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Non-malig.", "Malignant"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Non-malig.", "Malignant"])
    ax.set_title(NAME[mm], fontsize=10); ax.set_xlabel("Predicted (threshold 0.50)")
    ax.spines[:].set_visible(False)
axs[0].set_ylabel("Observed")
plt.savefig(OUT + "FigureS6.png", dpi=600); plt.close()
# S7 OOF SHAP beeswarm RF / XGB / LGBM, common order
def oof_s(mm):
    Sx = np.zeros((len(y), len(FEATS)))
    for tr, te, sel, mod, sc in prim[mm]["fits"]:
        Zt = sc.transform(df.iloc[te][sel].values)
        sv = shap.TreeExplainer(mod).shap_values(Zt)
        if isinstance(sv, list): sv = sv[1]
        if sv.ndim == 3: sv = sv[:, :, 1]
        for j, f in enumerate(sel): Sx[te, FEATS.index(f)] = sv[:, j]
    return Sx
SS = {"RF": oof_s("RF"), "XGBoost": oof_s("XGBoost"), "LightGBM": S}
fig, axs = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, mm in zip(axs, ["RF", "XGBoost", "LightGBM"]):
    Sx = SS[mm]
    for yi, j in zip(yy, order):
        v = df[FEATS[j]].values.astype(float); rk = pd.Series(v).rank(pct=True).values; nz = Sx[:, j] != 0
        ax.scatter(Sx[nz, j], yi + rng.normal(0, 0.11, nz.sum()), c=rk[nz], cmap="coolwarm", s=4, alpha=0.75, vmin=0, vmax=1, linewidths=0, rasterized=True)
    ax.axvline(0, color="#999", lw=0.6); ax.set_title(NAME[mm] + (" (primary)" if mm == "LightGBM" else ""), fontsize=10)
    ax.set_xlabel("SHAP value (RF: probability; XGBoost/LightGBM: log-odds)" if mm == "RF" else "SHAP value (log-odds)", fontsize=8)
axs[0].set_yticks(yy); axs[0].set_yticklabels([lab(FEATS[j]) for j in order])
plt.savefig(OUT + "FigureS7.png", dpi=600); plt.close()
# S8 domain shares (ring)
sh = R2["shap_domain_share"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
dm = {d: sum(ma[FEATS.index(f)] for f in fs) for d, fs in DOMAINS.items()}
ordd = sorted(dm, key=lambda k: -dm[k])
a1.barh(range(4)[::-1], [dm[k] for k in ordd], color=[DCOL[k] for k in ordd], edgecolor="white", height=0.6)
a1.set_yticks(range(4)[::-1]); a1.set_yticklabels(ordd); a1.set_xlabel("Sum of mean |SHAP| (log-odds)")
for i, k in zip(range(4)[::-1], ordd): a1.text(dm[k] + 0.05, i, f"{sh[k]*100:.1f}%", va="center", fontsize=8)
w, _ = a2.pie([sh[k] for k in ordd], colors=[DCOL[k] for k in ordd], startangle=90, counterclock=False,
              wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2))
a2.set_aspect("equal")
for wd, k in zip(w, ordd):
    ang = (wd.theta1 + wd.theta2) / 2; xx, yy2 = 1.18 * math.cos(math.radians(ang)), 1.18 * math.sin(math.radians(ang))
    a2.text(xx, yy2, f"{k}\n{sh[k]*100:.1f}%", ha="center", va="center", fontsize=7.6)
plt.savefig(OUT + "FigureS8.png", dpi=600); plt.close()
# S9 IECV calibration
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, labd in zip(axs, ["A->B", "B->A"]):
    te = np.where(df["center"].values == (1 if labd == "A->B" else 0))[0]; yt = y[te]
    for mm in ["LightGBM", "RF", "LR"]:
        p = iecv[(labd, mm)]; pt, pp = calibration_curve(yt, p, n_bins=8, strategy="quantile")
        ax.plot(pp, pt, color=COL[mm], ls=LS[mm], marker=MK[mm], ms=4, lw=1.3, label=f"{NAME[mm]} (AUC {roc_auc_score(yt, p):.2f})")
    ax.plot([0, 1], [0, 1], color="#999", ls=":", lw=0.8)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_title("Train Center A → test Center B" if labd == "A->B" else "Train Center B → test Center A", fontsize=9.5, loc="left")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed proportion malignant"); ax.legend(loc="upper left")
plt.savefig(OUT + "FigureS9.png", dpi=600); plt.close()
# S10 selection frequency (100 folds)
sf = R1["sel_freq_repeated"]; o2 = sorted(FEATS, key=lambda f: -sf[f])
fig, ax = plt.subplots(figsize=(11, 4))
ax.bar(range(len(o2)), [sf[f] for f in o2], color=[DCOL[dom_of[f]] for f in o2], edgecolor="white")
ax.set_xticks(range(len(o2))); ax.set_xticklabels([lab(f) for f in o2], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("Times selected (of 100 training folds)"); ax.set_ylim(0, 105)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in DCOL.values()], labels=list(DCOL.keys()), ncol=4, loc="upper right")
plt.savefig(OUT + "FigureS10.png", dpi=600); plt.close()
print("supp done")
