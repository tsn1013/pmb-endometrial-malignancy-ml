"""Descriptive statistics (Tables 1-2, Additional file 1: Table S1) and Fig. S5.

- Shapiro-Wilk normality test for continuous variables
- Continuous: median (IQR), Mann-Whitney U test
- Binary/categorical: n (%), Pearson chi-square test without continuity correction, or Fisher's exact test
  when any expected count < 5
- Benjamini-Hochberg FDR adjustment across all 35 comparisons (Table S1)
- Fig. S5 (descriptive): random forest AUC under stratified 10-fold CV (seed 42) as predictors are
  added in order of univariate ANOVA F on the full dataset (not used for any performance claim)

Outputs: out/table1_descriptive.csv, out/tableS1_fdr.csv, out/figS5_rf_npred.csv, fig/FigureS5.png
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import shapiro, mannwhitneyu, chi2_contingency, fisher_exact
from statsmodels.stats.multitest import multipletests
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipeline import load, LABEL

os.makedirs("out", exist_ok=True)
os.makedirs("fig", exist_ok=True)

df, FEATS = load()
y = df["pathology"].astype(int).values
mal, ben = df[y == 1], df[y == 0]


def is_binary(s):
    return set(pd.unique(s.dropna())) <= {0, 1}


rows = []
for f in FEATS:
    s = df[f].astype(float)
    if is_binary(s):
        ct = pd.crosstab(y, s).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        chi2, p_chi, _, exp = chi2_contingency(ct, correction=False)
        if (exp < 5).any():
            p, test, stat = fisher_exact(ct.values)[1], "Fisher's exact", np.nan
        else:
            p, test, stat = p_chi, "Chi-square", chi2
        fmt = lambda d: f"{int(d[f].sum())} ({100 * d[f].mean():.1f})"
        rows.append(dict(variable=LABEL[f], type="binary", benign=fmt(ben), malignant=fmt(mal),
                         test=test, statistic=stat, shapiro_p=np.nan, p=p))
    else:
        sw = shapiro(s).pvalue
        q = lambda d: f"{d[f].median():.2f} ({d[f].quantile(.25):.2f}-{d[f].quantile(.75):.2f})"
        u = mannwhitneyu(ben[f], mal[f], alternative="two-sided")
        rows.append(dict(variable=LABEL[f], type="continuous", benign=q(ben), malignant=q(mal),
                         test="Mann-Whitney U", statistic=u.statistic, shapiro_p=sw, p=u.pvalue))

t = pd.DataFrame(rows)
t["p_fdr"] = multipletests(t["p"], method="fdr_bh")[1]
t.to_csv("out/table1_descriptive.csv", index=False)
t[["variable", "test", "statistic", "p", "p_fdr"]].to_csv("out/tableS1_fdr.csv", index=False)
print(f"n benign = {len(ben)}, n malignant = {len(mal)}")
print(f"continuous variables with Shapiro-Wilk P >= 0.05: {(t['shapiro_p'] >= 0.05).sum()}")
print(f"significant unadjusted: {(t['p'] < 0.05).sum()} / {len(t)}; after BH-FDR: {(t['p_fdr'] < 0.05).sum()}")
print(f"significant only after correction: {((t['p'] >= 0.05) & (t['p_fdr'] < 0.05)).sum()}")

# ---- Fig. S5: RF AUC vs number of predictors (descriptive) ----
X = df[FEATS].astype(float).values
F, _ = f_classif(StandardScaler().fit_transform(X), y)
order = np.argsort(F)[::-1]
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
res = []
for k in range(1, len(FEATS) + 1):
    cols = order[:k]
    oof = np.zeros(len(y))
    fold_auc = []
    for tr, te in skf.split(X, y):
        rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
        rf.fit(X[tr][:, cols], y[tr])
        oof[te] = rf.predict_proba(X[te][:, cols])[:, 1]
        fold_auc.append(roc_auc_score(y[te], oof[te]))
    res.append(dict(n_predictors=k, added=LABEL[FEATS[order[k - 1]]], pooled_auc=roc_auc_score(y, oof),
                    fold_mean=np.mean(fold_auc), fold_sd=np.std(fold_auc)))
r = pd.DataFrame(res)
r.to_csv("out/figS5_rf_npred.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.fill_between(r.n_predictors, r.fold_mean - r.fold_sd, r.fold_mean + r.fold_sd, color="#257de0", alpha=0.15,
                linewidth=0, label="Fold mean ± SD")
ax.plot(r.n_predictors, r.pooled_auc, color="#257de0", lw=2, marker="o", ms=4, label="Pooled out-of-fold AUC")
ax.set_xlabel("Number of predictors (ranked by univariate ANOVA F, full dataset)")
ax.set_ylabel("Random forest AUC")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig("fig/FigureS5.png", dpi=600)
print(r[["n_predictors", "added", "pooled_auc"]].round(3).to_string(index=False))
