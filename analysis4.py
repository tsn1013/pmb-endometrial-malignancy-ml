import sys, json
import numpy as np
from sklearn.metrics import roc_auc_score
from pipeline import *
df, FEATS = load(); y = df["pathology"].values
df["TyG"] = np.log(df["TG"] * 88.57 * df["glucose"] * 18.0 / 2)
R = {"TyG_univariate_auc": roc_auc_score(y, df["TyG"]),
     "TyG_median_mal": float(df.loc[y == 1, "TyG"].median()), "TyG_median_non": float(df.loc[y == 0, "TyG"].median())}
o = run_cv(df, FEATS + ["TyG"], models=["LR", "LightGBM"])
R["with_TyG"] = {m: dict(auc=roc_auc_score(y, o[m]["oof"]), ci=boot_ci(y, o[m]["oof"], roc_auc_score)) for m in ("LR", "LightGBM")}
R["TyG_selected_folds"] = sum("TyG" in s for s in o["LR"]["sel"])
cen = df["center"].values
for trc, tec, lab in ((0, 1, "A->B"), (1, 0, "B->A")):
    tr = np.where(cen == trc)[0]; te = np.where(cen == tec)[0]
    for name, pool in (("ET+age+TyG", ["Endometrial thickness", "Age", "TyG"]),):
        _, _, p = fit_predict("LR", df.iloc[tr][pool].values, y[tr], df.iloc[te][pool].values)
        R[f"{lab}|{name}|LR"] = roc_auc_score(y[te], p)
print(json.dumps(R, indent=1, default=float))
json.dump(R, open("res4.json", "w"), indent=1, default=float)
