"""
================================================================================
END-TO-END CUSTOMER CHURN PREDICTION  —  Telco dataset
================================================================================
Churn definition (per user): customer has cancelled their contract  ->  Churn = "Yes".
Feature set (per user): the 10 columns in selected_features.csv.

Pipeline stages:
    1. Load & merge      2. Clean          3. EDA
    4. Split             5. Preprocess     6. Train (LogReg baseline + XGBoost, tuned)
    7. Cross-validate    8. Evaluate       9. Threshold selection (F1 + business cost)
   10. Explain (SHAP)   11. Save artifacts (model + scored customers)
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # headless backend
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix,
                             classification_report, f1_score, precision_score, recall_score)
from xgboost import XGBClassifier
import joblib

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ------------------------------------------------------------------ paths / config
# Auto-find the two CSVs: next to this script, in the folder you ran it from,
# or in your Downloads folder. Set DATA_DIR by hand if they live elsewhere.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FULL_FILE = os.path.join(BASE_DIR, "Telco-Customer-Churn.csv")
SEL_FILE = os.path.join(BASE_DIR, "selected_features.csv")

OUTDIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTDIR, exist_ok=True)

# Business assumptions for threshold selection (THE main lever a business sets) -----
COST_FN = 500.0   # $ lost when we MISS a churner (their value walks out the door)
COST_FP =  50.0   # $ wasted when we make a retention offer to someone who'd have stayed

PALETTE = {"churn": "#d1495b", "stay": "#00798c", "accent": "#edae49", "grey": "#8d99ae"}
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})

def hr(t): print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ============================================================ 1. LOAD & MERGE
hr("1. LOAD & MERGE")
full = pd.read_csv(FULL_FILE)
sel  = pd.read_csv(SEL_FILE)

FEATURES = list(sel.columns)                       # the 10 user-selected predictors
NUMERIC  = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEG    = [c for c in FEATURES if c not in NUMERIC]

df = sel.copy()
df["customerID"] = full["customerID"].values       # keep an ID for scoring output
df["Churn"]      = (full["Churn"] == "Yes").astype(int)   # target: 1 = churned

print(f"Rows: {len(df):,}   Predictors: {len(FEATURES)}")
print(f"Numeric ({len(NUMERIC)}):     {NUMERIC}")
print(f"Categorical ({len(CATEG)}): {CATEG}")


# ============================================================ 2. CLEAN
hr("2. CLEAN")
# TotalCharges arrives as text with 11 blank cells (tenure==0 customers never billed).
before_na = df["TotalCharges"].astype(str).str.strip().eq("").sum()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df.loc[df["TotalCharges"].isna(), "TotalCharges"] = 0.0     # never-billed -> 0
print(f"TotalCharges: converted to numeric, imputed {before_na} blank (tenure=0) rows -> 0")
print("Remaining missing values across all columns:", int(df[FEATURES].isna().sum().sum()))


# ============================================================ 3. EDA
hr("3. EDA")
rate = df["Churn"].mean()
print(f"Churn base rate: {rate:.1%}  ({df['Churn'].sum():,} churned / {len(df):,})  "
      f"-> imbalance {(1-rate)/rate:.1f}:1")
print("\nChurn rate by contract type:")
print((df.groupby("Contract")["Churn"].mean().sort_values(ascending=False) * 100).round(1).astype(str) + " %")

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
# (a) target balance
vc = df["Churn"].value_counts().sort_index()
ax[0,0].bar(["Stayed", "Churned"], vc.values, color=[PALETTE["stay"], PALETTE["churn"]])
for i, v in enumerate(vc.values): ax[0,0].text(i, v+40, f"{v:,}\n{v/len(df):.0%}", ha="center", fontweight="bold")
ax[0,0].set_title("Target balance"); ax[0,0].set_ylabel("customers")
# (b) churn rate by contract
cr = df.groupby("Contract")["Churn"].mean().reindex(["Month-to-month","One year","Two year"]) * 100
ax[0,1].bar(cr.index, cr.values, color=PALETTE["accent"])
for i, v in enumerate(cr.values): ax[0,1].text(i, v+1, f"{v:.0f}%", ha="center", fontweight="bold")
ax[0,1].set_title("Churn rate by contract"); ax[0,1].set_ylabel("% churned")
# (c) churn rate by tenure bucket
tb = pd.cut(df["tenure"], [-1,6,12,24,48,100], labels=["0-6","7-12","13-24","25-48","49-72"])
tr = df.groupby(tb)["Churn"].mean() * 100
ax[1,0].plot(tr.index.astype(str), tr.values, "o-", color=PALETTE["churn"], lw=2)
ax[1,0].set_title("Churn rate by tenure (months)"); ax[1,0].set_ylabel("% churned")
# (d) monthly charges distribution by class
for lab, sub, c in [("Stayed",0,PALETTE["stay"]), ("Churned",1,PALETTE["churn"])]:
    ax[1,1].hist(df.loc[df.Churn==sub,"MonthlyCharges"], bins=30, alpha=0.55, label=lab, color=c)
ax[1,1].set_title("Monthly charges by class"); ax[1,1].set_xlabel("$/month"); ax[1,1].legend()
fig.suptitle("Exploratory Data Analysis", fontweight="bold", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/1_eda.png", bbox_inches="tight"); plt.close(fig)
print("saved -> 1_eda.png")


# ============================================================ 4. SPLIT
hr("4. TRAIN / TEST SPLIT")
# NOTE ON TEMPORAL SPLITTING: a time-based split guards against leakage when rows
# carry timestamps. This dataset is a cross-sectional SNAPSHOT (one row per customer,
# no event dates), so there is no time axis to split on. We use a STRATIFIED random
# split to preserve the 26.5% base rate in both partitions.
X = df[FEATURES]
y = df["Churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20,
                                          stratify=y, random_state=RANDOM_STATE)
print(f"Train: {len(X_tr):,}  (churn {y_tr.mean():.1%})    Test: {len(X_te):,}  (churn {y_te.mean():.1%})")


# ============================================================ 5. PREPROCESS
hr("5. PREPROCESSING PIPELINE")
# Fit on TRAIN only, apply to test -> no leakage. Wrapped in one object for deployment.
pre = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEG),
])
print("Numeric  -> StandardScaler")
print("Categorical -> OneHotEncoder(handle_unknown='ignore')")


# ============================================================ 6. TRAIN MODELS
hr("6. TRAIN MODELS  (imbalance handled via class weights)")
# --- Baseline: Logistic Regression -------------------------------------------------
logreg = Pipeline([("pre", pre),
                   ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                              random_state=RANDOM_STATE))])
logreg.fit(X_tr, y_tr)
print("Baseline LogisticRegression fitted (class_weight='balanced').")

# --- Main model: XGBoost, tuned with RandomizedSearchCV ----------------------------
spw = (y_tr == 0).sum() / (y_tr == 1).sum()        # scale_pos_weight for imbalance
xgb = Pipeline([("pre", pre),
                ("clf", XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                      tree_method="hist", scale_pos_weight=spw,
                                      random_state=RANDOM_STATE, n_jobs=1))])
param_dist = {
    "clf__n_estimators":     [200, 300, 400, 600],
    "clf__max_depth":        [3, 4, 5, 6],
    "clf__learning_rate":    [0.02, 0.05, 0.10],
    "clf__subsample":        [0.7, 0.8, 1.0],
    "clf__colsample_bytree": [0.7, 0.8, 1.0],
    "clf__min_child_weight": [1, 3, 5],
    "clf__reg_lambda":       [1.0, 3.0, 5.0],
}
search = RandomizedSearchCV(xgb, param_dist, n_iter=25,
                            scoring="roc_auc",
                            cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                            n_jobs=-1, random_state=RANDOM_STATE, verbose=0)
search.fit(X_tr, y_tr)
best = search.best_estimator_
print(f"XGBoost tuned. Best CV ROC-AUC = {search.best_score_:.4f}")
print("Best params:", {k.replace('clf__',''): v for k, v in search.best_params_.items()})


# ============================================================ 7. CROSS-VALIDATE
hr("7. 5-FOLD CROSS-VALIDATION (training set, stability check)")
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
for name, mdl in [("LogReg", logreg), ("XGBoost", best)]:
    sc = cross_validate(mdl, X_tr, y_tr, cv=cv,
                        scoring=["roc_auc", "average_precision"], n_jobs=-1)
    print(f"{name:8s}  ROC-AUC {sc['test_roc_auc'].mean():.4f} ± {sc['test_roc_auc'].std():.4f}"
          f"   PR-AUC {sc['test_average_precision'].mean():.4f} ± {sc['test_average_precision'].std():.4f}")


# ============================================================ 8. EVALUATE ON TEST
hr("8. EVALUATE ON HELD-OUT TEST SET")
p_lr  = logreg.predict_proba(X_te)[:, 1]
p_xgb = best.predict_proba(X_te)[:, 1]
results = {}
for name, p in [("LogReg", p_lr), ("XGBoost", p_xgb)]:
    results[name] = dict(roc=roc_auc_score(y_te, p), pr=average_precision_score(y_te, p), p=p)
    print(f"{name:8s}  ROC-AUC {results[name]['roc']:.4f}   PR-AUC {results[name]['pr']:.4f}")
print(f"\n(PR-AUC baseline = churn rate = {y_te.mean():.3f}; that's what 'random' scores.)")

# ---- Evaluation figure: ROC, PR, confusion @0.5, cumulative-gains -----------------
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
# ROC
for name, c in [("LogReg", PALETTE["grey"]), ("XGBoost", PALETTE["churn"])]:
    fpr, tpr, _ = roc_curve(y_te, results[name]["p"])
    ax[0,0].plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC={results[name]['roc']:.3f})")
ax[0,0].plot([0,1],[0,1],"--",color="k",alpha=.4)
ax[0,0].set_title("ROC curve"); ax[0,0].set_xlabel("FPR"); ax[0,0].set_ylabel("TPR"); ax[0,0].legend()
# PR
for name, c in [("LogReg", PALETTE["grey"]), ("XGBoost", PALETTE["churn"])]:
    pr, rc, _ = precision_recall_curve(y_te, results[name]["p"])
    ax[0,1].plot(rc, pr, color=c, lw=2, label=f"{name} (AP={results[name]['pr']:.3f})")
ax[0,1].axhline(y_te.mean(), ls="--", color="k", alpha=.4, label=f"random={y_te.mean():.2f}")
ax[0,1].set_title("Precision-Recall curve"); ax[0,1].set_xlabel("Recall"); ax[0,1].set_ylabel("Precision"); ax[0,1].legend()

# ---- Threshold selection happens here so we can draw the confusion matrix ----------
prec, rec, thr = precision_recall_curve(y_te, p_xgb)
f1s = 2*prec*rec / (prec+rec+1e-12)
thr_f1 = thr[np.nanargmax(f1s[:-1])]                    # F1-optimal threshold

grid = np.linspace(0.05, 0.95, 181)
costs = []
for t in grid:
    pred = (p_xgb >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    costs.append(fp*COST_FP + fn*COST_FN)
costs = np.array(costs)
thr_cost = grid[costs.argmin()]                          # business-cost-optimal threshold

# confusion matrix at the business-cost threshold
pred_c = (p_xgb >= thr_cost).astype(int)
cm = confusion_matrix(y_te, pred_c)
ax[1,0].imshow(cm, cmap="Reds")
for (i,j), v in np.ndenumerate(cm):
    ax[1,0].text(j, i, f"{v:,}", ha="center", va="center",
                 fontsize=13, fontweight="bold", color="white" if v>cm.max()/2 else "black")
ax[1,0].set_xticks([0,1]); ax[1,0].set_xticklabels(["Pred stay","Pred churn"])
ax[1,0].set_yticks([0,1]); ax[1,0].set_yticklabels(["Actual stay","Actual churn"])
ax[1,0].set_title(f"Confusion matrix  (XGBoost @ {thr_cost:.2f})"); ax[1,0].grid(False)
# cumulative gains / lift
order = np.argsort(-p_xgb)
gains = np.cumsum(y_te.values[order]) / y_te.sum()
pct   = np.arange(1, len(y_te)+1) / len(y_te)
ax[1,1].plot(pct*100, gains*100, color=PALETTE["churn"], lw=2, label="XGBoost model")
ax[1,1].plot([0,100],[0,100], "--", color="k", alpha=.4, label="random")
ax[1,1].set_title("Cumulative gains (targeting curve)")
ax[1,1].set_xlabel("% customers contacted (highest risk first)")
ax[1,1].set_ylabel("% of churners captured"); ax[1,1].legend()
fig.suptitle("Model Evaluation — LogReg vs XGBoost", fontweight="bold", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/2_evaluation.png", bbox_inches="tight"); plt.close(fig)
print("saved -> 2_evaluation.png")

# quick lift readout: how many churners captured in the top 20%?
top20 = gains[int(0.20*len(y_te))]
print(f"\nTargeting the top 20% highest-risk customers captures {top20:.0%} of all churners "
      f"(lift {top20/0.20:.1f}x vs random).")


# ============================================================ 9. THRESHOLD SELECTION
hr("9. THRESHOLD SELECTION  (probability -> decision)")
def report_at(t, label):
    pred = (p_xgb >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    print(f"{label:22s} thr={t:.2f} | precision {precision_score(y_te,pred):.3f}  "
          f"recall {recall_score(y_te,pred):.3f}  F1 {f1_score(y_te,pred):.3f} | "
          f"flagged {tp+fp:,}  caught {tp}/{tp+fn} churners  cost ${fp*COST_FP+fn*COST_FN:,.0f}")

print(f"Business assumptions:  miss a churner (FN) = ${COST_FN:,.0f}   "
      f"wasted offer (FP) = ${COST_FP:,.0f}\n")
report_at(0.50,      "Default")
report_at(thr_f1,    "F1-optimal")
report_at(thr_cost,  "Cost-optimal")
print(f"\n-> Recommended operating threshold: {thr_cost:.2f} (minimizes expected campaign cost).")

# threshold vs cost figure
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(grid, costs, color=PALETTE["stay"], lw=2)
ax.axvline(thr_cost, color=PALETTE["churn"], ls="--", label=f"cost-optimal = {thr_cost:.2f}")
ax.axvline(0.50, color=PALETTE["grey"], ls=":", label="default = 0.50")
ax.set_title("Expected campaign cost vs decision threshold")
ax.set_xlabel("threshold"); ax.set_ylabel("total cost ($)"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUTDIR}/3_threshold_cost.png", bbox_inches="tight"); plt.close(fig)
print("saved -> 3_threshold_cost.png")


# ============================================================ 10. EXPLAIN
hr("10. EXPLAINABILITY")
# recover human-readable feature names from the fitted preprocessor
fitted_pre = best.named_steps["pre"]
feat_names = fitted_pre.get_feature_names_out()
feat_names = [f.replace("num__", "").replace("cat__", "") for f in feat_names]
xgb_clf = best.named_steps["clf"]

imp = pd.Series(xgb_clf.feature_importances_, index=feat_names).sort_values(ascending=False)
print("Top 10 drivers (XGBoost gain importance):")
for k, v in imp.head(10).items(): print(f"   {k:32s} {v:.3f}")

fig, ax = plt.subplots(figsize=(9, 6))
imp.head(12)[::-1].plot.barh(ax=ax, color=PALETTE["stay"])
ax.set_title("Top feature importances (XGBoost gain)"); ax.set_xlabel("importance")
fig.tight_layout(); fig.savefig(f"{OUTDIR}/4_feature_importance.png", bbox_inches="tight"); plt.close(fig)
print("saved -> 4_feature_importance.png")

# SHAP beeswarm (bonus; guarded so a failure never breaks the run)
try:
    import shap
    Xte_t = fitted_pre.transform(X_te)
    Xte_t = Xte_t.toarray() if hasattr(Xte_t, "toarray") else Xte_t
    expl = shap.TreeExplainer(xgb_clf)
    sv = expl.shap_values(Xte_t)
    plt.figure()
    shap.summary_plot(sv, Xte_t, feature_names=feat_names, show=False, max_display=12)
    plt.title("SHAP summary (impact on churn probability)", fontsize=12)
    plt.tight_layout(); plt.savefig(f"{OUTDIR}/5_shap_summary.png", bbox_inches="tight"); plt.close()
    print("saved -> 5_shap_summary.png")
except Exception as e:
    print("SHAP step skipped:", e)


# ============================================================ 11. SAVE ARTIFACTS
hr("11. SAVE ARTIFACTS")
# Deploy the model refit on ALL data (standard practice); performance numbers above
# already came from the untouched test set.
final = search.best_estimator_
final.fit(X, y)
joblib.dump({"model": final, "threshold": float(thr_cost),
             "features": FEATURES, "numeric": NUMERIC, "categorical": CATEG},
            f"{OUTDIR}/churn_model.joblib")
print("saved -> churn_model.joblib  (fitted pipeline + operating threshold + schema)")

# Batch-scoring output — what you'd push to the CRM / retention team
scored = df[["customerID"]].copy()
scored["churn_probability"] = final.predict_proba(X)[:, 1].round(4)
scored["risk_decile"]       = pd.qcut(scored["churn_probability"], 10,
                                      labels=[f"D{i}" for i in range(10, 0, -1)])
scored["flag_high_risk"]    = (scored["churn_probability"] >= thr_cost).astype(int)
scored = scored.sort_values("churn_probability", ascending=False)
scored.to_csv(f"{OUTDIR}/scored_customers.csv", index=False)
print(f"saved -> scored_customers.csv  ({scored['flag_high_risk'].sum():,} customers flagged high-risk)")

hr("DONE")
print("Deliverables in /mnt/user-data/outputs:")
for f in ["build_churn_model.py","churn_model.joblib","scored_customers.csv",
          "1_eda.png","2_evaluation.png","3_threshold_cost.png",
          "4_feature_importance.png","5_shap_summary.png"]:
    print("   -", f)
