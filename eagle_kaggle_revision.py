# EAGLE - leakage-free revision (IJRIS-318858). Paste into a Kaggle notebook cell.
# Add model1_210_features.csv as a Kaggle Dataset, then "Save & Run All".
# All tables/figures are written to the output folder. Set FAST=True for a quick trial.
import os, glob, json, warnings, platform, zipfile
from importlib.metadata import version
import numpy as np, pandas as pd, matplotlib.pyplot as plt, sklearn, shap, joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lime.lime_tabular import LimeTabularExplainer
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from scipy.stats import binomtest
from sklearn.model_selection import (StratifiedGroupKFold, GroupKFold,
                                     RandomizedSearchCV, cross_val_predict)
from sklearn.metrics import *
warnings.filterwarnings("ignore")

FAST = False
SEED = 42
WINDOW = 15
WINDOWS = [1, 2, 3, 7, 15]
SEEDS = [42] if FAST else [42, 1, 7, 21, 100]
RETUNE_PER_SPLIT = not FAST   # re-tune every model on each repeated split (slower)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"
os.makedirs(OUT, exist_ok=True)
np.random.seed(SEED)

# ---------------- data and features (days 1..w ONLY) ----------------
found = glob.glob("/kaggle/input/**/model1_210_features.csv", recursive=True)
df = pd.read_csv(found[0] if found else "model1_210_features.csv").fillna(0)
ACT = ["access", "problem", "wiki", "discussion", "navigate", "page_close", "video"]
y = df["dropout"].values
users, courses = df["username"].values, df["course_id"].values

def features(w, daily=True, summary=True):
    cols = [f"day_{d}_{a}" for d in range(1, w + 1) for a in ACT]
    C = df[cols].values.reshape(len(df), w, len(ACT))
    day = C.sum(2); on = day > 0
    X = df[cols].copy() if daily else pd.DataFrame(index=df.index)
    if summary:
        for i, a in enumerate(ACT):
            X[f"total_{a}"] = C[:, :, i].sum(1)
        X["total_events"] = day.sum(1)
        X["active_days"] = on.sum(1)
        X["last_active_day"] = np.where(on.any(1), w - np.argmax(on[:, ::-1], 1), 0)
        X["inactive_tail"] = w - X["last_active_day"]
        h = max(w // 2, 1)
        X["engagement_trend"] = day[:, h:].sum(1) - day[:, :h].sum(1)
    assert not any(c.startswith("day_") and int(c.split("_")[1]) > w for c in X.columns)
    return X.astype("float32")

# Split FIRST. Grouped by user so the same learner is never in train and test.
def split(seed):
    return next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, y, users))

tr, te = split(SEED)
X = features(WINDOW)
print("train/test:", len(tr), len(te), "| test dropout rate:", y[te].mean().round(4),
      "| features:", X.shape[1])

def scores(yt, p, t=0.5):
    h = (p >= t).astype(int)
    return dict(accuracy=accuracy_score(yt, h), balanced_acc=balanced_accuracy_score(yt, h),
                precision=precision_score(yt, h, zero_division=0), recall=recall_score(yt, h),
                F1=f1_score(yt, h), F1_macro=f1_score(yt, h, average="macro"),
                recall_persist=recall_score(yt, h, pos_label=0),
                MCC=matthews_corrcoef(yt, h), ROC_AUC=roc_auc_score(yt, p),
                PR_AUC_dropout=average_precision_score(yt, p),
                PR_AUC_persist=average_precision_score(1 - yt, 1 - p))

def save(table, name):
    table.to_csv(f"{OUT}/{name}.csv")
    print(f"\n=== {name} ===\n{table.round(4).to_string()}")

def pipe(model, smote=True, scale=False, seed=SEED):
    steps = []
    if scale: steps.append(("scaler", StandardScaler()))
    if smote: steps.append(("smote", SMOTE(random_state=seed)))   # training folds only
    return Pipeline(steps + [("model", model)])

# ---------------- SAME CONDITIONS for every model ----------------
# same training set, features, CV folds, SMOTE, n_iter, scoring and threshold rule
N_ITER = 3 if FAST else 20
cv = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)

# name: (class, fixed arguments, scaling, search space)
MODELS = {
 "LogReg": (LogisticRegression, dict(max_iter=3000), True,
    {"C": list(np.logspace(-7, 2, 40))}),
 "RandomForest": (RandomForestClassifier, dict(n_jobs=-1), False,
    {"n_estimators": [100, 200, 300], "max_depth": [None, 15, 25],
     "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 5, 10, 20, 50],
     "max_features": ["sqrt", "log2", 0.2], "bootstrap": [True, False]}),
 "XGBoost": (XGBClassifier, dict(n_jobs=-1), False,
    {"n_estimators": [50, 100, 300, 500], "max_depth": [3, 4, 6, 8],
     "learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
     "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5, 10]}),
 "LightGBM": (LGBMClassifier, dict(n_jobs=-1, verbose=-1, subsample_freq=1), False,
    {"n_estimators": [50, 100, 300, 500], "num_leaves": [15, 31, 63],
     "learning_rate": [0.005, 0.01, 0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
     "colsample_bytree": [0.6, 0.8, 1.0], "min_child_samples": [20, 50, 100]}),
}
BEST = {}

def make(name, seed=SEED):
    cls, fixed, _, _ = MODELS[name]
    return cls(**fixed, **BEST.get(name, {}), random_state=seed)

grid = np.linspace(0.2, 0.9, 71)

def tune(idx, seed=SEED):
    """Same search, folds, SMOTE and threshold rule for all models, using rows idx only."""
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    best_, th_, oof_ = {}, {}, {}
    for name, (cls, fixed, scale, space) in MODELS.items():
        print(f"Tuning {name} (seed {seed})")
        search = RandomizedSearchCV(pipe(cls(**fixed, random_state=seed), True, scale, seed),
            {f"model__{k}": v for k, v in space.items()}, n_iter=N_ITER, scoring="roc_auc",
            cv=inner, random_state=seed, n_jobs=1, refit=False, error_score="raise")
        search.fit(X.iloc[idx], y[idx], groups=users[idx])
        best_[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        oof_[name] = cross_val_predict(
            pipe(cls(**fixed, **best_[name], random_state=seed), True, scale, seed),
            X.iloc[idx], y[idx], cv=inner, groups=users[idx], method="predict_proba")[:, 1]
        th_[name] = float(grid[np.argmax([matthews_corrcoef(y[idx], oof_[name] >= t) for t in grid])])
        print("BEST:", best_[name], "| threshold:", round(th_[name], 2))
    return best_, th_, oof_

BEST_SEL, TH, OOF = tune(tr)
BEST.update(BEST_SEL)
save(pd.DataFrame([dict(model=n, threshold=TH[n], **{k: str(v) for k, v in BEST[n].items()})
                   for n in MODELS]).set_index("model").fillna("-"), "T0_hyperparameters")

best, T, oof = BEST["RandomForest"], TH["RandomForest"], OOF["RandomForest"]
def rf(seed=SEED): return make("RandomForest", seed)

def candidates(seed=SEED):
    return {n: (make(n, seed), v[2]) for n, v in MODELS.items()}

# ---------------- baselines on the same test set (EAGLE = tuned RF + SMOTE) ----------------
rows, probs, no_smote = {"Majority class": scores(y[te], np.ones(len(te)))}, {}, {}
for name, (m, scale) in candidates().items():
    fitted = pipe(m, True, scale).fit(X.iloc[tr], y[tr])
    probs[name] = fitted.predict_proba(X.iloc[te])[:, 1]
    label = "EAGLE (RandomForest)" if name == "RandomForest" else name
    rows[f"{label} thr=0.5"] = scores(y[te], probs[name])
    rows[f"{label} thr={TH[name]:.2f}"] = scores(y[te], probs[name], TH[name])
    if name == "RandomForest":
        eagle, model, p_eagle = fitted, fitted.named_steps["model"], probs[name]
    # SMOTE ablation: same hyperparameters, SMOTE removed
    q = pipe(make(name), False, scale).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    no_smote[f"{name} without SMOTE"] = scores(y[te], q)
    no_smote[f"{name} with SMOTE"] = scores(y[te], probs[name])
save(pd.DataFrame(rows).T, "T1_baselines")
save(pd.DataFrame(no_smote).T, "T1b_smote_ablation")

# ---------------- feature ablation ----------------
rows = {}
for name, kw in {"daily only": dict(summary=False), "summary only": dict(daily=False),
                 "daily + summary": {}}.items():
    Z = features(WINDOW, **kw)
    m = pipe(rf()).fit(Z.iloc[tr], y[tr])
    rows[name] = scores(y[te], m.predict_proba(Z.iloc[te])[:, 1])
save(pd.DataFrame(rows).T, "T2_feature_ablation")

# ---------------- observation windows, all models ----------------
# hyperparameters are those selected on the 15-day training set
rows = []
for w in WINDOWS:
    Z = features(w)
    for name, (m, scale) in candidates().items():
        q = pipe(m, True, scale).fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:, 1]
        rows.append(dict(days=w, model=name, **scores(y[te], q)))
save(pd.DataFrame(rows).set_index(["days", "model"]), "T3_windows")

# ---------------- repeated splits, all models ----------------
runs = []
for s_ in SEEDS:
    a, b = split(s_)
    if RETUNE_PER_SPLIT and s_ != SEED:
        params, th, _ = tune(a, s_)
    else:
        params, th = BEST_SEL, TH
    for name, (cls, fixed, scale, _) in MODELS.items():
        q = pipe(cls(**fixed, **params[name], random_state=s_), True, scale, s_).fit(
            X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
        runs.append(dict(model=name, seed=s_, **scores(y[b], q, th[name])))
runs = pd.DataFrame(runs)
save(runs.set_index(["model", "seed"]), "T4_runs")
save(runs.drop(columns="seed").groupby("model").agg(["mean", "std"]).T, "T4_repeated_splits")

# ---------------- cross-course, all models ----------------
rows = []
for k, (a, b) in enumerate(GroupKFold(5).split(X, y, courses)):
    a = a[~np.isin(users[a], users[b])]   # unseen courses AND unseen users
    for name, (m, scale) in candidates().items():
        q = pipe(m, True, scale).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
        rows.append(dict(model=name, fold=k, **scores(y[b], q)))
cc = pd.DataFrame(rows)
save(cc.set_index(["model", "fold"]), "T5_cross_course_folds")
save(cc.drop(columns="fold").groupby("model").agg(["mean", "std"]).T, "T5_cross_course")

# ---------------- bootstrap 95% CI and paired differences (users resampled) ----------------
groups = list(pd.Series(np.arange(len(te))).groupby(users[te]).indices.values())
rng = np.random.default_rng(SEED)
boot = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for _ in range(100 if FAST else 1000)]
rows = {}
for name, fn in {"ROC_AUC": roc_auc_score, "PR_AUC_persist":
                 lambda t, p: average_precision_score(1 - t, 1 - p)}.items():
    v = [fn(y[te][i], p_eagle[i]) for i in boot]
    rows[f"EAGLE {name}"] = [fn(y[te], p_eagle), *np.percentile(v, [2.5, 97.5])]
    for other in ["LogReg", "XGBoost", "LightGBM"]:
        d = [fn(y[te][i], p_eagle[i]) - fn(y[te][i], probs[other][i]) for i in boot]
        rows[f"EAGLE - {other} {name}"] = [fn(y[te], p_eagle) - fn(y[te], probs[other]),
                                          *np.percentile(d, [2.5, 97.5])]
save(pd.DataFrame(rows, index=["value", "CI_low", "CI_high"]).T, "T6_confidence_intervals")

# ---------------- McNemar test (decisions at selected thresholds), Holm correction ----------------
ok = {n: (probs[n] >= TH[n]).astype(int) == y[te] for n in MODELS}
rows = {}
for other in ["LogReg", "XGBoost", "LightGBM"]:
    b_ = int((ok["RandomForest"] & ~ok[other]).sum()); c_ = int((~ok["RandomForest"] & ok[other]).sum())
    rows[f"EAGLE vs {other}"] = dict(only_EAGLE_correct=b_, only_other_correct=c_,
                                     p_value=binomtest(b_, b_ + c_).pvalue if b_ + c_ else 1.0)
mc = pd.DataFrame(rows).T.sort_values("p_value")
mc["p_holm"] = np.minimum(np.maximum.accumulate(mc["p_value"] * np.arange(len(mc), 0, -1)), 1)
save(mc, "T6b_mcnemar")

# ---------------- calibration (isotonic fitted on out-of-fold TRAINING predictions) ----------------
def ece(t, p, bins=10):
    g = np.minimum((p * bins).astype(int), bins - 1)
    return sum((g == i).mean() * abs(t[g == i].mean() - p[g == i].mean())
               for i in range(bins) if (g == i).any())

rows, cal = {}, {}
for n in MODELS:
    iso = IsotonicRegression(out_of_bounds="clip").fit(OOF[n], y[tr])
    cal[n] = iso.predict(probs[n])
    for label, p in [("raw", probs[n]), ("calibrated", cal[n])]:
        rows[f"{n} {label}"] = dict(Brier=brier_score_loss(y[te], p), ECE=ece(y[te], p),
                                    ROC_AUC=roc_auc_score(y[te], p))
save(pd.DataFrame(rows).T, "T6c_calibration")

# ---------------- figures ----------------
def fig(name):
    plt.tight_layout(); plt.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    plt.show(); plt.close()

ConfusionMatrixDisplay.from_predictions(y[te], p_eagle >= T,
    display_labels=["Persist", "Dropout"], values_format="d"); fig("F1_confusion")
RocCurveDisplay.from_predictions(y[te], p_eagle); fig("F2_roc")
PrecisionRecallDisplay.from_predictions(1 - y[te], 1 - p_eagle,
    name="Persist (minority)"); fig("F3_pr_minority")
X.iloc[tr].corrwith(pd.Series(y[tr], index=X.index[tr])).sort_values(
    key=abs, ascending=False).head(20)[::-1].plot.barh(figsize=(8, 6)); fig("F4_correlation")

Z = StandardScaler().fit_transform(X.iloc[tr])
i = rng.choice(len(tr), 4000, replace=False)
pca = PCA(2, random_state=SEED).fit(Z)
Zs, ys = SMOTE(random_state=SEED).fit_resample(Z, y[tr])
j = rng.choice(len(ys), 4000, replace=False)
fg, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
for a_, (D, lab, title) in zip(ax, [(Z[i], y[tr][i], "Before SMOTE"), (Zs[j], ys[j], "After SMOTE")]):
    P = pca.transform(D)
    for c, n in enumerate(["Persist", "Dropout"]):
        a_.scatter(*P[lab == c].T, s=4, alpha=.4, label=n)
    a_.set_title(title); a_.legend()
fig("F5_pca_smote")

# ---------------- SHAP ----------------
S = X.iloc[te].sample(300 if FAST else 2000, random_state=SEED)
explainer = shap.TreeExplainer(model)

def shap_pos(ex, data):
    v = ex.shap_values(data, check_additivity=False)
    if isinstance(v, list): return v[1]
    return v[:, :, 1] if v.ndim == 3 else v

sv = shap_pos(explainer, S)
shap.summary_plot(sv, S, show=False); fig("F6_shap_summary")

# ---------------- explanation validation ----------------
ref = X.iloc[tr].median()
pS = model.predict_proba(S)[:, 1]
K = 5

def ablate(order):
    Z = S.to_numpy(copy=True)
    for r, idx in enumerate(order):
        Z[r, idx] = ref.values[idx]
    return model.predict_proba(pd.DataFrame(Z, columns=X.columns))[:, 1]

top = np.argsort(-sv, axis=1)[:, :K]                      # strongest risk evidence
rand = np.array([rng.choice(X.shape[1], K, replace=False) for _ in range(len(S))])
flag = pS >= T
val = {"fidelity: risk drop, top-5 SHAP": (pS - ablate(top))[flag].mean(),
       "fidelity: risk drop, random 5": (pS - ablate(rand))[flag].mean()}

def jac(a, b): return len(set(a) & set(b)) / len(set(a) | set(b))

a2, _ = tr, te
m2 = pipe(rf(123), seed=123).fit(X.iloc[a2], y[a2]).named_steps["model"]
few = S.iloc[:200]
sv2 = shap_pos(shap.TreeExplainer(m2), few)
val["consistency: SHAP top-5 Jaccard across seeds"] = np.mean(
    [jac(np.argsort(-u)[:K], np.argsort(-v)[:K]) for u, v in zip(sv[:200], sv2)])

noisy = np.clip(few.values * rng.uniform(.95, 1.05, few.shape), 0, None)
sv3 = shap_pos(explainer, pd.DataFrame(noisy, columns=X.columns))
val["sensitivity: SHAP top-5 Jaccard under 5% noise"] = np.mean(
    [jac(np.argsort(-u)[:K], np.argsort(-v)[:K]) for u, v in zip(sv[:200], sv3)])

def lime_make(seed):
    return LimeTabularExplainer(X.iloc[tr].values, feature_names=list(X.columns),
                                class_names=["Persist", "Dropout"], random_state=seed,
                                discretize_continuous=False)

predict = lambda Z: model.predict_proba(pd.DataFrame(Z, columns=X.columns))
stab, r2 = [], []
for r in range(5 if FAST else 30):
    tops = []
    for s in [1, 2, 3]:
        e = lime_make(s).explain_instance(S.values[r], predict, num_features=K, labels=(1,))
        tops.append([f for f, _ in e.as_map()[1]]); r2.append(float(np.ravel(e.score)[0]))
    stab += [jac(tops[0], tops[1]), jac(tops[0], tops[2]), jac(tops[1], tops[2])]
val["stability: LIME top-5 Jaccard across runs"] = np.mean(stab)
val["fidelity: LIME local R2"] = np.mean(r2)
save(pd.DataFrame(val, index=["value"]).T, "T7_explanation_validation")

# ---------------- reasoning layer: Claim -> Evidence -> Action ----------------
POLICY = [   # ordered rules, the first match wins
    ("A0: routine monitoring", f"risk < {T:.2f}", "no intervention, keep monitoring"),
    ("A1: onboarding message", "at most 1 active day", "welcome message and first steps"),
    ("A2: re-engagement reminder", f"inactive for the last {WINDOW // 2}+ days", "reminder with a resume link"),
    ("A3: first-assessment support", "no problem event", "guidance for the first exercise"),
    ("A4: study-plan prompt", "any other flagged learner", "suggest a weekly study plan"),
]
save(pd.DataFrame(POLICY, columns=["action", "condition", "intervention"]).set_index("action"),
     "T8a_policy_definition")

def action(row, p):
    if p < T: return POLICY[0][0]
    if row["active_days"] <= 1: return POLICY[1][0]
    if row["inactive_tail"] >= WINDOW // 2: return POLICY[2][0]
    if row["total_problem"] == 0: return POLICY[3][0]
    return POLICY[4][0]

Xte = X.iloc[te]
acts = [action(r, p) for r, p in zip(Xte.to_dict("records"), p_eagle)]
pol = pd.DataFrame(dict(action=acts, dropout=y[te], risk=p_eagle,
                        calibrated=cal["RandomForest"])).groupby("action").agg(
    n=("dropout", "size"), observed_dropout=("dropout", "mean"),
    mean_risk=("risk", "mean"), mean_calibrated_risk=("calibrated", "mean"))
ci = [binomtest(int(round(m * n)), int(n)).proportion_ci(method="wilson")
      for m, n in zip(pol.observed_dropout, pol.n)]          # Wilson 95% CI
pol["CI_low"], pol["CI_high"] = [c.low for c in ci], [c.high for c in ci]
save(pol, "T8_action_policy")

records = []
for r, (idx, row) in enumerate(S.iterrows()):
    ev = [dict(feature=X.columns[k], value=float(row.iloc[k]), shap=round(float(sv[r, k]), 4))
          for k in top[r] if sv[r, k] > 0]
    records.append(dict(instance=int(idx), claim="at risk" if pS[r] >= T else "not flagged",
                        risk=round(float(pS[r]), 3), evidence=ev, action=action(row, pS[r])))
with open(f"{OUT}/reasoning_records.json", "w") as f:
    json.dump(records, f, indent=1)

examples = {}
for r, rec in enumerate(records):
    examples.setdefault(rec["action"], (r, rec))
ex_lime = lime_make(SEED)
out = []
for a_, (r, rec) in sorted(examples.items()):
    e = ex_lime.explain_instance(S.values[r], predict, num_features=K, labels=(1,))
    out.append(dict(**rec, lime=[(X.columns[f], round(float(w), 4)) for f, w in e.as_map()[1]]))
with open(f"{OUT}/example_cases.json", "w") as f:
    json.dump(out, f, indent=1)

# ---------------- reproducibility ----------------
joblib.dump(eagle, f"{OUT}/eagle_model.joblib", compress=3)
json.dump(dict(best_params=BEST, thresholds=TH, n_iter=N_ITER, threshold=T, retune_per_split=RETUNE_PER_SPLIT, seed=SEED, seeds=SEEDS,
               window=WINDOW, smote="k_neighbors=5, sampling_strategy=auto, train folds only",
               features=list(X.columns), python=platform.python_version(),
               sklearn=sklearn.__version__, shap=shap.__version__),
          open(f"{OUT}/config.json", "w"), indent=1)
defs = {f"day_d_{a}": f"number of {a} events on day d (d = 1..{WINDOW})" for a in ACT}
defs.update({f"total_{a}": f"sum of {a} events over days 1..{WINDOW}" for a in ACT})
defs.update(total_events="all events in the window", active_days="days with at least one event",
            last_active_day="last day with an event (0 = none)",
            inactive_tail=f"{WINDOW} - last_active_day",
            engagement_trend="events in the second part of the window minus the first part")
pd.Series(defs, name="definition").rename_axis("feature").to_csv(f"{OUT}/feature_definitions.csv")
with open(f"{OUT}/requirements.txt", "w") as f:
    for m in ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm",
              "shap", "lime", "scipy", "matplotlib"]:
        try: f.write(f"{m}=={version(m)}\n")
        except Exception: f.write(m + "\n")
with zipfile.ZipFile(f"{OUT}/eagle_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in glob.glob(f"{OUT}/*"):
        if path.endswith((".csv", ".json", ".png", ".txt")):
            z.write(path, os.path.basename(path))
print("\nDONE ->", OUT)
