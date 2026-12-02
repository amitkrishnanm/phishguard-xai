"""Model zoo, tuning grids, probability calibration, uncertainty rule and SHAP helpers."""
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

TREE_MODELS = ["DecisionTree", "RandomForest", "XGBoost", "LightGBM"]
MODEL_NAMES = ["LogisticRegression", "DecisionTree", "RandomForest", "SVM", "XGBoost", "LightGBM"]


def make_model(name, seed=42, **params):
    if name == "LogisticRegression":
        m = Pipeline([("sc", StandardScaler()),
                      ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    elif name == "DecisionTree":
        m = DecisionTreeClassifier(max_depth=12, min_samples_leaf=5, class_weight="balanced", random_state=seed)
    elif name == "RandomForest":
        m = RandomForestClassifier(n_estimators=150, min_samples_leaf=5, class_weight="balanced",
                                   n_jobs=-1, random_state=seed)
    elif name == "SVM":  # linear SVM + sigmoid calibration -> probabilities (RBF-SVC is too slow at 100k rows)
        m = Pipeline([("sc", StandardScaler()),
                      ("m", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", dual="auto",
                                                             max_iter=5000), cv=3))])
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                          colsample_bytree=0.8, eval_metric="logloss", tree_method="hist",
                          n_jobs=-1, random_state=seed)
    elif name == "LightGBM":
        m = LGBMClassifier(n_estimators=300, learning_rate=0.1, num_leaves=63, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                           verbose=-1, n_jobs=-1, random_state=seed)
    else:
        raise ValueError(name)
    if params:
        m.set_params(**params)
    return m


# Proposal 4.6: tree depth, #estimators, learning rate, min samples per leaf, regularisation, feature sampling
GRIDS = {
    "LogisticRegression": {"m__C": [0.01, 0.1, 1, 10, 100]},
    "DecisionTree": {"max_depth": [6, 10, 15, 20], "min_samples_leaf": [1, 5, 20, 50]},
    # leaf sizes >= 5 keep the saved model small enough for GitHub (100 MB file limit)
    "RandomForest": {"n_estimators": [100, 150], "max_depth": [12, 16, 20],
                     "min_samples_leaf": [5, 10, 20], "max_features": ["sqrt", "log2", 0.5]},
    "XGBoost": {"n_estimators": [200, 400], "max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1, 0.2],
                "subsample": [0.7, 0.9], "colsample_bytree": [0.7, 0.9], "reg_lambda": [1, 5, 10]},
    "LightGBM": {"n_estimators": [200, 400], "num_leaves": [31, 63, 127], "learning_rate": [0.05, 0.1, 0.2],
                 "min_child_samples": [10, 20, 50], "colsample_bytree": [0.7, 0.9], "reg_lambda": [0, 1, 5]},
}


def tune(name, X, y, groups, n_iter=8, max_rows=30000, seed=42):
    """RandomizedSearchCV with StratifiedGroupKFold (a domain never sits in two folds), TRAIN data only.
    `groups` should come from data.group_ids() (classes with too few domains -> row-level groups)."""
    if name not in GRIDS:
        return {}, None
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X))
    if len(idx) > max_rows:
        idx = rng.choice(idx, max_rows, replace=False)
    Xs, ys, gs = X.iloc[idx], np.asarray(y)[idx], np.asarray(groups)[idx]
    cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(Xs, ys, gs))
    size = int(np.prod([len(v) for v in GRIDS[name].values()]))
    rs = RandomizedSearchCV(make_model(name, seed), GRIDS[name], n_iter=min(n_iter, size), cv=cv,
                            scoring="f1_macro", random_state=seed, n_jobs=1, refit=False, error_score="raise")
    rs.fit(Xs, ys)
    return rs.best_params_, float(rs.best_score_)


def fit_predict(name, Xtr, ytr, Xte_list, seed=42, params=None):
    """Fit one model, return (model, [proba on each Xte], fit_seconds, predict_ms_per_1000)."""
    m = make_model(name, seed, **(params or {}))
    t = time.time()
    m.fit(Xtr, ytr)
    fit_s = time.time() - t
    probs, ms = [], []
    for Xte in Xte_list:
        t = time.time()
        p = m.predict_proba(Xte)[:, 1]
        ms.append((time.time() - t) / max(len(Xte), 1) * 1000 * 1000)
        probs.append(p)
    return m, probs, fit_s, float(np.mean(ms)) if ms else 0.0


# ------------------------------------------------------------------ calibration / uncertainty
class IsotonicCalibrated:
    """Wraps a fitted classifier; probabilities are calibrated on a domain-disjoint validation set."""

    def __init__(self, base, iso):
        self.base, self.iso = base, iso

    @classmethod
    def fit(cls, base, X_val, y_val):
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(base.predict_proba(X_val)[:, 1], np.asarray(y_val))
        return cls(base, iso)

    def predict_proba(self, X):
        p = np.clip(self.iso.predict(self.base.predict_proba(X)[:, 1]), 0.0, 1.0)
        return np.column_stack([1 - p, p])


def expected_calibration_error(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def decide(p, lo, hi):
    """0 = legitimate, 1 = phishing, -1 = uncertain (requires further review)."""
    p = np.asarray(p)
    out = np.full(len(p), -1)
    out[p <= lo] = 0
    out[p >= hi] = 1
    return out


def uncertainty_summary(y, p, lo, hi):
    y = np.asarray(y)
    d = decide(p, lo, hi)
    keep = d != -1
    cov = float(keep.mean())
    if keep.sum() == 0:
        return dict(coverage=0.0, accuracy_decided=float("nan"), fpr_decided=float("nan"), fnr_decided=float("nan"))
    yk, dk = y[keep], d[keep]
    neg, pos = (yk == 0), (yk == 1)
    return dict(coverage=cov, uncertain_rate=1 - cov, accuracy_decided=float((yk == dk).mean()),
                fpr_decided=float((dk[neg] == 1).mean()) if neg.any() else float("nan"),
                fnr_decided=float((dk[pos] == 0).mean()) if pos.any() else float("nan"))


def choose_thresholds(y, p, min_acc=0.99, max_fpr=0.01):
    """Largest coverage s.t. accuracy / FPR targets are met on the decided samples."""
    best, fallback = None, None
    for lo in np.arange(0.02, 0.46, 0.02):
        for hi in np.arange(0.55, 0.99, 0.02):
            s = uncertainty_summary(y, p, lo, hi)
            if s["coverage"] < 0.3:
                continue
            score = s["accuracy_decided"] * s["coverage"]
            if fallback is None or score > fallback[0]:
                fallback = (score, lo, hi)
            if s["accuracy_decided"] >= min_acc and (np.isnan(s["fpr_decided"]) or s["fpr_decided"] <= max_fpr):
                if best is None or s["coverage"] > best[0]:
                    best = (s["coverage"], lo, hi)
    pick = best or fallback
    return float(round(pick[1], 2)), float(round(pick[2], 2)), best is not None


# ------------------------------------------------------------------ SHAP
def shap_matrix(explainer, X):
    """SHAP values for the PHISHING class as a 2-D array, whatever the shap/model version returns."""
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv


def topk_jaccard(a, b, k=5):
    """Jaccard overlap between the top-k |SHAP| features of two explanation vectors."""
    ta, tb = set(np.argsort(-np.abs(a))[:k]), set(np.argsort(-np.abs(b))[:k])
    return len(ta & tb) / len(ta | tb)
