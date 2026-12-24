# -*- coding: utf-8 -*-
"""Cac thuat toan bai bao neu (Table 3, Table 4) + XGBoost, LightGBM."""
import time

import numpy as np

from common import Prep, full_proba

# ten -> (loai tien xu ly)
PAPER8 = ["KNN", "C4.5", "5-NN", "Naive Bayes", "Adaboost", "Neural network", "RF", "SVM"]
KIND = {"KNN": "dense", "5-NN": "dense", "SVM": "dense", "Neural network": "dense", "Naive Bayes": "tree",
        "C4.5": "tree", "Adaboost": "tree", "RF": "tree", "XGBoost": "tree", "Gradient boosting": "tree"}
HYPER = {"KNN": "k=3, khoảng cách Euclid", "5-NN": "k=5", "C4.5": "cây quyết định entropy, min_samples_leaf=2",
         "Naive Bayes": "GaussianNB trên đặc trưng thô", "Adaboost": "100 cây độ sâu 3", "Neural network": "MLP (64,32), early stopping",
         "RF": "200 cây", "SVM": "RBF C=10, huấn luyện trên mẫu phân tầng ≤ 20 000", "XGBoost": "300 cây, depth 8, lr 0.1",
         "Gradient boosting": "HistGradientBoosting 200 vòng"}


def build(name, seed, quick=False, n_class=2):
    from sklearn.ensemble import AdaBoostClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    if name in ("KNN", "5-NN"):
        return KNeighborsClassifier(3 if name == "KNN" else 5, n_jobs=-1)
    if name == "C4.5":
        return DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=seed)
    if name == "Naive Bayes":
        return GaussianNB()
    if name == "Adaboost":
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=30 if quick else 100, random_state=seed)
    if name == "Neural network":
        return MLPClassifier((64, 32), batch_size=512, early_stopping=True, n_iter_no_change=6,
                             max_iter=10 if quick else 50, random_state=seed)
    if name == "RF":
        return RandomForestClassifier(40 if quick else 200, n_jobs=-1, random_state=seed)
    if name == "SVM":
        return SVC(C=10, gamma="scale", cache_size=1000, decision_function_shape="ovr")
    if name == "XGBoost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=60 if quick else 300, max_depth=8, learning_rate=0.1, subsample=0.9,
                                 colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed)
    if name == "Gradient boosting":
        return HistGradientBoostingClassifier(max_iter=40 if quick else 200, learning_rate=0.05, min_samples_leaf=40,
                                              l2_regularization=1.0, early_stopping=False, random_state=seed)
    raise KeyError(name)


def stratified_cap(y, cap, seed):
    if len(y) <= cap:
        return np.arange(len(y))
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), train_size=cap, stratify=y, random_state=seed)[0]


def run(name, tr, te, ytr, yte, K, seed=0, quick=False, keep_id=False, cache=None):
    """Huan luyen tren tr, du doan te. Tra (P, thong tin chi phi, model, prep)."""
    cache = {} if cache is None else cache
    kind = KIND[name]
    if kind not in cache:
        pre = Prep(kind, keep_id).fit(tr)
        cache[kind] = (pre, pre.transform(tr), pre.transform(te))
    pre, A, B = cache[kind]
    m = build(name, seed, quick, K)
    idx = np.arange(len(ytr))
    if name == "SVM":
        idx = stratified_cap(ytr, 4000 if quick else 20000, seed)
    t = time.time()
    m.fit(A[idx], ytr[idx])
    fit_s = time.time() - t
    t = time.time()
    if name == "SVM":
        d = m.decision_function(B)
        if d.ndim == 1:
            p = 1 / (1 + np.exp(-np.clip(d, -30, 30)))
            P = np.c_[1 - p, p]
        else:
            e = np.exp(d - d.max(1, keepdims=True))
            P = np.zeros((len(B), K))
            P[:, m.classes_] = e / e.sum(1, keepdims=True)
    else:
        P = full_proba(m, B, K)
    pred_s = time.time() - t
    return P, {"train_s": fit_s, "predict_s": pred_s, "ms_per_1000": 1e6 * pred_s / len(B), "n_train": len(idx)}, m, pre
