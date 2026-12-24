# -*- coding: utf-8 -*-
"""Mo hinh cuoi ky: dac trung phai sinh + focal loss + ensemble + hieu chinh nguong theo lop.
Moi tham so duoc chon CHI tren validation (tach tu train)."""
import itertools

import numpy as np
import pandas as pd

from common import CAT_COLS, Prep, full_proba

K = 10


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Dac trung tinh tren tung dong -> khong the ro ri giua train/test."""
    d = d.copy()
    e = 1.0
    d["f_sbpp"] = d.sbytes / (d.spkts + e)
    d["f_dbpp"] = d.dbytes / (d.dpkts + e)
    d["f_byte_share"] = d.sbytes / (d.sbytes + d.dbytes + e)
    d["f_pkt_share"] = d.spkts / (d.spkts + d.dpkts + e)
    d["f_sloss_r"] = d.sloss / (d.spkts + e)
    d["f_dloss_r"] = d.dloss / (d.dpkts + e)
    d["f_ttl_diff"] = d.sttl - d.dttl
    d["f_load_ratio"] = np.log1p(d.sload) - np.log1p(d.dload)
    d["f_jit_ratio"] = np.log1p(d.sjit) - np.log1p(d.djit)
    d["f_int_ratio"] = np.log1p(d.sinpkt) - np.log1p(d.dinpkt)
    d["f_srv_ratio"] = d.ct_srv_src / (d.ct_srv_dst + e)
    d["f_dst_ratio"] = d.ct_dst_src_ltm / (d.ct_dst_ltm + e)
    d["f_total_bytes"] = np.log1p(d.sbytes + d.dbytes)
    return d


class TreeData:
    """Ma hoa thu tu + (tuy chon) dac trung phai sinh + tan suat to hop proto|service|state hoc tren train."""

    def __init__(self, fe: bool):
        self.fe = fe

    def fit(self, tr):
        if self.fe:
            self.freq = (tr.proto + "|" + tr.service + "|" + tr.state).value_counts(normalize=True)
        self.pre = Prep("tree").fit(self._x(tr))
        return self

    def _x(self, d):
        if not self.fe:
            return d
        x = add_features(d)
        x["f_combo_freq"] = (d.proto + "|" + d.service + "|" + d.state).map(self.freq).fillna(0.0)
        return x

    def transform(self, d):
        return self.pre.transform(self._x(d))


def class_weights(y, alpha):
    c = np.maximum(np.bincount(y, minlength=K), 1)
    w = (c.max() / c) ** alpha
    return w[y] / w[y].mean()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def focal_objective(gamma, wclass):
    def obj(preds, dtrain):
        y = dtrain.get_label().astype(int)
        z = np.asarray(preds).reshape(len(y), K)
        p = softmax(z)
        idx = np.arange(len(y))
        pt = np.clip(p[idx, y], 1e-6, 1 - 1e-6)
        one = np.zeros_like(p)
        one[idx, y] = 1
        k = gamma * (1 - pt) ** (gamma - 1) * pt * np.log(pt) - (1 - pt) ** gamma
        w = wclass[y][:, None]
        g = w * (one - p) * k[:, None]
        h = np.maximum(w * 2 * p * (1 - p) * np.maximum((1 - pt) ** gamma, 0.1)[:, None], 1e-6)
        return g, h

    return obj


class XGB:
    def __init__(self, seed, rounds=600, cw=0.0, focal=0.0, depth=8):
        self.seed, self.rounds, self.cw, self.focal, self.depth = seed, rounds, cw, focal, depth

    def fit(self, A, y, V, yv):
        import xgboost as xgb
        par = {"max_depth": self.depth, "eta": 0.1, "subsample": 0.9, "colsample_bytree": 0.8, "tree_method": "hist",
               "num_class": K, "seed": self.seed}
        w = class_weights(y, self.cw) if self.cw else None
        dtr, dva = xgb.DMatrix(A, label=y, weight=w), xgb.DMatrix(V, label=yv)
        if self.focal:
            c = np.maximum(np.bincount(y, minlength=K), 1)
            wc = (c.max() / c) ** 0.25
            wc /= wc[y].mean()
            par.update(base_score=0.5, disable_default_eval_metric=1, objective="multi:softprob")

            def feval(preds, d):
                t = d.get_label().astype(int)
                p = softmax(np.asarray(preds).reshape(len(t), K))
                return "mlogloss_v", float(-np.log(np.clip(p[np.arange(len(t)), t], 1e-12, 1)).mean())

            self.m = xgb.train(par, dtr, self.rounds, obj=focal_objective(self.focal, wc), custom_metric=feval,
                               evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
        else:
            par.update(objective="multi:softprob", eval_metric="mlogloss")
            self.m = xgb.train(par, dtr, self.rounds, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
        return self

    def predict_proba(self, X):
        import xgboost as xgb
        it = (0, self.m.best_iteration + 1)
        if self.focal:
            z = self.m.predict(xgb.DMatrix(X), output_margin=True, iteration_range=it)
            return softmax(np.asarray(z, float).reshape(len(X), K))
        return np.asarray(self.m.predict(xgb.DMatrix(X), iteration_range=it), float)


class LGBM:
    def __init__(self, seed, rounds=600, cw=0.25):
        self.seed, self.rounds, self.cw = seed, rounds, cw

    def fit(self, A, y, V, yv):
        import lightgbm as lgb
        self.m = lgb.LGBMClassifier(n_estimators=self.rounds, learning_rate=0.05, num_leaves=63, min_child_samples=20,
                                    subsample=0.9, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0, max_delta_step=1.0,
                                    random_state=self.seed, n_jobs=-1, verbosity=-1)
        self.m.fit(A, y, sample_weight=class_weights(y, self.cw), eval_set=[(V, yv)], eval_metric="multi_logloss",
                   callbacks=[lgb.early_stopping(30, verbose=False)])
        return self

    def predict_proba(self, X):
        return full_proba(self.m, X, K)


class Forest:
    def __init__(self, seed, trees=200, kind="et", balanced=True):
        from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
        cls = ExtraTreesClassifier if kind == "et" else RandomForestClassifier
        extra = {"bootstrap": False} if kind == "et" else {}
        self.m = cls(trees, min_samples_leaf=2, class_weight="balanced_subsample" if balanced and kind == "rf" else None,
                     max_features=0.5 if kind == "et" else "sqrt", n_jobs=-1, random_state=seed, **extra)

    def fit(self, A, y, V, yv):
        self.m.fit(A, y)
        return self

    def predict_proba(self, X):
        return full_proba(self.m, X, K)


def macro_f1(y, pred):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1)
    return float((2 * tp[den > 0] / den[den > 0]).mean())


def logp(P):
    return np.log(np.clip(P, 1e-9, 1))


def temperature(P, y):
    from scipy.optimize import minimize_scalar
    L = logp(P)

    def nll(t):
        q = softmax(L / np.exp(t))
        return -np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)).mean()

    return float(np.exp(minimize_scalar(nll, bounds=(-2.5, 2.5), method="bounded").x))


def class_bias(P, y):
    """Do tim do lech tung lop (cong vao log xac suat) toi da macro-F1 tren validation; phat nhe do lech lon."""
    L, b = logp(P), np.zeros(K)

    def score(bb):
        return macro_f1(y, (L + bb).argmax(1)) - 0.002 * np.abs(bb).mean()

    best = score(b)
    for _ in range(3):
        for k in range(K):
            for g in np.linspace(-1.5, 1.5, 31):
                t = b.copy()
                t[k] = g
                s = score(t)
                if s > best + 1e-5:
                    best, b = s, t
    return b


def vote_weights(Ps, y):
    best = None
    for w in itertools.product(range(5), repeat=len(Ps)):
        if sum(w) != 4:
            continue
        P = sum(a / 4 * p for a, p in zip(w, Ps))
        s = macro_f1(y, P.argmax(1))
        if best is None or s > best[0]:
            best = (s, [a / 4 for a in w])
    return best[1]
