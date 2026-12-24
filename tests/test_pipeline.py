# -*- coding: utf-8 -*-
"""Unit / negative test:  python tests/test_pipeline.py   (khong can du lieu that)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import CAT_COLS, CLASSES, Prep, clean_official, features, row_hash  # noqa: E402
from predict import predict  # noqa: E402
from proposed import TreeData, add_features, class_bias, macro_f1, vote_weights  # noqa: E402
from s4_federated import epsilon, forward, init, local_train, partition, secure_aggregation_demo  # noqa: E402
from s7_nang_cap import soft_rows, tpr_at_fpr  # noqa: E402


def fake(n, seed):
    r = np.random.default_rng(seed)
    nums = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt",
            "sjit", "djit", "ct_srv_src", "ct_srv_dst", "ct_dst_src_ltm", "ct_dst_ltm"]
    d = pd.DataFrame({c: r.integers(0, 50, n).astype(float) for c in nums})
    for c in CAT_COLS:
        d[c] = r.choice(["a", "b", "c"], n)
    d["attack_cat"] = r.choice(CLASSES, n)
    d["label"] = (d.attack_cat != "Normal").astype(int)
    d.insert(0, "id", range(n))
    return d


def test_id_and_labels_are_not_features():
    assert not {"id", "label", "attack_cat"} & set(features(fake(10, 0)))


def test_cleaning_removes_overlap():
    a, b = fake(500, 0), fake(300, 1)
    b = pd.concat([b, a.head(40)], ignore_index=True)
    tr, te, rep = clean_official(a, b)
    f = features(a)
    assert not np.isin(row_hash(te, f), row_hash(tr, f)).any() and rep["cross_removed"] >= 40


def test_preprocessing_uses_train_only():
    a, b = fake(400, 0), fake(100, 1)
    p = Prep("dense").fit(a)
    mu = p.mu.copy()
    b["sbytes"] += 1e6
    p.transform(b)
    assert np.allclose(mu, p.mu)


def test_row_features_do_not_depend_on_other_rows():
    d = fake(50, 2)
    pd.testing.assert_frame_equal(add_features(d).head(5), add_features(d.head(5)))


def test_threshold_tuning_never_hurts_validation():
    r = np.random.default_rng(0)
    y = r.integers(0, 10, 800)
    P = r.dirichlet(np.ones(10), 800)
    assert macro_f1(y, (np.log(P) + class_bias(P, y)).argmax(1)) >= macro_f1(y, P.argmax(1)) - 0.005
    assert abs(sum(vote_weights([P, P], y)) - 1) < 1e-9


def test_privacy_accounting_monotonic():
    assert epsilon(0.01, 0.8, 500) > epsilon(0.01, 1.5, 500) > 0


def test_secure_aggregation_sum_unchanged():
    v = [np.random.default_rng(i).normal(size=2000) for i in range(8)]
    err, leak = secure_aggregation_demo(v)
    assert err < 1e-5 and abs(leak) < 0.1


def test_noniid_clients_match_table2_sizes():
    d = fake(100000, 3)
    d["attack_cat"] = np.random.default_rng(0).choice(CLASSES, len(d), p=[.55] + [.43 / 8] * 8 + [.02])
    assert [len(p) for p in partition(d, "noniid", 0)] == [5000, 10000, 8000, 15000, 12000, 7500, 9200, 6800]


def test_openset_score_and_soft_rows():
    assert tpr_at_fpr(np.r_[np.zeros(100), np.ones(100)], np.r_[np.zeros(100), np.ones(100)]) == 1.0
    i, k, w = soft_rows(np.array([[0.9, 0.06, 0.04], [0.5, 0.5, 0.0]]))
    assert list(zip(i, k)) == [(0, 0), (0, 1), (1, 0), (1, 1)] and np.isclose(w.sum(), 1.96)


def test_fedprox_pulls_towards_global_model():
    r = np.random.default_rng(0)
    X, y = r.normal(size=(400, 6)), r.integers(0, 2, 400)
    w0 = init(6, 2, 8, 0)
    dist = lambda w: sum(float(((a - b) ** 2).sum()) for a, b in zip(w, w0))
    free = local_train(w0, X, y, 2, 3, 0.05, 64, np.random.default_rng(1))
    prox = local_train(w0, X, y, 2, 3, 0.05, 64, np.random.default_rng(1), mu=5.0)
    assert dist(prox) < dist(free)


def test_negative_missing_column_rejected():
    d = fake(100, 0)
    b = {"prep": TreeData(False).fit(d), "models": [], "weights": []}
    try:
        predict(b, d.drop(columns=["sbytes"]))
    except ValueError as e:
        assert "sbytes" in str(e)
    else:
        raise AssertionError("phai bao loi")


if __name__ == "__main__":
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f()
                print("PASS", k)
            except Exception as e:
                bad += 1
                print("FAIL", k, type(e).__name__, e)
    sys.exit(bad)
