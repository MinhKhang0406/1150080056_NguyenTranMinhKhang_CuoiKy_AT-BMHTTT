# -*- coding: utf-8 -*-
"""B7 (NANG CAP cuoi ky), 3 phan doc lap:
  distill : nen ensemble de xuat thanh XGBoost nho (distillation) - do macro-F1 / do tre / dung luong
  fedprox : FedProx cho federated non-IID 8 thiet bi, mu chon tren validation
  openset : phat hien tan cong CHUA TUNG THAY (bo lan luot tung lop khi huan luyen)
Chay rieng mot phan:  set S7_PARTS=openset  (Windows cmd)  hoac  S7_PARTS=openset python ...  (Linux)"""
import io
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from common import CLASSES, Prep, clean_official, get_args, load, log, plt, save_fig, save_table, style, y10, y2
from predict import predict
from proposed import K, TreeData, XGB
from s4_federated import fedavg, forward, partition
from s5_final import bootstrap, evaluate

GREY, BLUE, GREEN, ORANGE, RED = "#8d8d8d", "#2a6fbb", "#2ca58d", "#f0a63a", "#c8453c"


# ====================================================================== 1. distillation
def soft_rows(P, thr=0.05):
    """Moi dong lap lai cho tung lop co xac suat >= thr, trong so = xac suat (nhan mem cho cay)."""
    i, k = np.where(P >= thr)
    return i, k, P[i, k]


def augment(d, seed, sigma=0.1):
    """Nhieu nhan tren dac trung lien tuc: tao dong moi de teacher gan nhan (khong dung du lieu test)."""
    rng = np.random.default_rng(seed)
    d = d.copy()
    for c in d.columns:
        if c not in ("label", "id") and d[c].dtype.kind in "fi" and d[c].nunique() > 2:
            d[c] = d[c] * np.exp(rng.normal(0, sigma, len(d)))
    return d


class Small:
    def __init__(self, rounds, depth, seed=0):
        self.rounds, self.depth, self.seed = rounds, depth, seed

    def fit(self, X, y, w, V, yv):
        import xgboost as xgb
        par = {"max_depth": self.depth, "eta": 0.2, "subsample": 0.9, "colsample_bytree": 0.8, "tree_method": "hist",
               "num_class": K, "objective": "multi:softprob", "eval_metric": "mlogloss", "seed": self.seed}
        self.m = xgb.train(par, xgb.DMatrix(X, label=y, weight=w), self.rounds, evals=[(xgb.DMatrix(V, label=yv), "val")],
                           early_stopping_rounds=15, verbose_eval=False)
        return self

    def predict_proba(self, X):
        import xgboost as xgb
        return self.m.predict(xgb.DMatrix(X), iteration_range=(0, self.m.best_iteration + 1))


def booster_mb(m):
    return len(m[: m.best_iteration + 1].save_raw("ubj")) / 2 ** 20


def latency(fn, te, n1=100):
    s = te.sample(min(n1, len(te)), random_state=0)
    t1 = []
    for i in range(len(s)):
        t = time.perf_counter()
        fn(s.iloc[[i]])
        t1.append(1000 * (time.perf_counter() - t))
    big = te.head(10000)
    t = time.perf_counter()
    fn(big)
    return float(np.median(t1)), len(big) / (time.perf_counter() - t)


def distill(tr, te, a, out):
    f = a.out / "F_cuoi_ky" / "model_de_xuat.joblib"
    if not f.exists():
        sys.exit(f"Chua co {f}\n-> chay buoc 5 truoc: python run_all.py --only 5")
    teacher = joblib.load(f)
    R = 60 if a.quick else 600
    tr_s, va = train_test_split(tr, test_size=0.15, stratify=tr.attack_cat, random_state=0)
    y, yv, yt = y10(tr_s), y10(va), y10(te)
    log("distill: teacher gan nhan tren du lieu goc + 2 ban nhieu")
    D = pd.concat([tr_s, augment(tr_s, 1), augment(tr_s, 2)], ignore_index=True)
    P = np.vstack([predict(teacher, D.iloc[i:i + 40000]) for i in range(0, len(D), 40000)])
    feats = {}
    for fe in (False, True):
        td = TreeData(fe).fit(tr_s)
        feats[fe] = (td, td.transform(tr_s), td.transform(va), td.transform(te), td.transform(D))
    td, X, V, T, _ = feats[False]
    i, k, w = soft_rows(P)
    rows, preds, sizes = [], {}, {}

    def add(name, Pt, fn, mb):
        m = evaluate(yt, Pt)
        p50, thr = latency(fn, te)
        rows.append((name, round(100 * m["macro_f1"], 2), round(100 * m["accuracy"], 2), round(100 * m["false_alarm"], 2),
                     round(100 * m["detection_rate"], 2), round(p50, 2), round(thr), round(mb, 2)))
        preds[name] = Pt.argmax(1)
        sizes[name] = (p50, rows[-1][1], mb)
        log(f"  {name:<42} macroF1={rows[-1][1]} p50={p50:.2f}ms {mb:.2f}MB")

    base = XGB(0, R).fit(X, y, V, yv)
    add("XGBoost (baseline)", base.predict_proba(T), lambda d: base.predict_proba(td.transform(d)), booster_mb(base.m))
    buf = io.BytesIO()
    joblib.dump(teacher, buf)
    add("Teacher: Ensemble + FE + ngưỡng", predict(teacher, te), lambda d: predict(teacher, d), len(buf.getvalue()) / 2 ** 20)
    for lab, r, dp, fe in (("nhỏ", 40, 5, False), ("vừa", 120, 7, False), ("vừa + FE", 120, 7, True)):
        r = min(r, R)
        tdf, Xf, Vf, Tf, XDf = feats[fe]
        sd = Small(r, dp).fit(XDf[i], k, w, Vf, yv)
        sh = Small(r, dp).fit(Xf, y, None, Vf, yv)
        add(f"Student {lab} – chưng cất", sd.predict_proba(Tf), lambda d, s=sd, t=tdf: s.predict_proba(t.transform(d)), booster_mb(sd.m))
        add(f"Student {lab} – nhãn thật (đối chứng)", sh.predict_proba(Tf), lambda d, s=sh, t=tdf: s.predict_proba(t.transform(d)), booster_mb(sh.m))
    df = pd.DataFrame(rows, columns=["Mô hình", "Macro-F1 (%)", "Accuracy (%)", "False alarm (%)", "Detection (%)",
                                     "Độ trễ p50 (ms)", "Thông lượng (flow/s)", "Dung lượng (MB)"])
    save_table(df, out, "nen_mo_hinh", "Nén mô hình bằng chưng cất (giao thức A, 1 seed)",
               "Student học xác suất của teacher (trên dữ liệu gốc + 2 bản nhiễu 10%), chỉ dùng tập train. 'Nhãn thật' = cùng cấu hình nhưng học nhãn gốc. "
               "Dung lượng = lúc lưu, không nén.")
    T_ = "Teacher: Ensemble + FE + ngưỡng"
    brow = []
    for lab in ("vừa", "vừa + FE"):
        sdn, shn = f"Student {lab} – chưng cất", f"Student {lab} – nhãn thật (đối chứng)"
        for nm, x, z in ((f"Student {lab}: chưng cất so với nhãn thật", shn, sdn), (f"Teacher so với Student {lab} (chưng cất)", sdn, T_)):
            d_, lo, hi = bootstrap(yt, preds[x], preds[z], 500)
            brow.append((nm, f"{100 * d_:+.2f}", f"[{100 * lo:+.2f}; {100 * hi:+.2f}]"))
    d_, lo, hi = bootstrap(yt, preds["XGBoost (baseline)"], preds["Student vừa + FE – nhãn thật (đối chứng)"], 500)
    brow.append(("XGBoost nhỏ + FE (nhãn thật) so với XGBoost baseline", f"{100 * d_:+.2f}", f"[{100 * lo:+.2f}; {100 * hi:+.2f}]"))
    save_table(pd.DataFrame(brow, columns=["So sánh", "Δ macro-F1 (điểm %)", "95% bootstrap"]), out, "nen_mo_hinh_bootstrap",
               "Chênh lệch macro-F1 trên tập test (500 lần lấy mẫu lại dòng test, 1 seed huấn luyện)")
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for j, (n, (p50, mf, mb)) in enumerate(sizes.items()):
        c = RED if n.startswith("Teacher") else GREY if "baseline" in n else BLUE if "chưng" in n else ORANGE
        ax.scatter(p50, mf, s=50 + 30 * mb ** 0.5 * 3, color=c, alpha=0.8, edgecolor="k")
        ax.annotate(n.replace("Student ", "S ").replace(" (đối chứng)", ""), (p50, mf), textcoords="offset points",
                    xytext=(9, 8 if j % 2 else -14), fontsize=8, ha="left" if not n.startswith("Teacher") else "right")
    ax.margins(x=0.12, y=0.08)
    ax.set(xscale="log", xlabel="Độ trễ p50 mỗi luồng (ms, log; nhỏ hơn = nhanh hơn)", ylabel="Macro-F1 (%)",
           title="Đánh đổi độ chính xác – tốc độ (kích thước điểm tăng theo dung lượng)")
    save_fig(fig, out, "fig_nen_mo_hinh")


# ====================================================================== 2. FedProx
def fedprox(tr, te, a, out):
    pre = Prep("dense").fit(tr)
    A, B = pre.transform(tr).astype(np.float64), pre.transform(te).astype(np.float64)
    R, seeds, ep = (4, [0, 1], 1) if a.quick else (20, [0, 1, 2], 2)
    mus = [0.0, 0.01, 0.1, 1.0]
    rows, curves, recall = [], {}, {}
    for task, ytr, yte, Kc in (("nhị phân", y2(tr), y2(te), 2), ("10 lớp", y10(tr), y10(te), 10)):
        for seed in seeds:
            # validation phan tang (10%) tach TRUOC khi chia thiet bi: may chu giu mot tap nho dai dien de chon mu
            rest, val = train_test_split(np.arange(len(tr)), test_size=0.1, stratify=tr.attack_cat, random_state=seed)
            parts = [rest[p] for p in partition(tr.iloc[rest].reset_index(drop=True), "noniid", seed)]

            def ev(w):
                pt, pv = forward(w, B)[1].argmax(1), forward(w, A[val])[1].argmax(1)
                return {"accuracy": 100 * (pt == yte).mean(), "macro_f1": 100 * f1_score(yte, pt, average="macro"),
                        "val_f1": 100 * f1_score(ytr[val], pv, average="macro", labels=np.unique(ytr[val]))}

            for mu in mus:
                w, h = fedavg(parts, A, ytr, Kc, R, ev, seed=seed, epochs=ep, mu=mu)
                rows.append((task, mu, seed, h[-1]["val_f1"], h[-1]["accuracy"], h[-1]["macro_f1"]))
                curves.setdefault((task, mu), []).append([x["macro_f1"] for x in h])
                pt = forward(w, B)[1].argmax(1)
                recall.setdefault((task, mu), []).append([100 * (pt[yte == k] == k).mean() if (yte == k).any() else np.nan for k in range(Kc)])
                log(f"  FedProx {task} seed{seed} mu={mu}: macroF1={rows[-1][5]:.2f} val={rows[-1][3]:.2f}")
    raw = pd.DataFrame(rows, columns=["task", "mu", "seed", "val_f1", "acc", "f1"])
    g = raw.groupby(["task", "mu"])
    s = g.agg(val=("val_f1", "mean"), acc=("acc", "mean"), accs=("acc", "std"), f1=("f1", "mean"), f1s=("f1", "std")).reset_index()
    best = s.loc[s[s.mu > 0].groupby("task").val.idxmax()].set_index("task").mu
    tab = pd.DataFrame({"Bài toán": s.task, "Phương pháp": [("FedAvg (μ=0)" if m == 0 else f"FedProx μ={m:g}") + (" ★" if m == best[t] else "")
                                                             for t, m in zip(s.task, s.mu)],
                        "Macro-F1 validation (%)": s.val.round(2), "Accuracy test (%)": [f"{x:.2f} ± {y:.2f}" for x, y in zip(s.acc, s.accs)],
                        "Macro-F1 test (%)": [f"{x:.2f} ± {y:.2f}" for x, y in zip(s.f1, s.f1s)]})
    save_table(tab, out, "fedprox_so_sanh", f"FedProx so với FedAvg – non-IID, 8 thiết bị, {len(seeds)} seed, {R} vòng, {ep} epoch cục bộ",
               "★ = μ chọn theo macro-F1 trên tập validation (10% dữ liệu train giữ lại, phân tầng, không thiết bị nào được học), không chọn theo test. Mean ± độ lệch chuẩn giữa các seed.")
    raw.to_csv(out / "fedprox_tung_seed.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.3))
    for mu, c in zip(mus, (GREY, BLUE, GREEN, RED)):
        ax[0].plot(range(1, R + 1), np.mean(curves[("10 lớp", mu)], 0), color=c, marker="o", ms=3,
                   label="FedAvg (μ=0)" if mu == 0 else f"FedProx μ={mu:g}")
    ax[0].set(title="10 lớp, non-IID: macro-F1 test theo vòng", xlabel="Vòng huấn luyện", ylabel="Macro-F1 (%)")
    ax[0].legend()
    x = np.arange(10)
    bm = best["10 lớp"]
    for j, (mu, c) in enumerate(((0.0, GREY), (bm, BLUE))):
        ax[1].bar(x + (j - 0.5) * 0.38, np.nanmean(recall[("10 lớp", mu)], 0), 0.37, color=c, label="FedAvg" if mu == 0 else f"FedProx μ={mu:g}")
    ax[1].set_xticks(x, CLASSES, rotation=35, ha="right")
    ax[1].set(title="Recall theo lớp (trung bình các seed)", ylabel="Recall (%)")
    ax[1].legend()
    fig.tight_layout()
    save_fig(fig, out, "fig_fedprox")


# ====================================================================== 3. tan cong la
def tpr_at_fpr(is_unk, score, fpr=0.05):
    """Ti le tan cong la bi danh dau khi chi 5% luong da biet bi danh dau nham."""
    f, t, _ = roc_curve(is_unk, score)
    return float(np.interp(fpr, f, t))


def openset(tr, te, a, out):
    from sklearn.ensemble import IsolationForest
    R = 20 if a.quick else 80
    rows = []
    for c in CLASSES[1:]:
        ci = CLASSES.index(c)
        kn = tr[tr.attack_cat != c]
        ks, kv = train_test_split(kn, test_size=0.15, stratify=kn.attack_cat, random_state=0)
        td = TreeData(False).fit(ks)
        X, V, T = td.transform(ks), td.transform(kv), td.transform(te)
        m = XGB(0, R, depth=6).fit(X, y10(ks), V, y10(kv))
        P = m.predict_proba(T)
        P[:, ci] = 0
        P /= P.sum(1, keepdims=True)
        unk = (te.attack_cat == c).to_numpy()
        iso = IsolationForest(n_estimators=100, random_state=0, n_jobs=-1).fit(X[np.random.default_rng(0).choice(len(X), min(30000, len(X)), replace=False)])
        sc = {"MSP": 1 - P.max(1), "Entropy": -(P * np.log(np.clip(P, 1e-12, 1))).sum(1), "IsolationForest": -iso.score_samples(T)}
        top = pd.Series(np.array(CLASSES)[P[unk].argmax(1)]).value_counts(normalize=True)
        r = [c, int(unk.sum())]
        for n in sc:
            r += [round(100 * roc_auc_score(unk, sc[n]), 2), round(100 * tpr_at_fpr(unk, sc[n]), 2)]
        rows.append(r + [f"{top.index[0]} ({100 * top.iloc[0]:.0f}%)"])
        log(f"  open-set {c}: AUROC MSP={r[2]} Entropy={r[4]} IF={r[6]}  nham thanh {rows[-1][-1]}")
    cols = ["Lớp bị ẩn", "n test"] + [f"{n} {k}" for n in ("MSP", "Entropy", "IsoForest") for k in ("AUROC", "TPR@FPR5%")] + ["Bị phân nhầm nhiều nhất thành"]
    df = pd.DataFrame(rows, columns=cols)
    df.loc[len(df)] = ["Trung bình", int(df["n test"].sum())] + [round(float(df[c].mean()), 2) for c in cols[2:8]] + [""]
    save_table(df, out, "tan_cong_la", "Phát hiện tấn công chưa từng thấy (ẩn từng lớp khi huấn luyện, giao thức A)",
               "Lớp bị ẩn không có trong train. Điểm 'lạ' càng cao càng đáng ngờ. AUROC 50% = đoán mò. TPR@FPR5% = tỉ lệ tấn công lạ bị bắt khi chỉ 5% lưu lượng đã biết bị báo nhầm.")
    d = df.iloc[:-1]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.3), sharey=False)
    x = np.arange(len(d))
    for j, (n, c) in enumerate((("MSP", BLUE), ("Entropy", GREEN), ("IsoForest", ORANGE))):
        ax[0].bar(x + (j - 1) * 0.27, d[f"{n} AUROC"], 0.26, color=c, label=n)
        ax[1].bar(x + (j - 1) * 0.27, d[f"{n} TPR@FPR5%"], 0.26, color=c, label=n)
    ax[0].axhline(50, color=RED, ls="--", lw=1)
    for k, t in enumerate(("AUROC (%)", "TPR tại FPR 5% (%)")):
        ax[k].set_xticks(x, d["Lớp bị ẩn"], rotation=35, ha="right")
        ax[k].set(ylabel=t, title="Phát hiện tấn công lạ: " + t)
        ax[k].legend()
    fig.tight_layout()
    save_fig(fig, out, "fig_tan_cong_la")


def main():
    a = get_args("Nang cap cuoi ky")
    style()
    train, test = load(a)
    if a.quick:
        train, test = train.sample(frac=0.12, random_state=0), test.sample(frac=0.2, random_state=0)
    tr, te, _ = clean_official(train, test)
    out = a.out / "H_nang_cap"
    out.mkdir(parents=True, exist_ok=True)
    fns = {"distill": distill, "fedprox": fedprox, "openset": openset}
    for p in os.environ.get("S7_PARTS", "distill,fedprox,openset").split(","):
        log(f"== {p}")
        fns[p](tr, te, a, out)
    log("xong H")


if __name__ == "__main__":
    main()
