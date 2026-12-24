# -*- coding: utf-8 -*-
"""B5 (CUOI KY): baseline vs bien the giua ky vs mo hinh de xuat, 10 lop.
Giao thuc A: train->test chinh thuc da khu trung, nhieu seed. Giao thuc B: 5-fold phan tang tren du lieu gop da khu trung."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import (CLASSES, Prep, clean_official, dedup, full_proba, get_args, load, log, metrics, plt, save_fig, save_json,
                    save_table, style, y10)
from proposed import (K, Forest, LGBM, TreeData, XGB, class_bias, logp, macro_f1, softmax, temperature, vote_weights)

ORDER = ["LR", "RF", "XGBoost", "XGB-CW", "XGB-CW-Cal-Tune", "XGB-Focal", "LightGBM-CW", "Ensemble (không FE)",
         "Ensemble + FE", "Đề xuất: Ensemble + FE + ngưỡng"]
PROP = ORDER[-1]


def ece(P, y, bins=15):
    c, ok = P.max(1), P.argmax(1) == y
    i = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum((i == b).mean() * abs(ok[i == b].mean() - c[i == b].mean()) for b in range(bins) if (i == b).any()))


def one_run(tr_all, te, seed, quick):
    """Tra dict ten -> (P_test, thong tin)."""
    tr, va = train_test_split(tr_all, test_size=0.15, stratify=tr_all.attack_cat, random_state=seed)
    y, yv = y10(tr), y10(va)
    R = 60 if quick else 600
    T = 40 if quick else 200
    out, store = {}, {}

    def add(name, Pt, secs, extra=None):
        out[name] = (Pt, {"train_s": secs, **(extra or {})})

    # ---- baseline
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    d = Prep("dense").fit(tr)
    t = time.time()
    m = LogisticRegression(max_iter=100 if quick else 400).fit(d.transform(tr), y)
    add("LR", full_proba(m, d.transform(te), K), time.time() - t)
    store["raw"] = TreeData(False).fit(tr)
    store["fe"] = TreeData(True).fit(tr)
    data = {k: (v.transform(tr), v.transform(va), v.transform(te)) for k, v in store.items()}
    A, V, B = data["raw"]
    t = time.time()
    m = RandomForestClassifier(T, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(A, y)
    add("RF", full_proba(m, B, K), time.time() - t)

    def train(model, key):
        A, V, B = data[key]
        t = time.time()
        model.fit(A, y, V, yv)
        return model, model.predict_proba(V), model.predict_proba(B), time.time() - t

    _, _, Pt, s = train(XGB(seed, R), "raw")
    add("XGBoost", Pt, s)
    _, Pv, Pt, s = train(XGB(seed, R, cw=0.5), "raw")
    add("XGB-CW", Pt, s)
    Tm = temperature(Pv, yv)
    b = class_bias(softmax(logp(Pv) / Tm), yv)
    add("XGB-CW-Cal-Tune", softmax(logp(softmax(logp(Pt) / Tm)) + b), s)
    _, _, Pt, s = train(XGB(seed, R, focal=1.5), "raw")
    add("XGB-Focal", Pt, s)
    _, _, Pt, s = train(LGBM(seed, R), "raw")
    add("LightGBM-CW", Pt, s)

    # ---- ensemble co / khong dac trung phai sinh
    bundle = None
    for key, label in (("raw", "Ensemble (không FE)"), ("fe", "Ensemble + FE")):
        ms = [train(XGB(seed, R, cw=0.25), key), train(LGBM(seed, R), key), train(Forest(seed, T, "rf"), key)]
        w = vote_weights([x[1] for x in ms], yv)
        Pv = sum(a * x[1] for a, x in zip(w, ms))
        Pt = sum(a * x[2] for a, x in zip(w, ms))
        secs = sum(x[3] for x in ms)
        add(label, Pt, secs, {"weights": w})
        if key == "fe":
            b = class_bias(Pv, yv)
            Tm = temperature(softmax(logp(Pv) + b), yv)
            add(PROP, softmax((logp(softmax(logp(Pt) + b))) / Tm), secs, {"weights": w, "bias": b.tolist(), "T": Tm})
            bundle = {"prep": store["fe"], "models": [x[0] for x in ms], "weights": w, "bias": b, "T": Tm, "classes": CLASSES}
    return out, bundle


def evaluate(y, P):
    m = metrics(y, P, False)
    pred = P.argmax(1)
    m["detection_rate"] = float((pred[y != 0] != 0).mean())
    m["false_alarm"] = float((pred[y == 0] != 0).mean())
    m["ece"] = ece(P, y)
    return m


def bootstrap(y, a, b, n=1000):
    rng = np.random.default_rng(0)
    d = np.empty(n)
    for i in range(n):
        j = rng.integers(0, len(y), len(y))
        d[i] = macro_f1(y[j], b[j]) - macro_f1(y[j], a[j])
    return macro_f1(y, b) - macro_f1(y, a), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    a = get_args("Cuoi ky")
    style()
    train, test = load(a)
    if a.quick:
        train = train.sample(frac=0.12, random_state=0)
        test = test.sample(frac=0.2, random_state=0)
        a.seeds = 2
    tr, te, _ = clean_official(train, test)
    merged, _ = dedup(pd.concat([train, test], ignore_index=True))
    out = a.out / "F_cuoi_ky"
    (out / "runs").mkdir(parents=True, exist_ok=True)
    jobs = [("A", s) for s in range(a.seeds)]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(merged, merged.attack_cat))
    jobs += [("B", f) for f in range(2 if a.quick else 5)]
    for proto, i in jobs:
        f = out / "runs" / f"{proto}{i}.json"
        pz = out / "runs" / f"{proto}{i}.npz"
        if f.exists() and ((proto, i) != ("A", 0) or (out / "model_de_xuat.joblib").exists()):  # A0 sinh ra model
            log(f"{proto}{i}: da co, bo qua (xoa {f.name} de chay lai)")
            continue
        if proto == "A":
            x, z, seed = tr, te, i
        else:
            x, z, seed = merged.iloc[folds[i][0]], merged.iloc[folds[i][1]], 0
        res, bundle = one_run(x, z, seed, a.quick)
        y = y10(z)
        rec = {n: {**evaluate(y, P), **info} for n, (P, info) in res.items()}
        for n in ORDER:
            log(f"  {proto}{i} {n:<34} macroF1={100 * rec[n]['macro_f1']:.2f} acc={100 * rec[n]['accuracy']:.2f}")
        if i == 0:
            np.savez_compressed(pz, y=y, **{f"m{ORDER.index(n)}": res[n][0].astype(np.float32) for n in ORDER})
            if proto == "A":
                import joblib
                joblib.dump(bundle, out / "model_de_xuat.joblib", compress=3)
                z.sample(300, random_state=1).to_csv(out / "sample_flows.csv", index=False)
        save_json(rec, f)

    # ------------------------------------------------ tong hop
    for proto, title in (("A", "A. train→test chính thức đã khử trùng"), ("B", "B. 5-fold phân tầng trên dữ liệu gộp đã khử trùng")):
        R = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "runs").glob(f"{proto}*.json"))]
        if not R:
            continue
        cols = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("macro_f1", "Macro-F1"),
                ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("detection_rate", "Detection"), ("false_alarm", "False alarm"), ("ece", "ECE")]
        rows = []
        for n in ORDER:
            r = {"Mô hình": n}
            for k, lab in cols:
                v = 100 * np.array([x[n][k] for x in R])
                r[lab] = f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:.2f}"
            r["Train (s)"] = f"{np.mean([x[n]['train_s'] for x in R]):.0f}"
            rows.append(r)
        save_table(pd.DataFrame(rows), out, f"bang_chinh_{proto}", f"{title} – 10 lớp, {len(R)} lần chạy (%, TB ± độ lệch chuẩn)",
                   "Precision/Recall/ROC-AUC/PR-AUC là trung bình macro. Mọi trọng số ensemble, ngưỡng, nhiệt độ được chọn trên validation.")
        mf = np.array([[100 * x[n]["macro_f1"] for x in R] for n in ORDER])
        fig, ax = plt.subplots(figsize=(11, 6))
        col = ["#9aa5b1"] * 3 + ["#f0a63a"] * 2 + ["#8e7cc3"] * 2 + ["#5dade2"] * 2 + ["#c0392b"]
        ax.barh(ORDER[::-1], mf.mean(1)[::-1], xerr=mf.std(1)[::-1], color=col[::-1], capsize=3)
        for i, v in enumerate(mf.mean(1)[::-1]):
            ax.text(v + mf.std(1)[::-1][i] + 0.3, i, f"{v:.2f}", va="center", fontsize=9)
        ax.set(xlim=(0, mf.mean(1).max() + 6), xlabel="Macro-F1 (%)", title=title)
        save_fig(fig, out, f"fig_macro_f1_{proto}")
        show = ["XGBoost", "XGB-CW-Cal-Tune", PROP]
        fig, ax = plt.subplots(figsize=(13, 5.5))
        x = np.arange(10)
        for j, (n, c) in enumerate(zip(show, ["#9aa5b1", "#f0a63a", "#c0392b"])):
            v = 100 * np.mean([r[n]["recall_per_class"] for r in R], 0)
            ax.bar(x + (j - 1) * 0.27, v, 0.26, label=n, color=c)
            for xx, vv in zip(x + (j - 1) * 0.27, v):
                ax.text(xx, vv + 1, f"{vv:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, CLASSES, rotation=20)
        ax.set(ylim=(0, 118), ylabel="Recall (%)", title=f"Recall từng lớp – {title}")
        ax.legend(ncol=3, loc="upper center")
        save_fig(fig, out, f"fig_recall_per_class_{proto}")
        z = np.load(out / "runs" / f"{proto}0.npz")
        y = z["y"]
        P = {n: z[f"m{ORDER.index(n)}"] for n in ORDER}
        rows = []
        for n in ORDER:
            if n == "XGBoost":
                continue
            d, lo, hi = bootstrap(y, P["XGBoost"].argmax(1), P[n].argmax(1), 200 if a.quick else 1000)
            wins = sum(r[n]["macro_f1"] > r["XGBoost"]["macro_f1"] for r in R)
            rows.append((n, f"{100 * d:+.2f}", f"[{100 * lo:+.2f}; {100 * hi:+.2f}]", f"{wins}/{len(R)}",
                         "tốt hơn" if lo > 0 else ("kém hơn" if hi < 0 else "chưa khác biệt rõ")))
        save_table(pd.DataFrame(rows, columns=["So với XGBoost", "Δ Macro-F1 (điểm %)", "CI 95% bootstrap", "Số lần thắng", "Kết luận"]),
                   out, f"bang_bootstrap_{proto}", f"Kiểm định cải thiện – {title}", "Bootstrap cặp đôi 1000 lần trên lần chạy đầu tiên.")
        from sklearn.metrics import precision_recall_curve, average_precision_score
        fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
        for axx, c in zip(ax.ravel(), ["Analysis", "Backdoor", "Shellcode", "Worms"]):
            k = CLASSES.index(c)
            for n, cc in zip(show, ["#9aa5b1", "#f0a63a", "#c0392b"]):
                p, r, _ = precision_recall_curve(y == k, P[n][:, k])
                axx.plot(r, p, color=cc, label=f"{n} (AP={average_precision_score(y == k, P[n][:, k]):.3f})")
            axx.set(title=f"{c} (n={(y == k).sum()})", xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
            axx.legend(fontsize=7.5)
        fig.tight_layout()
        save_fig(fig, out, f"fig_pr_lop_hiem_{proto}")
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.8))
        for ax, n in zip(axes, ("XGBoost", PROP)):
            cm = np.bincount(y * 10 + P[n].argmax(1), minlength=100).reshape(10, 10)
            rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for i in range(10):
                for j in range(10):
                    if rn[i, j] >= 0.005:
                        ax.text(j, i, f"{100 * rn[i, j]:.0f}", ha="center", va="center", fontsize=9, color="white" if rn[i, j] > .55 else "black")
            ax.set_xticks(range(10), CLASSES, rotation=40, ha="right")
            ax.set_yticks(range(10), CLASSES)
            ax.set(title=n, xlabel="Predicted", ylabel="Actual")
        fig.tight_layout()
        save_fig(fig, out, f"fig_confusion_{proto}")
        fig, ax = plt.subplots(figsize=(6.8, 6.4))
        ax.plot([0, 1], [0, 1], "k:", label="Lý tưởng")
        for n, cc in zip(show, ["#9aa5b1", "#f0a63a", "#c0392b"]):
            c, ok = P[n].max(1), P[n].argmax(1) == y
            b = np.minimum((c * 15).astype(int), 14)
            ks = [k for k in range(15) if (b == k).sum() > 20]
            ax.plot([c[b == k].mean() for k in ks], [ok[b == k].mean() for k in ks], "o-", color=cc, label=f"{n} (ECE={ece(P[n], y):.3f})")
        ax.set(xlabel="Confidence", ylabel="Accuracy", title=f"Reliability diagram – {proto}")
        ax.legend(fontsize=8)
        save_fig(fig, out, f"fig_calibration_{proto}")

    # ------------------------------------------------ Naive Bayes: sua phan phoi
    from sklearn.naive_bayes import GaussianNB
    from sklearn.preprocessing import QuantileTransformer
    rows = []
    raw, dense = Prep("tree").fit(tr), Prep("dense").fit(tr)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=0)
    for name, A, B in (("Thô (giống giữa kỳ)", raw.transform(tr), raw.transform(te)),
                       ("log1p + chuẩn hóa + one-hot", dense.transform(tr), dense.transform(te)),
                       ("+ biến đổi quantile chuẩn", None, None)):
        if A is None:
            A, B = qt.fit_transform(dense.transform(tr)), qt.transform(dense.transform(te))
        for task, col in (("nhị phân", "label"), ("10 lớp", "attack_cat")):
            yy = tr.label.to_numpy() if col == "label" else y10(tr)
            zz = te.label.to_numpy() if col == "label" else y10(te)
            p = GaussianNB(var_smoothing=1e-2 if "quantile" in name else 1e-9).fit(A, yy).predict(B)
            from sklearn.metrics import f1_score
            rows.append((name, task, round(100 * (p == zz).mean(), 2), round(100 * f1_score(zz, p, average="macro"), 2)))
    save_table(pd.DataFrame(rows, columns=["Tiền xử lý", "Bài toán", "Accuracy (%)", "Macro-F1 (%)"]), out, "naive_bayes_sua_loi",
               "Khắc phục Naive Bayes sụt giảm (giao thức sạch)")

    # ------------------------------------------------ do tre
    import joblib
    bun = joblib.load(out / "model_de_xuat.joblib")
    s = te.sample(100, random_state=0)
    rows = []

    def timed(name, fn):
        t1 = []
        for i in range(len(s)):
            t = time.perf_counter()
            fn(s.iloc[[i]])
            t1.append(1000 * (time.perf_counter() - t))
        t = time.perf_counter()
        fn(te.head(10000))
        rows.append((name, round(float(np.median(t1)), 2), round(float(np.percentile(t1, 95)), 2), round(min(len(te), 10000) / (time.perf_counter() - t))))

    td = TreeData(False).fit(tr)
    x, v = train_test_split(tr, test_size=0.15, stratify=tr.attack_cat, random_state=0)
    base = XGB(0, 60 if a.quick else 600).fit(td.transform(x), y10(x), td.transform(v), y10(v))
    timed("XGBoost", lambda d: base.predict_proba(td.transform(d)))
    from predict import predict
    timed(PROP, lambda d: predict(bun, d))
    save_table(pd.DataFrame(rows, columns=["Mô hình", "Độ trễ 1 luồng p50 (ms)", "p95 (ms)", "Thông lượng (flow/s)"]), out, "do_tre",
               "Độ trễ suy luận (gồm tiền xử lý)")
    log("xong F")


if __name__ == "__main__":
    main()
