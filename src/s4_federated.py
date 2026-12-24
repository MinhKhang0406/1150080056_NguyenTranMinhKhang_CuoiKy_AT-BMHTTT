# -*- coding: utf-8 -*-
"""B4: HOC LIEN KET THAT tren 8 thiet bi dung theo Table 2 -> Table 2, Table 6, Figure 11.
 * FedAvg cho mang no-ron (trung binh tham so co trong so)
 * FedForest (hop cay RF) va Federated XGBoost kieu xoay vong (cyclic) cho mo hinh cay
 * DP-SGD muc ban ghi (cat gradient tung mau + nhieu Gauss), epsilon tinh bang RDP
 * Secure aggregation: mat na doi mot cap, kiem chung tong khong doi
"""
from math import lgamma, log as ln

import numpy as np
import pandas as pd

from common import CLASSES, Prep, clean_official, get_args, load, log, metrics, plt, save_fig, save_table, style, y10, y2
from s1_paper import T2, T6

GREY, BLUE, GREEN, ORANGE, RED = "#8d8d8d", "#2a6fbb", "#2ca58d", "#f0a63a", "#c8453c"


# ------------------------------------------------------------------ chia du lieu
def partition(d, mode, seed):
    """Kich thuoc dung Table 2. iid: lay ngau nhien. noniid: 50% Normal + 50% hai loai tan cong cua thiet bi."""
    rng = np.random.default_rng(seed)
    y = d.attack_cat.to_numpy()
    sizes = [int(r[2] * min(1.0, 0.9 * len(d) / 73500)) for r in T2]
    if mode == "iid":
        p = rng.permutation(len(d))
        return [p[s - n:s] for s, n in zip(np.cumsum(sizes), sizes)]
    free = {c: list(rng.permutation(np.where(y == c)[0])) for c in CLASSES}
    parts = []
    for r, n in zip(T2, sizes):
        atk = r[3].split(", ")
        take = []
        for c, k in [(atk[0], n // 4), (atk[1], n // 4)]:
            have = free[c][:k]
            del free[c][:k]
            if len(have) < k:  # lop hiem khong du: lay lap lai tu toan bo lop do
                have += list(rng.choice(np.where(y == c)[0], min(k - len(have), (y == c).sum()), replace=False))
            take += have
        take = list(np.unique(take))
        rest = n - len(take)  # lop hiem thieu mau -> bu bang Normal de dung kich thuoc Table 2
        take += free["Normal"][:rest]
        del free["Normal"][:rest]
        parts.append(np.unique(take))
    return parts


# ------------------------------------------------------------------ mang no-ron numpy
def init(d, K, h, seed):
    r = np.random.default_rng(seed)
    return [r.normal(0, np.sqrt(2 / d), (d, h)), np.zeros(h), r.normal(0, np.sqrt(1 / h), (h, K)), np.zeros(K)]


def forward(w, X):
    H = np.maximum(X @ w[0] + w[1], 0)
    Z = H @ w[2] + w[3]
    Z -= Z.max(1, keepdims=True)
    E = np.exp(Z)
    return H, E / E.sum(1, keepdims=True)


def local_train(w, X, y, K, epochs, lr, batch, rng, dp=None, mu=0.0):
    """SGD + momentum. dp=(clip, sigma): DP-SGD muc ban ghi, lay mau Poisson. mu>0: FedProx (keo ve mo hinh toan cuc)."""
    w0 = w
    w = [p.copy() for p in w]
    v = [np.zeros_like(p) for p in w]
    n = len(y)
    steps = epochs * max(1, n // batch)
    for _ in range(steps):
        if dp is None:
            i = rng.integers(0, n, min(batch, n))
        else:
            i = np.where(rng.random(n) < batch / n)[0]
        xb, yb = X[i], y[i]
        H, P = forward(w, xb)
        D = P.copy()
        D[np.arange(len(i)), yb] -= 1
        Dh = (D @ w[2].T) * (H > 0)
        if dp is None:
            m = max(len(i), 1)
            g = [xb.T @ Dh / m, Dh.sum(0) / m, H.T @ D / m, D.sum(0) / m]
        else:
            C, s = dp
            sq = ((xb ** 2).sum(1) + 1) * (Dh ** 2).sum(1) + ((H ** 2).sum(1) + 1) * (D ** 2).sum(1)
            f = np.minimum(1, C / np.sqrt(sq + 1e-12))[:, None]
            Dh, D = Dh * f, D * f
            g = [xb.T @ Dh, Dh.sum(0), H.T @ D, D.sum(0)]
            g = [(gg + rng.normal(0, s * C, gg.shape)) / batch for gg in g]
        for k in range(4):
            if mu:
                g[k] = g[k] + mu * (w[k] - w0[k])
            v[k] = 0.9 * v[k] - lr * g[k]
            w[k] += v[k]
    return w


def epsilon(q, sigma, steps, delta=1e-5):
    """RDP cua co che Gauss lay mau Poisson (alpha nguyen), doi sang (eps, delta)."""
    best = np.inf
    for al in list(range(2, 64)) + [80, 128, 256]:
        t = [lgamma(al + 1) - lgamma(k + 1) - lgamma(al - k + 1) + (al - k) * ln(1 - q) + k * ln(q) + k * (k - 1) / (2 * sigma ** 2)
             for k in range(al + 1)]
        m = max(t)
        rdp = (m + ln(sum(np.exp(x - m) for x in t))) / (al - 1)
        best = min(best, steps * rdp + ln(1 / delta) / (al - 1))
    return best


def fedavg(parts, X, y, K, rounds, ev, seed=0, h=64, epochs=1, lr=0.03, batch=256, dp=None, device_rounds=False, mu=0.0):
    rng = np.random.default_rng(seed)
    w = init(X.shape[1], K, h, seed)
    hist = []
    for r in range(rounds):
        act = [i for i in range(len(parts)) if not device_rounds or r < T2[i][4]]
        loc = [local_train(w, X[parts[i]], y[parts[i]], K, epochs, lr, batch, rng, dp, mu) for i in act]
        n = np.array([len(parts[i]) for i in act], float)
        n /= n.sum()
        w = [sum(a * l[k] for a, l in zip(n, loc)) for k in range(4)]
        hist.append(ev(w))
    return w, hist


def secure_aggregation_demo(vectors, seed=0):
    """Moi cap (i,j) chung mot mat na ngau nhien; i cong, j tru. So nguyen mod 2^64 -> tong khu mat na chinh xac."""
    q = [np.round(v * 2 ** 24).astype(np.int64).view(np.uint64) for v in vectors]
    masked = [x.copy() for x in q]
    rng = np.random.default_rng(seed)
    for i in range(len(q)):
        for j in range(i + 1, len(q)):
            m = rng.integers(0, 2 ** 63, q[0].shape, dtype=np.uint64) * np.uint64(2)
            masked[i] += m
            masked[j] -= m
    total = sum(masked[1:], masked[0].copy()).view(np.int64) / 2 ** 24
    err = np.abs(total - sum(vectors)).max()
    leak = np.corrcoef(masked[0].view(np.int64).astype(float), vectors[0])[0, 1]
    return err, leak


def main():
    a = get_args("Federated learning")
    style()
    train, test = load(a)
    if a.quick:
        train = train.sample(frac=0.25, random_state=0)
        test = test.sample(frac=0.25, random_state=0)
    tr, te, _ = clean_official(train, test)
    out = a.out / "E_federated"
    out.mkdir(parents=True, exist_ok=True)
    pre = Prep("dense").fit(tr)
    A, B = pre.transform(tr).astype(np.float64), pre.transform(te).astype(np.float64)
    tpre = Prep("tree").fit(tr)
    TA, TB = tpre.transform(tr), tpre.transform(te)
    R = 5 if a.quick else 30
    ytr2, yte2, ytr10, yte10 = y2(tr), y2(te), y10(tr), y10(te)

    def ev_of(y, K):
        def ev(w):
            P = forward(w, B)[1]
            pred = P.argmax(1)
            from sklearn.metrics import f1_score
            return {"accuracy": 100 * (pred == y).mean(), "macro_f1": 100 * f1_score(y, pred, average="macro")}
        return ev

    results, conv, sizes = [], {}, []
    W = {}
    for mode in ("iid", "noniid"):
        parts = partition(tr, mode, 0)
        pool = np.unique(np.concatenate(parts))
        for task, ytr, yte, K in (("nhị phân", ytr2, yte2, 2), ("10 lớp", ytr10, yte10, 10)):
            ev = ev_of(yte, K)
            wf, h = fedavg(parts, A, ytr, K, R, ev, device_rounds=True)
            conv[(mode, task, "fed")] = h
            wc, hc = fedavg([pool], A, ytr, K, R, ev)
            conv[(mode, task, "cen")] = hc
            loc = [local_train(init(A.shape[1], K, 64, 0), A[p], ytr[p], K, R, 0.03, 256, np.random.default_rng(i)) for i, p in enumerate(parts)]
            lm = [ev(w) for w in loc]
            for meth, m in (("Local-only (TB 8 máy)", {k: np.mean([x[k] for x in lm]) for k in lm[0]}), ("FedAvg-MLP", h[-1]), ("Tập trung MLP", hc[-1])):
                results.append((mode, task, meth, round(m["accuracy"], 2), round(m["macro_f1"], 2)))
            W[(mode, task)] = (parts, wf, loc, wc)
            # ---- mo hinh cay
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.metrics import f1_score

            def score(P):
                pred = P.argmax(1)
                return round(100 * (pred == yte).mean(), 2), round(100 * f1_score(yte, pred, average="macro"), 2)

            forests = [RandomForestClassifier(10 if a.quick else 25, n_jobs=-1, random_state=i, min_samples_leaf=2).fit(TA[p], ytr[p]) for i, p in enumerate(parts)]
            num, den = np.zeros((len(TB), K)), np.zeros(K)
            for f, p in zip(forests, parts):
                num[:, f.classes_] += len(p) * f.predict_proba(TB)
                den[f.classes_] += len(p)
            results.append((mode, task, "FedForest (hợp cây)", *score(num / sum(map(len, parts)))))
            results.append((mode, task, "FedForest class-aware (đề xuất)", *score(num / np.maximum(den, 1))))
            import xgboost as xgb
            par = {"max_depth": 6, "eta": 0.1, "tree_method": "hist", "subsample": 0.9}
            par.update({"objective": "multi:softprob", "num_class": K})
            dm = [xgb.DMatrix(TA[p], label=ytr[p]) for p in parts]
            bst = None
            for r in range(2 if a.quick else 6):
                for d_ in dm:
                    bst = xgb.train(par, d_, num_boost_round=3, xgb_model=bst)
            results.append((mode, task, "Federated XGBoost (xoay vòng)", *score(bst.predict(xgb.DMatrix(TB)))))
            rf = RandomForestClassifier(80 if a.quick else 200, n_jobs=-1, random_state=0, min_samples_leaf=2).fit(TA[pool], ytr[pool])
            P = np.zeros((len(TB), K))
            P[:, rf.classes_] = rf.predict_proba(TB)
            results.append((mode, task, "Tập trung RF", *score(P)))
            log(f"  {mode} {task} xong")
        for i, p in enumerate(parts):
            vc = tr.attack_cat.iloc[p].value_counts()
            comm = (A.shape[1] * 64 + 64 + 64 * 10 + 10) * 4 * 2 * T2[i][4] / 1e6
            sizes.append((mode, i + 1, T2[i][1], len(p), T2[i][3], T2[i][4], T2[i][5], round(comm, 2),
                          ", ".join(f"{k}:{v}" for k, v in vc.items())))
    df = pd.DataFrame(results, columns=["Phân chia", "Bài toán", "Phương pháp", "Accuracy (%)", "Macro-F1 (%)"])
    save_table(df, out, "fed_so_sanh", "Học liên kết 8 thiết bị – đánh giá trên tập test sạch")
    s = pd.DataFrame(sizes, columns=["Chia", "ID", "Device type", "Records", "Attack types", "Rounds", "C-Cost bài báo (MB)", "C-Cost đo được (MB)", "Phân bố thực"])
    s.to_csv(out / "table2_day_du.csv", index=False, encoding="utf-8-sig")
    save_table(s[s.Chia == "noniid"].drop(columns=["Chia", "Phân bố thực"]), out, "table2_tai_lap", "Table 2 tái lập – cấu hình 8 thiết bị (non-IID)",
               "C-Cost đo được = số tham số MLP × 4 byte × 2 chiều × số vòng. Bài báo không định nghĩa cách tính C-Cost.")

    # ------------------------------------------------ Table 6 (non-IID, 10 lop -> phat hien theo loai)
    parts, wf, loc, wc = W[("noniid", "nhị phân")]
    pf = forward(wf, B)[1].argmax(1)
    pl = [forward(w, B)[1].argmax(1) for w in loc]
    paper = {r[0]: r[1:] for r in T6}
    rows = []
    for c, p in paper.items():
        m = (te.attack_cat == c).to_numpy()
        lv = 100 * np.mean([x[m].mean() for x in pl])
        gv = 100 * pf[m].mean()
        rows.append((c, f"{p[0]} → {p[1]} (+{p[2]})", round(lv, 2), round(gv, 2), round(100 * (gv - lv) / max(lv, 1e-9), 2), int(m.sum())))
    t6 = pd.DataFrame(rows, columns=["Attack type", "Bài báo: local → aggregated", "Local (%)", "Aggregated (%)", "Improvement (%)", "n test"])
    save_table(t6, out, "table6_tai_lap", "Table 6 tái lập – FedAvg non-IID, tỉ lệ phát hiện theo loại tấn công",
               "Local = trung bình 8 mô hình chỉ học trên dữ liệu máy mình. Công thức Improvement giống bài báo.")
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(t6))
    ax.bar(x - 0.2, t6["Local (%)"], 0.38, label="Local model", color=GREY)
    ax.bar(x + 0.2, t6["Aggregated (%)"], 0.38, label="Aggregated (FedAvg)", color=BLUE)
    for i, r in t6.iterrows():
        ax.text(i, max(r["Local (%)"], r["Aggregated (%)"]) + 1, f"{r['Improvement (%)']:+.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x, t6["Attack type"], rotation=20)
    ax.set(ylim=(0, 115), ylabel="Detection rate (%)", title="Federated model aggregation results by attack type")
    ax.legend(ncol=2, loc="upper left")
    save_fig(fig, out, "fig_table6")

    # ------------------------------------------------ DP-SGD
    parts = W[("iid", "nhị phân")][0]
    ev = ev_of(yte2, 2)
    batch, clip = 256, 1.0
    dp_rows = []
    for sigma in [0.0, 0.5, 0.7, 1.0, 1.5, 2.5, 4.0]:
        _, h = fedavg(parts, A, ytr2, 2, R, ev, batch=batch, lr=0.03 if sigma == 0 else 0.3, dp=None if sigma == 0 else (clip, sigma))
        eps = np.inf if sigma == 0 else max(epsilon(batch / len(p), sigma, R * (len(p) // batch)) for p in parts)
        dp_rows.append((sigma, round(eps, 2), round(h[-1]["accuracy"], 2), round(h[-1]["macro_f1"], 2)))
        log("  DP", dp_rows[-1])
    dpdf = pd.DataFrame(dp_rows, columns=["sigma", "epsilon (δ=1e-5)", "Accuracy (%)", "Macro-F1 (%)"])
    save_table(dpdf, out, "dp_epsilon", "Differential Privacy (DP-SGD mức bản ghi, clip C=1, IID, nhị phân)",
               "σ=0: không DP (ε = ∞, lr 0.03); có DP dùng lr 0.3 vì gradient đã bị cắt. ε lấy giá trị lớn nhất trong 8 thiết bị (dữ liệu các máy rời nhau).")
    vec = [np.concatenate([p.ravel() for p in w]) for w in W[("iid", "nhị phân")][2]]
    err, leak = secure_aggregation_demo(vec)
    save_table(pd.DataFrame([("Sai số lớn nhất của tổng sau khi khử mặt nạ", f"{err:.2e}"),
                             ("Tương quan giữa bản che và tham số thật của máy 1", f"{leak:.4f}")], columns=["Kiểm tra", "Giá trị"]),
               out, "secure_aggregation", "Secure aggregation (mô phỏng mặt nạ đôi một, không xử lý máy rớt)")

    # ------------------------------------------------ Figure 11 (4 o)
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 10))
    x = np.arange(1, R + 1)
    for mode, ls in (("iid", "-"), ("noniid", "--")):
        ax[0, 0].plot(x, [h["accuracy"] for h in conv[(mode, "nhị phân", "fed")]], ls, marker="o", ms=3, color="green", label=f"Federated {mode}")
    ax[0, 0].plot(x, [h["accuracy"] for h in conv[("iid", "nhị phân", "cen")]], "-s", ms=3, color="blue", label="Centralized")
    ax[0, 0].set(title="Accuracy vs Training Rounds", xlabel="Training Rounds", ylabel="Accuracy (%)")
    ax[0, 0].legend()
    kb = (A.shape[1] * 64 + 64 + 64 * 2 + 2) * 4 * 2 * len(parts) / 1e3
    for mode, c in (("iid", "purple"), ("noniid", "#b5651d")):
        ax[0, 1].plot(x * kb / 1e3, [h["accuracy"] for h in conv[(mode, "nhị phân", "fed")]], "-D", ms=3, color=c, label=mode)
    ax[0, 1].set(title="Communication Cost vs Detection Performance", xlabel="Cumulative communication (MB, 8 devices)", ylabel="Accuracy (%)")
    ax[0, 1].legend()
    names = ["DoS", "Reconnaissance", "Exploits", "Fuzzers", "Worms"]
    v = [t6.set_index("Attack type").loc[n, "Aggregated (%)"] for n in names]
    ax[1, 0].bar(["DoS", "Recon", "Exploits", "Fuzzers", "Worms"], v, color="#fbbd4c", edgecolor="#a87a20")
    for i, q in enumerate(v):
        ax[1, 0].text(i, q + 1, f"{q:.1f}", ha="center")
    ax[1, 0].set(title="Attack Type Impact on Accuracy", xlabel="Attack Type", ylabel="Detection rate (%)", ylim=(0, 112))
    d = dpdf[dpdf.sigma > 0].sort_values("epsilon (δ=1e-5)")
    ax[1, 1].plot(d["epsilon (δ=1e-5)"], d["Accuracy (%)"], "-+", color="red", ms=9, label="DP-SGD")
    ax[1, 1].axhline(dpdf["Accuracy (%)"].iloc[0], ls="--", color=GREY, label="Không DP")
    ax[1, 1].set(title="Privacy vs Model Performance", xlabel="Privacy budget ε (log; nhỏ hơn = riêng tư hơn)", ylabel="Accuracy (%)", xscale="log")
    ax[1, 1].legend()
    fig.tight_layout()
    save_fig(fig, out, "fig11_federated_tradeoffs")
    log("xong E")


if __name__ == "__main__":
    main()
