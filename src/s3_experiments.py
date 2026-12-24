# -*- coding: utf-8 -*-
"""B3: CHAY LAI THAT cac thuat toan cua bai bao -> Table 3, Table 4, Figure 2, 4, 10, 12, 13, 14
va KIEM TOAN RO RI (cach nao day so lieu len gan 99.98%)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (CLASSES, CAT_COLS, Prep, clean_official, get_args, load, log, metrics, plt, save_fig, save_json,
                    save_table, style, y10, y2)
from models import HYPER, PAPER8, run, stratified_cap
from s1_paper import T3, T4

BLUE, ORANGE, GREEN, RED, GREY = "#2a6fbb", "#e8833a", "#2ca58d", "#c8453c", "#8d8d8d"


def protocols(train, test, seed=0):
    """3 giao thuc: SACH (chinh thuc, da dedup) / THUONG GAP / RO RI (co cot id)."""
    tr, te, _ = clean_official(train, test)
    a, b = train_test_split(test, test_size=0.2, stratify=test.attack_cat, random_state=seed)
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    return {"P1_sach": (tr, te, False), "P2_testfile_80_20": (a, b, False), "P3_ro_ri_id": (a, b, True)}


PNAME = {"P1_sach": "P1 Sạch (train→test chính thức, khử trùng)", "P2_testfile_80_20": "P2 testing-set chia 80/20",
         "P3_ro_ri_id": "P3 như P2 + cột id (RÒ RỈ)"}


def table4(a, P, out):
    rows, keep = [], {}
    for pk, (tr, te, kid) in P.items():
        for task, yf, K in (("nhị phân", y2, 2), ("10 lớp", y10, 10)):
            if pk == "P3_ro_ri_id" and task == "10 lớp":
                continue
            cache = {}
            ytr, yte = yf(tr), yf(te)
            for name in PAPER8 + ["XGBoost", "Gradient boosting"]:
                Pr, cost, model, pre = run(name, tr, te, ytr, yte, K, 0, a.quick, kid, cache)
                m = metrics(yte, Pr, K == 2)
                rows.append({"protocol": pk, "task": task, "model": name, **{k: v for k, v in m.items() if k not in ("cm", "recall_per_class")},
                             **cost})
                keep[(pk, task, name)] = (Pr, yte, m, model, pre)
                log(f"  {pk} | {task} | {name:<18} acc={100 * m['accuracy']:.2f} F1={100 * m['f1']:.2f} AUC={m['roc_auc']:.4f} ({cost['train_s']:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_models_raw.csv", index=False, encoding="utf-8-sig")
    paper = {r[0]: r[1:] for r in T4}
    for task in ("nhị phân", "10 lớp"):
        t = []
        for name in PAPER8 + ["XGBoost", "Gradient boosting"]:
            r = {"Algorithm": name, "Bài báo Acc": f"{paper[name][0]:.2f}" if name in paper else "—"}
            for pk in P:
                s = df[(df.protocol == pk) & (df.task == task) & (df.model == name)]
                if len(s):
                    r[f"{pk[:2]} Acc"] = f"{100 * s.accuracy.iloc[0]:.2f}"
            for lab, col in (("P1 Prec", "precision"), ("P1 Recall", "recall"), ("P1 F1", "f1"), ("P1 ROC-AUC", "roc_auc"), ("P1 PR-AUC", "pr_auc")):
                s = df[(df.protocol == "P1_sach") & (df.task == task) & (df.model == name)]
                r[lab] = f"{100 * s[col].iloc[0]:.2f}"
            t.append(r)
        tag = "binary" if task == "nhị phân" else "10class"
        save_table(pd.DataFrame(t), out, f"table4_tai_lap_{tag}", f"Table 4 tái lập – {task} (%)",
                   "P1 = train→test chính thức đã khử trùng; P2 = testing-set chia 80/20; P3 = P2 nhưng đưa cột id vào đặc trưng (rò rỉ, "
                   "chỉ để kiểm toán). P/R/F1 của bài toán 10 lớp là trung bình macro. SVM huấn luyện trên mẫu ≤ 20 000.")
    save_table(pd.DataFrame([(k, v) for k, v in HYPER.items()], columns=["Thuật toán", "Cấu hình dùng khi tái lập"]),
               out, "cau_hinh_thuat_toan", "Siêu tham số (bài báo không công bố)")
    # hinh cot so sanh
    x = np.arange(len(PAPER8))
    fig, ax = plt.subplots(figsize=(12, 5.6))
    series = [("Bài báo (công bố)", [paper[n][0] for n in PAPER8], GREY)]
    for pk, c in zip(P, (BLUE, GREEN, RED)):
        series.append((PNAME[pk], [100 * keep[(pk, "nhị phân", n)][2]["accuracy"] for n in PAPER8], c))
    for i, (lab, v, c) in enumerate(series):
        xs = x + (i - 1.5) * 0.2
        ax.bar(xs, v, 0.19, color=c, label=lab)
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 0.6, f"{vv:.1f}", ha="center", fontsize=7, rotation=90, va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(PAPER8)
    ax.set_ylim(40, 112)
    ax.set_ylabel("Accuracy (%) – nhị phân")
    ax.set_title("Table 4: số công bố so với kết quả chạy lại theo 3 giao thức")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
    save_fig(fig, out, "fig_table4_so_sanh")
    return keep


def table3(P, keep, out):
    tr, te, _ = P["P1_sach"]
    algos = ["RF", "SVM", "Neural network", "XGBoost", "Gradient boosting"]
    paper = {r[0]: r[1:] for r in T3}
    rows, full = [], []
    for cat in paper:
        best = None
        for al in algos:
            Pr = keep[("P1_sach", "nhị phân", al)][0]
            pred = Pr.argmax(1)
            dr = 100 * pred[(te.attack_cat == cat).to_numpy()].mean()
            fpr = 100 * pred[(te.attack_cat == "Normal").to_numpy()].mean()
            r10 = 100 * keep[("P1_sach", "10 lớp", al)][2]["recall_per_class"][CLASSES.index(cat)]
            full.append((cat, al, round(dr, 2), round(fpr, 2), round(r10, 2)))
            score = dr - fpr
            if best is None or score > best[0]:
                best = (score, al, dr, fpr, r10)
        p = paper[cat]
        rows.append((cat, f"{p[0]} / {p[1]}", p[2], f"{best[2]:.2f} / {best[3]:.2f}", best[1], f"{best[4]:.1f}"))
    save_table(pd.DataFrame(rows, columns=["Attack category", "Bài báo DR/FPR (%)", "Thuật toán (bài báo)", "Tái lập DR/FPR (%)",
                                           "Tốt nhất khi tái lập", "Recall 10 lớp (%)"]), out, "table3_tai_lap",
               "Table 3 tái lập – phát hiện theo loại tấn công (giao thức P1)",
               "DR = tỉ lệ mẫu của loại đó bị gắn cờ tấn công; FPR = tỉ lệ Normal bị báo nhầm (chung cho một mô hình nhị phân). "
               "'Tốt nhất' = DR − FPR lớn nhất. Cột cuối: nhận đúng chính xác tên loại.")
    pd.DataFrame(full, columns=["category", "model", "DR", "FPR", "recall10"]).to_csv(out / "table3_day_du.csv", index=False, encoding="utf-8-sig")


def figures(a, P, keep, out):
    tr, te, _ = P["P1_sach"]
    rf = keep[("P1_sach", "nhị phân", "RF")]
    # ---- Figure 2: do quan trong dac trung
    xgbm, pre = keep[("P1_sach", "nhị phân", "XGBoost")][3:5]
    nine = ["rate", "dbytes", "sbytes", "dpkts", "spkts", "state", "service", "proto", "dur"]
    imp = pd.Series(rf[3].feature_importances_, index=rf[4].names)
    try:
        import shap
        Xs = pre.transform(te.sample(min(3000, len(te)), random_state=0))
        sv = shap.TreeExplainer(xgbm).shap_values(Xs)
        sh = pd.Series(np.abs(np.asarray(sv)).mean(0), index=pre.names).sort_values(ascending=False)
        shlabel = "mean |SHAP value| (XGBoost)"
        plt.figure()
        shap.summary_plot(sv, Xs, feature_names=pre.names, max_display=15, show=False, plot_size=(10, 7))
        save_fig(plt.gcf(), out, "fig02c_shap_beeswarm")
    except ImportError:
        sh = pd.Series(xgbm.feature_importances_, index=pre.names).sort_values(ascending=False)
        shlabel = "XGBoost importance (chưa cài shap)"
    fig, ax = plt.subplots(figsize=(10, 6.5))
    v = imp[nine] * 100
    cols = ["#48c9b0" if f not in CAT_COLS else "#5dade2" for f in nine]
    ax.barh(nine, v, color=cols)
    for i, x in enumerate(v):
        ax.text(x + v.max() * 0.01, i, f"{nine[i]} ({x:.2f}%)", va="center", fontsize=9)
    ax.set_xlim(0, v.max() * 1.25)
    ax.set_xlabel("Importance Score (Random Forest, % tổng)")
    ax.set_ylabel("Features")
    ax.set_title("Unleashing Feature Power – 9 đặc trưng trong Figure 2 (giá trị đo thật)")
    save_fig(fig, out, "fig02a_importance_9_dac_trung")
    fig, ax = plt.subplots(figsize=(10, 6.5))
    top = sh.head(15)[::-1]
    ax.barh(top.index, top.values, color="#48c9b0")
    for i, x in enumerate(top.values):
        ax.text(x, i, f" {x:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, top.max() * 1.12)
    ax.set_xlabel(shlabel)
    ax.set_title("Top 15 đặc trưng quan trọng nhất")
    save_fig(fig, out, "fig02b_shap_top15")
    sh.to_csv(out / "shap_importance.csv", encoding="utf-8-sig")
    # ---- Figure 4: mat do ket noi theo chi so
    from scipy.stats import gaussian_kde
    _, test = load(a)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_facecolor("#f5f5f5")
    for cat, c, lab in (("Reconnaissance", "blue", "Reconnaissance Attack"), ("DoS", "red", "Denial of Service Attack")):
        v = test.id[test.attack_cat == cat].to_numpy().astype(float)
        xs = np.linspace(v.min(), v.max(), 300)
        ax.plot(xs, gaussian_kde(v, 0.12)(xs), "o-", ms=2.4, lw=0.5, color=c, label=lab)
    ax.set_xlabel("Connection index in testing-set (bộ chia sẵn không có timestamp)")
    ax.set_ylabel("Traffic Volume (density)")
    ax.set_title("Network Attack Traffic Volume Over Time")
    ax.legend()
    save_fig(fig, out, "fig04_traffic_volume")
    # ---- Figure 10
    from sklearn.metrics import precision_recall_curve, roc_curve
    Pr, yte, m = rf[:3]
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    p, r, _ = precision_recall_curve(yte, Pr[:, 1])
    ax[0, 0].plot(r, p, color="orange", lw=2, label=f"PR AUC = {m['pr_auc']:.4f}")
    ax[0, 0].set(title="Precision-Recall Curve", xlabel="Recall", ylabel="Precision", ylim=(0, 1.03))
    ax[0, 0].legend(loc="lower left")
    f, t, _ = roc_curve(yte, Pr[:, 1])
    ax[0, 1].plot(f, t, color="green", lw=2, label=f"ROC AUC = {m['roc_auc']:.4f}")
    ax[0, 1].plot([0, 1], [0, 1], ":", color=GREY, label="Đoán ngẫu nhiên = 0.5")
    ax[0, 1].set(title="ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax[0, 1].legend(loc="lower right")
    plen = np.r_[te.smean.to_numpy()]
    ax[1, 0].hist(plen[plen <= np.percentile(plen, 99)], bins=30, color="blue", alpha=0.75, edgecolor="black")
    ax[1, 0].set(title="Packet Length Distribution (smean, ≤ P99)", xlabel="Packet Length (bytes)", ylabel="Frequency", yscale="log")
    s = te.sample(1500, random_state=1)
    ax[1, 1].scatter(s.sbytes + 1, s.dbytes + 1, s=10, c=np.where(s.label == 1, "#c0392b", "#6c3483"), alpha=0.55)
    ax[1, 1].set(title="Flow Bytes Sent vs. Received (tím: Normal, đỏ: Attack)", xlabel="Flow Bytes Sent", ylabel="Flow Bytes Received", xscale="log", yscale="log")
    fig.tight_layout()
    save_fig(fig, out, "fig10_pr_roc_packet_flow")
    # ---- Figure 12
    from matplotlib.colors import ListedColormap
    for pk, tag in (("P1_sach", "P1_sach"), ("P3_ro_ri_id", "P3_ro_ri")):
        fig, ax = plt.subplots(2, 2, figsize=(11, 9.5))
        for axx, (nm, title) in zip(ax.ravel(), (("RF", "Random Forest"), ("SVM", "Support Vector Machine"),
                                                  ("Neural network", "Neural Network"), ("Gradient boosting", "Gradient Boosting"))):
            k = keep[(pk, "nhị phân", nm)][2]
            cm = np.array(k["cm"])
            rn = cm / cm.sum(1, keepdims=True)
            axx.imshow((rn > 0.5).astype(float), cmap=ListedColormap(["#f7f7dc", "#08106b"]), vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    axx.text(j, i, f"{cm[i, j]:,}\n({100 * rn[i, j]:.2f}%)", ha="center", va="center",
                             color="white" if rn[i, j] > 0.5 else "black", fontsize=11)
            axx.grid(False)
            axx.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual", title=f"{title}  (acc {100 * k['accuracy']:.2f}%)")
            axx.set_xticklabels(["Predicted Negative", "Predicted Positive"])
            axx.set_yticklabels(["Actual Negative", "Actual Positive"], rotation=90, va="center")
        fig.suptitle(f"Confusion Matrices – {PNAME[pk]}", fontsize=14, color="#101a60")
        fig.tight_layout()
        save_fig(fig, out, f"fig12_confusion_{tag}")
    # ma tran 10 lop
    for nm in ("RF", "XGBoost"):
        cm = np.array(keep[("P1_sach", "10 lớp", nm)][2]["cm"])
        rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(10, 8.5))
        im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(10):
            for j in range(10):
                if cm[i, j]:
                    ax.text(j, i, f"{100 * rn[i, j]:.1f}\n{cm[i, j]:,}", ha="center", va="center", fontsize=7.5, color="white" if rn[i, j] > 0.55 else "black")
        ax.set_xticks(range(10), CLASSES, rotation=40, ha="right")
        ax.set_yticks(range(10), CLASSES)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{nm} – 10 lớp, P1 (% theo hàng / số mẫu)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        save_fig(fig, out, f"fig_confusion10_{nm}")
    # ---- Figure 13: loss mang no-ron qua 100 epoch
    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier
    pre = Prep("dense").fit(tr)
    A, B, ytr, yte = pre.transform(tr), pre.transform(te), y2(tr), y2(te)
    net = MLPClassifier((64, 32), batch_size=512, learning_rate_init=1e-3, random_state=0)
    ltr, lte, rng = [], [], np.random.default_rng(0)
    ep = 15 if a.quick else 100
    for e in range(ep):
        i = rng.permutation(len(A))
        net.partial_fit(A[i], ytr[i], classes=[0, 1])
        ltr.append(log_loss(ytr, net.predict_proba(A)))
        lte.append(log_loss(yte, net.predict_proba(B)))
    pd.DataFrame({"epoch": range(1, ep + 1), "train_loss": ltr, "test_loss": lte}).to_csv(out / "fig13_loss.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_facecolor("#e9eaf2")
    x = np.arange(1, ep + 1)
    ax.plot(x, ltr, color="#3b78a8", label="Training Loss")
    ax.plot(x, lte, "--", color="orange", label="Test Loss")
    for v, nm, dy in ((ltr, "Min Training Loss", -0.25), (lte, "Min Test Loss", 0.25)):
        i = int(np.argmin(v))
        ax.annotate(f"{nm}: {v[i]:.4f}", (x[i], v[i]), xytext=(x[i] * 0.55, v[i] * (1 + dy)), arrowprops={"arrowstyle": "->", "color": "#555"})
    ax.set(title="Training Loss versus Test Loss for Neural Network", xlabel="Epochs", ylabel="Loss (log-loss)")
    ax.legend(title="Loss Type")
    ax.grid(color="white", ls="-", alpha=1)
    save_fig(fig, out, "fig13_train_test_loss")
    # ---- Figure 14: do chinh xac theo ty le du lieu huan luyen (moi thuat toan deu do duoc)
    fr = [0.1, 0.5, 1.0] if a.quick else [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]
    order = np.random.default_rng(0).permutation(len(tr))
    curve = {}
    for nm in PAPER8:
        curve[nm] = []
        for f in fr:
            sub = tr.iloc[order[:int(f * len(tr))]]
            if nm == "SVM":
                sub = sub.iloc[stratified_cap(y2(sub), max(500, int(f * 20000)), 0)]
            Pr = run(nm, sub, te, y2(sub), y2(te), 2, 0, a.quick)[0]
            curve[nm].append(100 * (Pr.argmax(1) == y2(te)).mean())
        log(f"  fig14 {nm}: {curve[nm][-1]:.2f}")
    pd.DataFrame(curve, index=fr).to_csv(out / "fig14_learning_curve.csv", index_label="fraction")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    mk = ["o", "s", "^", "D", "v", "<", "*", "p"]
    cl = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]
    for (nm, v), k, c in zip(curve.items(), mk, cl):
        for axx in (ax, ax2):
            axx.plot(np.array(fr) * 100, v, marker=k, color=c, label=f"{nm} ({v[-1]:.2f}%)")
    hi = [v for n, v in curve.items() if n != "Naive Bayes"]
    ax.set_ylim(np.min(hi) - 1, 100.6)
    ax.axhline(99.98, color="red", ls="--", lw=1, label="Mốc bài báo: 99.98%")
    nb = curve["Naive Bayes"]
    ax2.set_ylim(min(nb) - 3, max(nb) + 3)
    ax.set(title="Model Accuracy theo tỉ lệ dữ liệu huấn luyện (P1, nhị phân)", ylabel="Accuracy (%)")
    ax2.set(xlabel="Tỉ lệ tập huấn luyện được dùng (%)", ylabel="Naive Bayes (%)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    save_fig(fig, out, "fig14_model_accuracy")


def leakage(a, train, test, out):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    trees = 40 if a.quick else 200
    tr, te, _ = clean_official(train, test)
    merged = pd.concat([train, test], ignore_index=True)

    def split(d, ts=0.2):
        x, y = train_test_split(d, test_size=ts, stratify=d.attack_cat, random_state=0)
        return x, y

    cases = [("A. Chính thức, đã khử trùng", tr, te, False, False),
             ("B. Chính thức, giữ dòng trùng", train, test, False, False),
             ("C. Gộp 2 file, chia 80/20", *split(merged), False, False),
             ("D. testing-set, chia 80/20", *split(test), False, False),
             ("E. D + cột id (rò rỉ)", *split(test), True, False),
             ("F. testing-set, chia 90/10 + id (rò rỉ)", *split(test, 0.1), True, False),
             ("G. CHỈ cột id (rò rỉ)", *split(test), True, True),
             ("H. Chấm trên chính tập huấn luyện (sai)", test, test, False, False)]
    rows = []
    for name, x, y, kid, only in cases:
        pre = Prep("tree", kid).fit(x)
        A, B = pre.transform(x), pre.transform(y)
        if only:
            j = pre.names.index("id")
            A, B = A[:, [j]], B[:, [j]]
        r = {"Trường hợp": name, "Số train": f"{len(x):,}", "Số test": f"{len(y):,}"}
        for task, f in (("nhị phân", y2), ("10 lớp", y10)):
            m = (DecisionTreeClassifier(random_state=0) if only else RandomForestClassifier(trees, n_jobs=-1, random_state=0)).fit(A, f(x))
            r[f"RF acc {task} (%)"] = round(100 * (m.predict(B) == f(y)).mean(), 2)
        rows.append(r)
        log("  ", r)
    df = pd.DataFrame(rows)
    save_table(df, out, "kiem_toan_ro_ri", "Kiểm toán rò rỉ: điều gì đẩy kết quả lên gần 99.98%?",
               "Bài báo công bố RF = 99.98%. Figure 3 của bài báo có cột id trong ma trận tương quan. Đây là giả thuyết kiểm tra được, "
               "KHÔNG phải bằng chứng tác giả đã làm như vậy. Dòng G dùng một cây quyết định. E–H không phải hiệu năng thật.")
    fig, ax = plt.subplots(figsize=(11, 6))
    v = df["RF acc nhị phân (%)"]
    col = [BLUE, GREEN, GREEN, GREEN, RED, RED, RED, RED]
    ax.barh(df["Trường hợp"][::-1], v[::-1], color=col[::-1])
    for i, x in enumerate(v[::-1]):
        ax.text(x + 0.3, i, f"{x:.2f}%", va="center", fontsize=10)
    ax.axvline(99.98, color="black", ls="--", lw=1)
    ax.text(99.98, 7.65, "bài báo 99.98%", ha="right", fontsize=9)
    ax.set_xlim(min(50, v.min() - 5), 106)
    ax.set(xlabel="Accuracy nhị phân (%)", title="Cùng một thuật toán Random Forest, khác giao thức đánh giá")
    save_fig(fig, out, "fig_kiem_toan_ro_ri")


def main():
    a = get_args("Chay lai thuat toan")
    style()
    train, test = load(a)
    if a.quick:
        train, test = train.sample(frac=0.08, random_state=0).sort_values("id"), test.sample(frac=0.15, random_state=0).sort_values("id")
    out = a.out / "C_chay_lai"
    out.mkdir(parents=True, exist_ok=True)
    P = protocols(train, test)
    keep = table4(a, P, out)
    table3(P, keep, out)
    figures(a, P, keep, out)
    leakage(a, train, test, a.out / "D_kiem_toan_ro_ri")
    save_json({"quick": a.quick, "protocols": PNAME}, out / "config.json")
    log("xong C + D")


if __name__ == "__main__":
    main()
