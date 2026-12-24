# -*- coding: utf-8 -*-
"""B2: ve lai tu DU LIEU THAT cac hinh/bang mo ta du lieu: Figure 3, 5, 6, 7, 9 va Table 5.
Phat hien: cac hinh nay cua bai bao khop voi file UNSW_NB15_testing-set.csv (82 332 dong)."""
import numpy as np
import pandas as pd

from common import (CLASSES, PAPER_ORDER, env_info, features, get_args, load, log, plt, row_hash,
                    save_fig, save_json, save_table, sha256, style, clean_official, FILES)

C5 = ["#7b7bf7", "#ef6f5a", "#2fbf9a", "#a56cf0", "#f7a35c", "#35c5e8", "#f0729a", "#a9d98a", "#f590f0", "#f5cc55"]
C9 = ["#f8766d", "#a3a500", "#00bf7d", "#00b0f6", "#e76bf3", "#ff8f87", "#b8bb2c", "#2ccf95", "#35bdf8", "#ee8cf5"]


def strip(d, col, ylabel, title, colors, marker, size, out, name, edge):
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_facecolor("#f4f4f4")
    for i, c in enumerate(PAPER_ORDER):
        v = d.loc[d.attack_cat == c, col].to_numpy()
        ax.scatter(np.full(len(v), i), v, s=size, marker=marker, color=colors[i], alpha=0.85,
                   edgecolors=edge, linewidths=0.4, label=c, rasterized=True)
    ax.set_xticks(range(10))
    ax.set_xticklabels(PAPER_ORDER, fontsize=9)
    ax.set_xlabel("Attack Category")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title="Attack Category", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False, markerscale=1.2)
    save_fig(fig, out, name)


def ceiling(d, target):
    h = row_hash(d, features(d))
    g = pd.DataFrame({"h": h, "y": d[target].to_numpy()}).value_counts()
    return 100 * g.groupby(level="h").max().sum() / len(d)


def main():
    a = get_args("Hinh tu du lieu that")
    style()
    train, test = load(a)
    out = a.out / "B_ve_lai_tu_du_lieu"

    # ---- manifest
    man = {"env": env_info(), "source": "https://research.unsw.edu.au/projects/unsw-nb15-dataset",
           "license": "Free for academic research; cite Moustafa & Slay (2015, 2016).",
           "files": {n: {"sha256": sha256(a.data_dir / n), "bytes": (a.data_dir / n).stat().st_size} for n in FILES.values()}}
    man["cleaning"] = clean_official(train, test)[2]
    both = pd.concat([train, test], ignore_index=True)
    man["train_rows_dup_pct"] = 100 * pd.Series(row_hash(train, features(train))).duplicated().mean()
    man["test_rows_dup_pct"] = 100 * pd.Series(row_hash(test, features(test))).duplicated().mean()
    save_json(man, out / "manifest.json")

    # ---- Figure 3
    c = test.select_dtypes("number").corr()
    n = len(c)
    fig, ax = plt.subplots(figsize=(17, 15))
    im = ax.imshow(c.to_numpy(), cmap="coolwarm", vmin=np.nanmin(c.to_numpy()), vmax=1)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            v = c.iat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.6,
                    color="white" if abs(v) > 0.65 or v < -0.35 else "#222222")
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=0.5, linestyle="-", alpha=1)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(n))
    ax.set_xticklabels(c.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(c.columns, fontsize=8)
    ax.set_title("Correlation Matrix", fontsize=16)
    fig.colorbar(im, ax=ax, shrink=0.85)
    save_fig(fig, out, "fig03_correlation_matrix")

    # ---- Figure 5 (dpkts), 9 (spkts), 7 (dur)
    strip(test, "dpkts", "Source to Destination Packet Count", "Source to Destination Packet Count by Attack Category",
          C5, "o", 55, out, "fig05_packet_count_dpkts", "black")
    strip(test, "spkts", "Source to Destination Packet Count",
          "Attack Distribution and Detection Techniques in Industrial Networks", C9, "s", 40, out, "fig09_packet_count_spkts", "none")
    strip(test, "dur", "Attack Duration", "Attack Duration Distribution by Category", C9, "s", 26, out, "fig07_attack_duration", "none")

    # ---- Figure 6
    vc = test.attack_cat.value_counts()
    order = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance", "Analysis", "Backdoor", "Shellcode", "Worms"]
    col = ["#393b79", "#6b6ecf", "#637939", "#b5cf6b", "#8c6d31", "#e7cb94", "#a55194", "#de9ed6", "#7b4173", "#ce6dbd"]
    col = ["#393b79", "#6b6ecf", "#637939", "#b5cf6b", "#8c6d31", "#e7cb94", "#a0484a", "#e7969c", "#7b4173", "#ce6dbd"]
    fig, ax = plt.subplots(figsize=(10, 7))
    v = [vc[k] for k in order]
    ax.barh(range(10), v, color=col)
    for i, x in enumerate(v):
        ax.text(x + 200, i, f"{x:,}", va="center", fontsize=9)
    ax.set_yticks(range(10))
    ax.set_yticklabels(order)
    ax.set_xlim(0, 40000)
    ax.xaxis.set_major_formatter(lambda x, p: f"{int(x):,}")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of Attacks")
    ax.set_ylabel("Attack Category")
    ax.set_title("Distribution of Attack Categories in UNSW-NB15")
    save_fig(fig, out, "fig06_attack_distribution")
    paper6 = dict(zip(order, [37000, 18871, 11132, 6062, 4089, 3496, 677, 583, 378, 44]))
    save_table(pd.DataFrame([(k, paper6[k], int(vc[k]), int(vc[k]) - paper6[k]) for k in order],
                            columns=["Category", "Bài báo (Fig. 6)", "Tính từ testing-set", "Chênh lệch"]),
               out, "check_fig06", "Đối chiếu Figure 6 với dữ liệu")

    # ---- Figure 8: thoi luong theo chi so ket noi (du lieu that)
    cols8 = {"Shellcode": "#1f77b4", "Generic": "#ff7f0e", "Normal": "#2ca02c", "Reconnaissance": "#d62728",
             "Exploits": "#9467bd", "Fuzzers": "#222222"}
    fig, ax = plt.subplots(figsize=(13, 8))
    for k, cc in cols8.items():
        s = train[train.attack_cat == k]
        ax.vlines(s.id, 0, s.dur, color=cc, lw=0.35, alpha=0.7, label=k, rasterized=True)
    trend = train.set_index("id").dur.rolling(2000, min_periods=1).mean()
    ax.plot(trend.index, trend.values, "k--", lw=1.8, label="Trend (rolling mean, 2000)")
    ax.set_xlabel("Frequency (connection index)")
    ax.set_ylabel("Duration (seconds)")
    ax.set_title("Distribution of Connection Frequency")
    leg = ax.legend(loc="upper right", framealpha=0.95)
    for h in leg.legend_handles:
        h.set_linewidth(2.5)
    save_fig(fig, out, "fig08_connection_frequency")

    # ---- Table 5 kiem chung
    vt = train.attack_cat.value_counts()
    pcaps = {"Normal": 2218761, "Fuzzers": 24246, "Analysis": 2677, "Backdoor": 2329, "DoS": 16353, "Exploits": 44525,
             "Generic": 215481, "Reconnaissance": 13987, "Shellcode": 1511, "Worms": 174}
    rows = [(k, f"{pcaps[k]:,}", f"{vt[k]:,}", f"{100 * pcaps[k] / sum(pcaps.values()):.2f}", f"{100 * vt[k] / len(train):.2f}")
            for k in pcaps]
    save_table(pd.DataFrame(rows, columns=["Attack type", "Pcaps (bài báo)", "Train data (đếm lại)", "% trên Pcaps", "% trên Train data"]),
               out, "table05_kiem_chung", "Table 5 – đếm lại từ dữ liệu",
               "Cột Percent của bài báo thực chất tính trên cột Pcaps, không phải trên Train data.")

    # ---- tran accuracy do dong trung dac trung khac nhan
    rows = [(n_, f"{len(d):,}", f"{ceiling(d, 'attack_cat'):.2f}", f"{ceiling(d, 'label'):.2f}")
            for n_, d in (("Train", train), ("Test", test), ("Gộp", both))]
    save_table(pd.DataFrame(rows, columns=["Tập", "Số dòng", "Trần accuracy 10 lớp (%)", "Trần accuracy nhị phân (%)"]),
               out, "tran_accuracy", "Trần accuracy trên chính tập đó với 42 đặc trưng (không dùng id)",
               "Các dòng giống hệt 42 đặc trưng nhưng khác nhãn thì một mô hình tất định không thể đoán đúng tất cả.")
    log("xong B")


if __name__ == "__main__":
    main()
