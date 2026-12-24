# -*- coding: utf-8 -*-
"""B6: ghep hinh bai bao | hinh tai lap, ve so do pipeline (Figure 1), bang anh xa ket qua."""
import numpy as np
import pandas as pd

from common import get_args, log, plt, save_fig, save_table, style

# hinh: (file tai lap, loai)
MAP = {
    1: ("C_chay_lai/fig01_pipeline", "Vẽ lại sơ đồ theo pipeline thật"),
    2: ("C_chay_lai/fig02a_importance_9_dac_trung", "Chạy thật (RF + SHAP) – số khác bài báo"),
    3: ("B_ve_lai_tu_du_lieu/fig03_correlation_matrix", "Khớp dữ liệu (testing-set)"),
    4: ("C_chay_lai/fig04_traffic_volume", "Chỉ cùng dạng hình – bài báo không nêu biến"),
    5: ("B_ve_lai_tu_du_lieu/fig05_packet_count_dpkts", "Khớp dữ liệu (dpkts, testing-set)"),
    6: ("B_ve_lai_tu_du_lieu/fig06_attack_distribution", "Khớp chính xác 10/10 số"),
    7: ("B_ve_lai_tu_du_lieu/fig07_attack_duration", "Khớp dữ liệu (dur, testing-set)"),
    8: ("B_ve_lai_tu_du_lieu/fig08_connection_frequency", "Chỉ cùng dạng hình – không khớp hoàn toàn"),
    9: ("B_ve_lai_tu_du_lieu/fig09_packet_count_spkts", "Khớp dữ liệu (spkts, testing-set)"),
    10: ("C_chay_lai/fig10_pr_roc_packet_flow", "Chạy thật – bài báo in AUC 0.52"),
    11: ("E_federated/fig11_federated_tradeoffs", "Chạy thật federated + DP – khác bài báo"),
    12: ("C_chay_lai/fig12_confusion_P1_sach", "Chạy thật – số khác bài báo"),
    13: ("C_chay_lai/fig13_train_test_loss", "Chạy thật 100 epoch – số khác"),
    14: ("C_chay_lai/fig14_model_accuracy", "Chạy thật; trục x đổi thành % dữ liệu"),
}


def pipeline_figure(out):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    L = [("UNSW_NB15\nDataset", "Preprocessing Data\nFeature Scaling", "Model Training\n(Labeled)"),
         ("Khử trùng lặp\n+ chặn rò rỉ", "Training Dataset\nSplit & Training Data", "Model\nEvaluation"),
         ("Federated\n8 thiết bị", "Evaluation Metrics\nDecision Process", "Initiating\nPrediction"),
         ("Network\nTraffic (CSV)", "New Network Data\nPrediction", "Anomaly\nDetection"),
         ("Anomaly\nFlag", "Action Needed", "Security\nActions")]
    for i, (a, m, b) in enumerate(L):
        y = 10.6 - i * 2.35
        for x, t, c in ((0.3, a, "#0f2540"), (6.6, b, "#12507a")):
            ax.add_patch(FancyBboxPatch((x, y - 0.55), 3.0, 1.2, boxstyle="round,pad=0.06", fc=c, ec="none"))
            ax.text(x + 1.5, y + 0.05, t, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        ax.annotate("", (6.45, y + 0.05), (3.45, y + 0.05), arrowprops={"arrowstyle": "->" if i < 2 else "<->", "lw": 3, "color": "#a83a3a"})
        ax.text(4.95, y + 0.22, m, ha="center", va="bottom", fontsize=9.5)
        if i < 4:
            ax.annotate("", (1.8, y - 1.73), (1.8, y - 0.65), arrowprops={"arrowstyle": "->", "lw": 3, "color": "#a83a3a"})
    ax.set_title("Functional flow of the model", fontsize=14)
    save_fig(fig, out, "fig01_pipeline")


def main():
    a = get_args("So sanh")
    style()
    pipeline_figure(a.out / "C_chay_lai")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    cmpdir = a.out / "G_so_sanh"
    cmpdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (rel, kind) in MAP.items():
        left, right = a.out / "A_bai_bao_goc" / "hinh" / f"fig{n:02d}_goc.png", a.out / f"{rel}.png"
        rows.append((f"Figure {n}", kind, rel + ".png", "có" if right.exists() else "CHƯA CHẠY"))
        if not (left.exists() and right.exists()):
            continue
        fig, ax = plt.subplots(1, 2, figsize=(16, 8))
        for axx, p, t in zip(ax, (left, right), ("BÀI BÁO (hình gốc, Ali 2025, CC BY 4.0)", "TÁI LẬP")):
            im = Image.open(p).convert("RGB")
            im.thumbnail((2600, 2600))
            axx.imshow(np.asarray(im))
            axx.axis("off")
            axx.set_title(t, fontsize=13, fontweight="bold")
        fig.suptitle(f"Figure {n} – {kind}", fontsize=14)
        fig.tight_layout()
        fig.savefig(cmpdir / f"so_sanh_fig{n:02d}.png", dpi=300)
        plt.close(fig)
        log("  so sanh figure", n)
    for t, kind, f in ((1, "Bảng mô tả – chép lại", "A_bai_bao_goc/bang/table1"), (2, "Dựng lại 8 thiết bị thật", "E_federated/table2_tai_lap"),
                       (3, "Chạy thật", "C_chay_lai/table3_tai_lap"), (4, "Chạy thật 3 giao thức", "C_chay_lai/table4_tai_lap_binary"),
                       (5, "Cột Train data khớp; Pcaps chép từ bài báo", "B_ve_lai_tu_du_lieu/table05_kiem_chung"),
                       (6, "Chạy thật FedAvg", "E_federated/table6_tai_lap")):
        rows.append((f"Table {t}", kind, f + ".png", "có" if (a.out / f"{f}.png").exists() else "CHƯA CHẠY"))
    save_table(pd.DataFrame(rows, columns=["Mục trong bài báo", "Mức độ tái lập", "File kết quả", "Trạng thái"]), cmpdir,
               "bang_anh_xa", "Bảng ánh xạ kết quả với bài báo")
    log("xong G")


if __name__ == "__main__":
    main()
