# -*- coding: utf-8 -*-
"""B1: trich 14 hinh GOC tu PDF (nguyen do phan giai) + dung lai 6 bang CONG BO trong bai bao.
Bai bao: B. Ali, J. Cybersecurity 2025, tyaf041, giay phep CC BY 4.0 -> duoc dung lai khi ghi nguon."""
import pandas as pd

from common import get_args, log, save_table, style

SRC = "Nguồn: B. Ali (2025), Journal of Cybersecurity, tyaf041 (CC BY 4.0). Số liệu do bài báo công bố."
# (trang, thu tu anh trong trang) -> so hinh
FIGS = {1: (5, 0), 2: (6, 0), 3: (7, 0), 4: (8, 0), 5: (8, 1), 6: (10, 0), 7: (10, 1), 8: (11, 0),
        9: (13, 0), 10: (13, 1), 11: (14, 0), 12: (16, 0), 13: (17, 0), 14: (19, 0)}

T1 = [("Detection methods", "Limited to traditional ML techniques",
       "Integrates classical ML with advanced deep architectures, offering improved adaptability and dynamic threat reasoning"),
      ("Dataset", "Older benchmark datasets", "Employs UNSW-NB15 to reflect realistic, industrial-scale network conditions"),
      ("Feature engineering", "Basic handcrafted features",
       "Applies supervised, unsupervised, and deep learning driven feature extraction for enriched representation"),
      ("Performance metrics", "Standard accuracy, precision, and recall",
       "Expands evaluation with overfitting-aware metrics, real-time performance analysis, and interpretability tools such as SHAP and SciPy"),
      ("Scalability", "Limited scaling on large datasets", "Achieves high scalability using distributed processing and GPU acceleration"),
      ("Deployment", "Minimal consideration for deployment",
       "Introduces practical deployment pipelines supporting continuous updates and adaptive model maintenance"),
      ("Testbed setup", "Restricted setup variations", "Implements robust testing with cross-validation, hyperparameter search, and ablation studies"),
      ("Novel contributions", "Incremental enhancements",
       "Introduces new methodologies addressing core gaps in intrusion detection accuracy, transparency, and system resilience")]
T2 = [(1, "IoT Sensor (Type A)", 5000, "DoS, Exploits", 20, 1.5), (2, "Industrial gateway", 10000, "Fuzzers, Reconnaissance", 25, 2.1),
      (3, "IoT hub", 8000, "Backdoor, Shellcode", 15, 1.8), (4, "Router", 15000, "DoS, Worms", 30, 2.3),
      (5, "Edge server", 12000, "Analysis, Reconnaissance", 18, 1.9), (6, "Industrial PC", 7500, "Generic, Fuzzers", 22, 2.0),
      (7, "IoT gateway", 9200, "Backdoor, Reconnaissance", 27, 2.5), (8, "Smart meter", 6800, "Shellcode, Worms", 19, 1.7)]
T3 = [("DoS", 99.9, 0.1, "RF"), ("Reconnaissance", 99.8, 0.2, "SVM"), ("Exploits", 99.7, 0.15, "RF"),
      ("Fuzzers", 99.5, 0.3, "Neural network"), ("Shellcode", 99.6, 0.25, "XGBoost"), ("Generic", 99.7, 0.1, "RF"),
      ("Worms", 99.4, 0.35, "XGBoost"), ("Backdoor", 99.2, 0.4, "Neural network"), ("Analysis", 99.1, 0.3, "Gradient boosting")]
T4 = [("KNN", 98.1, 98.5, 98.8, 98.5), ("C4.5", 95.1, 96.5, 95.8, 96.5), ("5-NN", 95.5, 96.0, 95.0, 96.0),
      ("Naive Bayes", 86.0, 88.0, 79.9, 85.7), ("Adaboost", 95.7, 97.5, 97.2, 97.1), ("Neural network", 98.0, 98.2, 98.1, 98.0),
      ("RF", 99.98, 99.96, 99.97, 99.98), ("SVM", 99.97, 99.92, 99.10, 99.10)]
T5 = [("Normal", 2218761, 56000, 87.35, "Supervised learning"), ("Fuzzers", 24246, 18184, 0.95, "Unsupervised learning"),
      ("Analysis", 2677, 2000, 0.11, "RF"), ("Backdoors", 2329, 1746, 0.09, "SVM and 5-NN"), ("DoS", 16353, 12264, 0.64, "KNN and C4.5"),
      ("Exploits", 44525, 33393, 1.75, "Naïve Bayes and KNN"), ("Generic", 215481, 40000, 8.48, "Supervised learning with SVM"),
      ("Recon", 13987, 10491, 0.55, "Neural network"), ("Shellcode", 1511, 1133, 0.06, "Adaboost, C4.5, KNN"),
      ("Worms", 174, 130, 0.01, "Unsupervised learning")]
T6 = [("DoS", 97.5, 99.98, 2.48), ("Reconnaissance", 97.8, 99.97, 2.17), ("Exploits", 96.9, 99.75, 2.85), ("Fuzzers", 96.3, 99.65, 3.35),
      ("Shellcode", 95.4, 99.50, 4.10), ("Generic", 97.6, 99.80, 2.20), ("Worms", 94.5, 99.20, 4.70), ("Backdoor", 96.1, 99.70, 3.60),
      ("Analysis", 95.9, 99.60, 3.70)]


def tables():
    return {
        1: (pd.DataFrame(T1, columns=["Aspect", "Previous work", "Our innovative approach"]), "Previously implemented work comparison"),
        2: (pd.DataFrame(T2, columns=["ID", "Device type", "Records", "Attack types encountered", "Training rounds", "C-Cost MB"]), "FL setup across edge devices"),
        3: (pd.DataFrame(T3, columns=["Attack category", "Detection rate (%)", "False positive rate (%)", "Most effective algorithm"]), "Attack detection rates by category"),
        4: (pd.DataFrame(T4, columns=["Algorithm", "Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]), "Algorithms and their classification performance"),
        5: (pd.DataFrame(T5, columns=["Attack type", "Pcaps", "Train data", "Percent (%)", "Detection method"]), "Attack categories, packet captures, and detection methods"),
        6: (pd.DataFrame(T6, columns=["Attack type", "Local model accuracy (%)", "Aggregated model accuracy (%)", "Improvement (%)"]), "Federated model aggregation results by attack type"),
    }


def main():
    a = get_args("Trich hinh goc + bang cong bo")
    style()
    out = a.out / "A_bai_bao_goc"
    for n, (df, title) in tables().items():
        save_table(df, out / "bang", f"table{n}", f"Table {n}. {title}", SRC)
    # kiem tra so hoc cac so cong bo
    chk = []
    for m, acc, p, r, f in T4:
        h = 2 * p * r / (p + r)
        chk.append((m, p, r, f, round(h, 2), "LỆCH" if abs(h - f) > 0.15 else "khớp"))
    save_table(pd.DataFrame(chk, columns=["Algorithm", "P (%)", "R (%)", "F1 công bố", "F1 tính lại", "Kết luận"]),
               out / "kiem_tra", "check_table4_f1", "Kiểm tra F1 = 2PR/(P+R) trong Table 4")
    chk = [(t, l, g, i, round(100 * (g - l) / l, 2), "LỆCH" if abs(100 * (g - l) / l - i) > 0.06 else "khớp") for t, l, g, i in T6]
    save_table(pd.DataFrame(chk, columns=["Attack type", "Local", "Aggregated", "Công bố (%)", "Tính theo công thức (%)", "Kết luận"]),
               out / "kiem_tra", "check_table6_improvement", "Kiểm tra cột Improvement trong Table 6")
    log(f"Tong ban ghi 8 thiet bi (Table 2) = {sum(r[2] for r in T2):,}")
    if not a.pdf.exists():
        log(f"Khong thay PDF {a.pdf} -> bo qua trich hinh (chep bai bao thanh data\\tyaf041.pdf).")
        return
    import pymupdf
    doc = pymupdf.open(a.pdf)
    figdir = out / "hinh"
    figdir.mkdir(parents=True, exist_ok=True)
    for n, (page, idx) in FIGS.items():
        p = doc[page - 1]
        items = sorted(((p.get_image_rects(x[0])[0].y0, x[0]) for x in p.get_images(full=True) if p.get_image_rects(x[0])))
        pix = pymupdf.Pixmap(doc, items[idx][1])
        if pix.alpha or pix.n > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        pix.save(figdir / f"fig{n:02d}_goc.png")
        log(f"  Figure {n}: {pix.width}x{pix.height}px")


if __name__ == "__main__":
    main()
