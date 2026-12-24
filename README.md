# DT017 – Baseline NIDS đa lớp trên UNSW-NB15 (giữa kỳ + cuối kỳ)

Bài báo: B. Ali, "On the fog's frontline…", *Journal of Cybersecurity* 2025, DOI [10.1093/cybsec/tyaf041](https://doi.org/10.1093/cybsec/tyaf041) (CC BY 4.0).
Hình/bảng trong `outputs/A_bai_bao_goc/` là **trích nguyên từ bài báo**, không phải kết quả của nhóm.

## 1. Cách chạy (Windows + Anaconda)

```bat
conda create -n dt017 python=3.12 -y
conda activate dt017
cd /d D:\ATANM\dt017
pip install -r requirements.txt
python run_all.py
```

Cần đặt trong `data\`: `UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`, và PDF bài báo đổi tên thành `tyaf041.pdf`.

| Lệnh | Tác dụng |
|---|---|
| `python run_all.py --quick` | chạy thử trên mẫu nhỏ, ghi vào `outputs_quick\` |
| `python run_all.py --only 3 4` | chỉ chạy một số bước |
| `python run_all.py --only 7` | chỉ chạy phần nâng cấp (cần đã chạy bước 5), khoảng 10 phút |
| `python tests\test_pipeline.py` | 11 test (unit + negative) |
| `python src\predict.py` | demo dự đoán file mẫu (sau khi chạy bước 5) |
| `python src\predict.py --input flows.csv` | dự đoán file CSV của bạn |

Bước 5 tự bỏ qua các lần chạy đã có trong `outputs\F_cuoi_ky\runs\`. Muốn chạy lại từ đầu thì xoá thư mục đó.
Gói nộp không kèm dữ liệu và file `model_de_xuat.joblib` (~86 MB); chạy `python run_all.py --only 5` sẽ tạo lại model (chỉ chạy lại lần A0).
Thời gian trên máy 2 CPU: bước 3 khoảng 30 phút, bước 5 khoảng 1 giờ, bước 7 khoảng 10 phút, các bước còn lại vài phút.

## 2. Thư mục kết quả

| Thư mục | Nội dung | Dùng cho |
|---|---|---|
| `A_bai_bao_goc` | Table 1–6, Figure 1–14 gốc + kiểm tra số học | dịch bài báo |
| `B_ve_lai_tu_du_lieu` | hình vẽ lại từ dữ liệu, manifest + SHA-256 | giữa kỳ |
| `C_chay_lai` | Table 3, 4; Figure 1, 2, 4, 10, 12–14 chạy thật | giữa kỳ |
| `D_kiem_toan_ro_ri` | kiểm toán rò rỉ dữ liệu | giữa kỳ (phân tích thêm) |
| `E_federated` | federated 8 thiết bị, DP, secure aggregation | giữa kỳ + cuối kỳ |
| `F_cuoi_ky` | mô hình đề xuất, 5 seed + 5-fold | cuối kỳ |
| `H_nang_cap` | nén mô hình, FedProx, phát hiện tấn công lạ (bước 7) | cuối kỳ (nâng cấp) |
| `G_so_sanh` | đặt cạnh hình gốc – hình chạy lại, **bảng ánh xạ bài báo** | báo cáo |

Hình xuất PNG 600 dpi và PDF vector; bảng có thêm CSV.

## 3. Khớp bài báo tới đâu

Không phải mọi kết quả đều tái lập "y chang" được. Xem `G_so_sanh\bang_anh_xa.csv`.

* **Khớp dữ liệu:** Figure 3, 5, 6, 7, 9 khớp file `UNSW_NB15_testing-set.csv` (Figure 6 khớp 10/10 số). Table 5 khớp cột Train data.
* **Chỉ cùng dạng hình:** Figure 4, 8.
* **Chạy thật, số khác bài báo:** Figure 2, 10–14; Table 3, 4, 6. Không có số nào được chỉnh cho giống.

### Accuracy nhị phân (%) – Table 4

| Thuật toán | Bài báo | P1: sạch, train→test chính thức | P2: testing-set 80/20 | P3: P2 + cột `id` (rò rỉ) |
|---|---|---|---|---|
| KNN | 98.1 | 80.79 | 96.33 | 98.28 |
| C4.5 | 95.1 | 81.94 | 96.86 | 100.00 |
| 5-NN | 95.5 | 80.88 | 96.29 | 98.29 |
| Naive Bayes | 86.0 | 65.80 | 71.65 | 72.93 |
| Adaboost | 95.7 | 82.09 | 96.58 | 96.47 |
| Neural network | 98.0 | 79.93 | 96.46 | 98.74 |
| RF | 99.98 | 82.22 | 97.83 | 99.93 |
| SVM (train ≤ 20.000 dòng) | 99.97 | 79.55 | 96.17 | 98.76 |
| XGBoost (thêm) | – | 82.59 | 98.09 | 99.98 |

**Phát hiện:** `id` là số thứ tự dòng và làm lộ nhãn: chỉ riêng cột này, RF đạt 100% nhị phân trên P3. Mức ~99.9% đạt được khi giữ `id` (hoặc chấm trên chính tập train). Đây là **giả thuyết** giải thích số của bài báo (Figure 3 của bài có `id`), không phải bằng chứng tác giả đã làm vậy.

## 4. Câu hỏi nghiên cứu

| # | Câu hỏi | Trả lời từ thí nghiệm |
|---|---|---|
| RQ1 | Pipeline không rò rỉ có đạt mức bài báo? | Không: RF 82.22% so với 99.98% |
| RQ2 | Dòng trùng và `id` ảnh hưởng thế nào? | `id` đẩy RF testing-set 80/20 từ 97.83% lên 99.93% (`D_kiem_toan_ro_ri`) |
| RQ3 | Non-IID ảnh hưởng federated ra sao? | 10 lớp: FedAvg-MLP macro-F1 15.54 so với tập trung 43.0; FedForest class-aware 43.48 so với hợp cây thường 18.28 |
| RQ4 | Mô hình đề xuất có hơn XGBoost về macro-F1? | Có (mục 5), kèm đánh đổi |

Federated XGBoost xoay vòng thất bại ở non-IID 10 lớp (macro-F1 7.83). Cập nhật gộp cũng không tốt hơn local ở mọi lớp (Fuzzers, Analysis giảm mạnh, xem Table 6 chạy lại).
DP: không DP 79.86%; có DP khoảng 76.1–76.4% với ε từ 86.45 đến 1.58 (δ=1e-5). Secure aggregation là **mô phỏng** mặt nạ từng cặp.

Lưu ý khi đọc: lần chạy DP dùng learning rate 0.3 (không DP: 0.03) và accuracy gần như không đổi theo mức nhiễu, nên **không tách được** phần giảm do nhiễu với phần do clipping/learning rate. Chia IID và non-IID có tỉ lệ lớp khác nhau, nên không so trực tiếp hai đường với nhau.

## 5. Cuối kỳ

Làm sạch: bỏ dòng trùng và bỏ nhóm cùng đặc trưng nhưng khác nhãn trong từng file, sau đó bỏ khỏi test các dòng đã có trong train (953 dòng; slide ghi 940, cần sửa slide hoặc giải thích). Train 99.268, test 52.418.

Đề xuất: đặc trưng dẫn xuất + soft-vote XGBoost (class weight) + LightGBM + RF; trọng số, nhiệt độ và độ lệch từng lớp chọn **trên validation**.

| 10 lớp (%) | A: XGBoost | A: Ensemble+FE | A: Đề xuất (+ngưỡng) | B: XGBoost | B: Ensemble+FE | B: Đề xuất (+ngưỡng) |
|---|---|---|---|---|---|---|
| Macro-F1 | 59.66 | 61.71 | 61.54 | 71.59 | 74.48 | 74.26 |
| Accuracy | 78.52 | 76.63 | 75.26 | 88.12 | 88.26 | 87.86 |

A = train→test chính thức đã làm sạch, 5 seed. B = 5-fold trên dữ liệu gộp đã khử trùng.

Nói đúng khi báo cáo:
* Đề xuất hơn XGBoost về macro-F1 (bootstrap: A +2.64 [1.32; 4.04], B +1.91 [0.37; 3.52], tính trên lần chạy đầu, không hiệu chỉnh so sánh nhiều lần).
* Accuracy trên A **giảm** 3.3 điểm; false alarm tăng (23.07 → 28.89).
* **Bước chỉnh ngưỡng không tăng macro-F1** so với Ensemble+FE ở cả A và B. Nếu chọn Ensemble+FE làm mô hình chính thì phải ghi rõ là chọn sau khi đã xem kết quả test.
* Chậm hơn nhiều: p50 49.6 ms/luồng so với 2.2 ms; 4.752 so với 44.344 flow/s (đo trên máy 2 CPU, mỗi lần đo hơi khác).
* Lớp Analysis ở protocol A gần như không nhận ra được (AP ≈ 0.01).
* Không được nói "vượt bài báo": số 99.98% không đo trong cùng điều kiện không rò rỉ.

## 5b. Nâng cấp cuối kỳ (`H_nang_cap`, bước 7)

Ba thí nghiệm bổ sung, đều chạy offline trên dữ liệu công khai. **Hai trong ba cho kết quả âm**, ghi lại đúng như vậy.

**(1) Chưng cất** (`nen_mo_hinh`, giao thức A, 1 seed): student XGBoost nhỏ học xác suất của ensemble đề xuất.

| Mô hình | Macro-F1 | p50 (ms) | MB |
|---|---|---|---|
| XGBoost baseline | 59.44 | 2.4 | 12.3 |
| Teacher (ensemble đề xuất) | 62.09 | 53.8 | 357 |
| Student vừa, chưng cất | 59.30 | 2.4 | 6.4 |
| Student vừa, nhãn thật (đối chứng) | 59.45 | 2.2 | 4.4 |
| Student vừa + FE, chưng cất | 59.63 | 6.0 | 6.5 |
| Student vừa + FE, nhãn thật (đối chứng) | 60.29 | 6.7 | 4.3 |

* Chưng cất **không** giúp: so với học nhãn thật, chênh lệch −0.15 [−1.35; +1.14] và −0.67 [−1.76; +0.68] (khoảng tin cậy chứa 0). Teacher vẫn hơn student 2.5–2.8 điểm.
* Kết quả phụ: XGBoost nhỏ + đặc trưng dẫn xuất hơn baseline +0.85 [+0.02; +1.83] macro-F1, nhẹ hơn (4.3 so với 12.3 MB) nhưng chậm hơn ~2.5 lần. Chỉ 1 seed, biên rất mỏng, chưa đủ để khẳng định.
* Độ trễ đo trên máy 2 CPU, mỗi lần đo lệch nhẹ.

**(2) FedProx** (`fedprox_so_sanh`, non-IID 8 thiết bị, 3 seed, 20 vòng, 2 epoch cục bộ): μ chọn trên 10% dữ liệu train giữ lại.

* FedProx **không tốt hơn** FedAvg: 10 lớp macro-F1 test 25.89 (FedAvg) so với 25.54 (μ=0.01) và 17.79 (μ=1); nhị phân 84.34 so với 84.03 và 78.71.
* Với nhị phân, validation chọn μ=1 nhưng test giảm ~5.6 điểm: tập validation lấy từ cùng phân phối train nên không phản ánh lệch phân phối train→test chính thức. Đây là hạn chế của cách chọn μ.
* Số ở đây không so trực tiếp với `E_federated` (khác số vòng, epoch, và đã tách 10% dữ liệu làm validation).

**(3) Tấn công chưa từng thấy** (`tan_cong_la`): ẩn từng lớp tấn công khi huấn luyện, xem điểm "lạ" có tách được lớp đó khỏi lưu lượng đã biết không.

* AUROC trung bình: Entropy 79.1, MSP 74.4, Isolation Forest 45.2 (dưới mức đoán mò; IF học trên cả dữ liệu tấn công nên không dùng được cách này).
* Tỉ lệ bắt được khi chỉ báo nhầm 5% lưu lượng đã biết: trung bình khoảng 20–23% (Entropy/MSP). Shellcode dễ nhất (AUROC 93), DoS và Exploits khó nhất (67–72).
* Tấn công lạ phần lớn bị phân nhầm vào Exploits, Fuzzers hoặc Normal, tức là mô hình đóng vẫn trả lời tự tin. Kết luận dùng được: cần ngưỡng độ bất định chứ không nên tin nhãn argmax.

Sửa Naive Bayes (nhị phân, macro-F1): thô 53.93 → log1p + chuẩn hoá 66.33 → quantile 72.53.

Trần accuracy 10 lớp do các dòng giống hệt đặc trưng nhưng khác nhãn (bản chưa làm sạch): train 90.75%, test 93.60%, gộp 91.39%.

## 6. Hạn chế của bài báo

1. Không thấy link mã nguồn hay random seed trong văn bản.
2. Không thấy giá trị ε / privacy budget dù khẳng định dùng differential privacy.
3. Không thấy bước xử lý dòng trùng, trong khi dữ liệu có tỉ lệ trùng lớn (train 42%, test 34% theo cách làm sạch ở trên).
4. Có nhắc k-fold nhưng không thấy nêu k hay độ lệch chuẩn.
5. Table 4: F1 công bố lệch so với tính lại từ P, R ở 6/8 thuật toán.
6. Table 6: phần trăm cải thiện lệch công thức ở 7/9 loại tấn công.
7. Figure 10 in AUC 0.52, khó đi cùng accuracy 99.98%.

Mục 1–4 dựa trên tìm từ khoá trong văn bản PDF; đọc lại bài trước khi đưa vào báo cáo.

## 7. Dữ liệu, giấy phép, đạo đức

* Nguồn gốc: <https://research.unsw.edu.au/projects/unsw-nb15-dataset>; miễn phí cho nghiên cứu học thuật, trích dẫn Moustafa & Slay.
* Bản dùng để chạy lấy từ bản sao trên GitHub (`Nir-J/ML-Projects`). Số dòng đúng, nhưng **chưa đối chiếu checksum với bản chính thức**: tải bản gốc và so SHA-256 trong `B_ve_lai_tu_du_lieu\manifest.json`.
* Chỉ xử lý file CSV công khai, offline; không quét hay tấn công hệ thống nào. Chỉ nạp file `.joblib` do chính mình huấn luyện.

## 8. Công trình liên quan có mã (đã kiểm tra ngày 5–6/12/2026)

| Nguồn | Tình trạng |
|---|---|
| <https://github.com/danishmemon847/AOC-IDS-Pipeline> | có repo; code bỏ cột `id` |
| <https://github.com/ShoeMaker-pixel/FGF-IDS> | có repo (notebook, TensorFlow) |
| <https://github.com/ssam18/zta-federated-learning> | có repo |
| <https://github.com/arunachaleswaranms/Cyber-Intrusion-Detection-System> | có repo, chống rò rỉ, có test |
| Zenodo 22854716 (F-ACVAE) | có; dùng UNSW-NB15 để đánh giá chéo, không khẳng định DP hình thức |
| QFuzzy-CampaignNet (`qfuzzy-campaignnet/qfcnet`) | chưa truy cập được; bài báo ghi sẽ công khai sau khi được nhận |
| Hai mục cuối trong danh sách (split study, reliability auditing) | thiếu link đầy đủ, chưa xác minh |

Không mã nào ở trên được chép vào dự án này.

## 9. Chưa làm

Báo cáo 20–30 trang, slide, video; kiểm tra bộ UNSW-NB15 thô (2,54 triệu dòng); chạy thử trên Windows; đo trên thiết bị biên thật.
