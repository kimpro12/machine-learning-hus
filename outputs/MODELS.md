# PhishVN — Logistic Regression và Gaussian Naive Bayes

Hai mô hình đại diện cho hai cách tiếp cận khác nhau:
- **Logistic Regression** (mô hình **phân biệt**, discriminative): học trực tiếp P(phishing | x) = sigmoid(w·x + b).
- **Gaussian Naive Bayes** (mô hình **sinh**, generative): học cách dữ liệu của từng lớp được "sinh ra", P(x | lớp), rồi dùng định lý Bayes: P(lớp | x) ∝ P(lớp) · ∏ⱼ P(xⱼ | lớp). Giả định "naive": các feature **độc lập** với nhau khi biết lớp, và mỗi feature trong mỗi lớp có **phân phối chuẩn** (Gaussian), tham số là trung bình và phương sai tính trên train.

Mọi bước tiền xử lý (median, log1p, StandardScaler, one-hot đuôi domain, PCA, LDA) chỉ học trên **train**. Siêu tham số chọn theo **val**. **Test** được chấm một lần cho mỗi cấu hình để so sánh cuối, không dùng để chọn gì.

## 1. Chọn siêu tham số và kiểm tra overfit (đầu vào: 21 số + đuôi domain)
- Logistic Regression: `C` nhỏ = phạt trọng số mạnh hơn (regularization L2 mạnh hơn).
- Gaussian NB: `var_smoothing` cộng thêm một lượng nhỏ vào phương sai của mọi feature, tránh phương sai gần 0 làm xác suất bùng nổ. Ngoài ra thử **bỏ các feature gần như hằng số** (≥ 99% giá trị bằng 0 trên train: `is_ip`, `eq_cnt`, `qm_cnt`, `amp_cnt`, `under_cnt`, `slash_cnt`, `path_len`, `query_len`); lý do ở mục 3.

| Model | Bỏ feature gần hằng số? | Tham số | Giá trị | Train macro-F1 | Val macro-F1 |
|---|---|---|---|---|---|
| Logistic Regression | — | `C` | 0.01 | 0.842 | 0.765 |
| Logistic Regression | — | `C` | 0.1 | 0.865 | 0.793 |
| Logistic Regression | — | `C` | 1 | 0.867 | 0.796 |
| Logistic Regression | — | `C` | 10 | 0.867 | 0.795 |
| Logistic Regression | — | `C` | 100 | 0.868 | 0.795 |
| Gaussian Naive Bayes | không | `var_smoothing` | 1e-09 | 0.518 | 0.395 |
| Gaussian Naive Bayes | không | `var_smoothing` | 1e-06 | 0.539 | 0.418 |
| Gaussian Naive Bayes | không | `var_smoothing` | 0.001 | 0.581 | 0.462 |
| Gaussian Naive Bayes | không | `var_smoothing` | 0.1 | 0.544 | 0.424 |
| Gaussian Naive Bayes | có | `var_smoothing` | 1e-09 | 0.710 | 0.605 |
| Gaussian Naive Bayes | có | `var_smoothing` | 1e-06 | 0.691 | 0.580 |
| Gaussian Naive Bayes | có | `var_smoothing` | 0.001 | 0.677 | 0.568 |
| Gaussian Naive Bayes | có | `var_smoothing` | 0.1 | 0.722 | 0.610 |

Chọn theo val: Logistic Regression `C` = 1; Gaussian NB `var_smoothing` = 0.1, có bỏ feature gần hằng số.

**Overfit?** Với Logistic Regression, chênh lệch train−val gần như không đổi dù regularization mạnh hay yếu (+0.077 ở `C` = 0.01, +0.072 ở `C` = 100). Nếu là overfit thì phạt mạnh phải thu hẹp khoảng cách này. Vậy chênh lệch chủ yếu đến từ việc **val khác train** (thu thập ở thời điểm sau, tỷ lệ phishing 0.79 so với khoảng 0.70 ở train), không phải do model học thuộc train.

## 2. Kết quả theo từng loại đầu vào
Mỗi model dùng siêu tham số đã chọn ở mục 1 cho mọi loại đầu vào.

| Model | Đầu vào | Số chiều | Train macro-F1 | Val macro-F1 | Chênh train−val | Val accuracy | Val AUC | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 21 feature số | 21 | 0.849 | **0.780** | +0.068 | 0.869 | 0.899 | 0.899 | 0.903 |
| Gaussian Naive Bayes | 21 feature số | 13 | 0.638 | **0.539** | +0.098 | 0.553 | 0.710 | 0.678 | 0.684 |
| Logistic Regression | 21 feature số + đuôi domain (one-hot) | 42 | 0.867 | **0.796** | +0.072 | 0.876 | 0.922 | 0.910 | 0.914 |
| Gaussian Naive Bayes | 21 feature số + đuôi domain (one-hot) | 34 | 0.722 | **0.610** | +0.112 | 0.667 | 0.762 | 0.789 | 0.790 |
| Logistic Regression | num+tld → PCA giữ 1/3 số chiều | 14 | 0.731 | **0.616** | +0.115 | 0.763 | 0.788 | 0.798 | 0.805 |
| Gaussian Naive Bayes | num+tld → PCA giữ 1/3 số chiều | 14 | 0.763 | **0.629** | +0.134 | 0.819 | 0.759 | 0.837 | 0.848 |
| Logistic Regression | num+tld → LDA (1 chiều) | 1 | 0.860 | **0.786** | +0.074 | 0.870 | 0.902 | 0.908 | 0.912 |
| Gaussian Naive Bayes | num+tld → LDA (1 chiều) | 1 | 0.858 | **0.785** | +0.073 | 0.873 | 0.902 | 0.907 | 0.910 |

## 3. Nhận xét
- **Logistic Regression tốt hơn Gaussian NB rõ rệt** trên đầu vào đầy đủ: val macro-F1 0.796 so với 0.610; test 0.910 so với 0.789.
- **Vì sao Gaussian NB thất bại khi dùng nguyên 21 feature:** NB bỏ sót 5,489/5,705 URL phishing trên val. Nguyên nhân là các feature hầu như luôn bằng 0 ở lớp benign: `qm_cnt` (100.0% benign bằng 0), `eq_cnt` (100.0% benign bằng 0), `query_len` (100.0% benign bằng 0), `under_cnt` (100.0% benign bằng 0), `amp_cnt` (100.0% benign bằng 0). Phương sai của chúng trong lớp benign gần bằng 0, nên Gaussian của lớp benign "nhọn" tại 0, và mọi URL không có tham số truy vấn (gần như toàn bộ phishing) nhận khoảng -10.5 điểm log-likelihood nghiêng về benign **ở mỗi feature**. Cộng lại, các feature này lấn át mọi bằng chứng khác. Đây là hệ quả trực tiếp của hai giả định của Gaussian NB: feature độc lập (nên các feature trùng thông tin bị cộng nhiều lần) và có phân phối chuẩn (trong khi chúng là số đếm, phần lớn bằng 0).
- **Bỏ feature gần hằng số** giúp NB tăng từ val macro-F1 0.462 lên 0.610, nhưng vẫn kém Logistic Regression. Tỷ lệ xác suất nằm ở hai cực (< 0.05 hoặc > 0.95): NB 47%, Logistic Regression 49%; phân phối xác suất của hai model trên val ở `figures/models_probabilities.png`.
- **Thêm đuôi domain (one-hot)** giúp cả hai model: Logistic Regression val 0.780 → 0.796, test 0.899 → 0.910; Gaussian NB val 0.539 → 0.610. Đuôi như `gov.vn` (toàn benign) và `xyz`, `vip` (gần như toàn phishing) mang thông tin mà 21 feature số không có (xem `DATA_ANALYSIS.md` A0.3).
- **Giảm chiều bằng PCA** (giữ 1/3 số chiều, 14 chiều): Logistic Regression val 0.796 → 0.616 (kém đi), vì PCA giữ hướng có phương sai lớn chứ không phải hướng tách nhãn (`DATA_ANALYSIS.md` A2.3). Gaussian NB 0.610 → 0.629 (tốt lên). Với NB, PCA có cả mặt lợi lẫn mặt hại: các thành phần chính không tương quan với nhau, gần hơn với giả định độc lập của NB, nhưng một phần thông tin tách nhãn bị mất.
- **Giảm chiều bằng LDA** (1 chiều) giữ được gần hết thông tin: Logistic Regression val 0.786 (so với 0.796 khi dùng đủ chiều), và **Gaussian NB tăng vọt lên 0.785**. Với đúng một chiều, giả định "các feature độc lập" của NB không còn gì để vi phạm. Trên trục LDA, cả hai model chỉ còn là **một ngưỡng**, và hai ngưỡng gần như trùng nhau: dự đoán của chúng chỉ khác nhau ở 101/7,266 URL trên val, nên hai dòng LDA trong bảng gần như bằng nhau.
- Cấu hình tốt nhất theo val: **Logistic Regression, đầu vào `num+tld`** (val macro-F1 0.796, test 0.910).

## 4. Chia train:val theo các tỷ lệ 4:1, 7:3, 6:4
**Làm gì:** gộp train và val chính thức (44,175 URL), chia lại theo ba tỷ lệ. Phép chia **tách theo domain** (`GroupShuffleSplit`): mọi URL cùng một domain nằm cùng một phía, để model không được "nhìn thấy" domain của val khi train. Mỗi tỷ lệ chạy 5 seed ngẫu nhiên, báo cáo trung bình ± độ lệch chuẩn. **Test chính thức giữ nguyên** để so sánh công bằng. Siêu tham số giữ như mục 1.

| Model | Đầu vào | Tỷ lệ train:val | Số URL train / val | Train macro-F1 | Val macro-F1 | Chênh train−val | Test macro-F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | num | 4:1 | 35,077 / 9,098 | 0.837 ± 0.004 | 0.843 ± 0.016 | -0.006 | 0.899 ± 0.000 |
| Gaussian Naive Bayes | num | 4:1 | 35,077 / 9,098 | 0.633 ± 0.005 | 0.650 ± 0.032 | -0.017 | 0.687 ± 0.005 |
| Logistic Regression | num+tld | 4:1 | 35,077 / 9,098 | 0.856 ± 0.003 | 0.870 ± 0.011 | -0.013 | 0.909 ± 0.001 |
| Gaussian Naive Bayes | num+tld | 4:1 | 35,077 / 9,098 | 0.724 ± 0.005 | 0.740 ± 0.027 | -0.016 | 0.798 ± 0.006 |
| Logistic Regression | pca | 4:1 | 35,077 / 9,098 | 0.754 ± 0.032 | 0.769 ± 0.029 | -0.015 | 0.826 ± 0.021 |
| Gaussian Naive Bayes | pca | 4:1 | 35,077 / 9,098 | 0.743 ± 0.010 | 0.768 ± 0.031 | -0.024 | 0.836 ± 0.002 |
| Logistic Regression | lda | 4:1 | 35,077 / 9,098 | 0.846 ± 0.004 | 0.859 ± 0.013 | -0.013 | 0.907 ± 0.001 |
| Gaussian Naive Bayes | lda | 4:1 | 35,077 / 9,098 | 0.840 ± 0.004 | 0.853 ± 0.014 | -0.013 | 0.902 ± 0.002 |
| Logistic Regression | num | 7:3 | 30,665 / 13,510 | 0.836 ± 0.005 | 0.841 ± 0.010 | -0.005 | 0.899 ± 0.001 |
| Gaussian Naive Bayes | num | 7:3 | 30,665 / 13,510 | 0.632 ± 0.004 | 0.645 ± 0.028 | -0.013 | 0.687 ± 0.006 |
| Logistic Regression | num+tld | 7:3 | 30,665 / 13,510 | 0.856 ± 0.005 | 0.866 ± 0.010 | -0.010 | 0.910 ± 0.001 |
| Gaussian Naive Bayes | num+tld | 7:3 | 30,665 / 13,510 | 0.723 ± 0.007 | 0.737 ± 0.027 | -0.014 | 0.798 ± 0.008 |
| Logistic Regression | pca | 7:3 | 30,665 / 13,510 | 0.760 ± 0.014 | 0.765 ± 0.032 | -0.005 | 0.814 ± 0.038 |
| Gaussian Naive Bayes | pca | 7:3 | 30,665 / 13,510 | 0.741 ± 0.012 | 0.764 ± 0.023 | -0.023 | 0.836 ± 0.002 |
| Logistic Regression | lda | 7:3 | 30,665 / 13,510 | 0.845 ± 0.006 | 0.857 ± 0.011 | -0.011 | 0.907 ± 0.000 |
| Gaussian Naive Bayes | lda | 7:3 | 30,665 / 13,510 | 0.840 ± 0.006 | 0.853 ± 0.010 | -0.013 | 0.903 ± 0.001 |
| Logistic Regression | num | 6:4 | 26,173 / 18,002 | 0.834 ± 0.008 | 0.840 ± 0.013 | -0.006 | 0.899 ± 0.001 |
| Gaussian Naive Bayes | num | 6:4 | 26,173 / 18,002 | 0.643 ± 0.018 | 0.660 ± 0.031 | -0.016 | 0.701 ± 0.027 |
| Logistic Regression | num+tld | 6:4 | 26,173 / 18,002 | 0.853 ± 0.007 | 0.867 ± 0.008 | -0.014 | 0.910 ± 0.001 |
| Gaussian Naive Bayes | num+tld | 6:4 | 26,173 / 18,002 | 0.725 ± 0.011 | 0.741 ± 0.025 | -0.016 | 0.796 ± 0.007 |
| Logistic Regression | pca | 6:4 | 26,173 / 18,002 | 0.750 ± 0.025 | 0.746 ± 0.034 | +0.005 | 0.786 ± 0.057 |
| Gaussian Naive Bayes | pca | 6:4 | 26,173 / 18,002 | 0.729 ± 0.028 | 0.744 ± 0.034 | -0.015 | 0.794 ± 0.092 |
| Logistic Regression | lda | 6:4 | 26,173 / 18,002 | 0.842 ± 0.007 | 0.858 ± 0.008 | -0.016 | 0.907 ± 0.000 |
| Gaussian Naive Bayes | lda | 6:4 | 26,173 / 18,002 | 0.837 ± 0.008 | 0.853 ± 0.008 | -0.017 | 0.902 ± 0.001 |

- **Tỷ lệ chia gần như không ảnh hưởng:** với Logistic Regression (đầu vào 21 số + đuôi domain), val macro-F1 dao động 0.866–0.870 giữa ba tỷ lệ, test 0.909–0.910. Với khoảng 26,173–35,077 URL train, model tuyến tính ít tham số đã học đủ; bớt train từ 80% xuống 60% không làm giảm điểm.
- **Không overfit:** chênh lệch train−val của Logistic Regression chỉ -0.014 đến -0.010 khi val được chia ngẫu nhiên (cùng giai đoạn với train) (âm: val còn nhỉnh hơn train), nhỏ hơn nhiều so với 0.072 ở phép chia theo thời gian (mục 2). Điều này khẳng định chênh lệch ở mục 2 đến từ **dữ liệu thay đổi theo thời gian**, không phải overfit.
- **Val ngẫu nhiên "dễ" hơn val theo thời gian:** val macro-F1 khi chia ngẫu nhiên (0.868) cao hơn val chính thức (0.796). Nếu chỉ chia ngẫu nhiên, ta sẽ đánh giá model lạc quan hơn thực tế; vì vậy model chính vẫn được chọn trên val theo thời gian.
- **Thứ hạng hai model không đổi** ở mọi tỷ lệ: Logistic Regression hơn Gaussian NB trên đầu vào gốc, và hai model gần như bằng nhau trên LDA.

Hình: `figures/models_split_ratios.png`. Dữ liệu: `model_split_ratios.csv` (từng seed), `model_split_ratios_summary.csv`.

## 5. Vì sao `log1p` + `StandardScaler`? (thí nghiệm thay khối tiền xử lý)
**Làm gì:** giữ nguyên mọi thứ khác (đuôi domain one-hot, cách chọn trên val), chỉ thay cách biến đổi 21 feature số. Với **mỗi** cách biến đổi, chọn lại siêu tham số trên val (`C` cho Logistic Regression; `var_smoothing` và việc bỏ feature gần hằng số cho Gaussian NB), rồi chấm test một lần.

| Biến đổi 21 feature số | PC1 chiếm | Số PC để giữ 90% | Vòng lặp LR (C = 1) | LR: tham số chọn | LR val | LR test | NB: tham số chọn | NB val | NB test |
|---|---|---|---|---|---|---|---|---|---|
| không biến đổi | 81.6% | 2 | 507 | C = 100 | 0.793 | 0.909 | var_smoothing = 0.001, drop_rare = True | 0.653 | 0.829 |
| chỉ StandardScaler | 28.6% | 8 | 63 | C = 0.1 | 0.792 | 0.907 | var_smoothing = 0.1, drop_rare = True | 0.626 | 0.808 |
| chỉ log1p | 46.7% | 4 | 147 | C = 100 | 0.794 | 0.910 | var_smoothing = 0.1, drop_rare = False | 0.670 | 0.850 |
| log1p + StandardScaler (đang dùng) | 27.4% | 7 | 85 | C = 1 | 0.796 | 0.910 | var_smoothing = 0.1, drop_rare = True | 0.610 | 0.789 |
| Yeo–Johnson (PowerTransformer) | 26.1% | 8 | 70 | C = 0.1 | 0.798 | 0.909 | var_smoothing = 0.1, drop_rare = True | 0.614 | 0.787 |

- **Logistic Regression gần như không phụ thuộc cách biến đổi:** val macro-F1 0.792–0.798, test 0.907–0.910. Lợi ích rõ nhất của `StandardScaler` với Logistic Regression là **tối ưu hội tụ nhanh hơn**: 507 vòng lặp lbfgs khi không biến đổi, 63 khi chỉ chuẩn hóa (cùng `C` = 1).
- **PCA phụ thuộc mạnh vào chuẩn hóa:** không chuẩn hóa thì PC1 chiếm 81.6% phương sai; có chuẩn hóa thì 27.4%.
- **Gaussian NB:** về lý thuyết NB không đổi khi một feature bị nhân/cộng với hằng số (trung bình và phương sai đổi theo, xác suất giữ nguyên). Nó chỉ bị ảnh hưởng qua `var_smoothing` (cộng `var_smoothing × phương sai lớn nhất` vào mọi phương sai) và qua phép biến đổi phi tuyến như `log1p`. Kết quả: tốt nhất là **chỉ log1p** (val 0.670), còn cấu hình đang dùng đạt 0.610.
- **`log1p` làm các feature đếm bớt lệch** (độ lệch skew, 0 = đối xứng): `url_len` 3.9 → 0.4, `digit_cnt` 8.6 → 1.0, `dot_cnt` 1.1 → 0.6. Nhưng với feature gần như luôn bằng 0 thì log không sửa được: `query_len` (99.9% bằng 0) 64 → 46, `path_len` (99.7% bằng 0) 39 → 20.

Dữ liệu: `model_preprocessing.csv`, `feature_skew.csv`.

Hình: `figures/models_macro_f1.png`, `figures/models_confusion_roc.png` (ma trận nhầm lẫn và ROC trên val), `figures/models_probabilities.png`. Dữ liệu: `model_comparison.csv`, `model_regularization.csv`.
