# PhishVN — Mô tả và phân tích dữ liệu (thống kê, chọn feature, PCA, LDA, phân cụm)

Mọi phân tích dùng **tập train** (36,909 URL) của PhishVN. Tập val chỉ dùng để chấm các thí nghiệm có giám sát (đường cong top-k, đường L1, AUC từng thành phần PCA). **Tập test không được dùng ở đây.**
Trừ khi ghi khác, dữ liệu được tiền xử lý bằng: điền median → `log1p` → `StandardScaler`. Lý do dùng `log1p`: các feature đếm lệch rất mạnh (12/21 feature có hơn 50% giá trị bằng 0, vài URL có giá trị rất lớn); `log1p(x) = log(1 + x)` giữ 0 là 0 và kéo các giá trị cực lớn lại gần, để chúng không lấn át khoảng cách trong PCA và K-Means.

---

## A0. Mô tả dữ liệu

### A0.1 Số mẫu và tỷ lệ nhãn theo từng tập
| split | benign | phishing | total | pct_phishing |
|---|---|---|---|---|
| train | 11,004 | 25,905 | 36,909 | 70.2% |
| val | 1,561 | 5,705 | 7,266 | 78.5% |
| test | 3,845 | 5,096 | 8,941 | 57.0% |

Dữ liệu lệch lớp: phishing chiếm 70.2% ở train, nên ngoài accuracy cần xem F1 và macro-F1.

### A0.2 Thống kê 21 thuộc tính số, trước và sau chuẩn hóa (train)
"Sau chuẩn hóa" = `log1p` rồi `StandardScaler`: mỗi feature có trung bình 0 và độ lệch chuẩn 1 (trừ feature hằng số); cột min/max sau chuẩn hóa cho thấy giá trị cực trị còn cách trung bình bao nhiêu độ lệch chuẩn.

| feature | mean | std | min | median | max | pct_zero | scaled_mean | scaled_std | scaled_min | scaled_max |
|---|---|---|---|---|---|---|---|---|---|---|
| url_len | 16.087 | 6.788 | 4 | 15 | 184 | 0.0% | -0.00 | 1.00 | -3.41 | +7.14 |
| dom_len | 13.096 | 4.129 | 4 | 12 | 41 | 0.0% | +0.00 | 1.00 | -3.69 | +4.17 |
| is_ip | 0.000 | 0.000 | 0 | 0 | 0 | 100.0% | +0.00 | 0.00 | +0.00 | +0.00 |
| tld_len | 3.448 | 1.267 | 0 | 3 | 12 | 0.0% | -0.00 | 1.00 | -5.69 | +4.33 |
| subdom_cnt | 0.499 | 0.563 | 0 | 0 | 6 | 53.3% | -0.00 | 1.00 | -0.92 | +4.39 |
| letter_cnt | 13.317 | 6.263 | 2 | 12 | 122 | 0.0% | -0.00 | 1.00 | -3.50 | +5.31 |
| digit_cnt | 0.977 | 1.839 | 0 | 0 | 62 | 65.7% | +0.00 | 1.00 | -0.68 | +5.78 |
| special_cnt | 1.793 | 0.923 | 1 | 2 | 20 | 0.0% | +0.00 | 1.00 | -0.99 | +7.07 |
| eq_cnt | 0.001 | 0.047 | 0 | 0 | 4 | 99.9% | +0.00 | 1.00 | -0.03 | +64.79 |
| qm_cnt | 0.001 | 0.030 | 0 | 0 | 2 | 99.9% | -0.00 | 1.00 | -0.03 | +53.40 |
| amp_cnt | 0.000 | 0.023 | 0 | 0 | 2 | 100.0% | +0.00 | 1.00 | -0.01 | +85.91 |
| dot_cnt | 1.655 | 0.755 | 1 | 2 | 8 | 0.0% | +0.00 | 1.00 | -0.93 | +4.76 |
| dash_cnt | 0.126 | 0.400 | 0 | 0 | 9 | 89.1% | -0.00 | 1.00 | -0.34 | +9.25 |
| under_cnt | 0.000 | 0.030 | 0 | 0 | 3 | 100.0% | -0.00 | 1.00 | -0.02 | +82.74 |
| letter_ratio | 0.813 | 0.130 | 0.181818 | 0.863636 | 0.975 | 0.0% | -0.00 | 1.00 | -5.59 | +1.16 |
| digit_ratio | 0.074 | 0.124 | 0 | 0 | 0.727273 | 65.7% | -0.00 | 1.00 | -0.61 | +4.54 |
| spec_ratio | 0.113 | 0.037 | 0.025 | 0.111111 | 0.333333 | 0.0% | +0.00 | 1.00 | -2.46 | +5.42 |
| slash_cnt | 0.010 | 0.140 | 0 | 0 | 5 | 99.3% | +0.00 | 1.00 | -0.08 | +24.38 |
| entropy | 3.279 | 0.340 | 1.45915 | 3.30827 | 5.10753 | 0.0% | -0.00 | 1.00 | -6.80 | +4.44 |
| path_len | 0.064 | 1.599 | 0 | 0 | 122 | 99.7% | +0.00 | 1.00 | -0.05 | +30.30 |
| query_len | 0.026 | 1.425 | 0 | 0 | 116 | 99.9% | +0.00 | 1.00 | -0.03 | +56.33 |

### A0.3 Thuộc tính dạng category: đuôi domain (TLD)
Cột `tld` có 439 giá trị khác nhau trên train. Giữ 20 giá trị phổ biến nhất, gộp phần còn lại thành `other`; khi đưa vào model, cột này được **one-hot**: mỗi giá trị thành một cột 0/1.

| tld | benign | phishing | n | pct_phishing |
|---|---|---|---|---|
| com | 2,064 | 13,054 | 15,118 | 86.3% |
| gov.vn | 3,952 | 0 | 3,952 | 0.0% |
| xyz | 28 | 2,156 | 2,184 | 98.7% |
| vn | 1,617 | 546 | 2,163 | 25.2% |
| net | 307 | 1,255 | 1,562 | 80.3% |
| vip | 8 | 1,127 | 1,135 | 99.3% |
| top | 14 | 642 | 656 | 97.9% |
| live | 8 | 610 | 618 | 98.7% |
| com.vn | 481 | 137 | 618 | 22.2% |
| club | 3 | 543 | 546 | 99.5% |
| edu.vn | 487 | 8 | 495 | 1.6% |
| org | 165 | 262 | 427 | 61.4% |
| online | 15 | 409 | 424 | 96.5% |
| cc | 25 | 379 | 404 | 93.8% |
| me | 21 | 378 | 399 | 94.7% |
| cn | 29 | 323 | 352 | 91.8% |
| info | 17 | 328 | 345 | 95.1% |
| co | 34 | 224 | 258 | 86.8% |
| io | 70 | 165 | 235 | 70.2% |
| pro | 8 | 196 | 204 | 96.1% |
| other | 1,651 | 3,163 | 4,814 | 65.7% |

- Đuôi gần như chỉ có benign (< 5% phishing): `gov.vn`, `edu.vn`. Đuôi gần như chỉ có phishing (> 95%): `xyz`, `vip`, `top`, `live`, `club`, `online`, `info`, `pro`.
- Lưu ý: `gov.vn` toàn benign vì danh sách benign tinnhiem chủ yếu là website cơ quan nhà nước. Đây vừa là tín hiệu thật (kẻ lừa đảo khó đăng ký `gov.vn`), vừa là đặc điểm của cách thu thập dữ liệu.

Hình: `figures/tld_by_label.png`. Dữ liệu: `class_balance.csv`, `data_description.csv`, `tld_by_label.csv`.

---

## A1. Xếp hạng và chọn feature

**Làm gì:** xếp hạng feature theo **mutual information (MI)** với nhãn: biết giá trị feature thì giảm được bao nhiêu độ bất định về nhãn (0 = feature và nhãn độc lập). MI bắt được cả quan hệ phi tuyến.

Sau đó thử hai cách **chọn feature**: (1) giữ k feature có MI cao nhất, k = 1..21; (2) **L1 / Lasso**: phạt tổng |trọng số| khiến các feature yếu bị đưa trọng số về đúng 0.
**Tại sao:** ít feature hơn thì model đơn giản và dễ giải thích hơn, và cho biết thông tin thật sự nằm ở đâu.

| mi_rank | feature | mutual_info | l1_entry_C |
|---|---|---|---|
| 1 | tld_len | 0.206 | 0.001 |
| 2 | dot_cnt | 0.145 | 0.001 |
| 3 | letter_ratio | 0.123 | 0.00464 |
| 4 | entropy | 0.099 | 0.00215 |
| 5 | digit_ratio | 0.098 | 0.0464 |
| 6 | digit_cnt | 0.097 | 0.001 |
| 7 | special_cnt | 0.083 | 0.0464 |
| 8 | spec_ratio | 0.059 | 0.00464 |
| 9 | subdom_cnt | 0.046 | 0.001 |
| 10 | url_len | 0.046 | 0.0215 |
| 11 | dom_len | 0.045 | 0.00215 |
| 12 | letter_cnt | 0.029 | 0.01 |
| 13 | is_ip | 0.004 | không vào |
| 14 | path_len | 0.002 | 0.00464 |
| 15 | qm_cnt | 0.001 | 0.1 |
| 16 | slash_cnt | 0.000 | 0.00464 |
| 17 | dash_cnt | 0.000 | 0.001 |
| 18 | amp_cnt | 0.000 | không vào |
| 19 | eq_cnt | 0.000 | không vào |
| 20 | under_cnt | 0.000 | 0.01 |
| 21 | query_len | 0.000 | không vào |

`l1_entry_C`: giá trị C nhỏ nhất (phạt mạnh nhất) mà feature vẫn có trọng số khác 0 trên đường L1. C càng nhỏ mà feature vẫn được giữ thì feature càng quan trọng.

**Đọc kết quả:**
- 5 feature có MI cao nhất: `tld_len`, `dot_cnt`, `letter_ratio`, `entropy`, `digit_ratio`. Các feature đếm tham số truy vấn (`query_len`, `eq_cnt`, `amp_cnt`…) có MI ≈ 0 vì gần như mọi URL đều không có tham số.
- **Đường cong top-k:** dùng đủ 21 feature đạt val macro-F1 0.780; tốt nhất 0.783 tại k=15. Chỉ cần **9 feature** đầu là đã cách mức tốt nhất không quá 0.005. Bước nhảy lớn nhất (+0.181 macro-F1) xảy ra ở k=9, khi thêm **`subdom_cnt`**. Đây chính là feature chứa tiền tố `www.` (www được tính là một subdomain), tức dấu vết thu thập dữ liệu đã nói ở `EXPERIMENTS.md` mục 0: phần lớn khả năng phân loại của 21 feature số đến từ nó.
- **Đường L1:** với C=0.0215, model chỉ giữ **12 feature** mà val macro-F1 = 0.782, cách mức tốt nhất của đường L1 (0.783) không quá 0.005. Các feature được giữ: `url_len`, `dom_len`, `tld_len`, `subdom_cnt`, `letter_cnt`, `digit_cnt`, `dot_cnt`, `under_cnt`, `spec_ratio`, `slash_cnt`, `entropy`, `path_len`.

Hình: `figures/feature_selection.png`. Dữ liệu: `feature_ranking.csv`, `feature_selection_curve.csv`, `l1_path.csv`.

---

## A2. PCA (phân tích thành phần chính)

**Làm gì:** PCA tìm các hướng (thành phần chính, PC) mà dữ liệu biến thiên nhiều nhất. Mỗi PC là tổ hợp tuyến tính của 21 feature; trọng số của từng feature trong một PC gọi là **loading**.
**Tại sao:** giảm chiều, khử các feature trùng thông tin, và vẽ dữ liệu 21 chiều lên mặt phẳng 2D.

### A2.1 Vì sao phải chuẩn hóa trước khi làm PCA
| preprocessing | pc1_var | pc2_var | n_for_90pct | n_for_95pct | pc1_top_features |
|---|---|---|---|---|---|
| raw (no scaling) | 81.6% | 9.2% | 2 | 3 | url_len (+0.69), letter_cnt (+0.64), dom_len (+0.31) |
| StandardScaler | 28.6% | 21.4% | 8 | 10 | url_len (+0.38), special_cnt (+0.35), letter_cnt (+0.34) |
| log1p + StandardScaler | 27.4% | 20.8% | 7 | 9 | letter_cnt (+0.39), url_len (+0.39), special_cnt (+0.33) |

Không chuẩn hóa thì PC1 chiếm 81.6% phương sai và bị chi phối bởi url_len (+0.69): PCA chỉ "thấy" feature có đơn vị lớn nhất. Sau `log1p + StandardScaler`, phương sai trải đều hơn (PC1 27.4%) và cần 7 thành phần để giữ 90% thông tin. **Đây là lý do luôn chuẩn hóa trước PCA.**

### A2.2 Các thành phần chính có ý nghĩa gì (loadings)
- **PC1**: `letter_cnt` (+0.39), `url_len` (+0.39), `special_cnt` (+0.33), `dot_cnt` (+0.30)
- **PC2**: `query_len` (+0.41), `eq_cnt` (+0.40), `qm_cnt` (+0.36), `under_cnt` (+0.34)
- **PC3**: `spec_ratio` (+0.42), `letter_ratio` (-0.37), `subdom_cnt` (+0.37), `dot_cnt` (+0.36)

### A2.3 Phương sai lớn có đồng nghĩa với hữu ích cho việc phân loại không?
| component | var_ratio | single_pc_val_auc |
|---|---|---|
| PC1 | 27.4% | 0.584 |
| PC2 | 20.8% | 0.597 |
| PC3 | 15.1% | 0.704 |
| PC4 | 9.8% | 0.640 |
| PC5 | 7.2% | 0.579 |
| PC6 | 5.5% | 0.510 |
| PC7 | 4.5% | 0.507 |
| PC8 | 3.7% | 0.605 |
| PC9 | 1.5% | 0.536 |
| PC10 | 1.2% | 0.509 |

PC phân biệt phishing tốt nhất khi đứng một mình là **PC3** (AUC 0.704), dù nó chỉ chiếm 15.1% phương sai. PCA chọn hướng theo **phương sai**, không theo **nhãn**; hướng biến thiên nhiều nhất không nhất thiết là hướng tách phishing khỏi benign. Điều này giải thích vì sao giảm chiều bằng PCA làm accuracy giảm (RQ3 trong `QUICK_RESULTS.md`).

### A2.4 Lượng thông tin được giữ lại (explained variance)
| Số PC giữ lại | 2 | 5 | 7 (= 1/3 số chiều, ≥ 90%) | 9 (≥ 95%) |
|---|---|---|---|---|
| Phương sai giải thích tích lũy | 48.2% | 80.3% | 90.3% | 95.5% |

### A2.5 Trực quan hóa từng cặp thành phần chính (PC1..PC5)
Hình `figures/pca_pairs.png` vẽ 10 cặp (PC1–PC2, PC1–PC3, …, PC4–PC5), tô màu theo nhãn, kèm % phương sai của mỗi PC trên trục. So sánh với bảng A2.3: cặp nào chứa PC có AUC cao thì hai màu tách nhau rõ hơn.

Hình: `figures/pca_explained_variance.png`, `figures/pca_pairs.png`, `figures/pca_loadings.png`, `figures/pca_2d_label_source.png`. Dữ liệu: `pca_scaling_comparison.csv`, `pca_loadings.csv`, `pca_component_auc.csv`.

---

## A3. LDA (Linear Discriminant Analysis) và so sánh với PCA

**Làm gì:** LDA tìm hướng chiếu sao cho **hai lớp cách xa nhau nhất** so với độ trải rộng bên trong mỗi lớp. Khác PCA, LDA **dùng nhãn**. Với C lớp, LDA cho tối đa C − 1 thành phần, nên ở bài toán 2 lớp chỉ có **1 thành phần**.
**Tại sao:** đề bài yêu cầu ít nhất 2 phương pháp giảm chiều; LDA (có giám sát) so sánh trực tiếp được với PCA (không giám sát).

| Phương pháp | Có dùng nhãn? | Số chiều | Val AUC của 1 thành phần tốt nhất |
|---|---|---|---|
| PCA | Không | 21 → tùy chọn (giữ 90% phương sai cần 7) | 0.704 (PC3) |
| LDA | Có | 21 → 1 | **0.885** |

- Chỉ với **1 chiều**, LDA đạt val AUC 0.885, cao hơn mọi thành phần PCA đứng riêng, vì LDA được tối ưu đúng cho việc tách nhãn. Dùng LDA làm bộ phân loại trực tiếp cho val macro-F1 0.712.
- Feature có trọng số lớn nhất trên trục LDA: `subdom_cnt` (+3.22), `dot_cnt` (-2.89), `digit_ratio` (+2.38), `letter_ratio` (+1.48), `special_cnt` (-1.39). Đứng đầu là `subdom_cnt`, feature chứa tiền tố `www.`: hướng tách nhãn tốt nhất mà LDA tìm được cũng dựa chủ yếu vào dấu vết thu thập này (giống kết luận ở A1).
- Hình `figures/lda_projection.png`: bên trái là phân phối trục LDA theo nhãn, bên phải theo họ nguồn.

Dữ liệu: `lda_coefficients.csv`.

---

## A4. Quan hệ giữa dữ liệu và đầu ra (nhãn)

### A4.1 Tương quan giữa các feature
Ma trận tương quan Pearson giữa 21 feature (sau `log1p + StandardScaler`, hình `figures/feature_correlation.png` bên trái). Các cặp tương quan mạnh nhất:

| feature_a | feature_b | r |
|---|---|---|
| letter_ratio | digit_ratio | -0.96 |
| digit_cnt | digit_ratio | +0.95 |
| url_len | letter_cnt | +0.93 |
| subdom_cnt | dot_cnt | +0.90 |
| special_cnt | dot_cnt | +0.90 |
| digit_cnt | letter_ratio | -0.88 |
| qm_cnt | query_len | +0.88 |
| eq_cnt | query_len | +0.85 |

Nhiều feature mang thông tin trùng nhau (ví dụ độ dài URL và số chữ cái). Đây là lý do PCA gộp được nhiều chiều, và là một giả định bị vi phạm của Naive Bayes (các feature độc lập).

### A4.2 Tương quan tuyến tính của từng feature với nhãn
`r_label`: hệ số tương quan **Pearson** giữa feature (đã chuẩn hóa) và nhãn (0 = benign, 1 = phishing), đo quan hệ **tuyến tính**. `rho_label`: hệ số **Spearman**, tính trên thứ hạng nên ít bị giá trị ngoại lai kéo lệch và bắt được quan hệ đơn điệu (tăng/giảm đều) dù không tuyến tính. Giá trị > 0: feature càng lớn càng nghiêng về phishing. |r| nhỏ không có nghĩa feature vô dụng (so với MI ở A1).

| feature | r_label | rho_label | median_benign | median_phishing | mean_benign | mean_phishing |
|---|---|---|---|---|---|---|
| digit_cnt | +0.38 | +0.39 | 0 | 0 | 0.127 | 1.338 |
| tld_len | -0.35 | -0.24 | 4 | 3 | 4.255 | 3.105 |
| digit_ratio | +0.34 | +0.38 | 0 | 0 | 0.010 | 0.101 |
| letter_ratio | -0.30 | -0.26 | 0.879 | 0.833 | 0.874 | 0.787 |
| letter_cnt | -0.21 | -0.20 | 14 | 12 | 15.421 | 12.423 |
| dot_cnt | -0.20 | -0.14 | 2 | 2 | 1.950 | 1.529 |
| special_cnt | -0.14 | -0.11 | 2 | 2 | 2.043 | 1.687 |
| url_len | -0.12 | -0.10 | 16 | 14 | 17.591 | 15.447 |
| dom_len | -0.08 | -0.13 | 14 | 12 | 13.557 | 12.900 |
| subdom_cnt | +0.08 | +0.09 | 0 | 1 | 0.459 | 0.516 |
| dash_cnt | +0.06 | +0.06 | 0 | 0 | 0.089 | 0.141 |
| spec_ratio | -0.05 | -0.06 | 0.118 | 0.111 | 0.116 | 0.112 |
| slash_cnt | +0.03 | +0.04 | 0 | 0 | 0.003 | 0.013 |
| path_len | +0.03 | +0.03 | 0 | 0 | 0.012 | 0.086 |
| qm_cnt | +0.02 | +0.02 | 0 | 0 | 0.000 | 0.001 |
| eq_cnt | +0.02 | +0.02 | 0 | 0 | 0.000 | 0.002 |
| query_len | +0.02 | +0.02 | 0 | 0 | 0.000 | 0.037 |
| under_cnt | +0.01 | +0.01 | 0 | 0 | 0.000 | 0.001 |
| entropy | +0.01 | -0.02 | 3.32 | 3.28 | 3.275 | 3.281 |
| amp_cnt | +0.01 | +0.01 | 0 | 0 | 0.000 | 0.000 |
| is_ip | +0.00 | +0.00 | 0 | 0 | 0.000 | 0.000 |

- Tương quan tuyến tính mạnh nhất: `digit_cnt` (+0.38), `tld_len` (-0.35), `digit_ratio` (+0.34), `letter_ratio` (-0.30). Không feature nào có |r| vượt 0.38: **không một feature đơn lẻ nào tách được hai lớp**, cần kết hợp nhiều feature.
- `subdom_cnt` rất quan trọng ở A1 nhưng r chỉ +0.08: quan hệ của nó với nhãn **không tuyến tính** (đúng 1 subdomain, đa số là `www.`, thì nghiêng mạnh về phishing; từ 2 subdomain trở lên lại nghiêng về benign). Tương quan tuyến tính không bắt được kiểu quan hệ này, còn MI thì bắt được.
- Phân phối theo nhãn của 8 feature chính: `figures/features_by_label.png`.

### A4.3 Thống kê các thành phần chính (PCA) và trục LDA, quan hệ với nhãn
Mỗi thành phần là một "chiều dữ liệu chính" mới. Thống kê trên train (`var_share`: tỷ lệ phương sai của 21 feature chuẩn hóa mà thành phần giữ được; `r_label` / `rho_label`: tương quan Pearson / Spearman với nhãn trên train; `single_train_auc` / `single_val_auc`: AUC khi chỉ dùng thành phần đó để xếp hạng URL, trên train / val):

| component | var_share | mean | std | min | max | skew | kurtosis | mean_benign | mean_phishing | r_label | rho_label | single_train_auc | single_val_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PC1 | 27.4% | +0.00 | 2.34 | -7.3 | +45.8 | +1.5 | 21 | +0.76 | -0.32 | -0.21 | -0.19 | 0.622 | 0.584 |
| PC2 | 20.8% | -0.00 | 2.04 | -2.0 | +121.1 | +35.3 | 1823 | -0.50 | +0.21 | +0.16 | +0.35 | 0.718 | 0.597 |
| PC3 | 15.1% | +0.00 | 1.74 | -29.1 | +6.0 | -0.7 | 10 | -0.28 | +0.12 | +0.10 | +0.09 | 0.559 | 0.704 |
| PC4 | 9.8% | +0.00 | 1.40 | -12.5 | +8.3 | -0.1 | 1 | -0.53 | +0.22 | +0.24 | +0.25 | 0.660 | 0.640 |
| PC5 | 7.2% | -0.00 | 1.20 | -30.7 | +30.7 | +9.0 | 251 | -0.15 | +0.06 | +0.08 | +0.06 | 0.540 | 0.579 |
| LDA1 | 0.3% | -0.00 | 1.40 | -6.5 | +4.4 | -1.1 | 1 | -1.50 | +0.64 | +0.70 | +0.67 | 0.926 | 0.885 |

Đọc bảng:
- Các PC có trung bình 0 (do chuẩn hóa) và độ lệch chuẩn giảm dần (PC1 giữ nhiều phương sai nhất). Độ lệch (skew) và độ nhọn (kurtosis) lớn cho thấy phân phối rất lệch, có đuôi dài: vài URL bất thường nằm rất xa phần còn lại.
- Trong PC1..PC5, thành phần liên quan tới nhãn nhiều nhất **trên train** là **PC2** (AUC 0.72, Spearman |ρ| lớn nhất 0.35 ở PC2); **trên val** là **PC3** (AUC 0.70). Không phải PC1 trong cả hai trường hợp. Mọi PC đều chỉ có tương quan **yếu** với nhãn (|r| ≤ 0.24, |ρ| ≤ 0.35). PC hữu ích nhất thay đổi giữa train và val: val được thu thập ở giai đoạn sau, nên các hướng biến thiên lớn của dữ liệu không gắn ổn định với nhãn.
- Trục LDA có |r| = **0.70** và |ρ| = 0.67, cao hơn hẳn mọi PC: LDA được tối ưu để tách nhãn nên có **tương quan tuyến tính rõ rệt** với đầu ra. Đổi lại, trục LDA chỉ giữ 0.3% phương sai của dữ liệu: **giữ phương sai (PCA) và tách nhãn (LDA) là hai mục tiêu khác nhau**.
- Hình `figures/components_vs_label.png`: phân phối PC1..PC5 và trục LDA theo nhãn. Hai màu chồng lên nhau càng ít thì thành phần đó càng có quan hệ với nhãn.

Dữ liệu: `feature_correlation.csv`, `feature_label_correlation.csv`, `component_statistics.csv`.

---

## A5. Phân cụm (K-Means, GMM)

**Làm gì:** gom URL thành k nhóm mà **không dùng nhãn**, với k = 2..10, bằng hai thuật toán:
- **K-Means:** mỗi cụm có một tâm; mỗi URL thuộc về tâm gần nhất. Lặp lại cho tới khi tâm không đổi.
- **GMM (Gaussian Mixture Model):** mỗi cụm là một phân phối chuẩn nhiều chiều (hình elip, ma trận hiệp phương sai đầy đủ); mỗi URL có xác suất thuộc từng cụm.

Cách chọn k (không cần nhãn):
- **Elbow:** inertia (tổng bình phương khoảng cách tới tâm) giảm khi k tăng; chọn chỗ đường cong "gãy khúc".
- **Silhouette** (−1..1, càng cao càng tốt): mỗi điểm gần cụm của mình hơn cụm khác bao nhiêu. Tính trên 5,000 URL lấy mẫu.
- **Davies–Bouldin** (càng thấp càng tốt), **Calinski–Harabasz** (càng cao càng tốt).
- **BIC** cho GMM (càng thấp càng tốt): cân bằng giữa độ khớp dữ liệu và số tham số.

Cách đối chiếu với nhãn (chỉ để đánh giá, không dùng khi phân cụm): **ARI** (Adjusted Rand Index, 0 = như ngẫu nhiên, 1 = khớp hoàn toàn) và **NMI** (Normalized Mutual Information, 0..1). Đối chiếu với **cả nhãn lẫn họ nguồn** dữ liệu.

### A5.1 Chọn k
| k | inertia | silhouette | davies_bouldin | calinski_harabasz | ari_label | ari_source | nmi_label | nmi_source |
|---|---|---|---|---|---|---|---|---|
| 2 | 609,061 | 0.255 | 1.612 | 7,824 | 0.022 | 0.060 | 0.010 | 0.095 |
| 3 | 499,260 | 0.267 | 1.312 | 8,831 | 0.001 | 0.047 | 0.001 | 0.097 |
| 4 | 413,703 | 0.298 | 1.134 | 9,648 | 0.008 | 0.035 | 0.068 | 0.142 |
| 5 | 357,694 | 0.300 | 0.906 | 9,814 | 0.008 | 0.035 | 0.068 | 0.142 |
| 6 | 310,286 | 0.303 | 0.880 | 10,178 | 0.007 | 0.039 | 0.068 | 0.152 |
| 7 | 273,272 | 0.272 | 0.945 | 10,463 | 0.024 | 0.059 | 0.064 | 0.149 |
| 8 | 244,831 | 0.286 | 1.015 | 10,623 | 0.027 | 0.061 | 0.062 | 0.136 |
| 9 | 223,344 | 0.291 | 1.018 | 10,632 | 0.022 | 0.046 | 0.083 | 0.161 |
| 10 | 199,156 | 0.325 | 0.961 | 11,097 | 0.073 | 0.104 | 0.159 | 0.237 |

GMM (ma trận hiệp phương sai đầy đủ):

| k | bic | silhouette | ari_label | ari_source |
|---|---|---|---|---|
| 2 | -1,945,338 | 0.435 | -0.015 | 0.009 |
| 3 | -2,254,189 | 0.216 | 0.193 | 0.225 |
| 4 | -3,029,210 | 0.267 | 0.071 | 0.112 |
| 5 | -2,696,732 | 0.227 | 0.178 | 0.225 |
| 6 | -3,308,451 | 0.225 | 0.098 | 0.141 |
| 7 | -3,271,383 | 0.261 | 0.136 | 0.185 |
| 8 | -3,445,230 | 0.268 | 0.025 | 0.056 |
| 9 | -3,404,620 | 0.275 | 0.095 | 0.124 |
| 10 | -3,595,337 | 0.275 | 0.056 | 0.088 |

- Silhouette cao nhất ở **k=10** (0.325); GMM có BIC thấp nhất ở **k=10**.
- **Cụm khớp với nguồn nhiều hơn khớp với nhãn ở 9/9 giá trị k** (ARI vs nguồn so với ARI vs nhãn, K-Means). Cấu trúc tự nhiên của dữ liệu chủ yếu phản ánh **URL đến từ danh sách nào**. Đây là cùng hiện tượng phụ thuộc nguồn đo được ở `EXPERIMENTS.md`.

### A5.2 Hồ sơ từng cụm (K-Means, k=6)
k được chọn là k có silhouette cao nhất trong khoảng 4..8, đủ chi tiết để diễn giải. Cột "Mô tả tự động" được sinh từ trung vị và tỷ lệ của cụm so với toàn bộ train.

| Cụm | Số URL (tỷ lệ) | % phishing | Nguồn chính (tỷ lệ) | `www.` | .vn | Mô tả tự động |
|---|---|---|---|---|---|---|
| 1 | 15,380 (41.7%) | 63.9% | chongluadao (59.1%) | 52.8% | 35.6% | có `www.`, chỉ domain |
| 0 | 13,241 (35.9%) | 61.5% | chongluadao (52.8%) | 0.1% | 12.8% | không `www.`, chỉ domain |
| 3 | 8,154 (22.1%) | 95.7% | chongluadao (92.5%) | 46.1% | 1.7% | không phải .vn, chỉ domain, nhiều chữ số |
| 2 | 102 (0.3%) | 92.2% | openphish (83.3%) | 6.9% | 4.9% | không `www.`, không phải .vn, có đường dẫn, URL dài |
| 5 | 27 (0.1%) | 100.0% | openphish (100.0%) | 29.6% | 0.0% | không phải .vn, chỉ domain, có tham số truy vấn, nhiều chữ số, nhiều dấu gạch ngang, URL dài |
| 4 | 5 (0.0%) | 100.0% | openphish (100.0%) | 100.0% | 0.0% | có `www.`, không phải .vn, có đường dẫn, có tham số truy vấn, nhiều chữ số, nhiều dấu gạch ngang, URL dài |

- Hai cụm lớn nhất (cụm 1 và 0, cộng lại 77.5% dữ liệu) khác nhau rõ nhất ở **tỷ lệ `www.`** (52.8% so với 0.1%). Khi không có nhãn, K-Means vẫn tự tìm ra đúng dấu vết thu thập mà `EXPERIMENTS.md` mục 0 đã chỉ ra.
- Trong 3 cụm chiếm ≥ 1% dữ liệu: **1 cụm gần như thuần một nhãn** (>95% hoặc <5% phishing), **1 cụm có hơn 80% URL từ cùng một họ nguồn**. Ngoài ra có 3 cụm tí hon (134 URL, chủ yếu từ openphish): K-Means tách riêng các URL ngoại lai này; xem cột mô tả trong bảng.
- Trung vị chi tiết từng feature theo cụm: `cluster_profiles.csv`.

### A5.3 Trực quan hóa cụm
Hình `figures/cluster_scatter.png` vẽ train lên mặt phẳng PC1–PC2: **màu = cụm** (K-Means bên trái, GMM bên phải, cùng k=6), **hình dạng điểm = nhãn** (tròn = benign, chữ x = phishing). Trong cùng một màu có cả hai hình dạng: cụm không trùng với nhãn, đúng như ARI thấp ở A5.1.

Hình: `figures/clustering_selection.png`, `figures/cluster_profiles.png`, `figures/cluster_scatter.png`. Dữ liệu: `clustering_selection.csv`, `cluster_profiles.csv`.

---

## Liên hệ với các phần khác
- Ảnh hưởng của PCA, undersampling và cụm K-Means làm feature lên Logistic Regression (val/test/Hassan, kèm kiểm định): `EXPERIMENTS.md` mục 1d.
- Logistic Regression và Gaussian Naive Bayes trên dữ liệu gốc, PCA và LDA: `MODELS.md`.
