# Phát hiện URL lừa đảo (Phishing) bằng Học máy trên bộ dữ liệu PhishVN

**Học phần:** Học máy (MAT3533) — Học kỳ 1, Năm học 2026–2027  
**Trường:** Trường Đại học Khoa học Tự nhiên, Đại học Quốc gia Hà Nội (VNU-HUS)  
**Nhóm:** Nhóm 15 (Nhóm 2 — Bài toán phân loại)  
**Báo cáo giữa kỳ:** [`report/BuiNgocKim_15_report.pdf`](report/BuiNgocKim_15_report.pdf)

---

## 1. Thông tin thành viên và phân công công việc

| STT | Họ và tên | Mã sinh viên | Vai trò |
|---|---|---|---|
| 1 | Bùi Ngọc Kim | 25000252 | Trưởng nhóm |
| 2 | Giáp Ngọc Hưng | 24002022 | Thành viên |
| 3 | Phan Mạnh Khởi | 24002033 | Thành viên |

### Phân công chi tiết

**Bùi Ngọc Kim — Xây dựng mô hình phân loại và đánh giá kết quả**
- Xây dựng và huấn luyện mô hình Logistic Regression và Gaussian Naive Bayes.
- Lựa chọn siêu tham số và thiết lập các cấu hình thực nghiệm.
- Đánh giá, so sánh hiệu năng phân loại trên dữ liệu gốc và dữ liệu giảm chiều.
- Phân tích lỗi dự đoán và thiên lệch dữ liệu (Data Bias).
- Kiểm chứng Overfitting, Distribution Shift và độ ổn định của mô hình với ba tỷ lệ chia dữ liệu (`4:1`, `7:3`, `6:4`).
- Tổng hợp kết quả, đánh giá hạn chế và đề xuất hướng phát triển.

**Giáp Ngọc Hưng — Phân tích và tiền xử lý dữ liệu**
- Giới thiệu bài toán phát hiện URL lừa đảo và bộ dữ liệu PhishVN.
- Trích xuất đặc trưng URL và mã hóa One-hot.
- Phân tích tương quan giữa các đặc trưng và nhãn.
- Lựa chọn đặc trưng bằng Mutual Information và L1 Regularization.
- Thực nghiệm, so sánh và lựa chọn phương pháp tiền xử lý dữ liệu.

**Phan Mạnh Khởi — Giảm chiều và phân cụm dữ liệu**
- Nghiên cứu và triển khai hai phương pháp giảm chiều PCA và LDA.
- Phân tích, trực quan hóa và so sánh kết quả giảm chiều.
- Triển khai hai thuật toán phân cụm K-Means và Gaussian Mixture Model (GMM).
- Lựa chọn số cụm bằng Elbow Method.
- Đánh giá chất lượng phân cụm bằng ARI, NMI và phân tích cấu trúc dữ liệu.

---

## 2. Dữ liệu và hướng dẫn tải

Dự án sử dụng duy nhất bộ dữ liệu **PhishVN v3.1.0** (giấy phép CC BY 4.0, 53.116 URL Việt Nam đã gán nhãn: 36.706 phishing, 16.410 hợp lệ; chia sẵn theo thời gian và nhóm tên miền thành train / validation / test):

- **Liên kết tải dữ liệu (Mendeley Data):** https://doi.org/10.17632/b97hxbxtpd.4
- **Hướng dẫn chuẩn bị:**
  1. Tải bản phát hành PhishVN v3.1.0 (open tier) từ liên kết trên.
  2. Giải nén vào thư mục `data/phishvn/` sao cho có đủ hai tệp CSV:
     - `data/phishvn/data/vn_compphish.csv` (URL, 21 thuộc tính số, `label`, `split`, `tier`)
     - `data/phishvn/data/dataset_url.csv` (URL và metadata `source`, `scenario` dùng để phân tích, không đưa vào mô hình)
  3. (Tùy chọn) Kiểm tra mã băm tệp bằng `data/phishvn/MANIFEST.txt`.

*(Dữ liệu gốc ~66 MB không lưu trong kho git; chương trình tự kiểm tra sự tồn tại của hai tệp CSV trước khi chạy.)*

---

## 3. Tổ chức thư mục

```text
machine-learning-hus/
├── README.md                     # Giới thiệu dự án, thành viên, hướng dẫn cài đặt và chạy
├── pyproject.toml                # Khai báo thư viện (ghim phiên bản) và cấu hình pytest/ruff
├── src/phishing_ml/
│   ├── cli.py                    # Giao diện dòng lệnh: run, analysis, models, experiments
│   ├── pipeline.py               # Đọc dữ liệu, kiểm tra dữ liệu và điều phối pipeline
│   ├── features.py               # Trích xuất 21 thuộc tính số từ chuỗi URL
│   ├── transformers.py           # Biến đổi tùy biến (lọc thuộc tính gần hằng số, K-Means, undersampling)
│   ├── analysis.py               # Thống kê mô tả, tương quan, chọn thuộc tính, PCA, LDA, K-Means, GMM
│   ├── models.py                 # Logistic Regression vs Gaussian Naive Bayes, 3 tỷ lệ chia, kiểm chứng tiền xử lý
│   ├── experiments.py            # Thí nghiệm bổ sung (các phương án tiền xử lý khác, leave-one-source-out)
│   └── evaluate.py               # Độ đo đánh giá và khoảng tin cậy thống kê
├── tests/                        # Kiểm thử tự động (pytest)
├── data/phishvn/data/            # Nơi đặt 2 tệp CSV tải từ Mendeley Data
├── outputs/                      # Kết quả chạy tự động (DATA_ANALYSIS.md, MODELS.md, CSV, figures/)
└── report/                       # Mã nguồn LaTeX (main.tex, ref.bib, figures/) và báo cáo PDF
```

---

## 4. Cài đặt và kịch bản thực nghiệm

Yêu cầu **Python ≥ 3.11** (chạy trên CPU).

### Cài đặt môi trường
```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -e ".[dev]"
```

### Chạy thực nghiệm
Mọi thí nghiệm cố định `random_state = 42` để đảm bảo tái lập. Kết quả ghi vào thư mục `outputs/`.

```bash
# 1. Phân tích dữ liệu, chọn đặc trưng, PCA, LDA và phân cụm K-Means/GMM (~2 phút)
python -m phishing_ml.cli analysis

# 2. Mô hình Logistic Regression vs Gaussian NB, 3 tỷ lệ chia, kiểm chứng tiền xử lý và bỏ www. (~1–2 phút)
python -m phishing_ml.cli models

# 3. Chạy toàn bộ pipeline (gồm cả các thí nghiệm bổ sung, ~8 phút)
python -m phishing_ml.cli run

# 4. Kiểm thử tự động
pytest -q
```

---

## 5. Tóm tắt kết quả chính (Giữa kỳ)

- **Giảm chiều (trên 21 thuộc tính số):** PCA cần 7 thành phần để giữ 90.3% phương sai (thành phần tốt nhất đạt val macro-F1 `0.62`); LDA nén còn 1 trục (0.3% phương sai) nhưng đạt val macro-F1 `0.77`.
- **Phân cụm (k = 6):** K-Means đạt ARI `0.06`, GMM đạt ARI `0.19` — các cụm phản ánh nguồn thu thập nhiều hơn nhãn phishing/hợp lệ.
- **Phân loại (macro-F1):**

| Đầu vào (số chiều LR / NB) | Validation LR | Validation NB | Test LR | Test NB |
|---|---:|---:|---:|---:|
| 21 thuộc tính số (21 / 13) | 0.780 | 0.539 | 0.899 | 0.678 |
| Thêm one-hot đuôi tên miền (42 / 34) | **0.796** | 0.610 | **0.910** | 0.789 |
| Nén bằng PCA (14 / 14) | 0.616 | 0.629 | 0.798 | 0.837 |
| Nén bằng LDA (1 / 1) | 0.786 | **0.785** | 0.908 | **0.907** |

- **Kiểm tra overfit & độ ổn định:** Khi chia ngẫu nhiên theo nhóm domain với ba tỷ lệ `4:1`, `7:3`, `6:4` (5 seed), điểm Logistic Regression ổn định quanh `0.866–0.870` (val) và `0.909–0.910` (test), hiệu train−val biến mất (`-0.024` đến `+0.005`), cho thấy chênh lệch ở phép chia gốc đến từ thay đổi phân bố theo thời gian chứ không phải overfit.
- **Thiên lệch tiền tố `www.`:** Bỏ `www.` khỏi mọi URL làm Logistic Regression giảm từ `0.796` xuống `0.759` trên validation (`0.910` xuống `0.902` trên test).
