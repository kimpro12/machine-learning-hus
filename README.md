# Phát hiện URL phishing bằng Học máy (dataset PhishVN)

Đồ án môn Học máy. Câu hỏi của đồ án: **chỉ nhìn vào chuỗi URL, máy có đoán được một đường link là lừa đảo (phishing) hay không?**

README chia hai phần theo hai mốc nộp bài:
- **Phần I. Giữa kì** (đã xong): mô tả và tiền xử lý dữ liệu, giảm chiều (PCA, LDA), trực quan hóa, phân cụm (K-Means, GMM), và hai mô hình phân loại: **Logistic Regression** và **Gaussian Naive Bayes**.
- **Phần II. Cuối kì** (sẽ bổ sung).

README viết cho người **chưa biết gì về repo**. Đọc từ trên xuống, bạn sẽ hiểu dữ liệu trông thế nào, mỗi bước xử lý làm gì và tại sao, model hoạt động ra sao, và nên tin con số nào. Ba URL ví dụ ở mục 2.5 được dùng lại ở mọi bước.

> ⚠️ Đây là bài tập nghiên cứu, **không phải công cụ chặn phishing để dùng thật**. Model chỉ được đánh giá trên PhishVN, chưa được kiểm chứng ngoài đời thực.
>
> 💡 Các khối **"❓ Thầy có thể hỏi"** trong README là những câu hỏi kiểm tra hiểu sâu, kèm lời giải thích hoặc chứng minh. Danh sách đầy đủ ở [mục 10](#10-câu-hỏi-có-thể-bị-hỏi-khi-thuyết-trình).

---

## Mục lục

**[Phần I. Giữa kì](#phần-i-giữa-kì)**
1. [Bài toán](#1-bài-toán)
2. [Dữ liệu](#2-dữ-liệu)
3. [Tiền xử lý dữ liệu](#3-tiền-xử-lý-dữ-liệu-từng-bước)
4. [Phân tích và trực quan hóa dữ liệu](#4-phân-tích-và-trực-quan-hóa-dữ-liệu)
5. [Phân cụm dữ liệu](#5-phân-cụm-dữ-liệu-k-means-gmm)
6. [Hai mô hình: Logistic Regression và Gaussian Naive Bayes](#6-hai-mô-hình-logistic-regression-và-gaussian-naive-bayes)
7. [Đánh giá thế nào cho đúng](#7-đánh-giá-thế-nào-cho-đúng)
8. [Kết quả giữa kì](#8-kết-quả-giữa-kì)
9. [Đối chiếu với yêu cầu giữa kì](#9-đối-chiếu-với-yêu-cầu-giữa-kì)
10. [Câu hỏi có thể bị hỏi khi thuyết trình](#10-câu-hỏi-có-thể-bị-hỏi-khi-thuyết-trình)

**[Phần II. Cuối kì](#phần-ii-cuối-kì)**

**Thông tin chung**
- [Phụ lục A. Các thí nghiệm làm thêm](#phụ-lục-a-các-thí-nghiệm-làm-thêm)
- [Cấu trúc repo và bản đồ code](#cấu-trúc-repo-và-bản-đồ-code)
- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [Đọc tiếp ở đâu](#đọc-tiếp-ở-đâu)
- [Câu hỏi thường gặp](#câu-hỏi-thường-gặp)
- [Nguồn dữ liệu](#nguồn-dữ-liệu)

---

# Phần I. Giữa kì

## 1. Bài toán

**Phishing** là trang web giả mạo (ngân hàng, cơ quan nhà nước, sàn thương mại…) dụ người dùng nhập mật khẩu, mã OTP hoặc chuyển tiền. Kẻ gian thường gửi link qua SMS, Zalo hay Facebook.

Đồ án coi đây là bài toán **phân loại nhị phân**:

| | |
|---|---|
| **Đầu vào** | Một chuỗi URL, ví dụ `https://www.abcbank-xacthuc.com/dang-nhap?id=12345` |
| **Đầu ra** | `1` = phishing, `0` = benign (an toàn) |
| **Cách làm** | Biến URL thành một dãy số (feature), rồi cho model học từ hàng chục nghìn URL đã gán nhãn |

Tại sao chỉ dùng URL mà không mở trang web ra xem? Vì URL có sẵn ngay lập tức, không cần truy cập trang lừa đảo (vừa nguy hiểm vừa chậm), và trang phishing thường bị gỡ chỉ sau vài giờ.

Lộ trình phần giữa kì:

```text
Dữ liệu (2) ──► Tiền xử lý (3) ──► Phân tích, trực quan hóa, giảm chiều (4) ──► Phân cụm (5)
            ──► 2 mô hình (6) ──► Đánh giá (7) ──► Kết quả (8)
```

---

## 2. Dữ liệu

### 2.1 PhishVN là gì
**PhishVN v3.1.0** là bộ URL phishing của Việt Nam, công bố trên Mendeley ([DOI `10.17632/b97hxbxtpd.4`](https://doi.org/10.17632/b97hxbxtpd.4), giấy phép CC BY 4.0). Đây là dataset đã đăng ký cho đồ án.

| | Số lượng |
|---|---|
| Tổng số URL | **53,116** |
| Phishing (`label=1`) | 36,706 (69%) |
| Benign (`label=0`) | 16,410 (31%) |
| Giá trị bị thiếu trong 21 feature | 0 |

Dữ liệu **lệch lớp**: phishing nhiều gấp đôi benign. Điều này ảnh hưởng tới việc chọn metric (mục 7.2).

### 2.2 URL đến từ đâu (rất quan trọng, sẽ quay lại nhiều lần)

| Nguồn | Là gì | Nhãn | Số URL |
|---|---|---|---|
| `tinnhiemmang` | Danh sách đen của Cục An toàn thông tin (NCSC) | phishing | 2,587 |
| `chongluadao` | Danh sách đen do cộng đồng ChongLuaDao báo cáo | phishing | 33,823 |
| `openphish` | Feed phishing quốc tế | phishing | 296 |
| `tinnhiem_org`, `tinnhiem_web` | Danh sách tổ chức, website được NCSC xác nhận tin cậy | benign | ≈7,900 |
| `tranco`, `tranco_vn` | Các website phổ biến nhất thế giới / ở Việt Nam (bảng xếp hạng Tranco) | benign | ≈8,500 |

Để ý: **mỗi nguồn chỉ chứa đúng một loại nhãn**. Nếu model học được "URL này trông giống nguồn nào", nó sẽ đoán đúng nhãn mà không cần hiểu phishing là gì. Đây là cái bẫy chính của dataset; mục 3.8 và 5 sẽ cho thấy nó.

### 2.3 Độ tin cậy của nhãn (tier)
Mỗi URL có một mức tin cậy:
- **gold** (9,593) và **silver** (9,404): đã được NCSC xác nhận, hoặc là benign từ danh sách tuyển chọn.
- **bronze** (34,119): toàn bộ là phishing do cộng đồng báo cáo (chongluadao, openphish), chưa được xác minh.

Tác giả dataset kiểm tra lại bằng tay và ước tính khoảng **12% URL phishing có thể bị gán nhãn sai** (chủ yếu ở bronze), và 4% URL benign đáng ngờ. Phần giữa kì dùng **toàn bộ dữ liệu** (mọi tier).

### 2.4 Hai file dữ liệu, các cột và cách chia
Bản phát hành có hai file CSV quan trọng (đặt trong `data/phishvn/data/`):

| File | Nội dung | Dùng để |
|---|---|---|
| `vn_compphish.csv` | URL + **21 feature số** đã tính sẵn + `is_https` + `label` + `split` + `tier` | Train model |
| `dataset_url.csv` | URL + metadata: `source`, `scenario` (giả mạo ngân hàng, cơ quan nhà nước…), ngày thu thập, … | Phân tích theo nguồn. **Không đưa vào model** |

Dữ liệu đã được tác giả **chia sẵn** thành train / val / test (cột `split`):

| Split | Phishing | Benign | Tổng | Dùng để |
|---|---|---|---|---|
| train | 25,905 | 11,004 | 36,909 | Học tham số model |
| val | 5,705 | 1,561 | 7,266 | Chọn model và siêu tham số |
| test | 5,096 | 3,845 | 8,941 | Chấm điểm cuối cùng |

Cách chia này có hai tính chất quan trọng:
- **Chia theo nhóm domain.** Mọi URL cùng một domain (ví dụ `abc.com/a` và `abc.com/b`) nằm chung một split. Nếu không, model chỉ cần nhớ tên domain là đoán đúng trên test.
- **Chia theo thời gian.** Train là phishing cũ nhất, test là phishing mới nhất. Điều này mô phỏng thực tế: model học từ quá khứ và phải đoán các chiêu lừa mới.

Đề bài yêu cầu thử thêm các tỷ lệ train:val 4:1, 7:3, 6:4. Cách làm ở mục 7.3, kết quả ở mục 8.4.

### 2.5 Bộ ví dụ dùng xuyên suốt README
Ba ví dụ sau xuất hiện ở mọi bước. Các con số đi kèm được tính bằng chính code trong repo.

| Ký hiệu | URL | Thực tế |
|---|---|---|
| **A** | `https://www.abcbank-xacthuc.com/dang-nhap?id=12345` | Phishing (giả lập: domain lạ giả mạo ngân hàng, có trang "đăng nhập") |
| **B** | `https://dichvucong.gov.vn/p/home/dvc-trang-chu.html` | Benign (Cổng dịch vụ công quốc gia) |
| **C** | `https://www.shopee.vn` và `https://shopee.vn` | Benign (cùng một trang thật, có và không có `www.`) |

### 2.6 Thống kê mô tả
**Số mẫu và tỷ lệ nhãn theo từng tập:**

| Tập | Benign | Phishing | Tổng | % phishing |
|---|---|---|---|---|
| train | 11,004 | 25,905 | 36,909 | 70.2% |
| val | 1,561 | 5,705 | 7,266 | 78.5% |
| test | 3,845 | 5,096 | 8,941 | 57.0% |

Tỷ lệ phishing khác nhau giữa ba tập vì dữ liệu được chia **theo thời gian**: nguồn dữ liệu và kiểu lừa đảo thay đổi theo từng giai đoạn.

**Thống kê một số feature trên train**, trước và sau chuẩn hóa `log1p` + `StandardScaler` (mục 3.7). Ý nghĩa từng feature ở mục 3.3; bảng đủ 21 feature ở `outputs/DATA_ANALYSIS.md` mục A0.2.

| Feature | Trung bình | Độ lệch chuẩn | Min | Trung vị | Max | % bằng 0 | Min / max sau chuẩn hóa |
|---|---|---|---|---|---|---|---|
| `url_len` | 16.09 | 6.79 | 4 | 15 | 184 | 0% | −3.4 / +7.1 |
| `digit_cnt` | 0.98 | 1.84 | 0 | 0 | 62 | 66% | −0.7 / +5.8 |
| `subdom_cnt` | 0.50 | 0.56 | 0 | 0 | 6 | 53% | −0.9 / +4.4 |
| `query_len` | 0.03 | 1.42 | 0 | 0 | 116 | 99.9% | −0.0 / +56.3 |
| `entropy` | 3.28 | 0.34 | 1.46 | 3.31 | 5.11 | 0% | −6.8 / +4.4 |

Đọc bảng:
- Đa số URL chỉ là domain trần, rất ngắn (trung vị 15 ký tự).
- Nhiều feature đếm gần như luôn bằng 0. Ví dụ `query_len` bằng 0 ở 99.9% URL, nhưng vẫn có URL dài tới 116 ký tự tham số: sau chuẩn hóa, giá trị đó cách trung bình tới 56 độ lệch chuẩn. Những feature "gần như hằng số" này gây rắc rối lớn cho Gaussian Naive Bayes (mục 6.3).

Thống kê cho thuộc tính dạng category (đuôi domain) ở mục 3.5.

---

## 3. Tiền xử lý dữ liệu (từng bước)

Luồng xử lý của phần giữa kì:

```text
URL thô ──► kiểm tra dữ liệu ──► bỏ "http(s)://" ──┬─► 21 feature số ──► điền thiếu ──► log1p ──► StandardScaler ──┐
                                                   └─► đuôi domain ──► one-hot (20 đuôi + "khác") ─────────────────┴─► (PCA / LDA) ──► model
```

Mỗi bước dưới đây trả lời ba câu: **làm gì**, **tại sao**, và **ví dụ**.

> **Quy tắc "chỉ fit trên train":** mọi con số mà bước xử lý cần học (median, trung bình, độ lệch chuẩn, danh sách đuôi domain, trục PCA/LDA) đều **chỉ được tính trên tập train**, rồi áp nguyên cho val và test. Nếu tính trên toàn bộ dữ liệu, thông tin của test đã lọt vào lúc huấn luyện. Repo bọc mọi bước và model trong một `sklearn.Pipeline` để quy tắc này luôn được giữ, và có test tự động kiểm tra (`tests/`).

### 3.1 Kiểm tra dữ liệu (audit)
- **Làm gì:** đếm URL trùng lặp, kiểm tra không domain nào xuất hiện ở hai split, kiểm tra giá trị thiếu, so sánh từng cột giữa hai nhãn.
- **Tại sao:** nếu cùng một URL nằm ở cả train lẫn test, model "nhìn thấy đáp án" và điểm số bị thổi phồng.
- **Kết quả:** 0 URL trùng, 0 domain trùng giữa các split, 0 giá trị thiếu. Có một cột bất thường là `is_https` (bước 3.2).
- Code: `run_audit()` trong `pipeline.py`. Kết quả: `outputs/feature_audit.csv`.

### 3.2 Bỏ scheme `http://` / `https://` và loại cột `is_https`
- **Làm gì:** mọi feature được tính trên URL **đã bỏ phần `http://` hoặc `https://`**. Cột `is_https` (URL có dùng https không) bị loại khỏi model.
- **Tại sao:** nghe thì có vẻ "có https = an toàn hơn", nhưng trong dataset này https chỉ phản ánh **cách thu thập dữ liệu**. 12.3% URL benign có ghi https, trong khi phishing chỉ 0.55%, do các nguồn lưu URL theo cách khác nhau. Nếu giữ lại, model sẽ học "có https = benign". Quy tắc đó sai ngoài đời: hầu hết trang phishing hiện nay đều dùng https. Tác giả dataset cũng khuyến nghị bỏ cột này.
- **Ví dụ:** A `https://www.abcbank-xacthuc.com/dang-nhap?id=12345` → `www.abcbank-xacthuc.com/dang-nhap?id=12345`

> Thuật ngữ: một feature chỉ phản ánh *cách dữ liệu được thu thập* chứ không phản ánh bản chất phishing gọi là **collection artefact** (dấu vết thu thập). Model học từ nó sẽ rất giỏi trên dataset nhưng thất bại ngoài đời.

### 3.3 Trích 21 feature số từ URL
- **Làm gì:** máy không đọc được chữ, nên mỗi URL được biến thành 21 con số mô tả "hình dạng" của nó.
- **Tại sao:** URL phishing thường có dấu hiệu nhận ra được: domain dài và lạ, nhiều dấu gạch ngang, nhiều chữ số, có tham số truy vấn, cố nhét tên thương hiệu vào subdomain…
- Code: `phishvn_features()` trong `src/phishing_ml/features.py`. Code này tái tạo đúng bộ số trong `vn_compphish.csv`: kiểm tra trên 53,116 URL, khớp chính xác 53,114 URL.

Giá trị thật của từng feature cho hai ví dụ A và B:

| Feature | Ý nghĩa | A (phishing) | B (benign) |
|---|---|---|---|
| `url_len` | Độ dài URL (đã bỏ scheme) | 42 | 43 |
| `dom_len` | Độ dài domain đăng ký (`abcbank-xacthuc.com`) | 19 | 17 |
| `tld_len` | Độ dài đuôi domain (`com` = 3, `gov.vn` = 6) | 3 | 6 |
| `subdom_cnt` | Số subdomain đứng trước domain (`www` tính là 1) | 1 | 0 |
| `is_ip` | Host có phải là địa chỉ IP không (0/1) | 0 | 0 |
| `letter_cnt` / `digit_cnt` / `special_cnt` | Số chữ cái / chữ số / ký tự đặc biệt | 30 / 5 / 7 | 35 / 0 / 8 |
| `letter_ratio` / `digit_ratio` / `spec_ratio` | Các số trên chia cho `url_len` | 0.71 / 0.12 / 0.17 | 0.81 / 0.00 / 0.19 |
| `dot_cnt` / `dash_cnt` / `under_cnt` / `slash_cnt` | Số dấu `.` `-` `_` `/` | 2 / 2 / 0 / 1 | 3 / 2 / 0 / 3 |
| `eq_cnt` / `qm_cnt` / `amp_cnt` | Số dấu `=` `?` `&` (dấu hiệu có tham số truy vấn) | 1 / 1 / 0 | 0 / 0 / 0 |
| `path_len` | Độ dài phần đường dẫn sau domain (`dang-nhap`) | 9 | 25 |
| `query_len` | Độ dài phần sau dấu `?` (`id=12345`) | 8 | 0 |
| `entropy` | Độ "hỗn loạn" của ký tự (Shannon entropy); chuỗi ngẫu nhiên có entropy cao | 4.46 | 4.08 |

Có thể thấy A và B **gần như dài bằng nhau**. Khác biệt nằm ở chi tiết: A có subdomain, có chữ số, có tham số truy vấn, có đuôi `.com`; B có đuôi `.gov.vn` và không có chữ số. Model phải học được những khác biệt nhỏ như vậy.

### 3.4 Loại các cột có thể gây leakage
- **Làm gì:** không đưa vào model các cột `source`, `tier`, `scenario`, ngày thu thập, ID.
- **Tại sao:** **leakage** (rò rỉ nhãn) là khi model được xem một thông tin mà lúc dùng thật sẽ không có, hoặc thông tin đó gần như chính là đáp án. Ví dụ `source = chongluadao` thì 100% là phishing (mục 2.2), nên đưa cột này vào thì accuracy gần 100% nhưng vô nghĩa. Khi gặp một URL mới ngoài đời, ta không biết nó "đến từ danh sách nào".
- Danh sách cột được dùng và bị loại (kèm lý do) nằm ở `outputs/feature_audit.csv`.

### 3.5 Thuộc tính dạng category: đuôi domain (one-hot)
- **Làm gì:** ngoài 21 feature số, dùng thêm cột `tld` (đuôi domain: `com`, `gov.vn`, `xyz`…). Đây là thuộc tính dạng **category** (nhãn chữ, không phải số), nên phải chuyển sang số bằng **one-hot encoding**: mỗi giá trị thành một cột 0/1.
  - Train có 439 đuôi khác nhau. Giữ 20 đuôi phổ biến nhất, gộp phần còn lại thành một cột "khác", tổng cộng 21 cột.
  - Danh sách 20 đuôi được học **trên train**. Đuôi chưa từng gặp (ví dụ xuất hiện lần đầu ở test) rơi vào cột "khác".
- **Tại sao:** `tld_len` (độ dài đuôi) chỉ cho biết đuôi dài bao nhiêu, không cho biết **là đuôi nào**. Mà đuôi nói lên rất nhiều:

  | Đuôi | Benign (train) | Phishing (train) | % phishing |
  |---|---|---|---|
  | `com` | 2,064 | 13,054 | 86% |
  | `gov.vn` | 3,952 | 0 | **0%** |
  | `xyz` | 28 | 2,156 | **99%** |
  | `vn` | 1,617 | 546 | 25% |
  | `vip` | 8 | 1,127 | **99%** |
  | `edu.vn` | 487 | 8 | 2% |

  Bảng đủ 20 đuôi: `outputs/DATA_ANALYSIS.md` mục A0.3, hình `outputs/figures/tld_by_label.png`.
- **Ví dụ:** A (`abcbank-xacthuc.com`) có cột `com` = 1, 20 cột còn lại = 0. B (`dichvucong.gov.vn`) có cột `gov.vn` = 1.
- **Lưu ý:** `gov.vn` toàn benign một phần vì danh sách benign tinnhiem chủ yếu là website nhà nước. Đây vừa là tín hiệu thật (kẻ lừa đảo khó đăng ký `gov.vn`) vừa là đặc điểm của cách thu thập dữ liệu.

> **❓ Thầy có thể hỏi: sao không đánh số các đuôi (`com` = 1, `vn` = 2, `xyz` = 3…) cho gọn?**
> Vì đánh số tạo ra **thứ tự và khoảng cách giả**. Logistic Regression tính `w · mã_đuôi`, nên với mã 1, 2, 3 nó buộc phải tin rằng "`vn` nằm giữa `com` và `xyz`" và "khoảng cách `com`→`vn` bằng `vn`→`xyz`". Nhìn bảng trên: `com` 86% phishing, `vn` 25%, `xyz` 99%: không có thứ tự tuyến tính nào như vậy. One-hot cho mỗi đuôi **một trọng số riêng**, không áp đặt thứ tự.

> **❓ Thầy có thể hỏi: 21 cột one-hot cộng lại luôn bằng 1, vậy có bị đa cộng tuyến ("dummy variable trap") không?**
> Có, về mặt đại số: tổng 21 cột trùng với cột hệ số chặn. Hệ quả là nếu **không** regularization thì có vô số nghiệm cho cùng một dự đoán (cộng c vào trọng số của mọi đuôi, trừ c khỏi hệ số chặn). Nhưng Logistic Regression ở đây có phạt L2 `‖w‖²`, nên trong vô số nghiệm đó chỉ có **một** nghiệm có tổng bình phương trọng số nhỏ nhất: bài toán lại có nghiệm duy nhất. Vì vậy không cần bỏ một cột như trong hồi quy tuyến tính không phạt. Gaussian NB xét từng cột riêng nên không bị ảnh hưởng; LDA của sklearn dùng phân tích SVD nên vẫn chạy được khi ma trận hiệp phương sai suy biến.

> **❓ Thầy có thể hỏi: sao giữ 20 đuôi mà không giữ cả 439?**
> 294/439 đuôi có **không quá 5 URL** trên train. Một trọng số học từ vài URL gần như chỉ là học thuộc (overfit). 20 đuôi phổ biến nhất đã phủ **87%** URL train (đuôi thứ 20 có 204 URL); phần còn lại gộp vào "khác". Đuôi chưa từng gặp trên train (1.0% URL val, 0.6% URL test) cũng rơi vào "khác", nên model không bao giờ gặp cột lạ.

### 3.6 Điền giá trị thiếu (median imputation)
- **Làm gì:** nếu một feature bị thiếu thì điền bằng **trung vị** (median) của cột đó trên tập train.
- **Tại sao:** đa số model không chạy được khi có ô trống. Dùng median thay vì trung bình vì median không bị kéo lệch bởi vài URL cực dài.
- PhishVN không có giá trị thiếu, nên bước này chỉ là lớp bảo vệ khi dữ liệu mới bị lỗi.

### 3.7 Chuẩn hóa: `log1p` rồi `StandardScaler`
- **Làm gì:** hai bước, áp cho 21 feature số (cột one-hot đã là 0/1 nên giữ nguyên):
  1. **`log1p`:** thay `x` bằng `log(1 + x)`. Giữ 0 là 0 và "nén" giá trị lớn lại: 1 → 0.69, 10 → 2.4, 100 → 4.6.
  2. **`StandardScaler`:** đưa mọi feature về cùng thang đo bằng công thức `z = (x − trung bình) / độ lệch chuẩn`. Sau bước này mỗi feature có trung bình 0, độ lệch chuẩn 1.
- **Ví dụ:** URL A có `url_len` = 42 → log1p(42) = 3.76. Trên train, log1p(`url_len`) có trung bình 2.78 và độ lệch chuẩn 0.34, nên A có z = (3.76 − 2.78) / 0.34 ≈ **2.9**, tức dài hơn mức bình thường gần 3 lần độ lệch chuẩn.

Code: `_numeric()` và `make_model()` trong `src/phishing_ml/models.py`. Đây gần như chắc chắn là câu thầy hỏi, nên phần dưới giải thích kỹ từng bước và có thí nghiệm kiểm chứng.

#### 3.7.1 Vì sao `log1p`?
**Vấn đề:** 21 feature phần lớn là **số đếm** (số chữ số, số dấu chấm, độ dài…). Số đếm có phân phối **lệch phải**: đa số URL có giá trị nhỏ, vài URL có giá trị rất lớn. Độ lệch (skewness, 0 = đối xứng như phân phối chuẩn) đo trên train:

| Feature | Skew trước | Skew sau `log1p` |
|---|---|---|
| `url_len` | 3.9 | **0.4** |
| `digit_cnt` | 8.6 | **1.0** |
| `letter_cnt` | 1.6 | **−0.05** |
| `dot_cnt` | 1.1 | 0.6 |
| `path_len` (99.7% bằng 0) | 39 | 20 |
| `query_len` (99.9% bằng 0) | 64 | 46 |

(`outputs/feature_skew.csv`)

**Lý do 1 — dữ liệu đếm thay đổi theo tỷ lệ, không theo hiệu.** Từ URL 10 ký tự lên 20 ký tự là thay đổi lớn; từ 160 lên 170 thì gần như không khác. Nhưng trên thang gốc, hai bước này bằng nhau (+10). Log biến **tỷ lệ thành hiệu**: `log(20) − log(10) = log(2) = log(160) − log(80)`. Đạo hàm `d/dx log(1+x) = 1/(1+x)` giảm dần khi x tăng, nên giá trị càng lớn càng bị nén mạnh.

**Lý do 2 — mô hình giả định gần chuẩn / tuyến tính.** Gaussian NB giả định mỗi feature có phân phối chuẩn; LDA giả định mỗi lớp là Gaussian; PCA và Logistic Regression dựa trên trung bình và phương sai, mà hai đại lượng này bị vài giá trị cực lớn kéo lệch. Bảng trên cho thấy log đưa các feature "đếm bình thường" về gần đối xứng.

**Vì sao `log(1 + x)` mà không phải `log(x)`?** Vì `log(0)` không xác định, mà 11/21 feature có hơn một nửa giá trị bằng 0. `log1p(0) = 0`, nên số 0 vẫn là 0.

**Giới hạn (nói thật):** log **không sửa được** feature gần như luôn bằng 0 (`query_len`, `path_len`: skew vẫn 20–46). Không có phép biến đổi đơn điệu nào làm một cột "99.9% bằng 0" trở thành phân phối chuẩn. Những cột này được xử lý riêng cho Gaussian NB (mục 6.3).

**Có cơ sở không?** Có. Đây là kỹ thuật kinh điển:
- **Box & Cox (1964)**, *An analysis of transformations*, JRSS-B: họ biến đổi lũy thừa làm dữ liệu gần chuẩn; log là trường hợp λ = 0.
- **Yeo & Johnson (2000)**, *Biometrika*: mở rộng Box–Cox cho dữ liệu có số 0 và số âm (có sẵn trong `sklearn.preprocessing.PowerTransformer`).
- **Tukey (1977)**, *Exploratory Data Analysis*: "biến đổi lại" (re-expression) dữ liệu lệch bằng căn, log trước khi phân tích.
- Phản biện nên biết: **O'Hara & Kotze (2010)**, *Do not log-transform count data*, khuyên không log dữ liệu đếm khi nó là **biến đầu ra** của hồi quy. Ở đây log áp cho **feature đầu vào**, nên phản biện này không áp dụng trực tiếp.

Nhưng log chỉ là một heuristic, **không được chứng minh là luôn giúp mô hình tốt hơn**. Phải kiểm tra trên dữ liệu của mình (3.7.4).

#### 3.7.2 Vì sao `StandardScaler`?
**Lý do 1 — regularization L2 không công bằng nếu các feature khác thang đo.** Logistic Regression phạt `‖w‖² = w₁² + … + wₙ²`. Giả sử đổi đơn vị một feature, nhân nó với k (ví dụ đo độ dài bằng "trăm ký tự" thay vì "ký tự", k = 1/100). Để dự đoán giữ nguyên thì trọng số phải thành `w/k`, vì `(w/k)·(k·x) = w·x`. Nhưng khoản phạt đổi từ `w²` thành `w²/k²`: **chỉ đổi đơn vị mà mức phạt đổi theo**. Feature có đơn vị lớn cần trọng số nhỏ nên gần như không bị phạt, feature có đơn vị nhỏ thì bị phạt nặng. Sau chuẩn hóa mọi feature có độ lệch chuẩn 1, nên phạt công bằng, và trọng số mới **so sánh được với nhau** (mục 6.2 dùng điều này để giải thích model).

**Lý do 2 — tối ưu hội tụ nhanh hơn.** Khi các feature khác thang đo, mặt hàm mất mát là một "thung lũng" rất dẹt, thuật toán phải đi zíc-zắc. Đo thật (Logistic Regression, C = 1, solver lbfgs): **507 vòng lặp** khi không chuẩn hóa, **63 vòng lặp** khi chuẩn hóa.

**Lý do 3 — PCA và K-Means dựa trên phương sai / khoảng cách.** Không chuẩn hóa thì PC1 chiếm **81.6%** phương sai, chỉ vì `url_len` và `letter_cnt` có đơn vị lớn nhất (hàng chục), còn các tỷ lệ chỉ nằm trong 0–1. Khoảng cách Euclid của K-Means cũng bị chính các cột đó quyết định. Chuẩn hóa xong, PCA làm việc trên **ma trận tương quan** thay vì ma trận hiệp phương sai (mục 4.3).

#### 3.7.3 Vì sao `log1p` **trước**, `StandardScaler` **sau**?
- `StandardScaler` tạo ra số âm (mọi giá trị dưới trung bình), mà `log(1 + x)` không xác định khi x ≤ −1. Đảo thứ tự là lỗi.
- Log cần thang đo gốc mới có ý nghĩa "tỷ lệ" (3.7.1). Chuẩn hóa ở cuối để thứ đưa vào model có cùng thang đo.
- Cả hai bước học tham số (trung bình, độ lệch chuẩn) **chỉ trên train** (xem quy tắc ở đầu mục 3).

#### 3.7.4 Kiểm chứng: thay khối tiền xử lý và đo lại
Giữ nguyên mọi thứ khác (one-hot đuôi domain, cách chọn trên val), chỉ thay cách biến đổi 21 feature số. Với **mỗi** cách, chọn lại siêu tham số trên val, rồi chấm test một lần. Số liệu: `outputs/model_preprocessing.csv`, `outputs/MODELS.md` mục 5.

| Biến đổi 21 feature số | PC1 chiếm | Số PC giữ 90% | Vòng lặp LR | LR val | LR test | NB val | NB test |
|---|---|---|---|---|---|---|---|
| Không biến đổi | 81.6% | 2 | 507 | 0.793 | 0.909 | 0.653 | 0.829 |
| Chỉ `StandardScaler` | 28.6% | 8 | 63 | 0.792 | 0.907 | 0.626 | 0.808 |
| Chỉ `log1p` | 46.7% | 4 | 147 | 0.794 | 0.910 | **0.670** | **0.850** |
| **`log1p` + `StandardScaler` (đang dùng)** | 27.4% | 7 | 85 | 0.796 | 0.910 | 0.610 | 0.789 |
| Yeo–Johnson | 26.1% | 8 | 70 | 0.798 | 0.909 | 0.614 | 0.787 |

(LR = Logistic Regression, NB = Gaussian Naive Bayes, macro-F1. "Vòng lặp LR" đo ở C = 1.)

Đọc bảng một cách trung thực:
1. **Với Logistic Regression, cách biến đổi gần như không ảnh hưởng điểm**: val 0.792–0.798, test 0.907–0.910. Lợi ích thật của chuẩn hóa ở đây là hội tụ nhanh, phạt L2 công bằng và trọng số đọc được, không phải điểm số.
2. **Với PCA, chuẩn hóa là bắt buộc** (81.6% → 27–29%). `log1p` thêm vào thì giảm số PC cần để giữ 90% phương sai từ 8 xuống 7.
3. **Với Gaussian NB, cấu hình đang dùng không phải tốt nhất.** Điều này có giải thích lý thuyết: Gaussian NB **không đổi** khi một feature bị nhân/cộng với hằng số. Chứng minh: nếu `z = (x − m)/s` thì trung bình và độ lệch chuẩn của mỗi lớp cũng biến đổi y hệt, nên mật độ `N(z | lớp)` = `s · N(x | lớp)`; hệ số `s` giống nhau ở cả hai lớp và triệt tiêu khi so sánh hai lớp. (Test `test_gaussian_nb_is_invariant_to_feature_scaling` kiểm tra điều này bằng code.) Vậy `StandardScaler` chỉ ảnh hưởng NB gián tiếp, qua `var_smoothing` (cộng `var_smoothing × phương sai lớn nhất` vào mọi phương sai). Còn `log1p` là phép biến đổi phi tuyến nên có ảnh hưởng thật, và ở đây nó giúp NB.
4. **Yeo–Johnson** (phiên bản "tự chọn λ" của Box–Cox) cho kết quả gần như bằng `log1p` + `StandardScaler`. `log1p` đơn giản hơn và dễ giải thích hơn.

**Vậy sao vẫn dùng `log1p` + `StandardScaler` cho mọi mô hình?** Vì đồ án so sánh hai mô hình và hai phương pháp giảm chiều **trên cùng một dữ liệu đầu vào**. Nếu mỗi mô hình dùng một cách tiền xử lý khác nhau thì không biết chênh lệch đến từ mô hình hay từ tiền xử lý. `log1p` + `StandardScaler` là lựa chọn tốt nhất cho Logistic Regression (val 0.796, chỉ kém Yeo–Johnson 0.002) và cho PCA. Riêng Gaussian NB có thể tốt hơn với "chỉ `log1p`" (+0.06 val); đây là cải tiến ghi nhận cho phần cuối kì.

### 3.8 Dấu vết thu thập `www.` (phát hiện quan trọng nhất)
Phần phân tích ở mục 4 sẽ liên tục chỉ về một feature: `subdom_cnt`, nơi tiền tố `www.` được tính là 1 subdomain. Đếm trên dữ liệu:

| Tập dữ liệu | Tỷ lệ URL bắt đầu bằng `www.` |
|---|---|
| PhishVN, benign (train) | **0.6%** (Tranco: 0%) |
| PhishVN, phishing (train) | **45.7%** (chongluadao: 49%) |

Lý do: các danh sách benign (Tranco, tinnhiem) lưu website dưới dạng domain trần như `shopee.vn`, còn danh sách đen nhiều khả năng lưu nguyên URL như người dùng báo cáo. Model vì thế học quy tắc **"có `www.` → phishing"**. Đây là một collection artefact giống `is_https` ở 3.2.

**Ví dụ C** với Logistic Regression của phần giữa kì (mục 6.2):

| URL | P(phishing) | Model kết luận |
|---|---|---|
| `https://shopee.vn` | 0.09 | benign ✅ |
| `https://www.shopee.vn` | **0.80** | **phishing** ❌ |

Cùng một trang Shopee thật, chỉ thêm `www.` mà bị coi là lừa đảo. Ngoài đời, `www.example.com` và `example.com` là cùng một trang, và người dùng gõ hay dán link có `www.` rất thường xuyên. Đây là giới hạn của dataset mà mọi kết quả bên dưới cần được đọc kèm.

> **❓ Thầy có thể hỏi: biết `www.` là dấu vết thu thập, sao không xóa nó đi?**
> Có thể, nhưng có cái giá. Xóa `www.` thì model không học được quy tắc sai đó nữa, nhưng điểm trên PhishVN sẽ **giảm** vì dataset "thưởng" cho quy tắc sai này (Phụ lục A.2: mô hình đọc chuỗi URL giảm từ 0.938 xuống 0.918 macro-F1 khi bỏ `www.`). Phần giữa kì giữ nguyên feature như tác giả dataset công bố, để kết quả so sánh được với người khác, và **báo cáo rõ** giới hạn này thay vì giấu nó. Điểm giảm khi bỏ `www.` chính là thước đo "bao nhiêu phần điểm số đến từ dấu vết thu thập".

---

## 4. Phân tích và trực quan hóa dữ liệu

Mục 3 biến URL thành các con số. Trước khi đưa vào model, ta cần **hiểu chính các con số đó**: các feature liên quan với nhau và với nhãn ra sao, có giảm được số chiều không, và các chiều chính mới có quan hệ thế nào với đầu ra. Mục này làm theo đúng các ý của đề (mục 2.2), với **hai phương pháp giảm chiều: PCA và LDA**:

| Ý của đề | Ở đâu |
|---|---|
| Phân tích các tham số thống kê của dữ liệu (theo từng trường hoặc tổng thể) | 2.6, 4.1, 4.2 |
| Chuẩn hóa và đánh giá các thành phần chính theo các tham số thống kê | 3.7, 4.3, 4.5 |
| Trực quan hóa từng cặp thành phần chính (4–6 thành phần) | 4.3 (PCA); 4.4 (LDA chỉ có 1 thành phần) |
| Lượng thông tin bảo tồn theo phương sai giải thích, cho mỗi phương pháp | 4.3, 4.4, 4.5 |
| Trực quan hóa quan hệ của các chiều chính với đầu ra, xem có tương quan tuyến tính không | 4.2, 4.5 |
| So sánh giữa các phương pháp phân tích, giảm chiều | 4.6 |

Quy ước cho cả mục:
- Phân tích trên **21 feature số** (chưa gồm one-hot đuôi domain), đã qua `log1p` + `StandardScaler` (mục 3.7).
- **Chỉ dùng tập train** (36,909 URL) để tính toán. Val chỉ dùng để chấm điểm ở các thí nghiệm có nhãn. **Test không được đụng tới.**
- Code: `src/phishing_ml/analysis.py`. Chạy riêng: `python -m phishing_ml.cli analysis` (≈2 phút). Báo cáo đầy đủ với mọi bảng số: `outputs/DATA_ANALYSIS.md`.

### 4.1 Tương quan giữa các feature
- **Làm gì:** tính **hệ số tương quan Pearson** `r` giữa mọi cặp trong 21 feature. `r` nằm trong [−1, 1]: gần +1 là hai feature tăng cùng nhau, gần −1 là cái này tăng thì cái kia giảm, gần 0 là không có quan hệ tuyến tính.
- **Tại sao:** nếu nhiều feature mang cùng một thông tin thì có thể gộp chúng lại (giảm chiều), và một số mô hình (như Naive Bayes, mục 6.3) giả định các feature độc lập.
- **Kết quả** (hình `outputs/figures/feature_correlation.png`, bên trái; `is_ip` luôn bằng 0 trên train nên bị bỏ khỏi hình):

  | Cặp feature | r |
  |---|---|
  | `letter_ratio` – `digit_ratio` | −0.96 |
  | `digit_cnt` – `digit_ratio` | +0.95 |
  | `url_len` – `letter_cnt` | +0.93 |
  | `subdom_cnt` – `dot_cnt` | +0.90 |
  | `special_cnt` – `dot_cnt` | +0.90 |
  | `qm_cnt` – `query_len` | +0.88 |

  Các feature tạo thành vài **nhóm trùng thông tin**: nhóm độ dài (`url_len`, `letter_cnt`, `dom_len`), nhóm chữ số (`digit_cnt`, `digit_ratio`, `letter_ratio`), nhóm dấu chấm/subdomain (`subdom_cnt`, `dot_cnt`, `special_cnt`), nhóm tham số truy vấn (`query_len`, `qm_cnt`, `eq_cnt`). Đây là lý do PCA nén được 21 chiều xuống 7 mà vẫn giữ 90% phương sai (4.3).

> **❓ Thầy có thể hỏi: Pearson và Spearman khác nhau thế nào, sao dùng cả hai?**
> Pearson `r = cov(X, Y) / (σ_X · σ_Y)` đo quan hệ **tuyến tính** và nhạy với giá trị ngoại lai (một URL dài 184 ký tự có thể kéo `r` đáng kể). Spearman `ρ` là Pearson tính trên **thứ hạng** thay vì giá trị, nên đo quan hệ **đơn điệu** (cứ tăng là tăng, không cần thẳng) và ít bị ngoại lai ảnh hưởng. Nếu `r` và `ρ` gần nhau (ví dụ `digit_cnt`: +0.38 và +0.39) thì quan hệ gần tuyến tính và không do ngoại lai. Nếu cả hai gần 0 mà feature vẫn hữu ích (như `subdom_cnt`, 4.2) thì quan hệ không đơn điệu. Lưu ý: tương quan với nhãn 0/1 bằng Pearson chính là hệ số tương quan **point-biserial**, tỷ lệ với chênh lệch trung bình giữa hai lớp.

### 4.2 Quan hệ của từng feature với đầu ra
**a) Tương quan tuyến tính với nhãn.** Tính `r` giữa từng feature (đã chuẩn hóa) và nhãn (0 = benign, 1 = phishing). `r` > 0: feature càng lớn càng nghiêng về phishing. Kèm hệ số **Spearman** `ρ`, tính trên thứ hạng nên ít bị giá trị ngoại lai kéo lệch. Hình `outputs/figures/feature_correlation.png`, bên phải:

| Feature | r | ρ | Trung bình (benign) | Trung bình (phishing) |
|---|---|---|---|---|
| `digit_cnt` | +0.38 | +0.39 | 0.13 | 1.34 |
| `tld_len` | −0.35 | −0.24 | 4.26 | 3.11 |
| `digit_ratio` | +0.34 | +0.38 | 0.010 | 0.101 |
| `letter_ratio` | −0.30 | −0.26 | 0.874 | 0.787 |
| `letter_cnt` | −0.21 | −0.20 | 15.4 | 12.4 |
| `subdom_cnt` | +0.08 | | 0.46 | 0.52 |
| `entropy` | +0.01 | | 3.28 | 3.28 |

Đọc bảng:
- URL phishing có **nhiều chữ số hơn** (trung bình 1.34 so với 0.13) và **đuôi domain ngắn hơn** (`com`, `xyz` so với `gov.vn`, `edu.vn`).
- **Không feature nào có |r| vượt 0.38**: không một feature đơn lẻ nào tách được hai lớp bằng một đường thẳng, cần kết hợp nhiều feature.
- `subdom_cnt` là feature tạo bước nhảy điểm lớn nhất khi chọn feature (phần c bên dưới) nhưng `r` chỉ +0.08. Lý do: quan hệ của nó với nhãn **không tuyến tính**. Đúng 1 subdomain (đa số là `www.`) thì 81% là phishing, nhưng từ 2 subdomain trở lên thì đa số lại là benign. Hệ số tương quan tuyến tính không bắt được kiểu quan hệ "lên rồi xuống" này.

**b) Phân phối theo nhãn.** Hình `outputs/figures/features_by_label.png`: boxplot của 8 feature chính, tách theo benign và phishing (hộp = 25%–75% số URL, đường giữa = trung vị). Ví dụ: `digit_cnt` của benign gần như luôn bằng 0, còn phishing thì 25% URL có từ 2 chữ số trở lên; `letter_ratio` của benign tập trung sát 0.88, còn phishing trải rộng hơn nhiều.

**c) Xếp hạng và chọn feature: feature nào quan trọng, cần bao nhiêu là đủ?**
- **Làm gì:**
  1. **Xếp hạng bằng mutual information (MI):** với mỗi feature, đo xem biết giá trị của nó thì bớt được bao nhiêu "không chắc chắn" về nhãn. MI = 0 nghĩa là feature và nhãn độc lập (feature vô dụng); MI càng lớn thì feature càng mang nhiều thông tin về nhãn. MI bắt được mọi kiểu quan hệ, kể cả phi tuyến.
  2. **Top-k theo MI:** lần lượt train Logistic Regression với 1, 2, …, 21 feature có MI cao nhất, đo macro-F1 trên val.
  3. **L1 / Lasso:** thêm vào hàm mất mát một khoản phạt bằng tổng |trọng số|. Khoản phạt này đẩy trọng số của feature yếu về **đúng 0**, tức feature bị loại ngay trong lúc train. Hệ số `C` càng nhỏ thì phạt càng nặng và càng ít feature sống sót. Thử 13 giá trị C từ 0.001 đến 10.
- **Tại sao:** model ít feature hơn thì đơn giản hơn, dễ giải thích hơn, và cho biết thông tin thật sự nằm ở đâu.

Kết quả (hình `outputs/figures/feature_selection.png`; số liệu `outputs/feature_ranking.csv`, `outputs/feature_selection_curve.csv`, `outputs/l1_path.csv`):
- **Top 5 theo MI:** `tld_len`, `dot_cnt`, `letter_ratio`, `entropy`, `digit_ratio`. Các feature đếm tham số truy vấn (`query_len`, `eq_cnt`, `amp_cnt`, `under_cnt`) có MI ≈ 0, vì 99.9% URL không có tham số. URL A (có `?id=12345`) thuộc số rất ít ngoại lệ.
- **Đường cong top-k:** dùng đủ 21 feature đạt val macro-F1 = 0.780. Chỉ **9 feature** đầu đã cách mức tốt nhất không quá 0.005.
- **Phát hiện quan trọng:** đường cong gần như phẳng ở mức 0.60 với 1–8 feature, rồi **nhảy +0.18 lên 0.78 đúng lúc thêm feature thứ 9 là `subdom_cnt`**. Đếm trên train:

  | `subdom_cnt` | Benign | Phishing |
  |---|---|---|
  | 0 | 6,995 | 12,685 |
  | 1 | 2,972 | **13,085** |
  | ≥ 2 | 1,037 | 135 |

  Khi có đúng 1 subdomain (đa số là `www.`), tỷ lệ phishing là 81%. Phần lớn sức mạnh của 21 feature số đến từ dấu vết thu thập `www.` (mục 3.8), chứ không phải từ "hình dạng" của URL lừa đảo. Ví dụ C: `www.shopee.vn` có `subdom_cnt` = 1, còn `shopee.vn` có `subdom_cnt` = 0.
- **L1:** với C = 0.02, model chỉ giữ **12/21 feature** mà val macro-F1 = 0.782, ngang mức tốt nhất. Có thể bỏ gần một nửa số feature mà không mất gì.

### 4.3 PCA (phân tích thành phần chính): giảm chiều không dùng nhãn
- **Làm gì:** PCA "xoay" hệ trục tọa độ 21 chiều sao cho trục thứ nhất (PC1) nằm theo hướng dữ liệu trải rộng nhất, PC2 theo hướng trải rộng nhất còn lại (vuông góc với PC1), và cứ thế tiếp. Mỗi PC là một tổ hợp tuyến tính của 21 feature, ví dụ `PC1 = 0.39·letter_cnt + 0.39·url_len + 0.33·special_cnt + …`. Các hệ số này gọi là **loading**: loading lớn nghĩa là feature đó đóng góp nhiều vào PC.
- **Tại sao:** (1) giảm chiều: nếu vài PC đầu giữ được gần hết phương sai thì bỏ được các PC sau; (2) gộp các feature trùng thông tin (ví dụ `url_len` và `letter_cnt` tương quan 0.95); (3) vẽ dữ liệu 21 chiều lên mặt phẳng 2D.

**Phải chuẩn hóa trước PCA.** So sánh ba cách tiền xử lý:

| Tiền xử lý | PC1 chiếm | Số PC để giữ 90% phương sai | Feature chi phối PC1 |
|---|---|---|---|
| Không chuẩn hóa | **81.6%** | 2 | `url_len` (+0.69), `letter_cnt` (+0.64) |
| StandardScaler | 28.6% | 8 | `url_len`, `special_cnt`, `letter_cnt` |
| log1p + StandardScaler | 27.4% | 7 | `letter_cnt`, `url_len`, `special_cnt` |

Không chuẩn hóa thì PCA chỉ "thấy" `url_len` và `letter_cnt`. Lý do không phải vì chúng quan trọng, mà vì chúng có **đơn vị lớn nhất** (hàng chục), trong khi các tỷ lệ chỉ nằm trong 0–1. Kết quả "2 PC giữ 90% phương sai" trông rất đẹp nhưng sai: nó chỉ nói rằng độ dài URL dao động mạnh.

**Giữ bao nhiêu thành phần?** Phương sai giải thích tích lũy (hình `outputs/figures/pca_explained_variance.png`):

| Số PC giữ lại | 2 | 5 | 7 (= 1/3 số chiều) | 9 |
|---|---|---|---|---|
| Phương sai giải thích tích lũy | 48.2% | 80.3% | 90.3% | 95.5% |

> **❓ Thầy có thể hỏi: PCA tìm các trục bằng cách nào? "Phương sai giải thích" tính ra sao?**
> Gọi X là ma trận dữ liệu train đã chuẩn hóa (n dòng, d cột, trung bình mỗi cột bằng 0), và Σ = XᵀX / (n − 1) là ma trận hiệp phương sai.
> 1. Chiếu dữ liệu lên một hướng đơn vị u (‖u‖ = 1) được các giá trị Xu. Phương sai của chúng là `uᵀΣu`.
> 2. PC1 là hướng làm phương sai này lớn nhất: tối đa `uᵀΣu` với ràng buộc `uᵀu = 1`. Dùng nhân tử Lagrange: đạo hàm của `uᵀΣu − λ(uᵀu − 1)` bằng 0 cho **`Σu = λu`**. Vậy u là **vector riêng** của Σ, và phương sai theo hướng đó là `uᵀΣu = λ`, chính là **giá trị riêng**. Muốn phương sai lớn nhất thì chọn vector riêng có λ lớn nhất.
> 3. PC2 là vector riêng có λ lớn thứ hai, và cứ thế. Σ đối xứng nên các vector riêng vuông góc với nhau: các PC **không tương quan** với nhau.
> 4. Tổng phương sai của dữ liệu = tổng các phần tử đường chéo của Σ = tổng mọi λ. Vậy **tỷ lệ phương sai giải thích** của PC thứ k là `λₖ / (λ₁ + … + λ_d)`.
>
> Sau `StandardScaler`, mỗi feature có phương sai 1, nên Σ chính là **ma trận tương quan** và tổng phương sai bằng số feature không hằng số (20, vì `is_ip` luôn bằng 0 trên train). PC1 chiếm 27.4% tức λ₁ ≈ 0.274 × 20 ≈ 5.5: một mình PC1 mang lượng phương sai bằng khoảng 5.5 feature gốc, vì nó gộp cả nhóm độ dài (4.1).

**Ý nghĩa của các PC** (hình `outputs/figures/pca_loadings.png`):
- **PC1 ≈ "URL dài cỡ nào":** `letter_cnt`, `url_len`, `special_cnt`, `dot_cnt` đều có loading dương.
- **PC2 ≈ "có tham số truy vấn không":** `query_len`, `eq_cnt`, `qm_cnt`, `under_cnt`.
- **PC3 ≈ "nhiều subdomain/dấu chấm, ít chữ cái":** `spec_ratio` (+), `letter_ratio` (−), `subdom_cnt` (+), `dot_cnt` (+).

*Ví dụ:* tọa độ của URL A trên (PC1, PC2) là (17.8, 40.4), còn B là (10.4, 9.5). A nằm rất xa mọi URL khác theo PC2, vì A có `?id=12345` mà 99.9% URL trong train không có tham số. Sau chuẩn hóa, một giá trị hiếm như vậy thành một con số rất lớn.

**Từng cặp thành phần chính.** Hình `outputs/figures/pca_pairs.png` vẽ đủ 10 cặp của PC1..PC5 (PC1–PC2, PC1–PC3, …, PC4–PC5), tô màu theo nhãn, có ghi % phương sai trên mỗi trục. Các cặp có PC3 (ví dụ PC1–PC3, PC2–PC3) cho thấy benign và phishing nằm thành các dải tách nhau. Cặp PC1–PC2, dù giữ nhiều phương sai nhất, thì hai lớp chồng lên nhau nhiều hơn. Trục được giới hạn ở phân vị 0.5–99.5% để vài URL cực dài không ép toàn bộ dữ liệu vào một góc. Hình `outputs/figures/pca_2d_label_source.png` vẽ PC1–PC2 tô màu theo nhãn và theo nguồn.

**Phương sai lớn có đồng nghĩa với hữu ích cho phân loại không?** Không. Train Logistic Regression chỉ với đúng một PC và đo AUC trên val:

| PC | % phương sai | AUC khi dùng riêng PC đó |
|---|---|---|
| PC1 | 27.4% | 0.58 |
| PC2 | 20.8% | 0.60 |
| **PC3** | 15.1% | **0.70** |
| PC4 | 9.8% | 0.64 |
| PC8 | 3.7% | 0.61 |

Trên val, PC hữu ích nhất là PC3; trên train là PC2 (mục 4.5). Trong cả hai trường hợp, **không phải PC1**. PCA chọn hướng theo **phương sai** mà không nhìn nhãn, nên hướng "trải rộng nhất" (độ dài URL) không trùng với hướng "tách phishing khỏi benign". Vì vậy giữ ít PC sẽ mất thông tin: ở mục 8.1, dùng PCA làm Logistic Regression kém hẳn.

Số liệu: `outputs/pca_scaling_comparison.csv`, `outputs/pca_loadings.csv`, `outputs/pca_component_auc.csv`.

### 4.4 LDA (Linear Discriminant Analysis): giảm chiều có dùng nhãn
- **Làm gì:** LDA cũng chiếu dữ liệu lên một hướng, nhưng chọn hướng sao cho **hai lớp cách xa nhau nhất** so với độ trải rộng bên trong mỗi lớp. Khác PCA, LDA **dùng nhãn** khi học. Với C lớp, LDA cho tối đa C − 1 thành phần; bài toán có 2 lớp nên LDA nén 21 chiều xuống **đúng 1 chiều**.
- **Tại sao:** đề bài yêu cầu ít nhất hai phương pháp giảm chiều. PCA và LDA là hai đại diện đối lập: không giám sát (giữ phương sai) và có giám sát (giữ khả năng tách lớp).

| | PCA | LDA |
|---|---|---|
| Có dùng nhãn? | Không | Có |
| Chọn hướng theo | Phương sai lớn nhất | Tách hai lớp tốt nhất |
| Số chiều | Tùy chọn (90% phương sai cần 7) | 1 |
| Val AUC của 1 thành phần tốt nhất | 0.70 (PC3) | **0.885** |

- **Kết quả:** chỉ với 1 chiều, LDA đạt AUC 0.885 trên val, cao hơn mọi thành phần PCA đứng riêng. Feature có trọng số lớn nhất trên trục LDA lại là `subdom_cnt` (+3.22), tức `www.`, giống phát hiện ở 4.2.
- **Phương sai giải thích:** LDA không chọn hướng theo phương sai, nên "giữ bao nhiêu % phương sai" có ý nghĩa khác với PCA. Trục LDA duy nhất chứa toàn bộ thông tin tách lớp mà LDA tìm được, nhưng chỉ giữ **0.3%** phương sai của 21 feature chuẩn hóa (so với 27.4% của PC1). LDA bỏ gần hết phương sai mà vẫn tách nhãn tốt hơn mọi PC: phương sai lớn và khả năng tách nhãn là hai thứ khác nhau.
- **Trực quan hóa:** vì chỉ có 1 thành phần nên LDA không vẽ được theo cặp như PCA; thay vào đó vẽ phân phối của trục LDA. Hình `outputs/figures/lda_projection.png`: bên trái tô màu theo nhãn, bên phải theo nguồn. Benign của tinnhiem và benign của Tranco nằm ở hai vị trí khác hẳn nhau trên trục: dữ liệu phân nhóm theo nguồn.
- Ở mục 8.1, LDA được dùng làm đầu vào cho cả hai mô hình: nén còn 1 chiều mà gần như không mất điểm.

> **❓ Thầy có thể hỏi: LDA tìm hướng bằng cách nào? Vì sao 2 lớp thì chỉ có 1 thành phần?**
> Chiếu dữ liệu lên hướng w. Gọi μ₀, μ₁ là trung bình của benign và phishing, `S_w` là ma trận tán xạ **trong lớp** (tổng hiệp phương sai của từng lớp). Fisher chọn w để **tỷ số** sau lớn nhất:
> ```text
>          (khoảng cách giữa hai trung bình sau khi chiếu)²     (wᵀ(μ₁ − μ₀))²
> J(w) = ──────────────────────────────────────────────── = ───────────────
>             độ trải rộng bên trong các lớp sau khi chiếu        wᵀ S_w w
> ```
> Lấy đạo hàm theo w và cho bằng 0 được nghiệm **`w ∝ S_w⁻¹ (μ₁ − μ₀)`**. Tử số muốn hai lớp xa nhau, mẫu số muốn mỗi lớp gọn lại; PCA chỉ có "tử số" (phương sai tổng) và không biết nhãn.
>
> Tổng quát với C lớp, các hướng của LDA là vector riêng của `S_w⁻¹ S_b`, trong đó `S_b` (tán xạ **giữa các lớp**) được dựng từ C vector trung bình. Chúng có tổng có trọng số bằng trung bình chung nên chỉ có C − 1 vector độc lập: `S_b` có hạng tối đa **C − 1**, tức tối đa C − 1 giá trị riêng khác 0. Với 2 lớp, `S_b = (μ₁ − μ₀)(μ₁ − μ₀)ᵀ` có hạng 1: **chỉ 1 thành phần**.
>
> Kiểm chứng bằng code: `test_lda_direction_matches_fisher_formula` (thư mục `tests/`) so trục LDA của sklearn với công thức `S_w⁻¹(μ₁ − μ₀)` tính tay: tương quan giữa hai phép chiếu > 0.9999.
>
> **Vì sao LDA chỉ giữ 0.3% phương sai mà vẫn tách lớp tốt nhất?** Vì công thức trên ưu tiên hướng mà **bên trong mỗi lớp ít biến động** (mẫu số nhỏ). Hướng ít biến động thì đương nhiên giữ ít phương sai tổng. Phương sai lớn (mục tiêu của PCA) và tách lớp tốt (mục tiêu của LDA) là hai mục tiêu khác nhau.

### 4.5 Thống kê các chiều chính mới và quan hệ với đầu ra
- **Làm gì:** coi mỗi thành phần (PC1..PC5 của PCA và trục LDA) là một "chiều dữ liệu" mới, rồi tính các tham số thống kê của nó trên train và đo quan hệ của nó với nhãn.
- **Tại sao:** đề yêu cầu đánh giá các thành phần chính theo tham số thống kê, và xem các chiều chính có tương quan tuyến tính với đầu ra không.

| Thành phần | % phương sai | Độ lệch chuẩn | Min / max | Độ lệch (skew) | Trung bình benign / phishing | r với nhãn | AUC train | AUC val |
|---|---|---|---|---|---|---|---|---|
| PC1 | 27.4% | 2.34 | −7.3 / +45.8 | +1.5 | +0.76 / −0.32 | −0.21 | 0.62 | 0.58 |
| PC2 | 20.8% | 2.04 | −2.0 / +121.1 | +35.3 | −0.50 / +0.21 | +0.16 | **0.72** | 0.60 |
| PC3 | 15.1% | 1.74 | −29.1 / +6.0 | −0.7 | −0.28 / +0.12 | +0.10 | 0.56 | **0.70** |
| PC4 | 9.8% | 1.40 | −12.5 / +8.3 | −0.1 | −0.53 / +0.22 | +0.24 | 0.66 | 0.64 |
| PC5 | 7.2% | 1.20 | −30.7 / +30.7 | +9.0 | −0.15 / +0.06 | +0.08 | 0.54 | 0.58 |
| **Trục LDA** | 0.3% | 1.40 | −6.5 / +4.4 | −1.1 | −1.50 / +0.64 | **+0.70** | **0.93** | **0.89** |

(Mọi thành phần có trung bình 0. "AUC train / val": khả năng xếp hạng phishing trên benign khi chỉ dùng thành phần đó, 0.5 = đoán mò, 1 = hoàn hảo.)

Đọc bảng:
- **Độ lệch chuẩn giảm dần từ PC1 đến PC5**, đúng như cách PCA xếp thứ tự. Độ lệch (skew) lớn ở PC2 (+35) và PC5 (+9) cho thấy phân phối có **đuôi rất dài**: vài URL bất thường (URL có tham số truy vấn, như URL A) nằm cực xa phần còn lại. Ví dụ PC2 có max = 121 trong khi độ lệch chuẩn chỉ 2.
- **Các PC chỉ có tương quan yếu với nhãn** (|r| ≤ 0.24). PC liên quan tới nhãn nhiều nhất trên train là PC2, trên val lại là PC3: hướng biến thiên lớn của dữ liệu không gắn ổn định với nhãn, vì val được thu thập ở giai đoạn sau train.
- **Trục LDA có tương quan tuyến tính rõ với nhãn** (r = +0.70): trung bình của benign là −1.50, của phishing là +0.64, cách nhau hơn 1.5 lần độ lệch chuẩn.
- **Hình** `outputs/figures/components_vs_label.png`: histogram của PC1..PC5 và trục LDA, tô màu theo nhãn. Ở các PC, hai màu chồng lên nhau gần hết. Trên trục LDA, phishing dồn về bên phải, còn benign tách thành mấy đỉnh riêng ở bên trái. Đối chiếu với `lda_projection.png` (bên phải, tô màu theo nguồn): đỉnh quanh −2 gần như toàn URL tinnhiem, hai đỉnh quanh −0.9 và −0.4 là URL Tranco, và hai đỉnh Tranco này nằm sát vùng phishing. Đây là lý do URL Tranco hay bị đoán nhầm hơn URL tinnhiem.

Số liệu: `outputs/component_statistics.csv`, `outputs/feature_label_correlation.csv`, `outputs/feature_correlation.csv`.

### 4.6 So sánh hai phương pháp giảm chiều

| | PCA | LDA |
|---|---|---|
| Loại | Không giám sát (không dùng nhãn) | Có giám sát (dùng nhãn) |
| Mục tiêu | Giữ nhiều phương sai nhất | Tách hai lớp xa nhất |
| Số thành phần tối đa | 21 (bằng số feature) | 1 (= số lớp − 1) |
| Phương sai giữ được | 5 PC: 80.3%; 7 PC: 90.3% | 0.3% |
| Tương quan với nhãn (thành phần tốt nhất) | yếu, \|r\| ≤ 0.24 | mạnh, r = +0.70 |
| AUC val (thành phần tốt nhất) | 0.70 (PC3) | **0.885** |
| Vẽ được theo cặp | Có (4.3) | Không, chỉ có 1 trục (4.4) |
| Khi làm đầu vào cho mô hình (mục 8.1) | Logistic Regression kém hẳn (val 0.796 → 0.616) | Gần như không mất điểm (0.796 → 0.786), giúp Gaussian NB (0.610 → 0.785) |

**Kết luận:** PCA hữu ích để **hiểu cấu trúc** dữ liệu (nhóm feature trùng thông tin, URL bất thường, trực quan hóa 2D), nhưng không phù hợp để giảm chiều cho bài toán phân loại này. LDA giữ đúng thông tin cần cho việc phân loại, nhưng chỉ cho 1 chiều nên khó dùng để khám phá dữ liệu. Hai phương pháp bổ sung cho nhau.

### 4.7 Tóm tắt: phân tích dữ liệu dẫn tới quyết định gì

| Phát hiện | Hệ quả |
|---|---|
| Feature lệch mạnh, nhiều số 0 (2.6, 4.5) | Dùng `log1p` trước khi chuẩn hóa (3.7); Gaussian NB cần xử lý riêng (6.3) |
| Nhiều nhóm feature trùng thông tin (4.1) | PCA nén được nhiều chiều; giả định độc lập của Naive Bayes bị vi phạm (6.3) |
| Không feature đơn lẻ nào tách được hai lớp (4.2) | Cần mô hình kết hợp nhiều feature |
| Sức mạnh của feature số phần lớn đến từ `subdom_cnt`, tức `www.` (4.2) | Đọc mọi kết quả kèm giới hạn ở 3.8 |
| PC hữu ích nhất không phải PC1, và thay đổi giữa train và val (4.3, 4.5) | PCA không phù hợp để giảm chiều cho bài toán này; kiểm chứng ở 8.1 |
| LDA nén còn 1 chiều mà AUC vẫn 0.885 (4.4, 4.6) | LDA là cách giảm chiều tốt hơn PCA ở đây; dùng làm đầu vào ở 8.1 |

---

## 5. Phân cụm dữ liệu (K-Means, GMM)
- **Làm gì:** gom URL thành k nhóm **mà không dùng nhãn** (bỏ qua trường đầu ra), rồi xem các nhóm đó là gì. Dữ liệu: 21 feature số của train, đã qua `log1p` + `StandardScaler`.
- **Tại sao:** nếu URL phishing và benign tự tách thành hai nhóm, bài toán sẽ dễ. Nếu không, ta muốn biết dữ liệu tự chia theo tiêu chí nào.

### 5.1 Hai thuật toán và cách chọn số cụm
**Hai thuật toán:**
- **K-Means:** (1) chọn ngẫu nhiên k điểm làm tâm; (2) gán mỗi URL vào tâm gần nhất; (3) dời mỗi tâm về trung bình các URL của nó; lặp (2)–(3) đến khi tâm không đổi. Kết quả là các cụm "tròn" quanh tâm. Chạy 10 lần với khởi tạo khác nhau, giữ lần tốt nhất.
- **GMM (Gaussian Mixture Model):** mỗi cụm là một phân phối chuẩn nhiều chiều có hình **elip** tùy ý (ma trận hiệp phương sai đầy đủ). Mỗi URL có xác suất thuộc từng cụm, nên các cụm được phép chồng lên nhau.

**Chọn k thế nào khi không có nhãn?** Thử k = 2..10 và dùng các chỉ số sau:

| Chỉ số | Đo cái gì | Tốt khi |
|---|---|---|
| **Inertia (elbow)** | Tổng bình phương khoảng cách từ mỗi URL tới tâm cụm. Luôn giảm khi k tăng; chọn k ở chỗ đường cong "gãy khúc" | Có khúc gãy rõ |
| **Silhouette** | Với mỗi URL: (khoảng cách trung bình tới cụm gần nhất khác − tới cụm của mình) / max của hai số. Từ −1 đến 1 | Cao |
| **Davies–Bouldin** | Trung bình độ "giống nhau" giữa mỗi cụm và cụm giống nó nhất | Thấp |
| **Calinski–Harabasz** | Tỷ lệ phương sai giữa các cụm so với phương sai trong cụm | Cao |
| **BIC** (cho GMM) | Độ khớp dữ liệu trừ đi một khoản phạt theo số tham số, để không chọn k quá lớn | Thấp |

> **❓ Thầy có thể hỏi: K-Means có chắc chắn dừng không? Có tìm được cách chia tốt nhất không?**
> K-Means tối thiểu **inertia** `J = Σᵢ ‖xᵢ − μ_cụm(i)‖²`.
> - **Bước gán:** đưa mỗi điểm về tâm gần nhất. Với tâm cố định, đây là cách gán làm J nhỏ nhất, nên J không tăng.
> - **Bước cập nhật:** với cách gán cố định, điểm m làm `Σ ‖xᵢ − m‖²` nhỏ nhất là **trung bình** của cụm (đạo hàm `−2Σ(xᵢ − m) = 0` ⇒ m = trung bình). Nên J lại không tăng.
>
> J không bao giờ tăng, và chỉ có hữu hạn cách chia n điểm vào k cụm, nên thuật toán **chắc chắn dừng**. Nhưng nó chỉ dừng ở **cực tiểu cục bộ**, phụ thuộc tâm khởi tạo. Vì vậy chạy 10 lần với khởi tạo khác nhau (`n_init = 10`, khởi tạo k-means++) và giữ lần có J nhỏ nhất. Cũng vì J dùng khoảng cách Euclid nên phải chuẩn hóa trước (3.7.2).

> **❓ Thầy có thể hỏi: sao đo quan hệ cụm–nhãn bằng ARI mà không bằng accuracy?**
> Số thứ tự cụm là tùy ý: "cụm 0" ở lần chạy này có thể là "cụm 3" ở lần khác, và số cụm (6) khác số nhãn (2), nên không có cách ghép cụm với nhãn để tính accuracy. ARI chỉ xét **từng cặp URL**: hai cách chia có đồng ý "cặp này cùng nhóm hay khác nhóm" không. Nó không phụ thuộc tên cụm, cho phép số nhóm khác nhau, và đã trừ đi phần trùng do ngẫu nhiên (chia ngẫu nhiên cho ARI ≈ 0).

### 5.2 Quan hệ giữa cụm và đầu ra (đo định lượng)
**Đối chiếu với nhãn (chỉ để đánh giá, không dùng khi phân cụm):**
- **ARI (Adjusted Rand Index):** xét mọi cặp URL, hai cách chia có đồng ý "cặp này cùng nhóm / khác nhóm" không, đã trừ phần trùng do ngẫu nhiên. 0 = như chia ngẫu nhiên, 1 = khớp hoàn toàn.
- **NMI (Normalized Mutual Information):** cụm chứa bao nhiêu thông tin về nhãn, từ 0 đến 1.

Mình đối chiếu cụm với **hai thứ**: nhãn (phishing/benign) và **họ nguồn** của URL (chongluadao, openphish, tinnhiemmang, tinnhiem, tranco).

**Kết quả** (hình `outputs/figures/clustering_selection.png`):
- Silhouette của K-Means chỉ từ 0.26 đến 0.33 (tối đa là 1): dữ liệu có cấu trúc cụm, nhưng các cụm không tách nhau rõ.
- ARI với nhãn cao nhất chỉ **0.07** (K-Means) và 0.19 (GMM): **cụm không trùng với phishing/benign**.
- Ở **cả 9 giá trị k**, ARI với **nguồn** cao hơn ARI với **nhãn**. Dữ liệu tự nhóm theo "URL đến từ danh sách nào" nhiều hơn là theo "URL có lừa đảo không".

**Hồ sơ cụm** (K-Means, k = 6: k có silhouette cao nhất trong 4..8; hình `outputs/figures/cluster_profiles.png`):

| Cụm | Số URL | % phishing | `www.` | Đuôi .vn | Đặc điểm |
|---|---|---|---|---|---|
| 1 | 15,380 (42%) | 64% | **53%** | 36% | Domain trần, có `www.` |
| 0 | 13,241 (36%) | 62% | **0.1%** | 13% | Domain trần, không `www.` |
| 3 | 8,154 (22%) | **96%** | 46% | 2% | Không phải .vn, nhiều chữ số |
| 2 | 102 | 92% | 7% | 5% | Có đường dẫn, URL dài |
| 5 | 27 | 100% | 30% | 0% | Có tham số truy vấn, nhiều chữ số, nhiều dấu gạch ngang |
| 4 | 5 | 100% | 100% | 0% | URL cực dài (trung vị 154 ký tự) |

Đọc bảng:
- **Hai cụm lớn nhất (78% dữ liệu) khác nhau chủ yếu ở việc có `www.` hay không** (53% so với 0.1%), còn tỷ lệ phishing gần như bằng nhau (64% và 62%). Không cần nhãn, K-Means vẫn tự tìm ra đúng dấu vết thu thập `www.` của mục 3.8.
- Cụm 3 gần như thuần phishing: URL nước ngoài (không phải .vn) với nhiều chữ số.
- Ba cụm tí hon (134 URL, chủ yếu từ openphish) là các URL bất thường: dài, có đường dẫn, có tham số. K-Means tách chúng ra như ngoại lai.

*Ví dụ với A, B, C:*

| URL | Rơi vào cụm |
|---|---|
| A `www.abcbank-xacthuc.com/dang-nhap?id=12345` | Cụm 5 (có tham số truy vấn, nhiều chữ số) |
| B `dichvucong.gov.vn/p/home/dvc-trang-chu.html` | Cụm 2 (có đường dẫn, URL dài) |
| C `www.shopee.vn` | **Cụm 1** (có `www.`) |
| C `shopee.vn` | **Cụm 0** (không `www.`) |

Cùng một trang Shopee mà nằm ở hai cụm khác nhau, chỉ vì có hay không có `www.`.

### 5.3 Trực quan hóa cụm
Hình `outputs/figures/cluster_scatter.png` vẽ train lên mặt phẳng PC1–PC2: **màu = cụm** (K-Means bên trái, GMM bên phải, cùng k = 6), **hình dạng điểm = nhãn** (tròn = benign, chữ x = phishing). Trong cùng một màu có lẫn cả hai hình dạng: cụm không trùng với nhãn, đúng như ARI thấp ở 5.2.

Số liệu: `outputs/clustering_selection.csv`, `outputs/cluster_profiles.csv`.

### 5.4 Kết luận phân cụm
Dữ liệu có cấu trúc cụm, nhưng **cụm khớp với nguồn thu thập hơn là với nhãn**, và hai cụm lớn nhất tách nhau theo `www.`. Phân cụm không tự tách được phishing khỏi benign; nó xác nhận lại hai giới hạn của dataset đã thấy ở mục 4: dữ liệu phân nhóm theo nguồn, và dấu vết `www.` (Phụ lục A.3 kiểm tra thêm điều này).

---

## 6. Hai mô hình: Logistic Regression và Gaussian Naive Bayes

Đề bài yêu cầu so sánh các mô hình khác nhau về bản chất. Hai mô hình giữa kì được chọn vì chúng đối lập nhau ở cả hai tiêu chí:

| | Logistic Regression | Gaussian Naive Bayes |
|---|---|---|
| Loại | **Phân biệt** (discriminative): học thẳng P(nhãn \| URL) | **Sinh** (generative): học P(URL \| nhãn) của từng lớp, rồi dùng định lý Bayes |
| Biên quyết định | **Tuyến tính** (một siêu phẳng) | **Phi tuyến** (đường cong bậc hai, vì mỗi lớp có phương sai riêng) |
| Giả định về dữ liệu | Gần như không có | Feature độc lập khi biết nhãn, mỗi feature có phân phối chuẩn |
| Siêu tham số chính | `C` (mức regularization) | `var_smoothing` |

Cả hai được chạy trên **bốn loại đầu vào** để so sánh dữ liệu gốc với dữ liệu đã giảm chiều:

| Đầu vào | Gồm | Số chiều |
|---|---|---|
| `num` | 21 feature số (3.3) | 21 |
| `num+tld` | 21 feature số + one-hot đuôi domain (3.5) | 42 |
| `pca` | `num+tld` → PCA giữ 1/3 số chiều | 14 |
| `lda` | `num+tld` → LDA | 1 |

Code: `src/phishing_ml/models.py`. Chạy riêng: `python -m phishing_ml.cli models` (≈1 phút). Báo cáo đầy đủ: `outputs/MODELS.md`.

### 6.1 Dummy (mốc so sánh tối thiểu)
- **Làm gì:** luôn đoán lớp xuất hiện nhiều nhất trong train (phishing), không nhìn vào dữ liệu.
- **Tại sao cần:** để biết một model "thật" có hơn đoán mò không. Dummy đạt accuracy **78.5% trên val** mà không học gì. Vậy model đạt 80% accuracy chưa chắc đã giỏi (mục 7.2).

### 6.2 Logistic Regression
- **Cách hoạt động:** gán cho mỗi feature một trọng số `w`, tính điểm `s = b + w₁·x₁ + … + wₙ·xₙ`, rồi đưa qua hàm sigmoid `P = 1 / (1 + e^(−s))` để được xác suất phishing từ 0 đến 1. Nếu `P ≥ 0.5` thì kết luận phishing. Vì điểm `s` là tổng có trọng số, tập các URL có `P = 0.5` là một siêu phẳng: biên quyết định tuyến tính.
- **Học thế nào:** tìm `w` để tổng log-loss trên train nhỏ nhất, cộng thêm một khoản phạt `‖w‖²` (regularization L2) để trọng số không quá lớn.
- **Siêu tham số `C`:** điều chỉnh mức phạt. C nhỏ thì phạt nặng, model đơn giản, ít học thuộc; C lớn thì model bám sát dữ liệu hơn. Thử C = 0.01, 0.1, 1, 10, 100 và chọn trên val: **C = 1** (mục 8.3).
- **Ví dụ** (đầu vào `num+tld`):

  | URL | P(phishing) | Kết luận |
  |---|---|---|
  | A `www.abcbank-xacthuc.com/dang-nhap?id=12345` | 1.00 | phishing ✅ |
  | B `dichvucong.gov.vn/p/home/...` | 0.00 | benign ✅ |
  | C `www.shopee.vn` | **0.80** | **phishing** ❌ |
  | C `shopee.vn` | 0.09 | benign ✅ |

- **Dễ giải thích:** trọng số cho biết feature nào đẩy về phía nào (feature đã chuẩn hóa nên so sánh được với nhau). Các trọng số lớn nhất:

  | Feature | Trọng số | Đọc là |
  |---|---|---|
  | đuôi `gov.vn` | −10.25 | Đẩy mạnh về benign |
  | đuôi `edu.vn` | −6.03 | Đẩy về benign |
  | `subdom_cnt` | **+4.51** | Nhiều subdomain (gồm `www.`) → phishing hơn. Đây là lý do C `www.shopee.vn` bị báo nhầm |
  | đuôi `vip` / `top` / `xyz` | +2.83 / +2.55 / +2.36 | Đuôi rẻ, hay bị lạm dụng → phishing |
  | `digit_ratio` | +2.45 | Nhiều chữ số → phishing hơn |

> **❓ Thầy có thể hỏi: trọng số của Logistic Regression có ý nghĩa gì chính xác?**
> Đảo hàm sigmoid: từ `P = 1/(1 + e^(−s))` suy ra `P/(1 − P) = e^s`, tức **`log(P/(1 − P)) = s = b + w₁x₁ + … + wₙxₙ`**. Đại lượng `P/(1 − P)` là **odds** (tỷ lệ cược phishing so với benign). Vậy tăng `xⱼ` thêm 1 đơn vị (ở đây là 1 độ lệch chuẩn, vì đã chuẩn hóa) thì log-odds tăng đúng `wⱼ`, tức odds **nhân với `e^wⱼ`**, bất kể các feature khác đang bằng bao nhiêu. Ví dụ cột `gov.vn` = 1 nhân odds với e^(−10.25) ≈ 0.00004: gần như chắc chắn benign.

> **❓ Thầy có thể hỏi: vì sao biên quyết định là tuyến tính? Vì sao dùng log-loss mà không dùng bình phương sai số?**
> - `P ≥ 0.5` ⇔ `e^(−s) ≤ 1` ⇔ `s ≥ 0` ⇔ `b + w·x ≥ 0`. Tập `{x : b + w·x = 0}` là một siêu phẳng: biên tuyến tính. Sigmoid chỉ biến điểm thành xác suất, không làm biên cong.
> - Log-loss `−[y·log P + (1 − y)·log(1 − P)]` chính là **âm log-likelihood** khi coi nhãn là biến Bernoulli với xác suất P, nên tối thiểu log-loss = ước lượng hợp lý cực đại. Quan trọng hơn: với Logistic Regression, log-loss là hàm **lồi** theo w, cộng thêm `‖w‖²` thì **lồi chặt**, nên có **đúng một cực tiểu toàn cục** và lbfgs chắc chắn tìm được nó. Bình phương sai số đặt sau sigmoid thì không lồi, có thể kẹt ở cực tiểu cục bộ.

### 6.3 Gaussian Naive Bayes
- **Cách hoạt động:** học xem URL của **từng lớp** "trông như thế nào", rồi dùng định lý Bayes để đảo lại:

  ```text
  P(lớp | x) ∝ P(lớp) × P(x₁ | lớp) × P(x₂ | lớp) × … × P(xₙ | lớp)
  ```

  Hai giả định:
  1. **"Naive"**: các feature độc lập với nhau khi đã biết lớp, nên được phép nhân từng xác suất riêng lẻ.
  2. **"Gaussian"**: mỗi feature trong mỗi lớp có phân phối chuẩn. Model chỉ cần học trung bình và phương sai của từng feature trong từng lớp, trên train.

  Vì lớp benign và lớp phishing có phương sai khác nhau, biên quyết định là một đường cong bậc hai (phi tuyến).
- **Siêu tham số:** `var_smoothing` cộng thêm một lượng nhỏ vào mọi phương sai, để không có phương sai nào bằng 0. Thử 1e-9, 1e-6, 1e-3, 0.1 và chọn trên val: **0.1**.
- **Vì sao Gaussian NB "ngây thơ" thật sự trên dữ liệu này:** các feature như `query_len`, `qm_cnt`, `path_len` **luôn bằng 0 ở URL benign** trong train. Phương sai của chúng trong lớp benign gần bằng 0, nên Gaussian của lớp benign là một cái "kim" tại 0. Hệ quả:
  - URL nào có đường dẫn hoặc tham số bị đẩy hẳn về phishing. Với NB dùng nguyên 21 feature, **B (Cổng dịch vụ công) bị chấm P(phishing) = 1.00**, chỉ vì B có đường dẫn `/p/home/...`.
  - Ngược lại, URL không có tham số (gần như toàn bộ phishing) bị kéo về benign: NB thô bỏ sót 5,489/5,705 URL phishing trên val.
- **Cách sửa: bỏ feature gần như hằng số.** Trước khi đưa vào NB, bỏ các cột bằng 0 ở ít nhất 99% URL train (danh sách cột bị bỏ học trên train). Với đầu vào `num`, NB còn 13/21 feature. Bước này giúp val macro-F1 của NB (đầu vào `num+tld`) tăng từ 0.46 lên 0.61. Có thể bật hoặc tắt bước này như một siêu tham số, chọn trên val. Code: `NearConstantDrop` trong `transformers.py`.
- **Ví dụ** (NB đã chỉnh, đầu vào `num+tld`; so với Logistic Regression ở 6.2):

  | URL | Logistic Regression | Gaussian NB |
  |---|---|---|
  | A `www.abcbank-xacthuc.com/dang-nhap?id=12345` | 1.00 ✅ | 1.00 ✅ |
  | B `dichvucong.gov.vn/p/home/...` | 0.00 ✅ | 0.00 ✅ |
  | C `www.shopee.vn` | **0.80** ❌ | 0.03 ✅ |
  | C `shopee.vn` | 0.09 ✅ | 0.04 ✅ |

  Logistic Regression mắc bẫy `www.` (mục 3.8), còn NB trong ví dụ này thì không. Nhưng tính trên toàn bộ val, NB kém hơn nhiều (mục 8): đúng ở vài ví dụ không có nghĩa là tốt hơn trên toàn bộ dữ liệu.

> **❓ Thầy có thể hỏi: vì sao biên quyết định của Gaussian NB là đường cong bậc hai? Khi nào nó thành tuyến tính?**
> NB kết luận phishing khi `log P(1 | x) − log P(0 | x) > 0`. Thay mật độ Gaussian `N(xⱼ; μ, σ²) = exp(−(xⱼ − μ)²/(2σ²)) / √(2πσ²)` vào:
> ```text
> log P(1|x) − log P(0|x) = log(π₁/π₀)
>     + Σⱼ [ (xⱼ − μ₀ⱼ)² / (2σ₀ⱼ²)  −  (xⱼ − μ₁ⱼ)² / (2σ₁ⱼ²)  +  log(σ₀ⱼ / σ₁ⱼ) ]
> ```
> (π là tỷ lệ mỗi lớp trên train.) Khai triển bình phương, hệ số của `xⱼ²` là `(1/σ₀ⱼ² − 1/σ₁ⱼ²) / 2`. Nếu hai lớp có phương sai khác nhau thì hệ số này khác 0: biên là **mặt bậc hai**. Nếu mọi feature có cùng phương sai ở hai lớp (σ₀ⱼ = σ₁ⱼ) thì các `xⱼ²` triệt tiêu, biên thành **tuyến tính**, và NB khi đó có cùng dạng với Logistic Regression.

> **❓ Thầy có thể hỏi: vì sao một feature "luôn bằng 0 ở benign" lại phá hỏng NB?**
> Nhìn số hạng `−(xⱼ − μ)² / (2σ²) − log σ` của lớp benign. Trên train, `query_len`, `qm_cnt`, `eq_cnt` bằng 0 ở **100%** URL benign, nên σ_benign = 0 đúng nghĩa đen; chỉ còn `var_smoothing` giữ nó khác 0.
> - URL có `xⱼ = 0`: số hạng `−log σ` rất lớn (σ nhỏ) → **thưởng** lớn cho lớp benign.
> - URL có `xⱼ ≠ 0`: số hạng `−(xⱼ)²/(2σ²)` âm cực lớn → **phạt** cực lớn cho lớp benign, gần như chắc chắn thành phishing.
>
> Một feature duy nhất như vậy đủ áp đảo mọi feature khác, vì NB **cộng** các log-likelihood như thể chúng độc lập. Đó là lý do B (có đường dẫn) bị chấm 1.00 và gần như mọi phishing không có tham số bị đẩy về benign. Cách sửa trong đồ án: bỏ các cột bằng 0 ở ≥ 99% URL train, và chọn `var_smoothing` trên val.

> **❓ Thầy có thể hỏi: mô hình sinh và mô hình phân biệt, cái nào tốt hơn?**
> Không có câu trả lời chung. **Ng & Jordan (2002)**, *On discriminative vs. generative classifiers: a comparison of logistic regression and naive Bayes* (NIPS), cho thấy: Naive Bayes tiến về sai số tiệm cận của nó **nhanh hơn** (cần ít dữ liệu hơn), nhưng sai số tiệm cận của Logistic Regression **thấp hơn hoặc bằng**, vì nó không phải trả giá cho giả định sai về P(x | lớp). Với ít dữ liệu NB có thể thắng; với nhiều dữ liệu LR thường thắng. Ở đây có ~37,000 URL train, và giả định của NB bị vi phạm nặng (feature tương quan 0.9+, feature đếm không chuẩn), nên LR thắng là đúng như lý thuyết dự đoán. Mục 8.4 cũng cho thấy giảm train còn ~26,000 URL không đổi kết quả: cả hai đã ở vùng "đủ dữ liệu".

---

## 7. Đánh giá thế nào cho đúng

### 7.1 Ba tập dữ liệu, ba vai trò
```text
train ──► model học tham số (trọng số, trung bình, phương sai, trục PCA/LDA, ...)
val   ──► so sánh các siêu tham số (C, var_smoothing, ...) ──► chọn cấu hình tốt nhất
test  ──► chấm điểm cấu hình đã chọn, chỉ để báo cáo
```
Tại sao không chọn trên test? Nếu nhìn điểm test, sửa model, rồi nhìn lại, ta đang gián tiếp "học" trên test và con số cuối sẽ đẹp hơn thực tế. Trong phần giữa kì, mọi siêu tham số đều được chọn trên val; test chỉ dùng để báo cáo.

### 7.2 Các metric và "nghịch lý accuracy"
Mọi metric đều coi **phishing là lớp dương**. Lấy kết quả thật của Logistic Regression (`num+tld`, C = 1) trên test làm ví dụ:

| | Đoán benign | Đoán phishing |
|---|---|---|
| **Thật là benign** (3,845) | TN = 3,189 | FP = 656 (báo nhầm) |
| **Thật là phishing** (5,096) | FN = 112 (bỏ sót) | TP = 4,984 |

| Metric | Công thức | Ý nghĩa | Giá trị |
|---|---|---|---|
| Accuracy | (TP+TN) / tổng | Tỷ lệ đoán đúng | 0.914 |
| Precision | TP / (TP+FP) | Trong các URL bị báo phishing, bao nhiêu là phishing thật | 0.884 |
| Recall | TP / (TP+FN) | Trong các URL phishing, bắt được bao nhiêu | 0.978 |
| Specificity | TN / (TN+FP) | Trong các URL benign, bao nhiêu được cho qua đúng | 0.829 |
| F1 | Trung bình điều hòa của precision và recall | Cân bằng giữa báo nhầm và bỏ sót | 0.928 |
| **macro-F1** | Trung bình F1 của lớp phishing và F1 của lớp benign | **Mỗi lớp quan trọng như nhau**, không phụ thuộc lớp nào đông hơn | 0.910 |
| ROC-AUC | Xác suất model chấm điểm một URL phishing cao hơn một URL benign ngẫu nhiên | Chất lượng xếp hạng, không phụ thuộc ngưỡng | 0.974 |

**Nghịch lý accuracy:** trên val, dummy "luôn đoán phishing" đạt accuracy **0.785**, còn Gaussian NB (`num+tld`) chỉ đạt **0.667**. Nhìn accuracy thì dummy "tốt hơn". Nhưng dummy không nhận ra được URL benign nào, nên macro-F1 của nó chỉ **0.44**, còn NB đạt 0.61. Vì vậy đồ án luôn so với dummy, và chốt kết quả bằng **macro-F1**, không chốt bằng accuracy.

> **❓ Thầy có thể hỏi: sao không dùng F1 bình thường mà dùng macro-F1?**
> F1 bình thường chỉ tính cho lớp dương (phishing). Dummy "luôn đoán phishing" có recall = 1 và precision = tỷ lệ phishing = 0.785 trên val, nên F1 = 2·0.785·1/(0.785 + 1) ≈ **0.88**: rất cao dù model không học gì. Macro-F1 lấy trung bình F1 của **cả hai lớp**. F1 của lớp benign của dummy bằng 0, nên macro-F1 chỉ còn (0.88 + 0)/2 = **0.44**. Một model phải nhận ra được cả benign lẫn phishing mới có macro-F1 cao.

> **❓ Thầy có thể hỏi: vì sao ROC-AUC bằng "xác suất xếp phishing trên benign"?**
> Đường ROC vẽ TPR theo FPR khi quét ngưỡng từ cao xuống thấp. Diện tích dưới đường này bằng tỷ lệ các cặp (một URL phishing, một URL benign) mà model chấm điểm phishing **cao hơn** (đây là thống kê Mann–Whitney U chia cho n₁·n₀). Vì chỉ dùng **thứ tự** các điểm số nên AUC không phụ thuộc ngưỡng 0.5 và không đổi khi tỷ lệ phishing/benign của tập thay đổi. AUC = 0.5 là đoán mò, 1 là xếp hoàn hảo.

### 7.3 Chia train:val theo các tỷ lệ 4:1, 7:3, 6:4
Đề bài yêu cầu thử nhiều tỷ lệ chia train:val. Cách làm:
1. **Giữ nguyên test chính thức**, để mọi tỷ lệ được chấm trên cùng một bộ test.
2. Gộp train và val chính thức thành một khối 44,175 URL.
3. Chia lại khối này theo tỷ lệ 4:1 (80% train), 7:3 (70%) và 6:4 (60%). Phép chia **tách theo domain** (`GroupShuffleSplit`): mọi URL cùng một domain nằm cùng một phía, để model không "nhìn thấy" domain của val khi train (giống cách tác giả dataset chia, mục 2.4).
4. Mỗi tỷ lệ lặp lại với **5 seed ngẫu nhiên**, báo cáo trung bình ± độ lệch chuẩn, để biết kết quả có ổn định không.

Khác biệt quan trọng: phép chia này **ngẫu nhiên**, nên train và val thuộc cùng giai đoạn thời gian. Phép chia chính thức thì **theo thời gian** (val mới hơn train). So sánh hai cách chia giúp tách hai nguyên nhân làm điểm val thấp hơn train: overfit, và dữ liệu thay đổi theo thời gian (mục 8.4).

### 7.4 Kiểm tra overfit
**Overfit** (học thuộc) là khi model rất giỏi trên train nhưng kém trên dữ liệu chưa thấy. Dấu hiệu: **chênh lệch train − val lớn**, và chênh lệch này **giảm khi tăng regularization** (C nhỏ hơn). Đồ án kiểm tra theo hai cách:
- Quét C từ 0.01 đến 100 và xem chênh lệch train − val thay đổi thế nào (mục 8.3).
- So chênh lệch train − val ở phép chia ngẫu nhiên với phép chia theo thời gian (mục 8.4).

> **❓ Thầy có thể hỏi: train cao hơn val 0.07, sao dám nói không overfit?**
> Có hai nguyên nhân có thể làm val thấp hơn train, và mỗi nguyên nhân để lại một "dấu vân tay" khác nhau:
>
> | | Overfit (học thuộc) | Dữ liệu thay đổi theo thời gian |
> |---|---|---|
> | Tăng regularization (giảm C) | Chênh lệch **thu hẹp** | Chênh lệch **gần như không đổi** |
> | Chia val ngẫu nhiên cùng giai đoạn với train | Chênh lệch **vẫn còn** | Chênh lệch **biến mất** |
> | Quan sát thực tế | | C từ 100 xuống 0.01: +0.072 → +0.077 (8.3). Chia ngẫu nhiên: chênh lệch ≈ −0.01 (8.4) |
>
> Cả hai phép thử đều khớp với cột "dữ liệu thay đổi theo thời gian". Thêm nữa, Logistic Regression chỉ có 43 tham số (42 trọng số + hệ số chặn) cho ~37,000 URL: rất ít khả năng học thuộc.

> **❓ Thầy có thể hỏi: sao phải chia theo domain? Chia ngẫu nhiên từng URL thì sao?**
> Nếu `abc-scam.xyz/a` nằm ở train và `abc-scam.xyz/b` nằm ở val, model chỉ cần "nhớ" domain `abc-scam.xyz` là đoán đúng, và điểm val đo khả năng **nhớ** chứ không đo khả năng **tổng quát hóa** sang domain lạ. Ngoài đời, kẻ lừa đảo liên tục đăng ký domain mới, nên thứ cần đo là khả năng nhận ra domain chưa từng thấy. `GroupShuffleSplit` theo domain đảm bảo điều đó.
---

## 8. Kết quả giữa kì

Mọi số liệu trong mục này được sinh tự động bởi `python -m phishing_ml.cli models` và ghi ra `outputs/MODELS.md`, `outputs/model_*.csv`.

### 8.1 Hai mô hình trên bốn loại đầu vào
Siêu tham số chọn trên val: Logistic Regression C = 1; Gaussian NB `var_smoothing` = 0.1, có bỏ feature gần hằng số. Số liệu là macro-F1 (hình `outputs/figures/models_macro_f1.png`).

| Đầu vào | Số chiều (LR / NB) | LR val | NB val | LR test | NB test |
|---|---|---|---|---|---|
| `num`: 21 feature số | 21 / 13 | 0.780 | 0.539 | 0.899 | 0.678 |
| `num+tld`: + đuôi domain (one-hot) | 42 / 34 | **0.796** | 0.610 | **0.910** | 0.789 |
| `pca`: PCA giữ 1/3 số chiều | 14 / 14 | 0.616 | 0.629 | 0.798 | 0.837 |
| `lda`: LDA | 1 / 1 | 0.786 | **0.785** | 0.908 | **0.907** |
| Dummy (luôn đoán phishing) | 0 | 0.440 | | 0.363 | |

Rút ra:
1. **Logistic Regression tốt hơn Gaussian NB rõ rệt trên dữ liệu gốc** (`num+tld`: val 0.796 so với 0.610). NB thua vì cả hai giả định đều bị vi phạm (mục 6.3): các feature đếm không có phân phối chuẩn, và nhiều feature trùng thông tin (`url_len` và `letter_cnt` tương quan 0.95) nên bằng chứng bị cộng nhiều lần.
2. **Thêm đuôi domain (thuộc tính category) giúp cả hai mô hình:** Logistic Regression val 0.780 → 0.796, test 0.899 → 0.910; Gaussian NB val 0.539 → 0.610.
3. **PCA làm Logistic Regression kém hẳn** (val 0.796 → 0.616), đúng như phân tích ở 4.3: PCA giữ hướng có phương sai lớn, không phải hướng tách nhãn. Với NB, PCA lại nhích lên một chút (0.610 → 0.629): các thành phần chính không tương quan với nhau, gần với giả định độc lập của NB hơn.
4. **LDA nén còn 1 chiều mà gần như không mất gì** với Logistic Regression (0.796 → 0.786), và **cứu Gaussian NB** (0.610 → 0.785): chỉ còn một chiều thì không còn giả định độc lập nào để vi phạm. Trên 1 chiều, cả hai mô hình chỉ còn là **một ngưỡng** trên trục LDA, nên kết quả gần như trùng nhau (khác nhau ở 101/7,266 URL val).
5. Mọi mô hình đều hơn hẳn dummy.

### 8.2 Nhìn kỹ hơn: ma trận nhầm lẫn, ROC, xác suất
Đầu vào `num+tld` (hình `outputs/figures/models_confusion_roc.png`):

| Metric | LR val | NB val | LR test | NB test |
|---|---|---|---|---|
| Accuracy | 0.876 | 0.667 | 0.914 | 0.790 |
| Precision | 0.893 | 0.878 | 0.884 | 0.876 |
| Recall | **0.956** | 0.669 | **0.978** | 0.735 |
| Specificity | 0.581 | **0.660** | 0.829 | **0.862** |
| macro-F1 | **0.796** | 0.610 | **0.910** | 0.789 |
| ROC-AUC | **0.922** | 0.762 | **0.974** | 0.911 |

Đọc bảng:
- **Hai mô hình sai theo hai kiểu khác nhau.** Logistic Regression bắt gần hết phishing (recall 0.96 trên val) nhưng báo nhầm nhiều URL benign (654/1,561 trên val). Gaussian NB thận trọng hơn với benign (specificity cao hơn) nhưng bỏ sót 1,891/5,705 URL phishing trên val.
- **ROC-AUC** đo chất lượng xếp hạng, không phụ thuộc ngưỡng 0.5. Logistic Regression vẫn hơn (0.922 so với 0.762 trên val), nên khoảng cách giữa hai mô hình không chỉ do chọn ngưỡng.
- **Phân phối xác suất** (hình `outputs/figures/models_probabilities.png`): cả hai mô hình đều cho nhiều xác suất sát 0 hoặc 1 (NB 47%, LR 49% số URL val có P < 0.05 hoặc > 0.95).

### 8.3 Regularization và overfit
Quét siêu tham số, chọn theo val (số liệu `outputs/model_regularization.csv`; macro-F1, đầu vào `num+tld`):

**Logistic Regression:**

| C | 0.01 | 0.1 | **1** | 10 | 100 |
|---|---|---|---|---|---|
| Train | 0.842 | 0.865 | 0.867 | 0.867 | 0.868 |
| Val | 0.765 | 0.793 | **0.796** | 0.795 | 0.795 |
| Chênh train − val | +0.077 | +0.072 | +0.072 | +0.072 | +0.072 |

**Gaussian Naive Bayes:**

| `var_smoothing` | 1e-9 | 1e-6 | 1e-3 | **0.1** |
|---|---|---|---|---|
| Val, giữ mọi feature | 0.395 | 0.418 | 0.462 | 0.424 |
| Val, bỏ feature gần hằng số | 0.605 | 0.580 | 0.568 | **0.610** |

Rút ra:
- **Logistic Regression không overfit đáng kể.** Nếu có overfit, chênh lệch train − val phải giảm rõ khi tăng regularization (C nhỏ). Ở đây chênh lệch gần như không đổi (+0.077 ở C = 0.01, +0.072 ở C = 100), và C quá nhỏ còn làm val kém đi (underfit). Từ C = 1 trở lên điểm val gần như không đổi, nên chọn C = 1.
- **Với Gaussian NB, việc bỏ feature gần hằng số quan trọng hơn nhiều so với `var_smoothing`** (+0.15 so với tối đa +0.07).
- Vậy chênh lệch +0.07 của Logistic Regression đến từ đâu? Mục 7.4 trả lời.

### 8.4 Chia train:val theo 4:1, 7:3, 6:4
Cách làm ở mục 7.3. Kết quả với đầu vào `num+tld`, macro-F1 trung bình ± độ lệch chuẩn qua 5 seed (hình `outputs/figures/models_split_ratios.png`):

| Tỷ lệ | Số URL train / val | LR train | LR val | LR test | NB val | NB test |
|---|---|---|---|---|---|---|
| 4:1 | 35,077 / 9,098 | 0.856 ± 0.003 | 0.870 ± 0.011 | 0.909 | 0.740 ± 0.027 | 0.798 |
| 7:3 | 30,665 / 13,510 | 0.856 ± 0.005 | 0.866 ± 0.010 | 0.910 | 0.737 ± 0.027 | 0.798 |
| 6:4 | 26,173 / 18,002 | 0.853 ± 0.007 | 0.867 ± 0.008 | 0.910 | 0.741 ± 0.025 | 0.796 |

Rút ra:
- **Tỷ lệ chia gần như không ảnh hưởng.** Bớt train từ 80% xuống 60% không làm giảm điểm: hơn 26,000 URL đã đủ cho các mô hình ít tham số này. Độ lệch chuẩn giữa các seed nhỏ (≈0.01 với Logistic Regression), nên kết quả ổn định.
- **Xác nhận không overfit.** Khi val được chia ngẫu nhiên (cùng giai đoạn với train), val của Logistic Regression còn nhỉnh hơn train một chút (chênh lệch ≈ −0.01). Chênh lệch +0.07 ở phép chia chính thức vì vậy đến từ việc **dữ liệu thay đổi theo thời gian** (val được thu thập ở giai đoạn sau, có tỷ lệ phishing khác train), không phải từ học thuộc.
- **Chia ngẫu nhiên cho kết quả lạc quan hơn:** val ≈ 0.87 so với 0.80 khi chia theo thời gian. Nếu chỉ chia ngẫu nhiên, ta sẽ đánh giá mô hình tốt hơn thực tế. Vì vậy mô hình vẫn được chọn trên val theo thời gian.
- **Thứ hạng hai mô hình không đổi** ở mọi tỷ lệ.

Bảng đủ 2 mô hình × 4 đầu vào × 3 tỷ lệ: `outputs/MODELS.md` mục 4.

### 8.5 Kết luận giữa kì
1. **Logistic Regression** với 21 feature số + one-hot đuôi domain là cấu hình tốt nhất: test macro-F1 0.910, ROC-AUC 0.974.
2. **Gaussian Naive Bayes** kém hơn vì giả định độc lập và phân phối chuẩn bị vi phạm. Hai cách giúp NB: bỏ feature gần hằng số (0.46 → 0.61 trên val) và giảm chiều bằng LDA (0.61 → 0.785).
3. **LDA tốt hơn PCA** cho bài toán này: LDA dùng nhãn nên giữ đúng hướng tách lớp; PCA giữ hướng phương sai lớn, vốn không phải hướng phân biệt phishing.
4. **Không có overfit đáng kể.** Khoảng cách train − val đến từ dữ liệu thay đổi theo thời gian.
5. **Giới hạn của dữ liệu:** dữ liệu tự nhóm theo nguồn thu thập (5), và một phần lớn sức mạnh của feature số đến từ dấu vết `www.` (3.8, 4.2). Ví dụ C cho thấy hậu quả: Logistic Regression báo nhầm `www.shopee.vn` là phishing.

---

## 9. Đối chiếu với yêu cầu giữa kì

| Yêu cầu của đề | Đã làm ở đâu |
|---|---|
| Mô tả cấu trúc dữ liệu (các cột, số bản ghi), nguồn dữ liệu | 2.1–2.4 |
| Thống kê mô tả, tỷ lệ nhãn | 2.6, `outputs/DATA_ANALYSIS.md` mục A0 |
| Xử lý dữ liệu lỗi, thiếu, trùng | 3.1, 3.6 |
| Thuộc tính category → one-hot | 3.5 |
| Chuẩn hóa dữ liệu và mô tả dữ liệu sau chuẩn hóa; lý do chọn cách chuẩn hóa (có thí nghiệm) | 3.7 (3.7.1–3.7.4), 2.6 |
| Ít nhất 2 phương pháp giảm chiều | PCA (4.3), LDA (4.4) |
| Tham số thống kê của dữ liệu, tương quan giữa các feature | 2.6, 4.1 |
| Đánh giá các thành phần chính theo tham số thống kê | 4.5: `component_statistics.csv` |
| Vẽ từng cặp thành phần chính, phương sai giải thích | 4.3: `pca_pairs.png`, `pca_explained_variance.png`; 4.4 (LDA) |
| Quan hệ của các chiều chính với đầu ra, tương quan tuyến tính | 4.2, 4.5: `feature_correlation.png`, `features_by_label.png`, `components_vs_label.png` |
| So sánh các phương pháp giảm chiều | 4.6 |
| Phân cụm (K-Means, GMM), đánh giá quan hệ cụm–đầu ra bằng độ đo định lượng | 5.1, 5.2 (ARI, NMI) |
| Trực quan hóa cụm (màu = cụm, hình dạng = nhãn) | 5.3: `cluster_scatter.png` |
| Ít nhất 2 mô hình (sinh / phân biệt, tuyến tính / phi tuyến) | 6: Logistic Regression, Gaussian Naive Bayes |
| So sánh dữ liệu gốc và dữ liệu đã giảm chiều | 8.1 |
| Chia train:val theo 4:1, 7:3, 6:4 | 7.3, 8.4 |
| Kiểm tra overfit, regularization | 7.4, 8.3, 8.4 |
| Mã nguồn, hướng dẫn chạy | `src/`, mục [Cài đặt và chạy](#cài-đặt-và-chạy) |

---

## 10. Câu hỏi có thể bị hỏi khi thuyết trình

Tổng hợp các câu kiểm tra hiểu sâu. Cột "Trả lời ngắn" là câu nói được ngay; giải thích đầy đủ, chứng minh và số liệu nằm ở mục ghi bên cạnh (các khối "❓ Thầy có thể hỏi").

**Dữ liệu và tiền xử lý**

| Câu hỏi | Trả lời ngắn | Chi tiết |
|---|---|---|
| Vì sao dùng `log1p`? | Feature đếm lệch phải mạnh (`url_len` skew 3.9, `digit_cnt` 8.6); log đổi tỷ lệ thành hiệu và đưa về gần đối xứng (0.4, 1.0). `log1p` vì có rất nhiều số 0. Cơ sở: Box–Cox 1964, Tukey 1977 | 3.7.1 |
| Vì sao `StandardScaler`? | Phạt L2 chỉ công bằng khi các feature cùng thang đo; tối ưu hội tụ nhanh hơn (507 → 63 vòng lặp); PCA/K-Means dựa trên phương sai và khoảng cách (không chuẩn hóa thì PC1 chiếm 81.6%) | 3.7.2 |
| Sao `log1p` trước, scaler sau? | Scaler tạo số âm, `log(1 + x)` không xác định khi x ≤ −1 | 3.7.3 |
| Có chứng minh được `log1p` + scaler giúp mô hình tốt hơn không? | Không phải lúc nào cũng giúp. Đã đo: LR gần như không đổi (val 0.792–0.798); PCA cần chuẩn hóa; Gaussian NB tốt nhất với "chỉ `log1p`". Giữ chung một cách tiền xử lý để so sánh mô hình công bằng | 3.7.4 |
| Gaussian NB có cần chuẩn hóa không? | Về lý thuyết không: NB không đổi khi feature bị nhân/cộng hằng số (có test kiểm chứng). Chỉ ảnh hưởng qua `var_smoothing` | 3.7.4 |
| Vì sao one-hot mà không đánh số đuôi domain? | Đánh số tạo thứ tự giả; one-hot cho mỗi đuôi một trọng số riêng | 3.5 |
| One-hot có bị dummy variable trap không? | Có đa cộng tuyến, nhưng phạt L2 làm nghiệm duy nhất, nên không cần bỏ cột | 3.5 |
| Vì sao chỉ giữ 20 đuôi? | 294/439 đuôi có ≤ 5 URL, học trọng số riêng sẽ overfit; 20 đuôi đã phủ 87% train | 3.5 |
| Vì sao bỏ `is_https`? | Nó phản ánh cách thu thập (12.3% benign có https so với 0.55% phishing), không phản ánh phishing | 3.2 |
| Vì sao không đưa `source` vào? | Mỗi nguồn chỉ có một nhãn: đó là leakage, accuracy gần 100% nhưng vô nghĩa | 2.2, 3.4 |
| Vì sao chỉ fit trên train? | Nếu tính median/trung bình/trục PCA trên cả test thì thông tin test đã lọt vào lúc huấn luyện | Đầu mục 3 |
| `www.` là gì mà quan trọng vậy? | Dấu vết thu thập: 45.7% phishing có `www.` so với 0.6% benign; model học "có `www.` → phishing" | 3.8 |

**Phân tích và giảm chiều**

| Câu hỏi | Trả lời ngắn | Chi tiết |
|---|---|---|
| Pearson và Spearman khác gì? | Pearson đo quan hệ tuyến tính, nhạy ngoại lai; Spearman tính trên thứ hạng, đo quan hệ đơn điệu | 4.1 |
| `subdom_cnt` có r chỉ +0.08 sao lại quan trọng nhất? | Quan hệ không đơn điệu: 1 subdomain → 81% phishing, ≥ 2 → đa số benign. Hệ số tương quan không bắt được | 4.2 |
| PCA tìm trục thế nào? | Trục là vector riêng của ma trận hiệp phương sai; phương sai theo trục = giá trị riêng; tỷ lệ giải thích = λₖ / Σλ | 4.3 |
| Sao PC1 không phải PC tốt nhất để phân loại? | PCA chọn hướng theo phương sai, không nhìn nhãn. PC1 là "độ dài URL", không phải "độ lừa đảo" | 4.3 |
| LDA tìm trục thế nào? | Tối đa tỷ số Fisher; nghiệm `w ∝ S_w⁻¹(μ₁ − μ₀)` (có test kiểm chứng) | 4.4 |
| Vì sao LDA chỉ có 1 thành phần? | Ma trận tán xạ giữa lớp có hạng ≤ C − 1 = 1 | 4.4 |
| LDA giữ 0.3% phương sai mà tách tốt nhất, có mâu thuẫn không? | Không. LDA chọn hướng mà bên trong mỗi lớp ít biến động; phương sai lớn ≠ tách lớp tốt | 4.4 |
| K-Means có chắc hội tụ không? | Có, inertia không tăng qua mỗi bước và số cách chia hữu hạn; nhưng chỉ tới cực tiểu cục bộ, nên chạy 10 lần | 5.1 |
| Sao đo cụm bằng ARI mà không bằng accuracy? | Tên cụm tùy ý và số cụm khác số nhãn; ARI xét từng cặp điểm và đã trừ phần ngẫu nhiên | 5.2 |

**Mô hình và đánh giá**

| Câu hỏi | Trả lời ngắn | Chi tiết |
|---|---|---|
| Trọng số Logistic Regression nghĩa là gì? | `log(P/(1 − P)) = b + w·x`: tăng xⱼ một độ lệch chuẩn thì odds nhân `e^wⱼ` | 6.2 |
| Vì sao biên của LR tuyến tính? | P ≥ 0.5 ⇔ b + w·x ≥ 0: một siêu phẳng | 6.2 |
| Vì sao dùng log-loss? | Là âm log-likelihood của Bernoulli; lồi, thêm L2 thì lồi chặt nên có đúng một nghiệm tối ưu | 6.2 |
| Vì sao biên của Gaussian NB là bậc hai? | Hệ số của xⱼ² là (1/σ₀ⱼ² − 1/σ₁ⱼ²)/2, khác 0 khi hai lớp có phương sai khác nhau | 6.3 |
| Vì sao NB thất bại với feature gần hằng số? | Phương sai lớp benign ≈ 0 → log-likelihood bùng nổ, một feature áp đảo mọi feature khác | 6.3 |
| Mô hình sinh hay phân biệt tốt hơn? | Ng & Jordan 2002: NB cần ít dữ liệu hơn, LR có sai số tiệm cận thấp hơn. 37,000 URL là nhiều nên LR thắng | 6.3 |
| Vì sao LDA giúp NB nhiều vậy? | Còn 1 chiều thì giả định độc lập không còn gì để vi phạm | 8.1 |
| Vì sao PCA làm LR kém đi? | 14 PC giữ phương sai lớn, bỏ mất hướng tách nhãn | 4.3, 8.1 |
| Sao không dùng accuracy? | Dummy "luôn đoán phishing" đạt 0.785 accuracy trên val; macro-F1 của nó chỉ 0.44 | 7.2 |
| Sao dùng macro-F1 mà không dùng F1? | F1 của dummy là 0.88; macro-F1 bắt buộc phải nhận ra cả lớp benign | 7.2 |
| ROC-AUC nghĩa là gì? | Xác suất một URL phishing ngẫu nhiên được chấm điểm cao hơn một URL benign ngẫu nhiên | 7.2 |
| Sao không chọn siêu tham số trên test? | Chọn trên test là gián tiếp học trên test, con số cuối sẽ lạc quan hơn thực tế | 7.1 |
| Train hơn val 0.07, có overfit không? | Không: giảm C không thu hẹp chênh lệch, chia val ngẫu nhiên thì chênh lệch biến mất → do dữ liệu thay đổi theo thời gian | 7.4, 8.3, 8.4 |
| Sao chia theo domain? | Để đo khả năng nhận ra domain chưa từng thấy, không phải khả năng nhớ domain | 7.4 |
| Tỷ lệ 4:1, 7:3, 6:4 cái nào tốt nhất? | Gần như như nhau (LR val 0.866–0.870); 26,000 URL train đã đủ cho mô hình ít tham số | 8.4 |
| Val thấp hơn test, có lạ không? | Ba tập ở ba giai đoạn, tỷ lệ nhãn khác nhau (val 78.5% phishing, test 57%); chỉ so mô hình trên cùng một tập | Câu hỏi thường gặp |

---

# Phần II. Cuối kì

*Sẽ bổ sung.*

---

# Thông tin chung

## Phụ lục A. Các thí nghiệm làm thêm

Các thí nghiệm dưới đây được làm trước phần giữa kì, nằm ngoài yêu cầu của đề. Code và kết quả vẫn được giữ trong repo (`pipeline.py`, `experiments.py`; chạy bằng `python -m phishing_ml.cli run`).

### A.1 Benchmark ban đầu: Logistic Regression, Random Forest, Linear SVM
- **Cấu hình:** 10 cấu hình (dummy; Logistic Regression C = 0.1, 1, 10; Random Forest 200 cây với 3 bộ `max_depth`/`min_samples_leaf`; Linear SVM C = 0.1, 1, 10), trên **21 feature số** chỉ qua median + `StandardScaler` (không `log1p`, không đuôi domain). Chọn trên val, đóng băng, chấm test đúng một lần.
- **Random Forest:** xây 200 **cây quyết định**. Mỗi cây là chuỗi câu hỏi có/không kiểu "`digit_cnt` > 3?" → "`tld_len` ≤ 2?" → … Mỗi cây học trên một phần dữ liệu ngẫu nhiên, kết quả cuối theo đa số phiếu. Bắt được quan hệ phi tuyến, không cần chuẩn hóa.
- **Linear SVM:** tìm siêu phẳng chia hai lớp sao cho **khoảng cách từ siêu phẳng tới các điểm gần nhất** là lớn nhất.
- **Kết quả:** chọn **Logistic Regression C = 10**. Test: accuracy 0.903 [khoảng tin cậy 95%: 0.896, 0.909], F1 0.919, macro-F1 0.898, ROC-AUC 0.958. Chi tiết: `outputs/DECISION.md`, `outputs/QUICK_RESULTS.md`.
- **Tập `GOLDSILVER`** (chỉ tier gold và silver, mục 2.3): val chỉ có 24 URL phishing trong 1,585 URL. Model "luôn đoán benign" đạt accuracy 98.5%, cao hơn Random Forest (96.7%), nhưng không bắt được URL phishing nào (F1 = 0).

### A.2 Các cách xử lý dữ liệu khác
Cùng Logistic Regression C = 10 của A.1, chỉ thay cách xử lý dữ liệu. Δ là chênh lệch macro-F1 so với baseline trên test (khoảng tin cậy 95% bootstrap ghép cặp, p-value McNemar). Chi tiết: `outputs/EXPERIMENTS.md`.

| Cách xử lý | Làm gì | Test macro-F1 | Δ so với baseline |
|---|---|---|---|
| Baseline | median + StandardScaler | 0.898 | — |
| log1p | `log(1 + x)` trước khi chuẩn hóa | 0.899 | +0.001 (p = 0.41) |
| QuantileTransformer | Thay giá trị bằng thứ hạng, ép về phân phối chuẩn | 0.884 | −0.015 |
| class_weight = balanced | Phạt lỗi trên lớp benign nặng hơn | 0.854 | −0.044 |
| Undersampling 50/50 | Bỏ bớt ngẫu nhiên URL phishing trong train | 0.857 | −0.041 |
| PCA 95% (10 thành phần) | Thay 21 feature bằng thành phần chính | 0.806 | −0.092 |
| Cụm K-Means làm feature (k = 8) | Thêm 8 cột 0/1 "URL thuộc cụm nào" | 0.898 | +0.000 |
| **TF-IDF n-gram ký tự** | Cắt URL thành mọi đoạn 2–5 ký tự, đếm và đánh trọng số | **0.938** | **+0.040** |
| TF-IDF n-gram, bỏ `www.` | Như trên, sau khi xóa `www.` ở đầu host | 0.918 | +0.019 |

Rút ra: đọc trực tiếp chuỗi URL (TF-IDF) tốt hơn 21 feature đếm; đổi cách scale hầu như không giúp Logistic Regression (khớp với mục 3.7.4); `class_weight` và undersampling chỉ dịch ngưỡng quyết định; bỏ `www.` làm điểm giảm 0.020, đó là phần điểm mà dấu vết thu thập `www.` (mục 3.8) "tặng" cho mô hình.

Thí nghiệm này chạy **sau khi** test đã mở cho model của A.1, nên được trình bày như một thí nghiệm thứ hai và không thay model đó.

### A.3 Leave-one-source-out: model có học vẹt nguồn không?
Vì mỗi nguồn chỉ có một nhãn (mục 2.2): **bỏ hẳn một nguồn ra khỏi train**, train lại, rồi đo xem model có nhận ra URL của nguồn đó không. URL benign của tinnhiem được nhận đúng 93–97% khi nguồn này có trong train, nhưng chỉ **7–12%** khi bị loại khỏi train; với Tranco là 36–79% → **15–23%**. Model phụ thuộc rất nặng vào nguồn, và đó là giới hạn của chính dataset.

### A.4 Công cụ đo độ tin cậy của con số
- **Khoảng tin cậy Clopper–Pearson** cho accuracy: nếu chấm trên một bộ test khác cùng kích thước, kết quả nhiều khả năng rơi trong khoảng này.
- **Kiểm định McNemar:** khi so hai model trên cùng bộ test, chỉ xét những URL mà hai model đoán **khác nhau**, để biết chênh lệch có phải do may rủi.
- **Bootstrap ghép cặp:** lấy mẫu lại bộ test 1,000 lần, mỗi lần tính chênh lệch macro-F1 giữa hai model, để được khoảng tin cậy của chênh lệch.

Code: `src/phishing_ml/evaluate.py`.

---

## Cấu trúc repo và bản đồ code

```text
Project/
├── README.md
├── pyproject.toml                ← thư viện cần cài (có pin version), cấu hình pytest/ruff
├── src/phishing_ml/
│   ├── cli.py                    ← lệnh chạy: run, analysis, models, experiments
│   ├── features.py               ← URL → 21 feature                       (mục 3.2–3.3)
│   ├── analysis.py               ← thống kê, tương quan, chọn feature, PCA, LDA, phân cụm (mục 2.6, 3.5, 4, 5)
│   ├── models.py                 ← Logistic Regression vs Gaussian NB, tỷ lệ chia, thí nghiệm log1p/scaler (mục 3.5–3.7, 6–8)
│   ├── transformers.py           ← bỏ feature gần hằng số, cụm K-Means làm feature, undersampling
│   ├── pipeline.py               ← nối mọi bước; benchmark ban đầu       (Phụ lục A.1)
│   ├── preprocess.py             ← imputer → scaler → model cho benchmark ban đầu
│   ├── experiments.py            ← các cách xử lý khác, leave-one-source-out (Phụ lục A.2–A.3)
│   └── evaluate.py               ← metric + khoảng tin cậy               (Phụ lục A.4)
├── tests/                        ← test tự động (pytest)
├── data/                         ← dữ liệu (CSV không có trong git)
│   └── phishvn/                  ← PhishVN: README, docs/, MANIFEST.txt, data/*.csv
├── outputs/                      ← mọi kết quả (sinh tự động, đừng sửa tay)
│   ├── DATA_ANALYSIS.md          ← giữa kì: mô tả và phân tích dữ liệu
│   ├── MODELS.md                 ← giữa kì: Logistic Regression vs Gaussian Naive Bayes, thí nghiệm log1p/scaler
│   ├── DECISION.md, QUICK_RESULTS.md ← phụ lục: benchmark ban đầu
│   ├── EXPERIMENTS.md            ← phụ lục: các cách xử lý khác
│   ├── *.csv                     ← bảng số liệu
│   └── figures/                  ← hình
```

`run_pipeline()` ở cuối `pipeline.py` là nơi nối mọi bước lại:

| # | Hàm | Làm gì | Ghi ra (`outputs/`) |
|---|---|---|---|
| 0 | `missing_inputs` | Kiểm tra đủ file dữ liệu; thiếu thì dừng và in ra file nào thiếu | — |
| 1 | `load_frames` | Đọc 2 file CSV, ghép `source`/`scenario` vào | — |
| 2 | `run_audit` | Kiểm tra dữ liệu (3.1) | `feature_audit.csv` |
| 3 | `run_quick`, `run_final_test` | Benchmark ban đầu (A.1) | `quick_val_*.csv`, `classification_metrics.csv`, `test_by_*.csv` |
| 5 | `run_pca_cluster`, `run_figures`, `write_reports` | PCA, phân cụm, hình và báo cáo của benchmark ban đầu | `pca_results.csv`, `clustering_results.csv`, `DECISION.md`, `QUICK_RESULTS.md` |
| 6 | `run_data_analysis` → `analysis.py` | **Giữa kì:** mô tả, phân tích dữ liệu, phân cụm (2.6, 4, 5). Bỏ qua khi `--mode quick` | `DATA_ANALYSIS.md`, `data_description.csv`, `feature_*.csv`, `pca_*.csv`, `lda_coefficients.csv`, `component_statistics.csv`, `clustering_*.csv` |
| 7 | `run_model_comparison` → `models.py` | **Giữa kì:** hai mô hình, tỷ lệ chia, thí nghiệm log1p/scaler (3.7.4, 6–8). Bỏ qua khi `--mode quick` | `MODELS.md`, `model_comparison.csv`, `model_regularization.csv`, `model_split_ratios*.csv`, `model_preprocessing.csv`, `feature_skew.csv` |
| 8 | `run_supplementary` → `experiments.py` | Các cách xử lý khác (A.2–A.3). Bỏ qua khi `--mode quick` | `EXPERIMENTS.md` và các CSV, hình đi kèm |

---

## Cài đặt và chạy

Cần Python ≥ 3.11, chỉ cần CPU.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\Activate.ps1      Linux/macOS:  source .venv/bin/activate
pip install -e ".[dev]"
```

**Chuẩn bị dữ liệu** (dữ liệu không có trong git):
1. Tải PhishVN (open tier) từ Mendeley, DOI `10.17632/b97hxbxtpd.4`. Giải nén sao cho có `data/phishvn/data/vn_compphish.csv` và `data/phishvn/data/dataset_url.csv`. Có thể kiểm tra mã hash bằng `data/phishvn/MANIFEST.txt`.

**Chạy phần giữa kì:**
```bash
python -m phishing_ml.cli analysis           # mô tả, phân tích dữ liệu, phân cụm (mục 2.6, 4, 5), ≈2 phút
python -m phishing_ml.cli models             # Logistic Regression vs Gaussian NB, 3 tỷ lệ chia, thí nghiệm log1p/scaler (mục 3.7.4, 6–8), ≈1 phút
```

**Chạy mọi thứ, kể cả phụ lục:**
```bash
python -m phishing_ml.cli run --mode quick   # chỉ benchmark ban đầu (A.1), ≈1 phút
python -m phishing_ml.cli run                # tất cả: benchmark, phân tích dữ liệu, hai mô hình, thí nghiệm bổ sung, ≈10 phút
python -m phishing_ml.cli experiments        # chỉ các cách xử lý khác (A.2–A.3), ≈4 phút
```
Kết quả ghi đè vào `outputs/`. Seed cố định (42), nên chạy lại ra cùng số liệu (chỉ cột thời gian chạy thay đổi). Nếu thiếu dữ liệu, lệnh in `BLOCKED` kèm danh sách file thiếu.

**Kiểm thử:** `pytest -q` và `ruff check .`

---

## Đọc tiếp ở đâu

| Muốn biết | Đọc |
|---|---|
| Giữa kì: mô tả và phân tích dữ liệu (thống kê, tương quan, đuôi domain, chọn feature, PCA, LDA, phân cụm) | `outputs/DATA_ANALYSIS.md` |
| Giữa kì: Logistic Regression vs Gaussian Naive Bayes, regularization, tỷ lệ chia, thí nghiệm log1p/scaler | `outputs/MODELS.md` |
| Hình giữa kì, nên xem trước | `outputs/figures/`: `feature_correlation.png`, `features_by_label.png`, `pca_pairs.png`, `components_vs_label.png`, `lda_projection.png`, `cluster_scatter.png`, `models_macro_f1.png`, `models_confusion_roc.png`, `models_split_ratios.png` |
| Benchmark ban đầu, phân tích theo nguồn và tier | `outputs/DECISION.md`, `outputs/QUICK_RESULTS.md`, `outputs/test_by_*.csv` |
| Các cách xử lý khác, `www.`, leave-one-source-out | `outputs/EXPERIMENTS.md` |
| Dataset được xây dựng thế nào, nhiễu nhãn ra sao | `data/phishvn/README.md`, `data/phishvn/docs/datasheet.md` |

---

## Câu hỏi thường gặp

**Accuracy 91% có thấp không?** Không, đó là con số trung thực: chia theo thời gian, không trùng domain, đã bỏ `is_https` và các cột gây leakage (`source`, `tier`…). Nếu giữ `source` thì accuracy gần 100% nhưng vô nghĩa (mục 3.4). Con số cao bất thường thường là dấu hiệu leakage, không phải model giỏi.

**Vì sao điểm val thấp hơn test?** Ba tập được thu thập ở ba giai đoạn khác nhau (mục 2.4) và có tỷ lệ nhãn khác nhau: val 78.5% phishing, test 57% (mục 2.6). Chỗ khác biệt nằm ở lớp benign: Logistic Regression cho qua đúng 58% URL benign trên val nhưng 83% trên test (mục 8.2). Vì vậy so sánh mô hình phải dựa trên cùng một tập, không so điểm val với điểm test.

**Muốn thêm mô hình vào phần so sánh?** Thêm một nhánh trong `make_model()` ở `src/phishing_ml/models.py`, rồi thêm tên mô hình vào vòng lặp của `run_comparison()`. Luôn chọn siêu tham số trên val.

**Nhãn là gì?** `1` = phishing, `0` = benign. Lớp dương (dùng để tính precision, recall, F1) luôn là phishing.

---

## Nguồn dữ liệu
- **PhishVN v3.1.0** (CC BY 4.0): Mendeley DOI `10.17632/b97hxbxtpd.4`. Cách trích dẫn: `data/phishvn/CITATION.cff`. Đây là dataset duy nhất của đồ án.
