# Báo cáo giữa kỳ (LaTeX)

- `main-vi.tex`: báo cáo, dựa trên template của môn (trang bìa, trang thông tin dự án, mục lục, 4 chương, tài liệu tham khảo; tổng 20 trang).
- `HUS.png`: logo trường. `figures/`: các hình dùng trong báo cáo, chép từ `outputs/figures/` (chạy lại `python -m phishing_ml.cli analysis` và `models` rồi chép lại nếu số liệu đổi).

## Biên dịch

**Overleaf:** tải cả thư mục `report/` lên (gồm `figures/` và `HUS.png`), mở `main-vi.tex`, biên dịch bằng pdfLaTeX (mặc định).

**Trên máy (MiKTeX hoặc TeX Live):**
```bash
cd report
pdflatex main-vi.tex && pdflatex main-vi.tex     # chạy 2 lần để có mục lục, số hình/bảng

```

## Định dạng theo yêu cầu của đề
- A4, lề 2 cm, chữ 13 pt, giãn dòng 1.3, căn đều hai bên.
- Font Times New Roman (gói `mathptmx` cùng gói `vietnam`, biên dịch bằng pdfLaTeX).
- Đề yêu cầu khoảng 15–20 trang; kiểm tra lại số trang sau khi biên dịch.
