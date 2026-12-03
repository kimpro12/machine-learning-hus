# Báo cáo giữa kỳ (LaTeX)

- `main-vi.tex`: báo cáo, dựa trên template của môn (trang bìa, trang thông tin dự án, 4 chương, tài liệu tham khảo, phụ lục).
- `HUS.png`: logo trường. `figures/`: các hình dùng trong báo cáo, chép từ `outputs/figures/` (chạy lại `python -m phishing_ml.cli analysis` và `models` rồi chép lại nếu số liệu đổi).

## Biên dịch

**Overleaf:** tải cả thư mục `report/` lên (gồm `figures/` và `HUS.png`), mở `main-vi.tex`, bấm Recompile. Compiler mặc định pdfLaTeX dùng được; chọn XeLaTeX (Menu → Compiler) nếu muốn đúng font Times New Roman.

**Trên máy (MiKTeX hoặc TeX Live):**
```bash
cd report
pdflatex main-vi.tex && pdflatex main-vi.tex     # chạy 2 lần để có mục lục, số hình/bảng
# hoặc: xelatex main-vi.tex && xelatex main-vi.tex
```

## Định dạng theo yêu cầu của đề
- A4, lề 2 cm, chữ 13 pt, giãn dòng 1.3, căn đều hai bên.
- Font: XeLaTeX dùng Times New Roman nếu máy có, nếu không thì dùng TeX Gyre Termes. pdfLaTeX dùng TeX Gyre Termes (bản tương đương Times, có dấu tiếng Việt).
- Đề yêu cầu khoảng 15–20 trang; kiểm tra lại số trang sau khi biên dịch.

## Cần điền trước khi nộp
- Tên, mã sinh viên, tên GitHub của 3 thành viên (trang bìa và bảng "Thành viên nhóm"). Cột "Đóng góp" đang ghi một cách chia việc gợi ý, sửa lại cho đúng.
- Mã học phần, học kỳ/năm học, ngày nộp.
