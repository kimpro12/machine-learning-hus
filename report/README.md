# Báo cáo giữa kỳ môn Học máy (MAT3533)

- `main.tex`: mã nguồn LaTeX.
- `ref.bib`: tài liệu tham khảo BibTeX.
- `figures/` và `HUS.png`: hình ảnh gốc.
- `BuiNgocKim_15_report.pdf`: PDF đã biên dịch, 20 trang A4 (tính cả bìa và tài liệu tham khảo).

## Biên dịch
Trên Overleaf, tải ZIP lên, đặt Main document là `main.tex`, chọn **XeLaTeX** (do dùng `fontspec` với phông Times New Roman).
Trên máy có TeX Live hoặc MiKTeX:

```sh
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

Định dạng nội dung chính: A4, lề 2 cm, cỡ chữ 13 pt (Times New Roman), giãn dòng 1.3.
