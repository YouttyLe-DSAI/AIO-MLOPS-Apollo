# Report và slides

| File | Nội dung |
| --- | --- |
| `report.tex` → `report.pdf` | Kết quả (Phần A), hướng dẫn người dùng (B), cài đặt và phát triển (C) |
| `slides.tex` → `slides.pdf` | Bản trình bày, ít chữ |
| `common.tex` | Font, màu, biểu đồ dùng chung |
| `build_data.py` | Đọc `benchmarks/`, sinh mọi con số và dữ liệu biểu đồ vào `gen/` (không commit, không sửa tay) |
| `examples/predict.py` | Gửi một ảnh tới Triton |

**Lấy PDF:** GitHub → Actions → `docs` → run mới nhất → Artifacts. Workflow tự chạy khi thư mục này hoặc `benchmarks/` thay đổi.

**Build trên máy** (Ubuntu):

```bash
sudo apt install texlive-xetex texlive-latex-extra texlive-fonts-extra texlive-fonts-recommended texlive-pictures latexmk fonts-noto-core fonts-noto-mono
python3 docs/report/build_data.py
cd docs/report && latexmk -xelatex report.tex slides.tex
```

**Có số đo mới:** chép `summary.csv`, `benchmark.csv`, `metadata.json`, `smoke_test.json`, `benchmark_config.yaml` của run vào `benchmarks/<run>/` rồi build lại. Script lấy run mới nhất của mỗi model và dừng nếu run đó thiếu điểm đo. Ảnh trong `img/` chụp từ Portal chạy trên máy dev, bảng version và biểu đồ dùng số thật từ MLflow.
