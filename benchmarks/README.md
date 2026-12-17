# benchmarks/

Bộ kết quả benchmark **chính thức**, đã chốt để đưa vào report (DEL-04): `benchmark.csv` thô, `metadata.json` (GPU, version Triton, thời điểm chạy, config), và bảng tổng hợp cho từng Model version.

Kết quả chạy thử hoặc chưa chốt thì để ở `results/` (không commit).

- `<model_version_id>_<UTC>/`: một lần benchmark đủ 12 điểm. CSV thô của từng lần chạy `perf_analyzer` (`raw/`) nằm trong MLflow, experiment `benchmark`.
- `compression/<model_version_id>/`: bằng chứng của từng biến thể (Top-1 theo lớp, calibration, số tham số và MACs trước và sau, lịch sử train).

`docs/report/build_data.py` đọc thư mục này để sinh các bảng và biểu đồ kết quả trong report và slides.
