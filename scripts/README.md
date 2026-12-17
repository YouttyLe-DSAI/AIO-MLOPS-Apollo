# scripts/

Lệnh chạy một bước hoàn chỉnh, có thể chạy lại được, ví dụ `train.sh`, `export_onnx.sh`, `build_engine.sh`, `run_benchmark.sh`, `download_cifar10.sh` (có kiểm tra checksum).

Mỗi script ghi rõ ở đầu file: làm gì, đọc config nào, ghi kết quả ra đâu.

Hiện có:

| Script | Làm gì |
| --- | --- |
| [`register_model_version.py`](register_model_version.py) | Đăng ký một thư mục Model version (`model.onnx` + `meta.yaml`, thêm `calibration.cache` cho INT8) lên MLflow registry, để Release / Benchmark dùng được. Xem [`docs/platform-workflow.md`](../docs/platform-workflow.md) |

Script vận hành hạ tầng (bật/tắt GPU, teardown) nằm ở [`infra/scripts/`](../infra/scripts/).
