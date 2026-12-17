# src/compression/ (Mạnh)

Tạo 4 biến thể còn lại của Charter từ baseline đã đăng ký, trên GPU L4 của cluster, rồi đăng ký vào MLflow.

| Biến thể | Cách làm | Bằng chứng kèm theo Model version |
| --- | --- | --- |
| `fp16` | Đổi ONNX baseline sang FP16, input/output giữ FP32 | `evaluation.json` |
| `int8` | PTQ dạng Q/DQ, đối xứng, trọng số theo kênh. Calibration 1.000 ảnh **train**; chọn phương pháp theo tập **validation** | `calibration.json` (chỉ số ảnh, kiểm tra không trùng validation) |
| `pruned` | Cắt 50 % số kênh (torch-pruning), fine-tune 60 epoch | `pruning.json` (params, MACs, số kênh trước và sau, đo cùng công cụ), `history.csv` |
| `distilled` | Teacher ResNet-50 → student ResNet-18, T = 4, α = 0,9, 100 epoch | `training.json`, `history.csv`; teacher nằm ở run riêng trong experiment `distillation` |

Chạy: Portal → **Tạo biến thể**, hoặc GitHub → Actions → `compress`, hoặc `infra/compression/run_compress.sh int8`.
Cấu hình: [`configs/compression.yaml`](../../configs/compression.yaml).

- Split, preprocessing và tập test lấy từ `src/baseline/`; pipeline dừng nếu manifest khác baseline.
- Tập test chỉ dùng để báo cáo. Mọi lựa chọn (epoch tốt nhất, phương pháp calibration) dựa trên validation.
- Mỗi biến thể được build Engine bằng đúng lệnh của bước Release và đo lại Top-1. Lệch ONNX quá 0,5 điểm thì không đăng ký.
- `model_version_id` đã đăng ký thì bỏ qua. Muốn làm lại với cấu hình khác thì đổi id trong config.
- Biến thể train bằng mixed precision để vừa với L4; baseline train bằng FP32.
