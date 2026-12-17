# src/baseline/ (Hoàng)

Data pipeline + baseline ResNet-18 (CIFAR stem, train từ đầu, FP32): split 45k/5k/10k stratified (seed 42), train 100 epoch, chọn checkpoint theo validation, đánh giá trên test, export ONNX và kiểm tra parity với PyTorch.

Kết quả hiện tại: **94.85% top-1** trên 10k ảnh test (ONNX Runtime cho kết quả y hệt).

## Train trên nền tảng

Portal → **Train baseline**, hoặc GitHub → Actions → `train`, hoặc `infra/training/run_job.sh trial|full`.

| Chế độ | Epoch | Đăng ký vào MLflow |
| --- | --- | --- |
| `trial` | 3 | Không, chỉ để thử luồng |
| `full` | 100 | Có, nếu qua cổng chất lượng |

`pipeline.py` làm 5 bước: lấy version dữ liệu → train → xuất ONNX và so với PyTorch → cổng chất lượng → đăng ký.

- Cổng chất lượng ([`configs/training.yaml`](../../configs/training.yaml)): Top-1 ít nhất 94 %, và không thấp hơn `resnet18-baseline-fp32-v1` quá 0,5 điểm %. Không qua thì run vẫn nằm trong MLflow, nhưng model không được đăng ký.
- Epoch tốt nhất chọn theo validation. Cổng đọc Top-1 trên tập test: đừng train nhiều seed rồi chỉ giữ seed cao nhất, vì như vậy là chọn theo tập test.
- Đổi seed chỉ đổi cách train, không đổi cách chia dữ liệu.
- Model mới nhận id kế tiếp (`resnet18-baseline-fp32-v2`, …). Các biến thể vẫn tạo từ `-v1` cho tới khi đổi `configs/compression.yaml`.

Train trên máy riêng: [`docs/baseline-training.md`](../../docs/baseline-training.md).
