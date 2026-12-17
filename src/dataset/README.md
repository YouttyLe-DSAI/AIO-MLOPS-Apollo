# src/dataset/

Luồng dữ liệu: tải CIFAR-10 → chia tập → 8 phép kiểm tra → lưu thành một version trong MLflow (experiment `data`). Không cần GPU, khoảng 2 phút.

Chạy: Portal → **Dữ liệu** → **Kiểm tra**, hoặc GitHub → Actions → `data`, hoặc `infra/training/run_job.sh data`.
Cấu hình: [`configs/dataset.yaml`](../../configs/dataset.yaml).

| Kiểm tra | Bắt lỗi gì |
| --- | --- |
| images, class balance, no blank images | Thiếu ảnh, sai kích thước, lệch lớp, ảnh trống |
| split covers everything once, validation is stratified | Chia thiếu, chia trùng, validation lệch lớp |
| calibration only from training | Ảnh calibration cho INT8 lấy nhầm từ validation |
| no identical image in two splits | Ảnh giống hệt nhau nằm ở hai tập (chỉ so từng byte, không bắt được ảnh gần giống) |
| preprocessing constants | Mean / std trong code khác dữ liệu thật |

- Một phép kiểm tra không đạt thì dừng, không lưu gì.
- Dữ liệu và cách chia không đổi thì giữ version cũ. Đổi thì có số mới (`cifar10-v2`), version cũ không bị sửa.
- Mỗi version giữ file gốc, danh sách chia tập, kết quả kiểm tra và SHA-256. Training tải lại từ đây và đối chiếu SHA-256 trước khi dùng.
- `cifar10-v1` có cùng danh sách chia tập (cùng SHA-256) với baseline gốc, nên số đo so sánh được với nhau.
- Tạo biến thể (`src/compression/`) vẫn tải file gốc trực tiếp, rồi đối chiếu danh sách chia tập với baseline.
