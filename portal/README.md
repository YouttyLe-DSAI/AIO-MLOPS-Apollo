# Model Portal

https://portal.3-39-32-158.sslip.io. Đăng nhập bằng **tài khoản MLflow** của bạn.

Trang gồm (từ trên xuống). Trang dùng icon và logo, ít chữ. Rê chuột lên một mục để xem giải thích đầy đủ.

- **Đầu trang**: tên model và các thành phần, mỗi thành phần có logo: PyTorch ResNet-18, CIFAR-10, ONNX, TensorRT · Triton, GPU L4, EKS, Seoul. Thanh trên cùng có link MLflow, Grafana, Argo CD, GitHub Actions; màn hẹp chỉ còn logo.
- **Dải tóm tắt**: Triton (*Đang phục vụ* / *Đang khởi động* kèm lý do, ví dụ "chờ node GPU L4" / *Lỗi khởi động* / *Đang tắt*), Model version gắn với Triton, Top-1 offline và throughput của nó, tác vụ đang chạy hoặc lần chạy gần nhất.
- **Luồng triển khai**: 5 bước Đăng ký (MLflow) → Release → Deploy (Argo CD) → Benchmark → Theo dõi (Grafana). Bấm vào một bước để mở công cụ tương ứng.
  - Khi có tác vụ: bước đã xong có dấu ✓, bước đang chạy có viền xanh. Bên dưới là checklist ngắn: Chuẩn bị → Build engine → Bật Triton → Đo hiệu năng → Tắt GPU. Bước lỗi có dấu ✗.
  - Trang tự cập nhật mỗi 10 giây mà không nhảy về đầu trang. Nút đếm ngược ở góc phải đầu trang: bấm để tạm dừng / chạy tiếp.
- **Phần cứng**: số đo GPU từ DCGM (qua Mimir, 15 giây một mẫu).
  - GPU đang chạy: 6 đồng hồ cho từng GPU: GPU %, Tensor core %, VRAM, công suất / 72 W, nhiệt độ, xung SM. Ô này tự cập nhật mỗi 10 giây.
  - GPU tắt: giá trị lớn nhất trong 30 ngày, lần bật cuối, số lần bật và tổng giờ GPU trong 30 ngày.
  - Thông số L4 (Ada Lovelace, 24 GB GDDR6, 300 GB/s, 72 W) và driver NVIDIA. Rê chuột lên tên GPU để xem TFLOPS.
  - **Node EKS**: số node đang chạy của từng nhóm (GPU L4 tối đa 2, Load gen tối đa 1, Hệ thống), loại máy và spot / on-demand.
- **Tiến độ theo kế hoạch**: 5 ô cho 5 nhóm variant Charter §3 yêu cầu: baseline FP32, TensorRT FP16, PTQ INT8, distillation, pruning.
  - Ký hiệu: ✓ xanh là đã benchmark, chấm vàng là đã đăng ký, ô viền đứt là chưa có.
  - Trạng thái dựa vào tag `variant` và `target_precision` của các version. Version thiếu tag `variant` thì lấy từ `model_version_id` (ví dụ `resnet18-ptq-int8-int8-v1` → `ptq-int8`).
- **Model versions**: bảng, mỗi version một dòng: precision, variant, Top-1, ảnh/s tối đa, p95, VRAM, smoke test và các nút.
  - Dưới Top-1 là chênh lệch so với mốc (điểm %), dưới ảnh/s là số lần nhanh hơn mốc (×N). Mốc là **baseline FP32 mới nhất đã benchmark**, dòng đó ghi "mốc". Placeholder không được so sánh.
  - Smoke test: ✓ là Top-1 qua Triton khớp offline (lệch ≤ 0,5 điểm %), ✗ kèm độ lệch nếu không khớp.
  - Benchmark `partial` có dấu ⚠, benchmark lỗi có dấu ✗.
  - Dòng của version gắn với Triton có viền xanh bên trái. Lần chạy gần nhất bị lỗi thì dòng có nhãn đỏ dẫn tới log.
  - Version đang có tác vụ chạy chỉ hiện nút **Log**, để không bấm trùng.
  - Placeholder có nhãn 🧪 và xếp cuối. Màn hẹp (dưới 1000 px) thì mỗi version thành một khối riêng.

| Nút | Gọi workflow | Làm gì |
| --- | --- | --- |
| 🚀 **Release** | `release.yml` | Build Engine TensorRT trên L4, đẩy image lên ECR, ghi tag vào GitOps cho Triton (~10–30 phút) |
| ⏱ **Benchmark** | `benchmark.yml` | Release nếu cần, bật Triton với version đó, chạy Smoke test và Perf Analyzer, ghi kết quả vào MLflow, rồi tắt GPU (trừ khi bật ô ⏻ cạnh nút) |

- **Kết quả benchmark**: bốn biểu đồ, đọc từ run MLflow của từng version.
  - Top-1 so với throughput: mỗi version một điểm (không có placeholder).
  - Throughput batch 8, latency p95 batch 1 và GPU util batch 8 theo concurrency. Nét đứt là placeholder.
  - Mỗi version giữ một màu trên mọi biểu đồ.
- **Lịch sử chạy**: 8 run gần nhất.
  - Kết quả hiện bằng icon: ✓ thành công, ✗ lỗi, ⦸ đã huỷ, đồng hồ là đang chờ.
  - Mỗi run có tên tác vụ, version (bấm để tới dòng của nó) và người bấm. Logo GitHub nghĩa là chạy từ GitHub, icon cửa sổ nghĩa là chạy từ Portal.
  - Có thời điểm chạy và thời lượng. Rê chuột lên thời điểm để xem giờ Việt Nam.

Khi một nguồn dữ liệu lỗi, trang vẫn hiện phần còn lại và ghi rõ nguồn nào lỗi (ví dụ "token GitHub sai hoặc hết hạn", "Không đọc được MLflow registry"), không hiện thành "chưa có gì".

Mẹo khi demo:
- Nút mặt trăng / mặt trời ở góc phải thanh trên cùng đổi giao diện sáng/tối. Máy chiếu nên dùng giao diện sáng.
- Mọi nút đều hỏi xác nhận trước khi chạy. Hộp xác nhận ghi rõ Triton sẽ chuyển từ version nào sang version nào.
- Release và Benchmark chạy lần lượt: bấm khi đang có tác vụ thì yêu cầu xếp hàng chờ tới lượt.
- Muốn gọi thử Triton sau khi đo thì bật ô ⏻ cạnh nút Benchmark. Xong nhớ tắt GPU: chạy Benchmark lại mà không bật ô đó, hoặc đặt `replicas: 0` trong GitOps.

Portal không lưu gì cả: dữ liệu đọc từ MLflow (bằng tài khoản của bạn), từ Kubernetes (Deployment và pod `serving/triton`, danh sách node; chỉ đọc), từ Mimir (số đo GPU) và từ GitHub Actions.

Biến môi trường `PORTAL_OPERATORS` (danh sách tài khoản MLflow, cách nhau bằng dấu phẩy) giới hạn ai được bấm Release / Benchmark; để trống thì ai đăng nhập được cũng bấm được. Tài khoản khác chỉ xem.

## Bật nút Release/Benchmark (làm một lần)

Portal cần một GitHub token để gọi `workflow_dispatch`. Chưa có token thì portal chỉ xem được.

1. Tạo token bằng link đã điền sẵn tên, quyền **Actions: Read and write** và hạn 30 ngày:
   https://github.com/settings/personal-access-tokens/new?name=apollo-model-portal&target_name=YouttyLe-DSAI&expires_in=30&actions=write
   - Repository access: **Only select repositories** → `AIO-MLOPS-Apollo` (link không điền sẵn được mục này)
   - Không thêm quyền nào khác. Hạn dùng nên kéo tới sau ngày gỡ hạ tầng (xem `infra/TEARDOWN.md`)
2. Lưu token vào cluster (token không bao giờ nằm trong Git). Token được nhập ẩn và đi qua stdin, không lộ trong lịch sử lệnh:
   ```bash
   read -rsp 'Token: ' T; echo; [ -n "$T" ] && printf %s "$T" | kubectl -n portal create secret generic portal-github --from-file=token=/dev/stdin --dry-run=client -o yaml | kubectl apply -f -; unset T
   kubectl -n portal rollout restart deploy/portal
   ```
3. Đổi token (hết hạn hoặc lộ): GitHub → Fine-grained tokens → `apollo-model-portal` → **Regenerate token**, rồi chạy lại bước 2.

Hiện tại: token `apollo-model-portal` tạo ngày 20/11/2026, hết hạn 30/12/2026. Revoke khi gỡ hạ tầng.

## Phát triển

```bash
cd portal
uv run --python 3.12 --with-requirements requirements.txt --with pytest python -m pytest -q tests
```

Push lên `main` (thư mục `portal/`) thì `.github/workflows/portal.yml` sẽ chạy test, build image `model-portal:<sha>` lên ECR và ghi tag vào GitOps `envs/dev/portal/kustomization.yaml`. Argo CD tự rollout.
