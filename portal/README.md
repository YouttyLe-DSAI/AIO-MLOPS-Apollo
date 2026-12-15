# Model Portal

https://portal.3-39-32-158.sslip.io. Đăng nhập bằng **tài khoản MLflow** của bạn.

Trang gồm (từ trên xuống):

- **Dải tóm tắt**: Triton đang phục vụ gì (đang phục vụ / đang khởi động / đang tắt), Model version gắn với Triton, Top-1 offline và throughput của nó, tác vụ đang chạy hoặc lần chạy gần nhất.
- **Đang chạy** (chỉ hiện khi có tác vụ): bước hiện tại trong luồng Đăng ký → Release → Deploy → Benchmark → Theo dõi, checklist từng bước và thanh tiến độ. Khi có tác vụ, trang tự cập nhật mỗi 10 giây (đếm ngược ở góc phải, dưới thanh trên cùng).
- **Tiến độ theo kế hoạch**: bảng 5 nhóm variant Charter §3 yêu cầu (baseline FP32, TensorRT FP16, PTQ INT8, distillation, pruning). Mỗi dòng cho biết nhóm đó chưa có, đã đăng ký hay đã benchmark, dựa vào tag `variant` và `target_precision` của các version (version thiếu tag `variant` thì lấy từ `model_version_id`).
- **Model versions**: bảng, mỗi version một dòng với Top-1 offline, throughput tối đa, p95, kết quả smoke test và hai nút. Dòng của version gắn với Triton có viền xanh bên trái. Version `variant: placeholder` xếp cuối. Trên điện thoại mỗi version thành một khối riêng.

| Nút | Gọi workflow | Làm gì |
| --- | --- | --- |
| **Release** | `release.yml` | Build Engine TensorRT trên L4, đẩy image lên ECR, Argo CD deploy Triton (~10–30 phút) |
| **Benchmark** | `benchmark.yml` | Release nếu cần, bật Triton với version đó, chạy Smoke test và Perf Analyzer, ghi kết quả vào MLflow, rồi tắt GPU (trừ khi tick "Giữ Triton chạy") |

- **So sánh các version**: Top-1, throughput (kèm thanh nhỏ), p95 và VRAM; Δ Top-1 (điểm %) và ×N throughput so với **baseline FP32 mới nhất đã benchmark**. Placeholder không được so sánh.
- **Kết quả benchmark**: biểu đồ Top-1 so với throughput (mỗi version một điểm), throughput batch 8 và latency p95 batch 1 theo concurrency (đọc từ run MLflow của từng version; nét đứt là placeholder). Mỗi version giữ một màu trên mọi biểu đồ.
- **Lịch sử chạy**: 8 run gần nhất, ai bấm, bao lâu, kết quả. Giờ hiển thị là giờ Việt Nam.

Mẹo khi demo: nút mặt trăng / mặt trời ở góc phải thanh trên cùng đổi giao diện sáng/tối (máy chiếu nên dùng sáng). Mọi nút đều hỏi xác nhận trước khi chạy. Muốn gọi thử Triton sau khi đo thì tick "Giữ Triton chạy", xong nhớ tắt GPU (Benchmark lại không tick, hoặc `replicas: 0` trong GitOps).

Portal không lưu gì cả: dữ liệu đọc từ MLflow (bằng tài khoản của bạn), từ Deployment `serving/triton` (chỉ đọc) và từ GitHub Actions.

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
