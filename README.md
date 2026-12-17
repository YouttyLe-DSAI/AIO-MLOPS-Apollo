# Apollo — Deep Learning Model Compression & Triton Inference Serving

Dự án AIO-MLOps 2026. Câu hỏi trọng tâm:

> Mô hình nhỏ hơn hoặc chạy ở precision thấp hơn có **thực sự** tăng throughput, giảm latency và giảm GPU memory khi được phục vụ qua **Triton** hay không?

Nhóm train baseline **ResNet-18 trên CIFAR-10**, nén bằng **knowledge distillation**, **structured pruning** và **PTQ INT8**, build **TensorRT** (FP32/FP16/INT8), phục vụ qua **Triton** trên GPU **NVIDIA L4** (AWS EKS), rồi benchmark trong điều kiện so sánh công bằng.

## Kiến trúc

```mermaid
flowchart LR
  subgraph Local["Workstation RTX 4090"]
    D[CIFAR-10] --> T[Train baseline ResNet-18]
    T --> C[Nén: KD · pruning · PTQ INT8]
    C --> X[Export ONNX + offline eval]
  end
  subgraph GH["GitHub"]
    GA[GitHub Actions<br/>release / benchmark]
    GR[GitOps repo<br/>envs/dev]
  end
  P[Model Portal<br/>chọn version, bấm Release/Benchmark]
  subgraph AWS["AWS ap-northeast-2 (Seoul)"]
    MF[MLflow<br/>runs · registry · S3]
    ECR[ECR<br/>resnet18-triton]
    subgraph EKS["EKS apollo-mlops"]
      B[Release Job trên L4<br/>trtexec → image Triton]
      TR[Triton Inference Server<br/>GPU L4]
      PA[Benchmark Job<br/>Smoke test + Perf Analyzer<br/>node loadgen riêng]
      OB[Observability<br/>DCGM · Alloy · Grafana]
      AC[Argo CD]
    end
  end
  X -- đăng ký Model version --> MF
  MF -- danh sách version --> P
  P -- workflow_dispatch --> GA
  MF -- Model version --> B
  GA -- chạy Job trên EKS --> B
  GA -- chạy Job trên EKS --> PA
  PA -- kết quả benchmark --> MF
  B -- Serving image --> ECR
  GA -- commit image tag --> GR
  GR -- watch --> AC
  AC -- deploy --> TR
  ECR -- pull --> TR
  PA -- tải benchmark --> TR
  TR -. metrics .-> OB
```

Chi tiết từng bước (đăng ký version, release, benchmark, monitoring): [`docs/platform-workflow.md`](docs/platform-workflow.md).

> Sơ đồ gốc (bản vẽ của nhóm) vẫn ghi region `ap-southeast-1`. Hạ tầng thực tế chạy ở **`ap-northeast-2` (Seoul)**, vì Singapore không có GPU L4 và Sydney hết hàng L4 (xem [`infra/terraform/README.md`](infra/terraform/README.md)).

## Thành viên và phần việc

| Thành viên | Vai trò | Phần chính trong repo |
| --- | --- | --- |
| **Tuấn** | PM + MLOps Engineer: Integration & Release | `infra/`, `.github/`, tích hợp, release |
| **Hoàng** | MLOps Engineer: Data & Training Pipeline | `src/baseline/`, `configs/` (training) |
| **Mạnh** | MLOps Engineer: Optimization Pipeline | `src/compression/`, script build TensorRT Engine |
| **Nam** | MLOps Engineer: Serving & Performance | `src/serving/`, `triton_models/`, `benchmarks/` |

## Cấu trúc repo (DEL-01)

```
AIO-MLOPS-Apollo/
├── src/                 # code Python
│   ├── dataset/         #   tải, chia, kiểm tra và lưu version dữ liệu
│   ├── baseline/        #   train/eval/export baseline (Hoàng)
│   ├── compression/     #   distillation, pruning, PTQ INT8 (Mạnh)
│   └── serving/         #   Triton, Smoke test, benchmark (Nam, ghép từ repo aio-mlops-serving)
├── configs/             # cấu hình YAML: training, compression, serving
├── scripts/             # lệnh chạy: train, export, build Engine, benchmark…
├── triton_models/       # Triton model repository: sinh ra khi chạy, không commit
├── benchmarks/          # bộ kết quả benchmark CHÍNH THỨC đã chốt cho report (DEL-04)
├── results/             # kết quả sinh ra khi chạy: không commit
├── docs/                # charter, kiến trúc, quyết định, report và slide
├── infra/               # hạ tầng AWS bằng Terraform + script vận hành (Tuấn)
└── .github/             # CI, mẫu PR
```

Mỗi thư mục có `README.md` ngắn mô tả phải đặt gì vào đó.

## Trạng thái (cập nhật 17/12/2026)

Đủ 5 nhóm model đã đăng ký, phục vụ qua Triton và benchmark trên L4. Bản **INT8 nhanh gấp 7,7 lần baseline**, Top-1 đổi −0,06 điểm %. Kết quả đầy đủ và hướng dẫn từ đầu đến cuối (người dùng, cài đặt, dev): [`docs/report/`](docs/report/README.md). Đối chiếu với Project Handbook: [`docs/handoff-checklist.md`](docs/handoff-checklist.md).

| Thành phần | Trạng thái | Phụ trách |
| --- | --- | --- |
| Dataset split + baseline ResNet-18 (**94.85%** top-1), ONNX đã kiểm tra | ✅ MLflow `resnet18-cifar10` v2, code ở `src/baseline/` | Hoàng |
| Luồng dữ liệu và luồng training chạy trên cluster, có kiểm tra dữ liệu và cổng chất lượng | ✅ `data.yml`, `train.yml` ([`src/dataset`](src/dataset/README.md), [`src/baseline`](src/baseline/README.md)) | Tuấn, Hoàng |
| TensorRT FP16, PTQ INT8, structured pruning, distillation | ✅ v3–v6, code ở `src/compression/` | Mạnh |
| Hạ tầng AWS: EKS, GPU L4, ECR, S3, budget (Terraform) | ✅ Đang chạy ([`infra/terraform`](infra/terraform/README.md)) | Tuấn |
| MLflow, GitOps + Argo CD, HTTPS có đăng nhập | ✅ Đang chạy | Tuấn |
| GPU và node benchmark tự bật từ 0, tự tắt khi rảnh (Cluster Autoscaler) | ✅ | Tuấn |
| Release: GitHub Actions → build TensorRT Engine trên L4 → Triton qua GitOps | ✅ Chạy trọn vòng với cả 5 model | Tuấn |
| Benchmark: Smoke test + Perf Analyzer, batch × concurrency 12 điểm, kết quả lên MLflow | ✅ Đủ 12/12 điểm cho v2–v6, file gốc ở [`benchmarks/`](benchmarks/README.md) | Tuấn, Nam |
| Observability: DCGM, Alloy, Mimir, Loki, Grafana | ✅ Đang chạy | Tuấn |
| Model Portal (chọn version, bấm Release / Benchmark, so sánh kết quả) | ✅ [portal.3-39-32-158.sslip.io](https://portal.3-39-32-158.sslip.io) | Tuấn |
| Repo serving (validate Model version, Smoke test, benchmark matrix) | ✅ Ở repo riêng [aio-mlops-serving](https://github.com/dauvannam1804/aio-mlops-serving), chưa ghép vào `src/serving/` | Nam |
| Report (DEL-05), slide (DEL-06) | ✅ Có bản đầu đủ nội dung ở [`docs/report/`](docs/report/README.md), cần nhóm góp ý | Cả nhóm |

Tiến độ chi tiết theo task: Google Sheet `AIO-MLOPS2026` của nhóm.

| Sprint | Thời gian | Mục tiêu |
| --- | --- | --- |
| 1 | 20–26/10 | Baseline end-to-end; thống nhất dữ liệu, cách đánh giá, môi trường |
| 2 | 27/10–02/11 | TensorRT FP32/FP16/INT8; prototype các kỹ thuật nén |
| 3 | 03–09/11 | Hoàn thiện distillation, pruning; tích hợp serving |
| 4 | 10–16/11 | Benchmark chính thức, tổng hợp và phân tích |
| 5 | 17–23/11 | Kiểm tra chạy lại; hoàn thiện report, slide; bàn giao |

## Dịch vụ dùng chung

Tài khoản và quyền của từng người: [`docs/handoff-checklist.md` mục 0](docs/handoff-checklist.md#0-quyền-truy-cập-cần-có). Mật khẩu nhận riêng từ Tuấn, không bao giờ ghi vào repo.

| Dịch vụ | Link | Ghi chú |
| --- | --- | --- |
| MLflow | https://mlflow.3-39-32-158.sslip.io | Mỗi người một tài khoản. Artifact lưu S3, upload qua MLflow |
| Model Portal | https://portal.3-39-32-158.sslip.io | Đăng nhập bằng tài khoản MLflow. Có CLI: `portal/apollo.py` |
| Grafana | https://grafana.3-39-32-158.sslip.io | Mỗi người một tài khoản (Editor): dashboard Apollo, metric GPU, log |
| Argo CD | https://argocd.3-39-32-158.sslip.io | Trạng thái deploy. Chỉ có tài khoản admin (Tuấn) |
| GitOps repo | https://github.com/YouttyLe-DSAI/AIO-MLOPS-Apollo-gitops | Private. Cấu hình deploy cho Argo CD, GitHub Actions tự ghi |
| Repo serving | https://github.com/dauvannam1804/aio-mlops-serving | Private. Sẽ ghép vào `src/serving/` |

Log một run lên MLflow từ máy training:

```bash
export MLFLOW_TRACKING_URI=https://mlflow.3-39-32-158.sslip.io
export MLFLOW_TRACKING_USERNAME=<tên>        # tuan | hoang | manh | nam
export MLFLOW_TRACKING_PASSWORD=<mật khẩu>   # nhận riêng từ Tuấn, KHÔNG commit
```

```python
import mlflow

mlflow.set_experiment("baseline")
with mlflow.start_run(run_name="resnet18-seed42"):
    mlflow.log_params({"epochs": 100, "lr": 0.1, "batch_size": 128})
    mlflow.log_metric("test_top1", 0.9485)
    mlflow.log_artifact("model.onnx")   # file lớn đi qua MLflow lên S3, không vào Git
```

Log run chỉ để ghi lại thí nghiệm. Muốn một model được build TensorRT, serve và benchmark thì phải **đăng ký Model version** bằng [`scripts/register_model_version.py`](scripts/register_model_version.py), rồi bấm Release / Benchmark trên Portal: xem [`docs/platform-workflow.md`](docs/platform-workflow.md).

## Đóng góp

Quy trình branch, PR, review và các quy tắc của repo (**repo đang public**: không commit mật khẩu hay file lớn): xem [`CONTRIBUTING.md`](CONTRIBUTING.md).
