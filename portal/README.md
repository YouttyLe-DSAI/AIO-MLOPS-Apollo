# Model Portal

https://portal.3-39-32-158.sslip.io. Đăng nhập bằng **tài khoản MLflow** của bạn.

Phần trên dành cho **người dùng**: mọi thao tác với model đều làm ngay trên trang. Phần dưới cùng, **Dành cho dev**, nói cách đẩy code lên và cho thấy PR, CI. Thanh tab dẫn tới từng mục.

Trang dùng icon và logo, ít chữ. Rê chuột lên một mục để xem giải thích đầy đủ. Từ trên xuống:

- **Đầu trang**: tên model đang xem và các thành phần, mỗi thành phần có logo: kiến trúc (tag `source.arch`, ví dụ ResNet-18), dataset (tag `dataset.name`), ONNX, TensorRT · Triton, GPU L4, EKS, Seoul. Có từ 2 model trở lên thì bấm vào tên model để đổi model. Thanh trên cùng có link MLflow, Grafana, Argo CD, GitHub Actions; màn hẹp chỉ còn logo.
- **Dải tóm tắt**: Triton (*Đang phục vụ* / *Đang khởi động* kèm lý do, ví dụ "chờ node GPU L4" / *Lỗi khởi động* / *Đang tắt*), Model version gắn với Triton, Top-1 offline và throughput của nó, tác vụ đang chạy hoặc lần chạy gần nhất, chi phí tháng này / ngân sách (hoặc ước tính theo giờ khi chưa nối hoá đơn AWS).
- **Thao tác**: mỗi việc một thẻ.
  - **Dữ liệu**: tải CIFAR-10, chia tập, chạy 8 phép kiểm tra rồi lưu thành version trong MLflow (`data.yml`, không dùng GPU). Dữ liệu không đổi thì giữ version cũ.
  - **Train baseline**: *Chạy thử* (3 epoch, không đăng ký) hoặc *Đầy đủ* (100 epoch, đăng ký khi qua cổng chất lượng), chọn được seed (`train.yml`, xem `src/baseline/README.md`).
  - **Thêm model**: chọn `model.onnx` (tối đa 300 MB) và `meta.yaml`, Portal kiểm tra rồi đăng ký vào MLflow bằng tài khoản của bạn. File sai thì báo rõ thiếu gì. Precision phải khớp với file ONNX: FP16 cần tensor FP16, INT8 cần node QuantizeLinear / DequantizeLinear.
  - **Tạo biến thể**: tạo FP16, INT8, pruning hoặc distillation từ baseline trên GPU L4, đo Top-1 rồi đăng ký (`compress.yml`, xem `src/compression/README.md`). Mỗi lần một tác vụ.
  - **Đưa lên Triton** (Release), **Đo hiệu năng** (Benchmark), **Bật / Tắt Triton**: như các nút ở bảng Model versions.
- **Luồng triển khai**: 7 bước Dữ liệu → Train → Đăng ký (MLflow) → Release → Deploy (Argo CD) → Benchmark → Theo dõi (Grafana). Bấm vào một bước để tới mục tương ứng trên trang.
  - Khi có tác vụ: bước đã xong có dấu ✓, bước đang chạy có viền xanh. Bên dưới là checklist ngắn: Chuẩn bị → Build engine → Bật Triton → Đo hiệu năng → Tắt GPU. Bước lỗi có dấu ✗.
  - Trang tự cập nhật mỗi 10 giây mà không nhảy về đầu trang. Nút đếm ngược ở góc phải đầu trang: bấm để tạm dừng / chạy tiếp.
- **Dữ liệu và training**: version dữ liệu đang dùng (số ảnh từng tập, kết quả 8 phép kiểm tra) và 5 lần train gần nhất. Lần đang chạy hiện epoch và Top-1 trên validation.
- **Phần cứng**: số đo GPU từ DCGM (qua Mimir, 15 giây một mẫu).
  - GPU đang chạy: 6 đồng hồ cho từng GPU: GPU %, Tensor core %, VRAM, công suất / 72 W, nhiệt độ, xung SM. Ô này tự cập nhật mỗi 10 giây.
  - GPU tắt: giá trị lớn nhất trong 30 ngày, lần bật cuối, số lần bật và tổng giờ GPU trong 30 ngày.
  - Thông số L4 (Ada Lovelace, 24 GB GDDR6, 300 GB/s, 72 W) và driver NVIDIA. Rê chuột lên tên GPU để xem TFLOPS.
  - **Node EKS**: số node đang chạy của từng nhóm (GPU L4 tối đa 2, Load gen tối đa 1, Hệ thống), loại máy và spot / on-demand.
- **Chi phí** (USD, toàn bộ chi phí AWS ở Seoul: chỉ Apollo chạy ở đó):
  - **Tháng này** (hoá đơn AWS): đã dùng / ngân sách $300, AWS dự báo cả tháng, còn lại, tháng trước. Nhãn *Trong ngân sách* / *Dự báo vượt ngân sách* / *Vượt ngân sách*.
  - Biểu đồ cột 30 ngày qua theo dịch vụ: EC2, EKS, EC2 khác (ổ EBS, snapshot, truyền dữ liệu giữa AZ), mạng (load balancer, IPv4), khác (S3, ECR, …). Rê chuột lên một cột để xem số tiền ngày đó. Hôm nay chưa có (Cost Explorer trễ khoảng một ngày). Chú thích màu ghi số từ đầu tháng của từng dịch vụ. Credit hay refund (số âm) không vẽ thành cột, nhưng vẫn trừ vào tổng.
  - **Lúc này** (ước tính): tiền mỗi giờ của các node đang chạy (GPU L4, load gen, hệ thống), cộng phần nền (EKS, load balancer, IP, ổ đĩa PVC). Số theo ngày và tháng chỉ nhân phần luôn chạy (node hệ thống và phần nền), vì GPU và load gen tự tắt. Dòng GPU / load gen có viền vàng khi đang bật. Dưới cùng: giờ GPU 30 ngày qua quy ra tiền. Khi GPU đang bật, ô này tự cập nhật cùng mục Phần cứng.
  - Số tháng lấy từ AWS Budgets và Cost Explorer (Portal đọc lại mỗi giờ và mỗi 6 giờ; Cost Explorer tính $0,01 mỗi lần gọi). Số "Lúc này" tính từ bảng giá công khai AWS Seoul trong `portal/billing.py` (cập nhật 16/12/2026; giá spot thay đổi theo giờ).
  - Chưa nối hoá đơn AWS (chưa có Pod Identity cho Portal) thì chỉ hiện phần ước tính, kèm nhãn 🔒 *Chưa nối hoá đơn AWS*.
  - Lần đọc AWS gần nhất bị lỗi thì Portal giữ số của lần đọc trước và gắn dấu ⚠ *Số liệu cũ*. Sang tháng mới, số Budgets của tháng trước không được hiện thành tháng này: Portal dùng tổng Cost Explorer của tháng mới cho tới khi Budgets có số.
- **Models**: mọi registered model trong MLflow, mỗi model một dòng: kiến trúc và dataset, số version, tiến độ 5 nhóm variant (5 chấm), Top-1 tốt nhất, ảnh/s tối đa, lần cập nhật. Model Triton đang gắn có nhãn trạng thái, model có tác vụ đang chạy có nhãn *Đang chạy*. Bấm tên model để xem các mục bên dưới cho model đó (link `?m=<tên>`, gửi cho người khác được). Mặc định là model Triton đang gắn.
  - Model mới: dùng thẻ Thêm model với tên mới, hoặc `scripts/register_model_version.py --name <tên-model>` (cùng hợp đồng `meta.yaml`). Tên model chỉ gồm chữ, số, `.`, `_`, `-` (workflow chỉ nhận như vậy).
  - `model_version_id` phải khác nhau giữa mọi model, vì nó cũng là tag image trên ECR (`resnet18-triton` dùng chung).
  - Triton chỉ phục vụ một model version tại một thời điểm. Benchmark hiện đo trên CIFAR-10 (input 3×32×32), nên model khác dataset cần sửa `infra/benchmark/` trước.
- **Tiến độ theo kế hoạch** (của model đang xem): 5 ô cho 5 nhóm variant Charter §3 yêu cầu: baseline FP32, TensorRT FP16, PTQ INT8, distillation, pruning.
  - Ký hiệu: ✓ xanh là đã benchmark, chấm vàng là đã đăng ký, ô viền đứt là chưa có, kèm nút **Tạo** nếu Portal tự tạo được.
  - Trạng thái dựa vào tag `variant` và `target_precision` của các version. Version thiếu tag `variant` thì lấy từ `model_version_id` (ví dụ `resnet18-ptq-int8-int8-v1` → `ptq-int8`).
- **Điều kiện nghiệm thu** (của model đang xem): 8 tiêu chí ở Charter §9, chấm từ dữ liệu trên MLflow registry.
  - ✓ đạt, ⚠ đạt một phần, ✗ chưa đạt. Hình người: Portal không tự biết được, cần người xác nhận (biên bản chạy lại, report, slides, bảng params / FLOPs).
  - Version INT8 được tính là calibration đúng khi tag `dataset.calibration_source` bắt đầu bằng `train` (ghi trong `meta.yaml`).
- **Model versions** (của model đang xem): bảng, mỗi version một dòng: precision, variant, Top-1, ảnh/s tối đa, p95, VRAM, smoke test và các nút.
  - Dưới Top-1 là chênh lệch so với mốc (điểm %), dưới ảnh/s là số lần nhanh hơn mốc (×N). Mốc là **baseline FP32 mới nhất đã benchmark**, dòng đó ghi "mốc". Placeholder không được so sánh.
  - Smoke test: ✓ là Top-1 qua Triton khớp offline (lệch ≤ 0,5 điểm %), ✗ kèm độ lệch nếu không khớp.
  - Benchmark `partial` có dấu ⚠, benchmark lỗi có dấu ✗.
  - Dòng của version gắn với Triton có viền xanh bên trái. Lần chạy gần nhất bị lỗi thì dòng có nhãn đỏ dẫn tới log.
  - Version đang có tác vụ chạy chỉ hiện nút **Log**, để không bấm trùng.
  - Placeholder có nhãn 🧪 và xếp cuối. Màn hẹp (dưới 1000 px) thì mỗi version thành một khối riêng.

| Nút | Gọi workflow | Làm gì |
| --- | --- | --- |
| 🚀 **Release** | `release.yml` | Build Engine TensorRT trên L4, đẩy image lên ECR, ghi tag vào GitOps cho Triton (~10–30 phút) |
| ⏻ **Bật / Tắt Triton** | `serve.yml` | Đổi `replicas` của Triton trong GitOps thành 1 hoặc 0, không build lại |
| ✓ **Kiểm tra** dữ liệu | `data.yml` | Tải, chia, kiểm tra và lưu version dữ liệu |
| ⚗ **Train** baseline | `train.yml` | Train ResNet-18 trên L4, cổng chất lượng, đăng ký vào MLflow |
| ☰ **Tạo** biến thể | `compress.yml` | Tạo model từ baseline trên L4, đo Top-1, đăng ký vào MLflow |
| ⏱ **Benchmark** | `benchmark.yml` | Release nếu cần, bật Triton với version đó, chạy Smoke test và Perf Analyzer, ghi kết quả vào MLflow, rồi tắt GPU (trừ khi bật ô ⏻ cạnh nút) |

- **Kết quả benchmark**: bốn biểu đồ, đọc từ run MLflow của từng version.
  - Top-1 so với throughput: mỗi version một điểm (không có placeholder).
  - Throughput batch 8, latency p95 batch 1 và GPU util batch 8 theo concurrency. Nét đứt là placeholder.
  - Mỗi version giữ một màu trên mọi biểu đồ.
- **Lịch sử chạy**: 8 run gần nhất. Bấm tên run để mở trang riêng của nó (`/runs/<số>`): các bước, thời lượng, chi phí và log, không cần mở GitHub. Run đã xong đọc log từ GitHub; run đang chạy đọc log của Job trên EKS từ Loki.
  - Kết quả hiện bằng icon: ✓ thành công, ✗ lỗi, ⦸ đã huỷ, đồng hồ là đang chờ.
  - Mỗi run có tên tác vụ, version (bấm để tới dòng của nó), tên model (khi có từ 2 model) và người bấm. Logo GitHub nghĩa là chạy từ GitHub, icon cửa sổ nghĩa là chạy từ Portal.
  - Có thời điểm chạy, thời lượng và chi phí ước tính theo thời gian từng bước (GitHub jobs API): node GPU L4 từ lúc bắt đầu build / bật Triton tới lúc xong, node load gen trong bước đo, mỗi node thêm 10 phút chờ Cluster Autoscaler tắt. Run đang xếp hàng, hoặc lỗi trước khi cần GPU, ghi "–". Không tính thời gian giữ GPU sau Benchmark và phí truyền dữ liệu giữa hai AZ (node GPU có thể ở AZ khác node load gen). Rê chuột lên thời điểm để xem giờ Việt Nam.

- **Dành cho dev**:
  - **Đẩy code lên**: 5 bước từ tạo nhánh tới merge, có nút chép lệnh, và việc gì tự chạy sau khi merge từng thư mục.
  - **Pull request đang mở** và commit mới nhất trên `main`, kèm kết quả CI. Nhãn *Portal đang chạy* ở commit mà Portal này được build.
  - **Từ terminal**: lệnh của CLI và API.
  - **GitHub token**: còn bao nhiêu ngày, và ô đổi token (chỉ tài khoản trong `PORTAL_ADMINS`). Từ 21 ngày trước khi hết hạn, đầu trang có nhắc.

Khi một nguồn dữ liệu lỗi, trang vẫn hiện phần còn lại và ghi rõ nguồn nào lỗi (ví dụ "token GitHub sai hoặc hết hạn", "Không đọc được MLflow registry"), không hiện thành "chưa có gì".

Mẹo khi demo:
- Nút mặt trăng / mặt trời ở góc phải thanh trên cùng đổi giao diện sáng/tối. Máy chiếu nên dùng giao diện sáng.
- Mọi nút đều hỏi xác nhận trước khi chạy. Hộp xác nhận ghi rõ Triton sẽ chuyển từ version nào sang version nào.
- Release và Benchmark chạy lần lượt: bấm khi đang có tác vụ thì yêu cầu xếp hàng chờ tới lượt.
- Muốn gọi thử Triton sau khi đo thì bật ô ⏻ cạnh nút Benchmark. Xong nhớ bấm **Tắt Triton**.

Portal không có cơ sở dữ liệu riêng (file đang tải lên nằm tạm ở `/tmp` và bị xoá sau khi đăng ký): dữ liệu đọc từ MLflow (bằng tài khoản của bạn), từ Kubernetes (Deployment và pod `serving/triton`, danh sách node và persistent volume; chỉ đọc), từ Mimir (số đo GPU), từ GitHub Actions và từ AWS Budgets / Cost Explorer (IAM role `apollo-mlops-portal` qua EKS Pod Identity, chỉ đọc: `ce:GetCostAndUsage` và `budgets:ViewBudget` trên budget của platform; Terraform `infra/terraform/environments/dev/foundation/iam.tf`). Portal gọi AWS bằng HTTPS và tự ký SigV4 (`portal/billing.py`), image không cần AWS SDK. Pod chỉ nhận quyền lúc khởi động: pod chạy từ trước khi có Pod Identity association thì cần khởi động lại.

Lưu ý quyền Cost Explorer: `ce:GetCostAndUsage` không giới hạn được theo region hay budget, nên role của Portal đọc được chi phí của **cả tài khoản AWS dùng chung**, không chỉ Seoul. Portal chỉ hỏi ap-northeast-2, nhưng ai chiếm được pod Portal thì đọc được hoá đơn của các region khác (chỉ đọc, không sửa được gì). Nếu chủ tài khoản không chấp nhận điều này, bỏ statement `ReadCostAndUsage` trong `iam.tf`: Portal vẫn chạy, chỉ còn số Budgets (đã dùng, dự báo), không còn biểu đồ theo ngày.

Biến môi trường `PORTAL_OPERATORS` (danh sách tài khoản MLflow, cách nhau bằng dấu phẩy) giới hạn ai được bấm Release / Benchmark; để trống thì ai đăng nhập được cũng bấm được. Tài khoản khác chỉ xem.

## Dùng từ terminal (CLI)

`apollo.py` làm được mọi việc của trang, chỉ cần Python 3.9 trở lên và tài khoản MLflow. Không cần quyền AWS, GitHub hay kubectl.

```bash
curl -fsSLO https://portal.3-39-32-158.sslip.io/apollo.py
python3 apollo.py login
python3 apollo.py status
```

| Lệnh | Làm gì |
| --- | --- |
| `status` | Triton, GPU, node, tác vụ đang chạy, chi phí mỗi giờ |
| `models`, `versions [-m model]` | Model đã đăng ký, số đo từng version |
| `check [-m model]` | Điều kiện nghiệm thu |
| `cost` | Chi phí tháng này và 14 ngày qua |
| `runs`, `log [số]`, `watch [số]` | Lịch sử, log, theo dõi tới khi xong (không ghi số: run đang chạy, hoặc gần nhất) |
| `release N`, `benchmark N [--keep]` | Như hai nút trên trang; `--keep` giữ GPU chạy sau khi đo |
| `training` | Version dữ liệu đang dùng và các lần train |
| `data` | Kiểm tra và lưu version dữ liệu |
| `train trial\|full [--seed N]` | Train baseline trên GPU L4 |
| `compress fp16\|int8\|pruned\|distilled\|all` | Tạo biến thể từ baseline |
| `on`, `off` | Bật / tắt Triton |
| `register <thư mục> [-m model]` | Đăng ký Model version. Cần clone repo này và có [uv](https://docs.astral.sh/uv/) |

- `data`, `train`, `compress`, `release`, `benchmark`, `on`, `off` đều hỏi lại trước khi gửi. Trong script thì thêm `--yes`; `--watch` đợi tới khi xong và trả mã lỗi khác 0 nếu run hỏng.
- Lệnh đọc nào cũng có `--json`.
- `login` lưu mật khẩu ở `~/.config/apollo/login.json`, chỉ tài khoản của bạn trên máy đó đọc được. Máy dùng chung thì chạy `logout` khi xong, hoặc dùng biến môi trường `APOLLO_USER`, `APOLLO_PASSWORD`.

CLI gọi API JSON của Portal (`portal/api.py`): `GET /api/{status,models,versions,training,check,cost,runs}`, `GET /api/runs/<số>[/log]`, `POST /api/{data,train,release,benchmark,compress,serve}`. Lệnh POST cần header `X-Apollo-Client` để trang web khác không lợi dụng được phiên đăng nhập trong trình duyệt. API dùng chung mọi kiểm tra với nút bấm trên trang, kể cả `PORTAL_OPERATORS`.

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
3. Đổi token (sắp hết hạn hoặc lộ): vào Portal, mục **Dành cho dev → GitHub token**, tạo token mới rồi dán vào. Portal thử token với GitHub trước; dùng được mới ghi vào Secret và có hiệu lực ngay. Token không hiện lại trên trang và không vào log. Sau đó xoá token cũ trên GitHub.
   - Cần `PORTAL_ADMINS` trong `envs/dev/portal/portal.yaml` và Role `portal-token-writer` (repo GitOps). Thiếu một trong hai thì làm lại bước 2.

Revoke token khi gỡ hạ tầng.

## Phát triển

```bash
cd portal
uv run --python 3.12 --with-requirements requirements.txt --with pytest python -m pytest -q tests
```

Push lên `main` (thư mục `portal/`) thì `.github/workflows/portal.yml` sẽ chạy test, build image `model-portal:<sha>` lên ECR và ghi tag vào GitOps `envs/dev/portal/kustomization.yaml`. Argo CD tự rollout.
