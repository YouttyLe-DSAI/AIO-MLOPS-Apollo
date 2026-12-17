# infra/training/

Job của luồng dữ liệu và luồng training, chạy trong namespace `release`.

| File | Việc |
| --- | --- |
| `run_job.sh data \| trial \| full` | Tạo Job, theo dõi log tới khi xong. `data.yml` và `train.yml` gọi script này; chạy tay cũng được nếu có quyền `kubectl` |
| `data-job.yaml` | CPU, tối đa 45 phút |
| `train-job.yaml` | GPU L4, tối đa 5,5 giờ, cùng image và thư viện với Job tạo biến thể |

Job chạy code của commit đã push, không phải code trên máy bạn. Chọn seed và version dữ liệu: `SEED=7 DATASET=cifar10-v1 infra/training/run_job.sh full`.
`train.yml` dùng chung hàng đợi với `compress.yml`, nên mỗi lúc chỉ một GPU tạo model.
