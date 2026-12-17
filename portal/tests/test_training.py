"""The data flow and the training flow on the page, in the API and in the CLI (no network)."""

import json

import pytest
from test_app import AUTH, DONE_RUN, SAME_ORIGIN, FakeResponse, client  # noqa: F401 - client is a fixture
from test_workspace import tag_list, with_baseline  # noqa: F401 - with_baseline is a fixture

import app as portal
import training

API = {**AUTH, "X-Apollo-Client": "test"}
CHECKS = [["images", True, "50000 training"], ["no identical image in two splits", True, "0 shared"]]


def mlflow_run(run_id, status, tags, metrics, params=None, step=0):
    return {"info": {"run_id": run_id, "status": status, "start_time": 1797500000000, "end_time": None},
            "data": {"tags": [{"key": k, "value": v} for k, v in tags.items()], "params": [{"key": k, "value": v} for k, v in (params or {}).items()],
                     "metrics": [{"key": k, "value": v, "step": step} for k, v in metrics.items()]}}


DATA = mlflow_run("d1", "FINISHED", {"dataset.version": "cifar10-v1", "dataset.name": "CIFAR-10", "checks": json.dumps(CHECKS)},
                  {"images.train": 45000, "images.validation": 5000, "images.calibration": 1000, "images.test": 10000})
TRIAL = mlflow_run("t1", "FINISHED", {"mode": "trial", "result": "trial", "epochs_total": "3", "dataset.version": "cifar10-v1"},
                   {"onnx_test_accuracy": 0.6512, "best_val_accuracy": 0.66, "val_accuracy": 0.66}, {"seed": "42"}, step=3)
GOING = mlflow_run("t2", "RUNNING", {"mode": "full", "epochs_total": "100"}, {"val_accuracy": 0.9012}, {"seed": "7"}, step=37)
REFUSED = mlflow_run("t3", "FINISHED", {"mode": "full", "result": "rejected", "epochs_total": "100"}, {"onnx_test_accuracy": 0.91}, {"seed": "8"})
BROKEN = mlflow_run("t4", "FAILED", {"mode": "full", "epochs_total": "100"}, {}, {"seed": "9"})


@pytest.fixture
def flows(with_baseline):  # noqa: F811
    with_baseline.state["flows"] = {"data": [DATA], "cifar10-baseline": [GOING, TRIAL, REFUSED, BROKEN]}
    return with_baseline


def section(body):
    part = body[body.index('id="training"'):]
    return part[:part.index("</section>")]


def test_before_the_first_run_only_the_data_button_works(with_baseline):  # noqa: F811
    body = with_baseline.get("/", headers=AUTH).text
    assert "Chưa có version nào" in section(body) and "Chưa có lần train nào" in section(body)
    cards = body[body.index('class="dos"'):body.index("Thêm model")]
    assert cards.index('action="actions/data"') < cards.index('action="actions/train"')
    assert cards.count(" disabled") == 1 and "Cần kiểm tra dữ liệu trước" in cards


def test_the_dataset_and_the_training_runs_are_shown(flows):
    body = flows.get("/", headers=AUTH).text
    part = section(body)
    assert "cifar10-v1" in part and "2/2 kiểm tra đạt" in part and "Không lộ ảnh giữa các tập" in part and "45,000" in part
    assert "37/100" in part and "Đang train" in part and "Không qua cổng chất lượng" in part and 'title="Lỗi"' in part
    assert "Đang dùng cifar10-v1" in body and "Cần kiểm tra dữ liệu trước" not in body


def test_an_unreadable_mlflow_does_not_take_the_page_down(flows, monkeypatch):
    monkeypatch.setattr(training, "_runs", lambda *a: FakeResponse(500).raise_for_status())
    r = flows.get("/", headers=AUTH)
    assert r.status_code == 200 and "Không đọc được MLflow" in section(r.text) and "Cần kiểm tra dữ liệu trước" not in r.text


def test_buttons_send_the_right_workflow(flows):
    r = flows.post("/actions/data", headers=SAME_ORIGIN, follow_redirects=False)
    assert r.status_code == 303 and "ok=data" in r.headers["location"]
    r = flows.post("/actions/train", data={"mode": "full", "seed": "7"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "ok=train" in r.headers["location"]
    (u1, b1), (u2, b2) = flows.calls["dispatch"]
    assert u1.endswith("/data.yml/dispatches") and b1["inputs"] == {"requested_by": "portal:hoang"}
    assert u2.endswith("/train.yml/dispatches") and b2["inputs"] == {"mode": "full", "seed": "7", "requested_by": "portal:hoang"}
    for bad in ({"mode": "rm", "seed": "1"}, {"mode": "full", "seed": "1; ls"}, {"mode": "full", "seed": "1\n"}):
        assert flows.post("/actions/train", data=bad, headers=SAME_ORIGIN).status_code == 400
    assert flows.post("/actions/train", data={"mode": "full"}, headers=AUTH).status_code == 403  # no Origin: CSRF
    assert flows.post("/actions/data", headers=AUTH).status_code == 403


def test_training_and_variants_take_turns(flows, monkeypatch):
    going = {**DONE_RUN, "status": "in_progress", "conclusion": None, "display_title": "train full seed 7 (portal:hoang)"}
    monkeypatch.setattr(portal, "recent_runs", lambda wf: ([going] if wf == "train" else [], None))
    r = flows.post("/actions/compress", data={"variant": "int8"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "e=building" in r.headers["location"]
    r = flows.post("/actions/train", data={"mode": "trial"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "e=dup" in r.headers["location"] and not flows.calls["dispatch"]
    assert flows.post("/api/compress", json={"variant": "int8"}, headers=API).status_code == 409
    assert flows.post("/api/data", headers=API).status_code == 202  # no GPU: may run next to a training
    body = flows.get("/", headers=AUTH).text
    assert "Train đầy đủ · seed 7" in body and "Đang tạo model khác" in body


def test_the_api(flows):
    d = flows.get("/api/training", headers=AUTH).json()
    assert d["data"]["version"] == "cifar10-v1" and d["data"]["counts"]["test"] == 10000
    assert [r["state"] for r in d["runs"]] == ["running", "trial", "rejected", "failed"]
    assert flows.post("/api/train", json={"mode": "trial", "seed": 5}, headers=API).json() == {"sent": "train"}
    assert flows.calls["dispatch"][0][1]["inputs"]["seed"] == "5"
    assert flows.post("/api/train", json={"mode": "x"}, headers=API).status_code == 400
    assert flows.post("/api/train", json={"mode": "full", "seed": -1}, headers=API).status_code == 422
    assert flows.post("/api/train", json={"mode": "trial"}, headers=AUTH).status_code == 403


def test_names_and_stages():
    d = portal.describe("train", {"display_title": "train trial seed 42 (portal:manh)", "id": 1})
    assert (d["title"], d["action"], d["by"]) == ("Train chạy thử · seed 42", "trial", "portal:manh")
    d = portal.describe("data", {"display_title": "data (tuan)", "id": 1})
    assert (d["title"], d["by"]) == ("Kiểm tra dữ liệu", "tuan")
    assert [portal.current_stage([{"workflow": w}]) for w in ("data", "train", "compress")] == [1, 2, 3]
    assert [n for n, *_ in portal.FLOW_NODES][:3] == ["Dữ liệu", "Train", "Đăng ký"] and len(portal.FLOW_NODES) == 7


def test_a_new_baseline_does_not_move_the_reference():
    def mv(version, mvid, variant="baseline", **tags):
        return {"model": "m", "version": version, "tags": {"model_version_id": mvid, "variant": variant, "target_precision": "FP32",
                "benchmark.run_id": "r", "benchmark.max_images_per_s": "1", "benchmark.status": "completed", **tags}}
    old, new = mv(2, "resnet18-baseline-fp32-v1"), mv(7, "resnet18-baseline-fp32-v2")
    assert portal.baseline_ref([new, old])["version"] == 7
    variant = mv(5, "resnet18-pruned-fp32-v1", "pruned", **{"source.baseline": "resnet18-baseline-fp32-v1"})
    assert portal.baseline_ref([new, variant, old])["version"] == 2
