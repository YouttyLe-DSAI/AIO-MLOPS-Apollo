"""Model Portal tests: auth against MLflow, CSRF guard, rendering, workflow dispatch, hardware panel (no network)."""

import base64
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import app as portal

AUTH = {"Authorization": "Basic " + base64.b64encode(b"hoang:secret").decode()}
SAME_ORIGIN = {**AUTH, "Origin": "http://testserver"}

VERSIONS = {
    "model_versions": [
        {"version": "1", "creation_timestamp": 1795140000000, "status": "READY",
         "tags": [{"key": "model_version_id", "value": "resnet18-placeholder-fp32-v1"},
                  {"key": "variant", "value": "placeholder"}, {"key": "target_precision", "value": "FP32"},
                  {"key": "offline_top1_accuracy", "value": "0.3853"},
                  {"key": "benchmark.run_id", "value": "run-v1"},
                  {"key": "benchmark.max_images_per_s", "value": "12345.6"},
                  {"key": "benchmark.smoke_top1", "value": "0.3853"}]},
        {"version": "2", "creation_timestamp": 1795150000000, "status": "READY",
         "tags": [{"key": "model_version_id", "value": "resnet18-baseline-fp16-v1"},
                  {"key": "target_precision", "value": "FP16"}, {"key": "offline_top1_accuracy", "value": "0.9480"}]},
    ]
}
DONE_RUN = {"id": 7, "status": "completed", "conclusion": "success", "display_title": "release resnet18-cifar10 v1 (portal:hoang)",
            "html_url": "https://x/7", "created_at": "2026-11-20T03:40:00Z", "run_started_at": "2026-11-20T03:40:05Z",
            "updated_at": "2026-11-20T03:52:00Z"}
GPU_OFF = {"gpus": [], "history": {"gpus": 0}, "error": None}
NODES = [{"name": "ip-10-0-1-1", "role": "system", "type": "t3.large", "capacity": "SPOT", "zone": "ap-northeast-2a",
          "ready": True, "created": "2026-11-01T00:00:00Z"}]


class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code, self._payload, self.text = status_code, payload or {}, ""

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=self)


@pytest.fixture
def client(monkeypatch, tmp_path):
    for cache in (portal._auth_cache, portal._runs_cache, portal._steps_cache, portal._metrics_cache,
                  portal._metrics_failed, portal._hw_cache):
        cache.clear()
    calls = {"dispatch": []}
    state = {"runs": [DONE_RUN], "steps": [], "metrics": {}, "login": 200, "runs_status": 200}

    def fake_get(url, **kw):
        if url.endswith("/registered-models/search"):
            return FakeResponse(state["login"] if kw["auth"] == ("hoang", "secret") else 401)
        if url.endswith("/model-versions/search"):
            return FakeResponse(state.get("versions_status", 200), state.get("versions", VERSIONS))
        if url.endswith("/runs/get"):
            metrics = [{"key": k, "value": v} for k, v in state["metrics"].items()]
            return FakeResponse(200, {"run": {"data": {"metrics": metrics}}})
        if "/actions/workflows/" in url:
            return FakeResponse(state["runs_status"], {"workflow_runs": state["runs"]})
        if "/actions/runs/" in url and url.endswith("/jobs"):
            return FakeResponse(200, {"jobs": [{"steps": state["steps"]}]})
        raise AssertionError(url)

    def fake_post(url, **kw):
        calls["dispatch"].append((url, kw["json"]))
        return FakeResponse(204)

    monkeypatch.setattr(portal.httpx, "get", fake_get)
    monkeypatch.setattr(portal.httpx, "post", fake_post)
    monkeypatch.setattr(portal, "serving_now", lambda: {"tag": "resnet18-placeholder-fp32-v1", "image": "x", "replicas": 1, "ready": 1})
    monkeypatch.setattr(portal, "triton_pods", lambda: [])
    monkeypatch.setattr(portal, "cluster_nodes", lambda: state.get("nodes", NODES))
    monkeypatch.setattr(portal, "gpu_status", lambda: state.get("gpu", GPU_OFF))
    token = tmp_path / "token"
    token.write_text("ghp_test\n")
    monkeypatch.setattr(portal, "GITHUB_TOKEN_FILE", token)
    c = TestClient(portal.app)
    c.calls, c.state = calls, state
    return c


def test_requires_mlflow_login(client):
    assert client.get("/").status_code == 401
    bad = {"Authorization": "Basic " + base64.b64encode(b"hoang:wrong").decode()}
    assert client.get("/", headers=bad).status_code == 401
    assert client.get("/healthz").text == "ok"


def test_mlflow_outage_is_not_a_wrong_password(client):
    client.state["login"] = 502
    r = client.get("/", headers={**AUTH, "Accept": "text/html"})
    assert r.status_code == 503 and "WWW-Authenticate" not in r.headers
    assert "MLflow tạm thời không phản hồi" in r.text and "<!doctype html>" in r.text


def test_security_headers_and_no_openapi(client):
    r = client.get("/", headers=AUTH)
    assert r.headers["X-Frame-Options"] == "DENY" and "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
    assert r.headers["Cache-Control"] == "no-store" and r.headers["X-Content-Type-Options"] == "nosniff"
    assert "unsafe-inline" not in r.headers["Content-Security-Policy"].split("script-src")[1].split(";")[0]
    assert client.get("/openapi.json").status_code == 404 and client.get("/docs").status_code == 404


def test_lists_versions_newest_first_and_marks_serving(client):
    r = client.get("/", headers=AUTH)
    assert r.status_code == 200
    body = r.text
    cards = body[body.index('id="versions"'):]
    # real versions first, the placeholder last
    assert cards.index("resnet18-baseline-fp16-v1") < cards.index("resnet18-placeholder-fp32-v1")
    assert 'class="mv serving ph"' in body and "38.53" in body and "12,346" in body
    assert "Triton khớp offline" in body  # smoke top-1 == offline top-1
    # nothing running: no auto-refresh, no highlighted pipeline stage
    assert "data-refresh" not in body and 'class="node now"' not in body


def test_release_redirects_back_to_the_page(client):
    r = client.post("/actions/release", data={"version": "2"}, headers=SAME_ORIGIN, follow_redirects=False)
    loc = r.headers["location"]
    assert r.status_code == 303 and loc.startswith("../?") and "ok=release" in loc and "v=2" in loc
    url, payload = client.calls["dispatch"][0]
    assert url.endswith("/actions/workflows/release.yml/dispatches")
    assert payload == {"ref": "main", "inputs": {"model_name": "resnet18-cifar10", "model_version": "2",
                                                  "requested_by": "portal:hoang"}}
    # following the redirect lands on the page (not a 404) with the notice, and keeps refreshing until the run shows up
    page = client.post("/actions/release", data={"version": "2"}, headers=SAME_ORIGIN)
    assert page.status_code == 200 and page.url.path == "/"
    assert "Đã gửi Release v2" in page.text and "data-refresh" in page.text


def test_old_or_forged_notice_is_ignored(client):
    old = int(time.time()) - 3600
    body = client.get(f"/?ok=release&v=2&t={old}", headers=AUTH).text
    assert "Đã gửi" not in body
    body = client.get("/?e=<script>alert(1)</script>&ok=<b>x</b>", headers=AUTH).text
    assert "<script>alert(1)" not in body and "<b>x</b>" not in body


def test_benchmark_passes_keep_serving(client):
    client.post("/actions/benchmark", data={"version": "1", "keep_serving": "true"}, headers=SAME_ORIGIN, follow_redirects=False)
    url, payload = client.calls["dispatch"][0]
    assert url.endswith("/benchmark.yml/dispatches") and payload["inputs"]["keep_serving"] == "true"


def test_rejects_cross_site_post_and_unknown_version(client):
    evil = {**AUTH, "Origin": "https://evil.example"}
    assert client.post("/actions/release", data={"version": "1"}, headers=evil).status_code == 403
    assert client.post("/actions/release", data={"version": "99"}, headers=SAME_ORIGIN).status_code == 404
    assert client.calls["dispatch"] == []


def test_read_only_without_github_token(client, monkeypatch, tmp_path):
    monkeypatch.setattr(portal, "GITHUB_TOKEN_FILE", tmp_path / "missing")
    body = client.get("/", headers=AUTH).text
    assert "disabled" in body and "Chế độ chỉ xem" in body
    r = client.post("/actions/release", data={"version": "1"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert r.status_code == 303 and "e=token" in r.headers["location"]
    assert client.calls["dispatch"] == []


def test_operators_allowlist(client, monkeypatch):
    monkeypatch.setattr(portal, "PORTAL_OPERATORS", frozenset({"tuan"}))
    body = client.get("/", headers=AUTH).text
    assert "disabled" in body and "tài khoản này chỉ được xem" in body
    r = client.post("/actions/release", data={"version": "1"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "e=denied" in r.headers["location"] and client.calls["dispatch"] == []


RUNNING = {"id": 42, "status": "in_progress", "conclusion": None,
           "display_title": "benchmark resnet18-cifar10 v1 (portal:hoang)", "html_url": "https://x/42",
           "created_at": "2026-11-20T15:17:26Z", "run_started_at": "2026-11-20T15:17:30Z"}
STEPS = [
    {"name": "Set up job", "status": "completed", "conclusion": "success"},
    {"name": "kubeconfig", "status": "completed", "conclusion": "success"},
    {"name": "Release the Model version (skipped when the image is already in ECR)", "status": "completed", "conclusion": "success"},
    {"name": "Check out the GitOps repo", "status": "completed", "conclusion": "success"},
    {"name": "Serve it (tag + replicas 1 in GitOps)", "status": "completed", "conclusion": "success"},
    {"name": "Benchmark (Smoke test + Perf Analyzer matrix -> MLflow)", "status": "in_progress"},
    {"name": "Free the GPU (replicas 0)", "status": "pending"},
    {"name": "Post Run actions/checkout@v4", "status": "pending"},
]


def test_live_progress_of_a_running_benchmark(client):
    client.state["runs"], client.state["steps"] = [RUNNING, DONE_RUN], STEPS
    body = client.get("/", headers=AUTH).text
    assert f'data-refresh="{portal.REFRESH_S}"' in body and 'id="countdown"' in body
    assert "Benchmark v1" in body and "hoang" in body and "Đang benchmark" in body
    # 5 readable steps: prep, release, serve done; benchmark running; free the GPU waiting
    job = body[body.index('class="checklist"'):]
    job = job[:job.index("</ol>")]
    assert job.count('<li class="done"') == 3 and job.count('<li class="now"') == 1 and "Đo hiệu năng" in job
    assert "Post Run" not in body and "Check out the GitOps repo" not in body
    items = portal.checklist(STEPS)
    assert [s for _, s, _, _ in items] == ["done", "done", "done", "now", "todo"] and items[-1][0] == "Tắt GPU"
    assert portal.current_stage([{"steps": STEPS}]) == 4
    # the busy row offers its log, not a second run
    row = body[body.index('id="mv-1"'):]
    row = row[:row.index("</tr>")]
    assert "https://x/42" in row and "actions/benchmark" not in row


def test_failed_step_is_shown_as_failed(client):
    steps = [dict(s) for s in STEPS[:6]]
    steps[5] |= {"status": "completed", "conclusion": "failure"}
    assert [s for _, s, _, _ in portal.checklist(steps)][-1] == "bad"


def test_queued_run_waits_for_the_previous_one(client):
    client.state["runs"] = [{"id": 43, "status": "queued", "conclusion": None,
                             "display_title": "release resnet18-cifar10 v2 (portal:hoang)", "html_url": "https://x/43",
                             "created_at": "2026-11-20T15:20:00Z"}]
    body = client.get("/", headers=AUTH).text
    assert "Đang xếp hàng" in body and "data-refresh" in body and "Chờ release" in body


def test_duplicate_run_is_refused(client):
    client.state["runs"] = [RUNNING]
    r = client.post("/actions/benchmark", data={"version": "1"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "e=dup" in r.headers["location"] and client.calls["dispatch"] == []
    # another workflow or another version is fine (it queues)
    r = client.post("/actions/release", data={"version": "2"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "ok=release" in r.headers["location"]


def test_github_outage_is_not_an_empty_history(client):
    client.state["runs_status"] = 401
    body = client.get("/", headers=AUTH).text
    assert "token GitHub sai hoặc hết hạn" in body and "chưa chạy lần nào" not in body


def test_registry_outage_is_not_an_empty_registry(client):
    client.state["versions_status"] = 500
    body = client.get("/", headers=AUTH).text
    assert "Không đọc được MLflow registry" in body and "Chưa có Model version nào" not in body
    assert "Tiến độ theo kế hoạch" not in body


def test_a_broken_source_does_not_take_the_page_down(client, monkeypatch):
    def boom():
        raise RuntimeError("unexpected")
    monkeypatch.setattr(portal, "cluster_nodes", boom)
    monkeypatch.setattr(portal, "serving_now", boom)
    r = client.get("/", headers=AUTH)
    assert r.status_code == 200 and "Không đọc được Kubernetes" in r.text


def test_bad_tag_values_do_not_crash(client):
    client.state["versions"] = {"model_versions": [
        {"version": "3", "creation_timestamp": 1795160000000, "status": "READY",
         "tags": [{"key": "model_version_id", "value": "x\" onmouseover=\"alert(1)"},
                  {"key": "offline_top1_accuracy", "value": "NaN"},
                  {"key": "benchmark.max_images_per_s", "value": "inf"},
                  {"key": "benchmark.at", "value": "99999999999999"}]}]}
    r = client.get("/", headers=AUTH)
    assert r.status_code == 200 and 'onmouseover="alert' not in r.text


def test_benchmark_charts_from_mlflow_metrics(client):
    client.state["metrics"] = ({f"c{c}_b8.images_per_s": 1000.0 * c for c in portal.CONCURRENCY}
                               | {f"c{c}_b1.p95_latency_ms": 1.0 + c / 10 for c in portal.CONCURRENCY}
                               | {f"c{c}_b8.gpu_util_mean_pct": min(100.0, 30.0 * c) for c in portal.CONCURRENCY})
    body = client.get("/", headers=AUTH).text
    assert body.count("<polyline") == 3 and "Kết quả benchmark" in body and "GPU util" in body
    assert "concurrency 32: 32,000 ảnh/s" in body and "concurrency 1: 1.10 ms" in body


def mv(version, mvid, precision, top1, variant=None, max_ips=None):
    tags = [{"key": "model_version_id", "value": mvid}, {"key": "target_precision", "value": precision},
            {"key": "offline_top1_accuracy", "value": str(top1)}]
    if variant:
        tags.append({"key": "variant", "value": variant})
    if max_ips:
        tags += [{"key": "benchmark.max_images_per_s", "value": str(max_ips)}, {"key": "benchmark.p95_ms_c1_b1", "value": "1.5"}]
    return {"version": str(version), "creation_timestamp": 1795140000000 + version, "status": "READY", "tags": tags}


def test_plan_progress_and_placeholder_is_never_compared(client):
    body = client.get("/", headers=AUTH).text
    # v2 has no variant tag: "baseline" comes from its model_version_id; registered but not benchmarked
    assert "Tiến độ theo kế hoạch" in body and 'class="plan reg"' in body
    assert "<b>0/5</b> đã benchmark" in body and "<b>1/5</b> đã đăng ký" in body
    # the placeholder is flagged, listed after real versions, and has no speed-up (there is no baseline FP32 yet)
    assert 'data-kind="placeholder"' in body and "chỉ để thử pipeline" in body
    assert 'class="sub speed"' not in body and "chưa có mốc" in body


def test_speed_up_and_delta_against_the_baseline(client):
    client.state["versions"] = {"model_versions": [
        mv(1, "resnet18-placeholder-fp32-v1", "FP32", 0.3853, "placeholder", 30000),
        mv(2, "resnet18-baseline-fp32-v1", "FP32", 0.9485, "baseline", 8000),
        mv(3, "resnet18-baseline-fp16-v1", "FP16", 0.9480, "baseline", 16000),
        mv(4, "resnet18-distilled-int8-v1", "INT8", 0.9300, "distilled"),
        mv(5, "resnet18-ptq-int8-int8-v1", "INT8", 0.9450, "ptq-int8"),
    ]}
    body = client.get("/", headers=AUTH).text
    table = body[body.index('id="versions"'):]
    assert "×2.00" in table and "-0.05 pp" in table and 'class="ref"' in table and "mốc <a" in table
    assert table.count('class="sub speed"') == 1  # FP16 only: not the baseline itself, not the placeholder, not unbenchmarked
    assert "<b>2/5</b> đã benchmark" in body and "<b>4/5</b> đã đăng ký" in body  # ptq-int8 counts as PTQ INT8
    # accuracy-vs-throughput chart: one point per benchmarked real version (placeholder left out), in both layouts
    assert body.count('class="dot-pt') == 4 and "Top-1 so với throughput" in body
    assert table.index("resnet18-distilled-int8-v1") < table.index("resnet18-baseline-fp32-v1") < table.index("resnet18-placeholder-fp32-v1")


def test_variant_from_model_version_id():
    assert portal.variant_of({"model_version_id": "resnet18-ptq-int8-int8-v1"}) == "ptq-int8"
    assert portal.variant_of({"model_version_id": "resnet18-baseline-fp32-v1"}) == "baseline"
    assert portal.variant_of({"variant": "Distillation"}) == "distillation"


LIVE_GPU = {"gpus": [{"util": 0.82, "tensor": 0.41, "fb_used": 3.6e9, "fb_total": 24152899584, "temp": 71.0, "power": 63.0,
                      "sm": 2.01e9, "model": "NVIDIA L4", "driver": "580.178.04", "node": "ip-10-0-2-2"}],
            "history": {"gpus": 9, "hours": 2.7, "util": 1.0, "last_seen": 1795000000, "model": "NVIDIA L4", "driver": "580.178.04"},
            "error": None}


def test_hardware_panel_live_gpu(client):
    client.state["gpu"] = LIVE_GPU
    client.state["nodes"] = NODES + [{"name": "ip-10-0-2-2", "role": "gpu", "type": "g6.xlarge", "capacity": "ON_DEMAND",
                                      "zone": "ap-northeast-2b", "ready": True, "created": "2026-11-20T15:18:00Z"}]
    body = client.get("/", headers=AUTH).text
    hw = body[body.index('id="hw-body"'):body.index('id="versions"')]
    assert "1 GPU đang chạy" in hw and "82<small>%</small>" in hw and "63<small>/ 72 W</small>" in hw
    assert "3.6<small>/ 24.2 GB</small>" in hw and "g6.xlarge · on-demand · ap-northeast-2b" in hw
    assert "driver 580.178.04" in hw and "9 lần bật" in hw and 'data-live="1"' in body
    assert client.get("/hw", headers=AUTH).text.count('class="meter"') == 6


def test_hardware_panel_gpu_off_and_unreadable(client):
    client.state["gpu"] = {"gpus": [], "history": dict(LIVE_GPU["history"], temp=83.0, power=72.9), "error": None}
    body = client.get("/", headers=AUTH).text
    assert "Đỉnh 30 ngày" in body and "bật lần cuối" in body and 'data-live="1"' not in body
    client.state["gpu"], client.state["nodes"] = {"gpus": [], "history": None, "error": "Không đọc được Mimir"}, None
    portal._hw_cache.clear()
    body = client.get("/", headers=AUTH).text
    assert "Không đọc được số đo GPU" in body and "Chưa đọc được danh sách node" in body


def test_gpu_status_from_mimir(monkeypatch):
    """Prometheus instant-query results (one tagged series per value) become one dict per GPU."""
    portal._hw_cache.clear()
    info = {"UUID": "GPU-1", "modelName": "NVIDIA L4", "DCGM_FI_SYSTEM_DRIVER_VERSION": "580.178.04", "hostname": "ip-10-0-2-2"}

    def rows(values, extra=None):
        out = [{"metric": {"UUID": "GPU-1", "k": k}, "value": [1795000000, str(v)]} for k, v in values.items()]
        return out + [{"metric": {**info, "k": "info"}, "value": [1795000000, "70"]}] + (extra or [])
    queries = []

    def fake_query(q):
        queries.append(q)
        if "[30d]" in q:  # history: two GPUs over 30 days
            other = [{"metric": {"UUID": "GPU-2", "k": "samples"}, "value": [0, "320"]},
                     {"metric": {"UUID": "GPU-2", "k": "temp"}, "value": [0, "83"]},
                     {"metric": {"UUID": "GPU-2", "k": "last_seen"}, "value": [0, "1790000000"]}]
            return rows({"util": 1, "power": 72.9, "temp": 79, "samples": 327, "last_seen": 1795000000, "fb_used": 3.67e8}, other)
        return rows({"util": 0.5, "fb_used": 1e9, "fb_total": 24152899584, "temp": 70, "power": 40, "sm": 1.9e9, "tensor": "NaN"})
    monkeypatch.setattr(portal, "prom_query", fake_query)
    g = portal.gpu_status()
    assert len(queries) == 2 and all(" or " in q for q in queries)
    live = g["gpus"][0]
    assert live["util"] == 0.5 and live["tensor"] is None and live["model"] == "NVIDIA L4" and live["node"] == "ip-10-0-2-2"
    h = g["history"]
    assert h["gpus"] == 2 and h["temp"] == 83 and h["power"] == 72.9 and abs(h["hours"] - 647 * 15 / 3600) < 1e-9
    assert h["last_seen"] == 1795000000 and h["driver"] == "580.178.04"
    portal.gpu_status()
    assert len(queries) == 2  # cached
    portal._hw_cache.clear()
    monkeypatch.setattr(portal, "prom_query", lambda q: None)
    assert portal.gpu_status()["error"] == "Không đọc được Mimir"
