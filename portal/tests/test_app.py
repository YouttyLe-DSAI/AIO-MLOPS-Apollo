"""Model Portal tests: auth against MLflow, CSRF guard, rendering, workflow dispatch, hardware panel (no network)."""

import base64
import time
from datetime import UTC, datetime, timedelta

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
NO_BILL = {"connected": False, "budget": None, "days": None, "error": None}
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

    def names():
        return [mv.get("name", "resnet18-cifar10") for mv in state.get("versions", VERSIONS)["model_versions"]]

    def fake_get(url, **kw):
        if url.endswith("/registered-models/search"):
            status = state["login"] if kw["auth"] == ("hoang", "secret") else 401
            if kw["params"].get("max_results") == 1:  # the login check
                return FakeResponse(status)
            status = state.get("versions_status", status)
            return FakeResponse(status, {"registered_models": [{"name": n} for n in sorted(set(names()) | set(state.get("empty", [])))]})
        if url.endswith("/model-versions/search"):
            wanted = kw["params"].get("filter", "").removeprefix("name='").removesuffix("'")
            mvs = [{"name": "resnet18-cifar10", **mv} for mv in state.get("versions", VERSIONS)["model_versions"]]
            mvs = [mv for mv in mvs if not wanted or mv["name"] == wanted]
            return FakeResponse(state.get("versions_status", 200), {"model_versions": mvs})
        if url.endswith("/runs/get"):
            metrics = [{"key": k, "value": v} for k, v in state["metrics"].items()]
            return FakeResponse(200, {"run": {"data": {"metrics": metrics}}})
        if url.endswith("/experiments/get-by-name"):
            name = kw["params"]["experiment_name"]
            return FakeResponse(200, {"experiment": {"experiment_id": name}}) if name in state.get("flows", {}) else FakeResponse(404)
        if "/actions/workflows/" in url:
            return FakeResponse(state["runs_status"], {"workflow_runs": state["runs"]})
        if "/actions/runs/" in url and url.endswith("/jobs"):
            return FakeResponse(200, {"jobs": [{"steps": state["steps"]}]})
        raise AssertionError(url)

    def fake_post(url, **kw):
        if url.endswith("/mlflow/runs/search"):
            return FakeResponse(200, {"runs": state["flows"][kw["json"]["experiment_ids"][0]]})
        calls["dispatch"].append((url, kw["json"]))
        return FakeResponse(204)

    monkeypatch.setattr(portal.httpx, "get", fake_get)
    monkeypatch.setattr(portal.httpx, "post", fake_post)
    monkeypatch.setattr(portal, "serving_now", lambda: {"tag": "resnet18-placeholder-fp32-v1", "image": "x", "replicas": 1, "ready": 1})
    monkeypatch.setattr(portal, "triton_pods", lambda: [])
    monkeypatch.setattr(portal.dev, "activity", lambda repo, headers: {"pulls": [], "commits": [], "error": None})
    monkeypatch.setattr(portal, "cluster_nodes", lambda: state.get("nodes", NODES))
    monkeypatch.setattr(portal, "gpu_status", lambda: state.get("gpu", GPU_OFF))
    monkeypatch.setattr(portal, "cluster_volumes", lambda: state.get("volumes", 30.0))
    monkeypatch.setattr(portal.billing, "bill", lambda: state.get("bill", NO_BILL))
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
    assert portal.current_stage([{"steps": STEPS}]) == 6
    # the busy row offers its log, not a second run
    row = body[body.index('id="mv-1"'):]
    row = row[:row.index("</tr>")]
    assert 'href="runs/42"' in row and "actions/benchmark" not in row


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
    hw = body[body.index('id="hw-body"'):body.index('id="cost"')]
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


def bill_for(today, actual=42.1, forecast=96.5, error=None):
    days = {}
    for i in range(1, 46):  # since the first day of last month, up to yesterday
        d = today - timedelta(days=i)
        days[d] = {"ec2": 2.0, "eks": 2.4, "disk": 0.3, "net": 0.15, "other": 0.02}
    days[today - timedelta(days=3)]["ec2"] = 9.0  # a benchmark day
    return {"connected": True, "error": error, "stale": error is not None, "days": days,
            "budget": {"limit": 300.0, "actual": actual, "forecast": forecast, "read": time.time() - 120,
                       "month": f"{today:%Y-%m}"}}


def test_cost_section_from_the_aws_bill(client):
    today = datetime.now(UTC).date()
    client.state["bill"] = bill_for(today)
    body = client.get("/", headers=AUTH).text
    cost = body[body.index('id="cost"'):body.index('id="dev"')]
    assert f"Chi phí tháng {today.month}" in body and "$42.10" in body and "/ $300" in body  # summary strip
    assert "Trong ngân sách" in cost and "$96.50" in cost and "$257.90" in cost  # spent, forecast, left
    assert cost.count('class="bar"') == 60  # 30 days, wide and narrow chart
    assert "EC2 <b>" in cost and "EKS <b>" in cost and "đọc 2 phút trước" in cost
    prev = today.replace(day=1) - timedelta(days=1)
    assert f"Tháng {prev.month}" in cost


def test_cost_over_budget_and_stale_numbers_are_flagged(client):
    today = datetime.now(UTC).date()
    client.state["bill"] = bill_for(today, actual=120.0, forecast=320.0, error="Không gọi được AWS")
    body = client.get("/", headers=AUTH).text
    assert "Dự báo vượt ngân sách" in body and "số liệu dưới là lần đọc trước" in body
    client.state["bill"] = bill_for(today, actual=310.0, forecast=330.0)
    body = client.get("/", headers=AUTH).text
    assert "Vượt ngân sách" in body and "$10.00" in body and "$-" not in body


def test_last_months_budget_is_not_shown_as_this_month(client):
    today = datetime.now(UTC).date()
    b = bill_for(today, actual=310.0, forecast=330.0)
    b["budget"]["month"] = f"{today.replace(day=1) - timedelta(days=1):%Y-%m}"  # read before the month changed
    client.state["bill"] = b
    body = client.get("/", headers=AUTH).text
    assert "Vượt ngân sách" not in body and "$310.00" not in body
    assert "Cost Explorer; AWS Budgets chưa có số" in body  # falls back to the daily costs of this month


def test_credits_do_not_break_the_chart(client):
    today = datetime.now(UTC).date()
    b = bill_for(today)
    for d, v in b["days"].items():
        v["other"] = -9.0  # a credit bigger than the day's usage
    client.state["bill"] = b
    body = client.get("/", headers=AUTH).text
    cost = body[body.index('id="cost"'):]
    assert cost.count('class="bar"') == 60 and "$-" not in cost and "−$" in cost


def test_cost_estimate_without_the_bill(client):
    client.state["nodes"] = [
        {"name": "a", "role": "system", "type": "m5.large", "capacity": "SPOT", "zone": "z", "ready": True, "created": None},
        {"name": "b", "role": "system", "type": "m5.large", "capacity": "SPOT", "zone": "z", "ready": True, "created": None},
        {"name": "g", "role": "gpu", "type": "g6.xlarge", "capacity": "ON_DEMAND", "zone": "z", "ready": True, "created": None}]
    client.state["gpu"] = {"gpus": [], "history": {"gpus": 3, "hours": 2.7, "last_seen": time.time() - 86400}, "error": None}
    body = client.get("/", headers=AUTH).text
    rate = portal.billing.hourly(client.state["nodes"], 30.0)["total"]
    assert "Chưa nối hoá đơn AWS" in body and f"≈ ${rate:.2f}" in body and "ước tính lúc này" in body
    assert 'class="hot"' in body  # the GPU node is the expensive line
    assert "GPU 30 ngày: 2.7 giờ ≈ $2.75" in body
    client.state["nodes"] = None  # node list unreadable: no estimate, no crash
    body = client.get("/", headers=AUTH).text
    assert "chưa đọc được" in body and "Chưa đọc được danh sách node." in body


def test_run_history_shows_an_estimated_cost(client):
    client.state["steps"] = [
        {"name": "Set up job", "status": "completed", "conclusion": "success",
         "started_at": "2026-11-20T03:40:05Z", "completed_at": "2026-11-20T03:40:20Z"},
        {"name": "Build TensorRT Engine and Serving image", "status": "completed", "conclusion": "success",
         "started_at": "2026-11-20T03:41:00Z", "completed_at": "2026-11-20T03:51:00Z"}]
    body = client.get("/", headers=AUTH).text
    history = body[body.index('class="history"'):]
    # only the build step needs the L4 node, plus 10 minutes before the idle node is removed
    expected = portal.billing.run_cost(600, gpu_tail=True)
    assert f"≈ ${expected:.2f}" in history and "Chi phí" in history


def test_queued_or_failed_before_the_gpu_costs_nothing(client):
    client.state["runs"] = [{**DONE_RUN, "id": 11, "status": "queued", "conclusion": None},
                            {**DONE_RUN, "id": 12, "conclusion": "failure"}]
    client.state["steps"] = [{"name": "Configure AWS credentials", "status": "completed", "conclusion": "failure",
                              "started_at": "2026-11-20T03:40:05Z", "completed_at": "2026-11-20T03:40:30Z"},
                             {"name": "Build TensorRT Engine and Serving image", "status": "completed",
                              "conclusion": "skipped", "started_at": None, "completed_at": None}]
    history = client.get("/", headers=AUTH).text.split('class="history"')[1].split("</table>")[0]
    assert "≈ $" not in history


def test_benchmark_cost_counts_the_load_generator_during_the_measurement():
    d = {"workflow": "benchmark", "status": "completed", "updated": "2026-11-20T04:30:00Z", "steps": [
        {"name": "Release the Model version", "status": "completed", "conclusion": "success",
         "started_at": "2026-11-20T03:40:00Z", "completed_at": "2026-11-20T03:41:00Z"},
        {"name": "Serve it", "status": "completed", "conclusion": "success",
         "started_at": "2026-11-20T03:41:00Z", "completed_at": "2026-11-20T03:50:00Z"},
        {"name": "Benchmark (Smoke test + Perf Analyzer)", "status": "completed", "conclusion": "success",
         "started_at": "2026-11-20T03:50:00Z", "completed_at": "2026-11-20T04:20:00Z"},
        {"name": "Free the GPU", "status": "completed", "conclusion": "success",
         "started_at": "2026-11-20T04:20:00Z", "completed_at": "2026-11-20T04:21:00Z"}]}
    assert portal.run_estimate(d) == pytest.approx(portal.billing.run_cost(41 * 60, 30 * 60, True, True))


def test_cluster_volumes_add_up_quantities(monkeypatch):
    portal._hw_cache.clear()
    pvs = {"items": [{"spec": {"capacity": {"storage": s}}} for s in ("20Gi", "10Gi", "512Mi", "1T", "junk")]}
    monkeypatch.setattr(portal, "k8s", lambda path: (200, pvs) if path == "/api/v1/persistentvolumes" else (404, None))
    assert portal.cluster_volumes() == pytest.approx(30.5 + 1e12 / 2**30)


MOBILENET = {"name": "mobilenetv2-cifar10", "version": "1", "creation_timestamp": 1795170000000, "status": "READY",
             "tags": [{"key": "model_version_id", "value": "mobilenetv2-baseline-fp32-v1"},
                      {"key": "source.arch", "value": "mobilenetv2"}, {"key": "dataset.name", "value": "CIFAR-10"},
                      {"key": "variant", "value": "baseline"}, {"key": "target_precision", "value": "FP32"},
                      {"key": "offline_top1_accuracy", "value": "0.9312"}]}


def two_models(client):
    client.state["versions"] = {"model_versions": VERSIONS["model_versions"] + [MOBILENET]}
    client.state["empty"] = ["vit-tiny-cifar10"]  # registered, no version yet


def test_several_models_are_listed_and_the_served_one_is_shown_first(client):
    two_models(client)
    body = client.get("/", headers=AUTH).text
    models = body[body.index('class="models"'):body.index('id="versions"')]
    assert models.index("mobilenetv2-cifar10") < models.index("resnet18-cifar10") < models.index("vit-tiny-cifar10")
    assert "MobileNetV2 · CIFAR-10" in models and "93.12" in models
    assert "<tr class=cur>" in models and models.count("aria-current=true") == 1
    # Triton serves resnet18 v1: that model is selected, its row says so, the switcher lists all three
    assert "<title>resnet18-cifar10 · Apollo Model Portal</title>" in body
    assert '<details class="msw">' in body and body.count('href="?m=') >= 6
    assert "Đang phục vụ · v1</span>" in models
    versions = body[body.index('id="versions"'):]
    assert "resnet18-baseline-fp16-v1" in versions and "mobilenetv2-baseline-fp32-v1" not in versions
    assert 'name="model" value="resnet18-cifar10"' in versions


def test_switching_model_with_the_query_string(client):
    two_models(client)
    body = client.get("/?m=mobilenetv2-cifar10", headers=AUTH).text
    versions = body[body.index('id="versions"'):]
    assert "mobilenetv2-baseline-fp32-v1" in versions and "resnet18-baseline-fp16-v1" not in versions
    assert 'name="model" value="mobilenetv2-cifar10"' in versions and "Release mobilenetv2-cifar10 v1" in versions
    assert "#/models/mobilenetv2-cifar10" in body and "MobileNetV2" in body[:body.index('class="summary"')]
    # the summary still shows what Triton serves, whichever model is selected
    assert 'href="?m=resnet18-cifar10#mv-1"' in body
    # an empty model shows how to register; an unknown one falls back to the served model
    empty = client.get("/?m=vit-tiny-cifar10", headers=AUTH).text
    assert "--name vit-tiny-cifar10" in empty
    unknown = client.get("/?m=nope", headers=AUTH).text
    assert "<title>resnet18-cifar10 · Apollo Model Portal</title>" in unknown


def test_actions_carry_the_model(client):
    two_models(client)
    r = client.post("/actions/benchmark", data={"version": "1", "model": "mobilenetv2-cifar10"}, headers=SAME_ORIGIN,
                    follow_redirects=False)
    assert r.status_code == 303 and "m=mobilenetv2-cifar10" in r.headers["location"]
    assert client.calls["dispatch"][0][1]["inputs"]["model_name"] == "mobilenetv2-cifar10"
    page = client.post("/actions/release", data={"version": "1", "model": "mobilenetv2-cifar10"}, headers=SAME_ORIGIN)
    assert "Đã gửi Release mobilenetv2-cifar10 v1" in page.text
    # v2 exists for resnet18 only; a name the workflow would refuse never reaches MLflow or GitHub
    assert client.post("/actions/release", data={"version": "2", "model": "mobilenetv2-cifar10"},
                       headers=SAME_ORIGIN).status_code == 404
    assert client.post("/actions/release", data={"version": "1", "model": "x' OR name LIKE '%"},
                       headers=SAME_ORIGIN).status_code == 404
    assert len(client.calls["dispatch"]) == 2


def test_running_job_of_another_model_does_not_block(client):
    two_models(client)
    client.state["runs"] = [{**DONE_RUN, "id": 9, "status": "in_progress", "conclusion": None,
                             "display_title": "benchmark mobilenetv2-cifar10 v1 (portal:hoang)"}]
    body = client.get("/", headers=AUTH).text
    assert '<span class="rmodel mono">mobilenetv2-cifar10</span>' in body
    models = body[body.index('class="models"'):body.index('id="versions"')]
    row = models[models.index("mobilenetv2-cifar10"):models.index("resnet18-cifar10")]
    assert "Đang chạy" in row
    r = client.post("/actions/benchmark", data={"version": "1", "model": "resnet18-cifar10"}, headers=SAME_ORIGIN,
                    follow_redirects=False)
    assert "e=dup" not in r.headers["location"] and len(client.calls["dispatch"]) == 1
    r = client.post("/actions/benchmark", data={"version": "1", "model": "mobilenetv2-cifar10"}, headers=SAME_ORIGIN,
                    follow_redirects=False)
    assert "e=dup" in r.headers["location"] and len(client.calls["dispatch"]) == 1


def test_finished_runs_steps_are_fetched_once(client, monkeypatch):
    jobs = []
    real_get = portal.httpx.get

    def counting_get(url, **kw):
        if url.endswith("/jobs"):
            jobs.append(url)
        return real_get(url, **kw)
    monkeypatch.setattr(portal.httpx, "get", counting_get)
    client.state["runs"] = [{**DONE_RUN, "id": 20 + i} for i in range(3)]  # finished, no steps returned
    for _ in range(2):
        portal._runs_cache.clear()
        client.get("/", headers=AUTH)
    assert len(jobs) == 3  # cached for a finished run even when GitHub lists no steps
    client.state["runs"] = [{**DONE_RUN, "id": 20, "run_attempt": 2, "status": "in_progress", "conclusion": None}]
    portal._runs_cache.clear()
    client.get("/", headers=AUTH)
    assert len(jobs) == 4  # a re-run is a new attempt: its steps are fetched again


def test_benchmark_is_refused_for_a_model_that_is_not_cifar10(client):
    other = {"name": "vit-tiny-imagenet", "version": "1", "creation_timestamp": 1795170000000, "status": "READY",
             "tags": [{"key": "model_version_id", "value": "vit-tiny-baseline-fp32-v1"},
                      {"key": "dataset.name", "value": "ImageNet-1k"}, {"key": "num_classes", "value": "1000"},
                      {"key": "input.shape", "value": "[-1, 3, 224, 224]"}]}
    client.state["versions"] = {"model_versions": VERSIONS["model_versions"] + [other]}
    body = client.get("/?m=vit-tiny-imagenet", headers=AUTH).text
    versions = body[body.index('id="versions"'):]
    assert "Benchmark hiện chỉ đo được CIFAR-10" in versions and "tập test ImageNet-1k" in versions
    bench = versions[versions.index('action="actions/benchmark"'):]
    assert bench[:bench.index("</form>")].count(" disabled") == 1  # Benchmark off, Release still on
    r = client.post("/actions/benchmark", data={"version": "1", "model": "vit-tiny-imagenet"}, headers=SAME_ORIGIN,
                    follow_redirects=False)
    assert "e=dataset" in r.headers["location"] and not client.calls["dispatch"]
    assert portal.bench_mismatch({"num_classes": "10", "input.shape": "[-1, 3, 32, 32]", "dataset.name": "CIFAR-10"}) == ""
    assert portal.bench_mismatch({}) == ""  # untagged: the contract's default (CIFAR-10)


def test_a_model_version_id_used_by_two_models_is_flagged_and_refused(client):
    copy = {**MOBILENET, "tags": [{"key": "model_version_id", "value": "resnet18-baseline-fp16-v1"}]}  # same ID as resnet v2
    client.state["versions"] = {"model_versions": VERSIONS["model_versions"] + [copy]}
    body = client.get("/?m=mobilenetv2-cifar10", headers=AUTH).text
    versions = body[body.index('id="versions"'):]
    assert "ID trùng" in versions and "trùng với resnet18-cifar10" in versions
    r = client.post("/actions/release", data={"version": "1", "model": "mobilenetv2-cifar10"}, headers=SAME_ORIGIN,
                    follow_redirects=False)
    assert "e=clash" in r.headers["location"] and not client.calls["dispatch"]


def test_serving_tag_shared_by_two_models_goes_to_the_last_released_one(client, monkeypatch):
    copy = {**MOBILENET, "tags": [{"key": "model_version_id", "value": "resnet18-placeholder-fp32-v1"}]}
    client.state["versions"] = {"model_versions": VERSIONS["model_versions"] + [copy]}
    client.state["runs"] = [{**DONE_RUN, "display_title": "release mobilenetv2-cifar10 v1 (portal:hoang)"}]
    body = client.get("/", headers=AUTH).text
    assert "<title>mobilenetv2-cifar10 · Apollo Model Portal</title>" in body


def test_registry_outage_keeps_the_requested_model(client):
    client.state["versions_status"] = 500
    body = client.get("/?m=mobilenetv2-cifar10&ok=release&v=2&t=" + str(int(time.time())), headers=AUTH).text
    assert "<title>mobilenetv2-cifar10 · Apollo Model Portal</title>" in body
    assert "Đã gửi Release mobilenetv2-cifar10 v2" in body


def test_a_run_of_a_model_not_shown_names_its_model(client):
    client.state["runs"] = [{**DONE_RUN, "id": 9, "status": "in_progress", "conclusion": None,
                             "display_title": "benchmark mobilenetv2-cifar10 v2 (portal:hoang)"}]
    body = client.get("/", headers=AUTH).text  # only resnet18-cifar10 is visible to this account
    assert body.count('<span class="rmodel mono">mobilenetv2-cifar10</span>') >= 3  # summary, job, history
    history = body[body.index('class="history"'):]
    assert 'href="runs/9" title="Các bước và log (model không có' in history  # no link to a model page it cannot show
