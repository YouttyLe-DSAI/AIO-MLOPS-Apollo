"""The user half and the developer half of the page: build variants, upload a model, replace the token (no network)."""

import json
import re
import time
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from test_app import AUTH, DONE_RUN, SAME_ORIGIN, FakeResponse, client  # noqa: F401 - client is a fixture

import app as portal
import dev
import publish

ADMIN_TOKEN = "github_pat_" + "A1b2" * 15
META = """model_version_id: resnet18-kd-fp32-v9
variant: distilled
target_precision: FP32
input: {name: input, shape: [-1, 3, 32, 32], dtype: float32}
output: {name: logits, shape: [-1, 10], dtype: float32}
num_classes: 10
offline_top1_accuracy: 0.951
"""
ONNX = b"\x08\x08" + b"x" * 5000
UPLOAD = "a" * 32


def tag_list(**tags):
    return [{"key": k.replace("__", "."), "value": v} for k, v in tags.items()]


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    monkeypatch.setattr(publish, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setitem(dev.expiry, "at", None)
    dev._cache.clear()
    portal._new_token.update(value=None, until=0.0)
    yield
    portal._new_token.update(value=None, until=0.0)


@pytest.fixture
def with_baseline(client):  # noqa: F811
    client.state["versions"] = {"model_versions": [{"version": "2", "creation_timestamp": 1, "status": "READY", "tags": tag_list(
        model_version_id="resnet18-baseline-fp32-v1", variant="baseline", target_precision="FP32", offline_top1_accuracy="0.9485")}]}
    return client


# ------------------------------------------------------------------ variants

def test_labels_of_close_points_do_not_overlap():
    pts = [({"version": 2, "tags": {}}, 94.85, 7908), ({"version": 6, "tags": {}}, 95.01, 7727), ({"version": 5, "tags": {}}, 93.99, 25927),
           ({"version": 4, "tags": {}}, 94.79, 60796)]
    svg = portal.tradeoff_svg(pts, {}, 1100, 230, "x")
    sides = dict(re.findall(r'text-anchor="(\w+)">(v\d)<', svg)[i][::-1] for i in range(4))
    assert sides["v2"] != sides["v6"]
    assert re.findall(r'class="yl"[^>]*>([^<]+)<', svg) == ["92%", "93%", "94%", "95%", "96%", "97%"]


def test_missing_variants_can_be_built_from_their_tile(with_baseline):
    body = with_baseline.get("/", headers=AUTH).text
    plan = body[body.index('id="plan"'):body.index('id="versions"')]
    assert re.findall(r'name="variant" value="(\w+)"', plan) == ["fp16", "int8", "distilled", "pruned"]
    with_baseline.state["versions"]["model_versions"].append({"version": "3", "creation_timestamp": 2, "status": "READY", "tags": tag_list(
        model_version_id="resnet18-baseline-int8-v1", variant="baseline", target_precision="INT8", offline_top1_accuracy="0.94")})
    body = with_baseline.get("/", headers=AUTH).text
    assert 'name="variant" value="int8"' not in body and '<option value="int8" disabled>INT8 ✓ đã có' in body


def test_the_variant_menu_says_when_nothing_is_left(with_baseline):
    for n, (variant, precision) in enumerate((("baseline", "FP16"), ("baseline", "INT8"), ("pruned", "FP32"), ("distilled", "FP32")), 3):
        with_baseline.state["versions"]["model_versions"].append({"version": str(n), "creation_timestamp": n, "status": "READY", "tags": tag_list(
            model_version_id=f"resnet18-{variant}-{precision.lower()}-v1", variant=variant, target_precision=precision, offline_top1_accuracy="0.94")})
    body = with_baseline.get("/", headers=AUTH).text
    assert '<select name="variant" aria-label="Biến thể" disabled><option>Đã có đủ 4 biến thể</option></select>' in body


def test_compress_is_dispatched_once(with_baseline, monkeypatch):
    r = with_baseline.post("/actions/compress", data={"variant": "int8"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert r.status_code == 303 and "ok=compress" in r.headers["location"]
    url, body = with_baseline.calls["dispatch"][0]
    assert url.endswith("/workflows/compress.yml/dispatches") and body["inputs"] == {"variant": "int8", "requested_by": "portal:hoang"}
    running = {**DONE_RUN, "status": "in_progress", "conclusion": None, "display_title": "compress int8 (portal:hoang)"}
    monkeypatch.setattr(portal, "recent_runs", lambda wf: ([running] if wf == "compress" else [], None))
    r = with_baseline.post("/actions/compress", data={"variant": "fp16"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert "e=dup" in r.headers["location"] and len(with_baseline.calls["dispatch"]) == 1
    assert with_baseline.post("/actions/compress", data={"variant": "rm"}, headers=SAME_ORIGIN).status_code == 400
    assert with_baseline.post("/actions/compress", data={"variant": "int8"}, headers=AUTH).status_code == 403  # no Origin: CSRF


def test_compress_from_the_api(with_baseline):
    api = {**AUTH, "X-Apollo-Client": "test"}
    assert with_baseline.post("/api/compress", json={"variant": "fp16"}, headers=AUTH).status_code == 403
    assert with_baseline.post("/api/compress", json={"variant": "x"}, headers=api).status_code == 400
    assert with_baseline.post("/api/compress", json={"variant": "fp16"}, headers=api).json() == {"sent": "compress"}
    assert with_baseline.calls["dispatch"][0][1]["inputs"]["variant"] == "fp16"


def test_a_compress_run_lights_the_register_step():
    prep = [{"name": "Set up job", "status": "in_progress"}]
    assert portal.current_stage([{"workflow": "compress", "steps": prep}]) == portal.current_stage([{"workflow": "compress"}]) == 1
    assert portal.current_stage([{"workflow": "release", "steps": prep}]) == 2


def test_a_compress_run_has_a_readable_name():
    d = portal.describe("compress", {"display_title": "compress distilled (portal:manh)", "id": 1})
    assert (d["title"], d["action"], d["by"]) == ("Tạo Distillation", "distilled", "portal:manh")


def test_measured_pruning_evidence_meets_the_condition():
    def state(**tags):
        mv = {"model": "m", "version": 1, "created": 0, "status": "", "tags": {"variant": "pruned", **tags}}
        return next(c for c in portal.conditions([mv]) if c["id"] == "pruning")
    good = {"compression.params": "2797610", "compression.baseline_params": "11173962", "compression.macs": "1", "compression.baseline_macs": "2"}
    assert state(**good)["state"] == "ok" and "11.2 → 2.8" in state(**good)["detail"]
    assert state()["state"] == "manual" and state(**{**good, "compression.params": "11173962"})["state"] == "manual"


# ------------------------------------------------------------------ upload

def send(c, data=ONNX, offset=0, upload=UPLOAD, headers=SAME_ORIGIN):
    return c.post(f"/actions/upload?id={upload}&offset={offset}", content=data, headers=headers)


def test_upload_in_pieces_and_register(client, monkeypatch):  # noqa: F811
    written, stored = {}, {}

    def post(url, json=None, **kw):
        assert kw["auth"] == ("hoang", "secret")  # the caller's own MLflow rights
        written[url.split("/mlflow/")[1]] = json
        return FakeResponse(200, {"run": {"info": {"run_id": "r1", "artifact_uri": "mlflow-artifacts:/5/r1/artifacts"}},
                                  "model_version": {"version": "7"}})

    def put(url, content, **kw):
        stored[url.split("/mlflow-artifacts/artifacts/")[1]] = content if isinstance(content, bytes) else b"".join(content)
        return FakeResponse(200)
    listing = portal.httpx.get
    monkeypatch.setattr(portal.httpx, "get", lambda url, **kw: FakeResponse(200, {"experiment": {"experiment_id": "5"}})
                        if url.endswith("get-by-name") else listing(url, **kw))
    monkeypatch.setattr(portal.httpx, "post", post)
    monkeypatch.setattr(portal.httpx, "put", put)
    assert send(client, ONNX[:3000]).json() == {"size": 3000}
    assert send(client, ONNX[3000:], 3000).json() == {"size": len(ONNX)}
    r = client.post("/actions/register", data={"id": UPLOAD, "model": "resnet18-cifar10", "meta": META}, headers=SAME_ORIGIN)
    assert r.status_code == 200 and r.json()["version"] == 7
    assert stored == {"5/r1/artifacts/model/model.onnx": ONNX, "5/r1/artifacts/model/meta.yaml": META.encode()}
    tags = {t["key"]: t["value"] for t in written["model-versions/create"]["tags"]}
    assert tags["input.shape"] == "[-1, 3, 32, 32]" and tags["offline_top1_accuracy"] == "0.951"
    assert written["runs/update"]["status"] == "FINISHED"
    assert not list(publish.UPLOAD_DIR.glob("*"))  # nothing left behind


@pytest.mark.parametrize("meta, onnx, words", [
    (META.replace("variant: distilled\n", ""), ONNX, "thiếu variant"),
    (META.replace("FP32", "INT8"), ONNX, "không có node Q/DQ"),
    (META, ONNX + b"QuantizeLinear", "INT8"),
    (META, b"PK" + ONNX, "không phải ONNX"),
    (META.replace("0.951", "95.1"), ONNX, "0 đến 1"),
    (META.replace("resnet18-kd-fp32-v9", "a b/c"), ONNX, "model_version_id"),
    (META.replace("resnet18-kd-fp32-v9", "resnet18-baseline-fp16-v1"), ONNX, "đã có"),
    (META + "source: {onnx_sha256: deadbeef}\n", ONNX, "sai file"),
    ("a: [", ONNX, "YAML"), ("- x", ONNX, "meta.yaml"),
])
def test_bad_uploads_are_refused_with_a_reason(client, meta, onnx, words):  # noqa: F811
    send(client, onnx)
    r = client.post("/actions/register", data={"id": UPLOAD, "model": "resnet18-cifar10", "meta": meta}, headers=SAME_ORIGIN)
    assert r.status_code == 400 and words in r.json()["error"], r.text
    assert client.calls["dispatch"] == []  # nothing was written to MLflow


def test_upload_limits(client, monkeypatch):  # noqa: F811
    assert send(client, headers=AUTH).status_code == 403  # no Origin
    assert send(client, headers={"Origin": "http://testserver"}).status_code == 401
    assert send(client, upload="../../etc/passwd").status_code == 400
    assert send(client, offset=5).status_code == 400
    monkeypatch.setattr(publish, "CHUNK_MAX", 100)
    assert send(client).status_code == 413
    monkeypatch.setattr(publish, "CHUNK_MAX", 10**6)
    monkeypatch.setattr(publish, "FILE_MAX", 6000)
    assert send(client).status_code == 200 and send(client, offset=len(ONNX)).status_code == 400
    monkeypatch.setattr(portal, "PORTAL_OPERATORS", frozenset({"tuan"}))
    assert send(client, upload="b" * 32).status_code == 403
    assert publish.upload_path("hoang", UPLOAD) != publish.upload_path("manh", UPLOAD)


# ------------------------------------------------------------------ token

@pytest.fixture
def admin(client, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(portal, "PORTAL_ADMINS", frozenset({"hoang"}))
    sa = tmp_path / "sa"
    sa.mkdir()
    (sa / "token").write_text("sa-token")
    monkeypatch.setattr(portal, "SA_DIR", sa)
    state = {"github": 422, "k8s": 200, "patched": []}

    def post(url, json=None, headers=None, **kw):
        assert headers["Authorization"] == f"Bearer {ADMIN_TOKEN}" and ".." in json["ref"]  # a ref git forbids: nothing can start
        r = FakeResponse(state["github"])
        r.headers = {"github-authentication-token-expiration": "2027-03-17 10:00:00 UTC"}
        return r

    def patch(url, content, headers, **kw):
        state["patched"].append((url, json.loads(content)))
        return FakeResponse(state["k8s"])
    monkeypatch.setattr(portal.httpx, "post", post)
    monkeypatch.setattr(portal.httpx, "patch", patch)
    client.admin = state
    return client


def replace(c, token=ADMIN_TOKEN):
    return c.post("/actions/token", data={"token": token}, headers=SAME_ORIGIN, follow_redirects=False).headers["location"]


def test_a_good_token_is_stored_and_used_at_once(admin, caplog):
    assert "ok=token" in replace(admin)
    (url, body), = admin.admin["patched"]
    assert url.endswith("/namespaces/portal/secrets/portal-github") and list(body) == ["data"] and list(body["data"]) == ["token"]
    assert portal.github_token() == ADMIN_TOKEN and dev.expiry["at"].year == 2027
    assert ADMIN_TOKEN not in caplog.text and ADMIN_TOKEN not in admin.get("/", headers=AUTH).text


@pytest.mark.parametrize("github, code", [(401, "token_401"), (403, "token_403"), (404, "token_404"), (500, "github")])
def test_a_token_github_refuses_is_not_stored(admin, github, code):
    admin.admin["github"] = github
    assert replace(admin).startswith(f"../?e={code}") and admin.admin["patched"] == []
    assert portal.github_token() != ADMIN_TOKEN


def test_only_an_admin_may_replace_the_token(admin, monkeypatch):
    assert "e=token_format" in replace(admin, "ghp_classic")
    admin.admin["k8s"] = 403
    assert "e=token_store" in replace(admin) and portal.github_token() != ADMIN_TOKEN
    monkeypatch.setattr(portal, "PORTAL_ADMINS", frozenset())
    admin.admin["patched"].clear()
    assert "e=admin" in replace(admin) and admin.admin["patched"] == []
    assert 'name="token"' not in admin.get("/", headers=AUTH).text


def test_the_page_warns_before_the_token_expires(client, monkeypatch):  # noqa: F811
    assert "Gia hạn" not in client.get("/", headers=AUTH).text
    monkeypatch.setitem(dev.expiry, "at", datetime.now(UTC) + timedelta(days=12, hours=1))
    body = client.get("/", headers=AUTH).text
    assert "Còn 12 ngày" in body and 'href="#token">Gia hạn' in body


def test_expiry_header():
    dev.remember_expiry({"github-authentication-token-expiration": "2026-12-29 17:00:00 UTC"})
    assert dev.days_left(datetime(2026, 12, 17, 12, tzinfo=UTC)) == 12
    dev.remember_expiry({})  # an answer without it changes nothing
    assert dev.expiry["at"] == datetime(2026, 12, 29, 17, tzinfo=UTC)


# ------------------------------------------------------------------ developers

def test_activity_lists_pulls_and_main(monkeypatch):
    def get(url, **kw):
        if url.endswith("/pulls"):
            return FakeResponse(200, [{"number": 16, "title": "<b>x</b>", "html_url": "https://g/16", "head": {"ref": "feat/x", "sha": "s1"},
                                       "user": {"login": "tuan"}, "updated_at": "2026-12-17T01:00:00Z"}])
        if url.endswith("/commits"):
            return FakeResponse(200, [{"sha": "s2", "html_url": "https://g/s2", "author": None,
                                       "commit": {"message": "Merge\n\nbody", "author": {"name": "M"}, "committer": {"date": "2026-12-16T01:00:00Z"}}}])
        bad = "/s1/" in url
        return FakeResponse(200, {"check_runs": [{"status": "completed", "conclusion": "success"},
                                                 {"status": "completed", "conclusion": "failure" if bad else "skipped"}]})
    monkeypatch.setattr(dev.httpx, "get", get)
    act = dev.activity("o/r", {})
    assert act["pulls"][0]["checks"] == "bad" and act["commits"][0]["checks"] == "ok" and act["commits"][0]["title"] == "Merge"
    import workspace
    assert "&lt;b&gt;x" in workspace.activity_panel(act)

    def down(url, **kw):
        raise httpx.ConnectError("down")
    monkeypatch.setattr(dev.httpx, "get", down)
    dev._cache["o/r"] = (0, dev._cache["o/r"][1])
    assert dev.activity("o/r", {})["error"] and dev._cache["o/r"][1]["pulls"]  # the last good list stays


def test_user_tools_come_before_developer_tools(client):  # noqa: F811
    body = client.get("/", headers=AUTH).text
    order = [body.index(f'id="{x}"') for x in ("do", "flow", "plan", "versions", "conditions", "history-h", "hw", "cost", "dev", "token")]
    assert order == sorted(order)
    for url in set(re.findall(r'<nav class="tabs".*?</nav>', body, re.S)[0].split('href="#')[1:]):
        anchor = url.split('"')[0]
        assert f'id="{anchor}"' in body or anchor == "charts", anchor  # charts appear with the first benchmark


def test_old_notices_do_not_come_back(client):  # noqa: F811
    assert "Đã đăng ký" in client.get(f"/?ok=registered&v=3&t={int(time.time())}", headers=AUTH).text
    assert 'class="flash ok"' not in client.get("/?ok=registered&v=3&t=1", headers=AUTH).text
