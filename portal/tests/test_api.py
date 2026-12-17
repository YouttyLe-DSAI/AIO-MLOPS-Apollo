"""JSON API, run pages, Triton on / off, acceptance conditions, and the CLI against a real local server (no network)."""

import json
import os
import socket
import stat
import threading
import time

import pytest
import uvicorn
from test_app import AUTH, DONE_RUN, SAME_ORIGIN, FakeResponse, client  # noqa: F401 - client is a fixture

import apollo
import app as portal

CLI = {**AUTH, "X-Apollo-Client": "test"}
STAMP = "2026-12-16T14:20:01.1234567Z "


def tagged(version, **tags):
    return {"model": "m", "version": version, "created": 0, "status": "READY", "tags": {k.replace("__", "."): v for k, v in tags.items()}}


BASE = dict(model_version_id="resnet18-baseline-fp32-v1", variant="baseline", target_precision="FP32", offline_top1_accuracy="0.9485",
            benchmark__run_id="r", benchmark__max_images_per_s="7908", benchmark__status="completed", benchmark__smoke_top1="0.9485")


@pytest.fixture
def github(client, monkeypatch):  # noqa: F811
    """GitHub's single-run and log endpoints on top of test_app's fakes."""
    portal._log_cache.clear()
    listing = portal.httpx.get
    state = {"run": {**DONE_RUN, "path": ".github/workflows/release.yml"}, "log": f"﻿{STAMP}hello\n{STAMP}\x1b[31mError: <b>boom</b>\x1b[0m\n",
             "log_status": 200, "loki": []}

    def get(url, **kw):
        if url.endswith("/query_range"):
            return FakeResponse(200, {"data": {"result": state["loki"]}})
        if "/actions/jobs/" in url:
            assert kw["follow_redirects"]
            r = FakeResponse(state["log_status"])
            r.text = state["log"]
            return r
        if "/actions/runs/" in url and not url.endswith("/jobs"):
            return FakeResponse(200 if state["run"] else 404, state["run"])
        if url.endswith("/jobs"):
            return FakeResponse(200, {"jobs": [{"id": 70, "steps": client.state["steps"]}]})
        return listing(url, **kw)
    monkeypatch.setattr(portal.httpx, "get", get)
    client.gh = state
    return client


# ------------------------------------------------------------------ API

@pytest.mark.parametrize("path", ["/api/status", "/api/models", "/api/versions", "/api/check", "/api/cost", "/api/runs", "/api/runs/7",
                                  "/api/runs/7/log", "/runs/7", "/runs/7/log"])
def test_every_read_needs_a_login(github, path):
    assert github.get(path).status_code == 401
    r = github.get(path, headers=AUTH)
    assert r.status_code == 200 and r.headers["Cache-Control"] == "no-store"


def test_the_cli_download_is_public_and_is_the_file(client):  # noqa: F811
    r = client.get("/apollo.py")
    assert r.status_code == 200 and r.text == open(apollo.__file__).read()


def test_api_posts_need_the_client_header(client):  # noqa: F811
    for path, body in (("release", {"version": 2}), ("benchmark", {"version": 2}), ("serve", {"action": "on"})):
        assert client.post(f"/api/{path}", json=body, headers=SAME_ORIGIN).status_code == 403
        assert client.post(f"/api/{path}", json=body, headers={"X-Apollo-Client": "x"}).status_code == 401
    assert client.calls["dispatch"] == []


def test_api_release_and_benchmark_send_the_same_inputs_as_the_page(client):  # noqa: F811
    assert client.post("/api/release", json={"version": 2}, headers=CLI).status_code == 202
    assert client.post("/api/benchmark", json={"version": 2, "keep_serving": True}, headers=CLI).status_code == 202
    (u1, b1), (u2, b2) = client.calls["dispatch"]
    assert u1.endswith("release.yml/dispatches") and u2.endswith("benchmark.yml/dispatches")
    assert b1["inputs"] == {"model_name": "resnet18-cifar10", "model_version": "2", "requested_by": "portal:hoang"}
    assert b2["inputs"]["keep_serving"] == "true"


def test_api_refusals_have_a_reason(client, monkeypatch):  # noqa: F811
    assert client.post("/api/release", json={"version": 99}, headers=CLI).status_code == 404
    assert client.post("/api/release", json={"version": 2, "model": "a' OR name='b"}, headers=CLI).status_code == 404
    monkeypatch.setattr(portal, "PORTAL_OPERATORS", frozenset({"tuan"}))
    r = client.post("/api/release", json={"version": 2}, headers=CLI)
    assert r.status_code == 403 and r.json() == {"error": "denied", "detail": "Tài khoản này chỉ được xem"}
    assert client.calls["dispatch"] == []


def test_api_status_and_versions(client):  # noqa: F811
    s = client.get("/api/status", headers=AUTH).json()
    assert s["user"] == "hoang" and s["can_trigger"] and s["triton"]["state"] == "ok" and s["triton"]["version"]["version"] == 1
    d = client.get("/api/versions?m=resnet18-cifar10", headers=AUTH).json()
    assert [v["version"] for v in d["versions"]] == [2, 1] and d["versions"][1]["images_per_s"] == 12345.6
    assert client.get("/api/versions?m=nope", headers=AUTH).status_code == 404


# ------------------------------------------------------------------ Triton on / off

def test_the_page_offers_the_opposite_of_the_current_state(client, monkeypatch):  # noqa: F811
    assert 'name="action" value="off"' in client.get("/", headers=AUTH).text
    monkeypatch.setattr(portal, "serving_now", lambda: {"tag": "resnet18-placeholder-fp32-v1", "image": "x", "replicas": 0, "ready": 0})
    assert 'name="action" value="on"' in client.get("/", headers=AUTH).text
    monkeypatch.setattr(portal, "serving_now", lambda: {"error": "Không đọc được Kubernetes"})
    assert 'actions/serve' not in client.get("/", headers=AUTH).text


def test_serve_dispatches_once(client):  # noqa: F811
    r = client.post("/actions/serve", data={"action": "off"}, headers=SAME_ORIGIN, follow_redirects=False)
    assert r.status_code == 303 and "ok=off" in r.headers["location"]
    url, body = client.calls["dispatch"][0]
    assert url.endswith("serve.yml/dispatches") and body["inputs"] == {"action": "off", "requested_by": "portal:hoang"}
    assert client.post("/actions/serve", data={"action": "off"}, headers=AUTH).status_code == 403  # no Origin: CSRF guard
    assert client.post("/actions/serve", data={"action": "delete"}, headers=SAME_ORIGIN).status_code == 400
    assert "Đã gửi yêu cầu tắt Triton" in client.get("/?ok=off&t=" + str(int(time.time())), headers=AUTH).text


def test_a_second_request_in_the_same_direction_is_refused(client, monkeypatch):  # noqa: F811
    run = portal.describe("serve", {"id": 3, "status": "queued", "display_title": "serve on (portal:hoang)", "created_at": "2026-12-16T14:00:00Z"})
    assert run["title"] == "Bật Triton" and run["by"] == "portal:hoang" and run["version"] is None
    monkeypatch.setattr(portal, "collect_runs", lambda: ([{**run, "steps": []}], None))
    assert client.post("/api/serve", json={"action": "on"}, headers=CLI).status_code == 409
    assert client.post("/api/serve", json={"action": "off"}, headers=CLI).status_code == 202
    body = client.get("/", headers=AUTH).text
    assert "Bật Triton" in body and body.count("actions/serve") == 1


# ------------------------------------------------------------------ run page and log

def test_run_page_shows_the_cleaned_and_escaped_log(github):
    body = github.get("/runs/7", headers=AUTH).text
    log = body[body.index('class="logbox"'):body.index("</pre>")]
    assert "hello" in log and "Error: &lt;b&gt;boom&lt;/b&gt;" in log and "<b>" not in log
    assert "2026-12-16T" not in log and "\x1b" not in log and 'class="err"' in log
    assert "data-refresh" not in body and 'href="../"' in body
    assert github.get("/runs/7/log", headers=AUTH).text == "hello\nError: <b>boom</b>\n"


def test_log_groups_and_error_lines_are_readable(github):
    github.gh["log"] = f'{STAMP}##[group]Run tests\n{STAMP}echo "::error::bad"\n{STAMP}##[endgroup]\n{STAMP}##[error]Process failed\n'
    body = github.get("/runs/7", headers=AUTH).text
    log = body[body.index('class="logbox"'):body.index("</pre>")]
    assert "▸ Run tests" in log and "endgroup" not in log
    assert log.count('class="err"') == 1 and '<span class="err">##[error]Process failed</span>' in log


def test_runs_of_other_workflows_are_not_shown(github):
    github.gh["run"] = {**DONE_RUN, "path": ".github/workflows/ci.yml"}
    assert github.get("/runs/7", headers=AUTH).status_code == 404
    github.gh["run"] = None
    assert github.get("/api/runs/7/log", headers=AUTH).status_code == 404


def test_expired_log_is_explained_and_not_cached(github):
    github.gh["log_status"] = 410
    assert "không còn giữ log" in github.get("/runs/7", headers=AUTH).text
    github.gh["log_status"] = 200
    assert "hello" in github.get("/runs/7", headers=AUTH).text


def test_a_running_job_shows_its_output_from_loki(github):
    github.gh["run"] = {**DONE_RUN, "status": "in_progress", "conclusion": None, "path": ".github/workflows/release.yml"}
    assert github.get("/api/runs/7/log", headers=AUTH).json()["lines"] == []  # no step has started yet
    portal._steps_cache.clear()
    github.state["steps"] = [{"name": "Set up job", "status": "in_progress", "started_at": "2026-11-20T03:41:00Z"}]
    github.gh["loki"] = [{"stream": {"container": "b"}, "values": [["2", "second"]]}, {"stream": {"container": "a"}, "values": [["1", "first"]]}]
    d = github.get("/api/runs/7/log", headers=AUTH).json()
    assert d["lines"] == ["[a] first", "[b] second"] and d["source"] == "loki" and d["active"]
    assert "data-refresh" in github.get("/runs/7", headers=AUTH).text
    github.gh["run"]["status"] = "queued"  # the Jobs in the cluster belong to the run before this one
    assert github.get("/api/runs/7/log", headers=AUTH).json()["lines"] == []


# ------------------------------------------------------------------ acceptance conditions

def states(versions):
    return {c["id"]: c["state"] for c in portal.conditions(versions)}


def test_conditions_with_only_a_placeholder_pass_nothing():
    s = states([tagged(1, **{**BASE, "variant": "placeholder"})])
    assert "ok" not in s.values() and s["report"] == s["rerun"] == "manual"


def test_conditions_of_the_baseline_alone():
    s = states([tagged(2, **BASE)])
    assert s == {"variants": "part", "quality": "ok", "repeats": "ok", "calibration": "no", "pruning": "no", "trace": "ok",
                 "rerun": "manual", "report": "manual"}


def test_conditions_catch_weak_evidence():
    s = states([tagged(2, **BASE), tagged(3, **{**BASE, "target_precision": "INT8", "benchmark__status": "partial", "benchmark__smoke_top1": "0.93",
                                                "model_version_id": "resnet18-baseline-int8-v1"}),
                tagged(4, **{**BASE, "variant": "pruning", "model_version_id": "x"})])
    assert s["quality"] == "part" and s["repeats"] == "part" and s["calibration"] == "manual" and s["pruning"] == "manual"
    good = tagged(3, **{**BASE, "target_precision": "INT8", "dataset__calibration_source": "training subset only"})
    assert states([good])["calibration"] == "ok"


# ------------------------------------------------------------------ CLI

@pytest.fixture
def cli(github, monkeypatch, tmp_path, capsys):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(portal.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    for k in ("APOLLO_URL", "APOLLO_USER", "APOLLO_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(apollo, "CONFIG", tmp_path / "cfg" / "login.json")
    monkeypatch.setattr(apollo.getpass, "getpass", lambda *_: "secret")

    def run(*argv):
        code = apollo.main(list(argv))
        out = capsys.readouterr()
        return code, out.out, out.err
    run.url, run.portal = f"http://127.0.0.1:{port}", github
    yield run
    server.should_exit = True
    thread.join(5)


def test_cli_login_is_checked_and_saved_privately(cli, monkeypatch):
    assert cli("status")[0] == 1
    monkeypatch.setattr(apollo.getpass, "getpass", lambda *_: "wrong")
    code, _, err = cli("login", "--url", cli.url, "--user", "hoang")
    assert code == 1 and "Sai tài khoản" in err and not apollo.CONFIG.exists()
    monkeypatch.setattr(apollo.getpass, "getpass", lambda *_: "secret")
    code, out, _ = cli("login", "--url", cli.url, "--user", "hoang")
    assert code == 0 and "secret" not in out
    assert stat.S_IMODE(os.stat(apollo.CONFIG).st_mode) == 0o600
    cli("logout")
    assert not apollo.CONFIG.exists()


def test_cli_reads(cli):
    cli("login", "--url", cli.url, "--user", "hoang")
    expected = {"status": "Đang phục vụ", "models": "resnet18-cifar10", "versions": "resnet18-baseline-fp16-v1",
                "check": "Điều kiện nghiệm thu", "cost": "chưa nối hoá đơn", "runs": "Release v1", "log": "hello"}
    for name, text in expected.items():
        code, out, err = cli(name)
        assert code == 0 and text in out, (name, out, err)
        if name not in ("log",):
            assert json.loads(cli(name, "--json")[1])
    assert cli("log", "7", "-n", "1")[1] == "Error: <b>boom</b>\n"
    assert cli("versions", "-m", "nope")[0] == 1


def test_cli_asks_before_it_starts_a_gpu(cli, monkeypatch):
    cli("login", "--url", cli.url, "--user", "hoang")
    sent = cli.portal.calls["dispatch"]
    assert cli("benchmark", "2")[0] == 1 and sent == []  # no terminal and no --yes
    monkeypatch.setattr(apollo.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda q: "n")
    assert cli("on")[0] == 1 and sent == []
    assert cli("benchmark", "99", "--yes")[0] == 1 and sent == []
    assert cli("benchmark", "2", "--yes", "--keep")[0] == 0 and cli("off", "--yes")[0] == 0
    assert sent[0][1]["inputs"]["keep_serving"] == "true" and sent[1][1]["inputs"]["action"] == "off"


def test_cli_never_sends_the_password_in_clear(cli, monkeypatch):
    monkeypatch.setenv("APOLLO_USER", "hoang")
    monkeypatch.setenv("APOLLO_PASSWORD", "secret")
    monkeypatch.setenv("APOLLO_URL", "http://portal.example")
    code, _, err = cli("status")
    assert code == 1 and "https" in err


def test_cli_strips_terminal_control_characters():
    assert apollo.clean("a\x1b[2Jb\x07") == "a[2Jb"


def test_cli_watch_survives_a_short_outage(monkeypatch, capsys):
    done = {"title": "Release v2", "steps": [], "active": False, "state": "ok", "label": "Thành công", "cost_usd": None}
    answers = [apollo.Fail("mất mạng"), {**done, "active": True}, apollo.Fail("mất mạng"), done]

    def call(path):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(apollo, "call", call)
    monkeypatch.setattr(apollo.time, "sleep", lambda s: None)
    apollo.follow(7)
    assert "Thành công" in capsys.readouterr().out and answers == []
    monkeypatch.setattr(apollo, "call", lambda path: {**done, "state": "bad", "label": "Lỗi"})
    with pytest.raises(apollo.Fail):
        apollo.follow(7)
