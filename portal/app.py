"""Model Portal: pick a Model version from the MLflow registry and trigger a release or a benchmark.

Architecture box "Model Portal (FastAPI): pick version, trigger a release". The portal holds no
state of its own:

- Login = an MLflow account (HTTP Basic, checked against MLflow); registry reads use the caller's
  own credentials, so MLflow permissions apply as they do in the MLflow UI.
- "Serving now" = the Triton Deployment in namespace `serving` (in-cluster ServiceAccount, read-only).
- Release / Benchmark = GitHub Actions workflow_dispatch (release.yml / benchmark.yml) with a
  fine-grained token (Actions: read and write on this repo only), mounted from Secret portal-github.
  Without that Secret the portal is read-only.

The page is laid out like an operations console, mostly tables: a summary strip (what Triton serves,
its numbers, what is running), live progress of running workflows (the page reloads itself while
something runs), progress against the five variant groups of the Charter, one row per Model version
with its benchmark numbers and actions (placeholders last), a comparison against the newest benchmarked
baseline FP32, charts drawn from the benchmark runs in MLflow (experiment "benchmark": Top-1 vs
throughput, throughput and p95 latency vs concurrency) and the run history.
"""

from __future__ import annotations

import hashlib
import html
import math
import os
import re
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

import httpx
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

MLFLOW_URL = os.environ.get("MLFLOW_URL", "http://mlflow.mlflow.svc.cluster.local")
MLFLOW_PUBLIC_URL = os.environ.get("MLFLOW_PUBLIC_URL", "https://mlflow.3-39-32-158.sslip.io")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "https://grafana.3-39-32-158.sslip.io")
ARGOCD_URL = os.environ.get("ARGOCD_URL", "https://argocd.3-39-32-158.sslip.io")
REGISTERED_MODEL = os.environ.get("REGISTERED_MODEL", "resnet18-cifar10")
GITHUB_REPO = os.environ.get("GITHUB_REPO", "YouttyLe-DSAI/AIO-MLOPS-Apollo")
GITHUB_TOKEN_FILE = Path(os.environ.get("GITHUB_TOKEN_FILE", "/var/run/secrets/portal-github/token"))
TRITON_NAMESPACE = os.environ.get("TRITON_NAMESPACE", "serving")
TRITON_DEPLOYMENT = os.environ.get("TRITON_DEPLOYMENT", "triton")
SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
WORKFLOWS = {"release": "release.yml", "benchmark": "benchmark.yml"}
WF_LABEL = {"release": "Release", "benchmark": "Benchmark"}
ACTIVE_STATUSES = {"queued", "in_progress", "waiting", "requested", "pending"}
CONCURRENCY = (1, 2, 4, 8, 16, 32)  # benchmark matrix (infra/benchmark/benchmark.yaml)
LOCAL_TZ = timezone(timedelta(hours=7), "ICT")  # giờ Việt Nam (no daylight saving)
REFRESH_S = 10  # page reload interval while a workflow runs

app = FastAPI(title="Apollo Model Portal", docs_url=None, redoc_url=None)
security = HTTPBasic(realm="Apollo Model Portal (MLflow account)")
_auth_cache: dict[str, float] = {}  # sha256(user:password) -> expiry
_runs_cache: dict[str, tuple[float, list]] = {}
_steps_cache: dict[int, tuple[float, list]] = {}
_metrics_cache: dict[str, dict[str, float]] = {}  # benchmark run_id -> metrics (a finished run never changes)


# ------------------------------------------------------------------ auth

def current_user(creds: HTTPBasicCredentials = Depends(security)) -> HTTPBasicCredentials:
    key = hashlib.sha256(f"{creds.username}:{creds.password}".encode()).hexdigest()
    if _auth_cache.get(key, 0) > time.time():
        return creds
    try:
        r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/registered-models/search", params={"max_results": 1},
                      auth=(creds.username, creds.password), timeout=10)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"MLflow unreachable: {e}") from e
    if r.status_code != 200:
        raise HTTPException(401, "Sai tài khoản MLflow", headers={"WWW-Authenticate": 'Basic realm="Apollo Model Portal"'})
    _auth_cache[key] = time.time() + 300
    return creds


def same_origin(request: Request) -> None:
    """Basic auth is sent automatically by the browser, so POSTs must come from this page (CSRF)."""
    source = request.headers.get("origin") or request.headers.get("referer") or ""
    if urlsplit(source).netloc != request.headers.get("host"):
        raise HTTPException(403, "cross-site request refused")


# ------------------------------------------------------------------ data sources

def model_versions(creds: HTTPBasicCredentials) -> list[dict]:
    r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/model-versions/search",
                  params={"filter": f"name='{REGISTERED_MODEL}'", "max_results": 200},
                  auth=(creds.username, creds.password), timeout=15)
    r.raise_for_status()
    out = []
    for mv in r.json().get("model_versions", []):
        tags = {t["key"]: t["value"] for t in mv.get("tags", [])}
        out.append({"version": int(mv["version"]), "created": int(mv.get("creation_timestamp", 0)) // 1000,
                    "status": mv.get("status", ""), "tags": tags})
    return sorted(out, key=lambda m: m["version"], reverse=True)


def benchmark_metrics(run_id: str, creds: HTTPBasicCredentials) -> dict[str, float]:
    """Metrics of a benchmark run (c{c}_b{b}.images_per_s, .p95_latency_ms, ...); {} when unreadable.

    Cached across users: benchmark numbers are not secret and every MLflow user can read them.
    """
    if run_id in _metrics_cache:
        return _metrics_cache[run_id]
    try:
        r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/runs/get", params={"run_id": run_id},
                      auth=(creds.username, creds.password), timeout=10)
    except httpx.HTTPError:
        return {}
    if r.status_code != 200:
        return {}
    metrics = {m["key"]: float(m["value"]) for m in r.json().get("run", {}).get("data", {}).get("metrics", [])}
    _metrics_cache[run_id] = metrics
    return metrics


def serving_now() -> dict:
    """Image tag, desired and ready replicas of the Triton Deployment (None outside the cluster)."""
    token_file = SA_DIR / "token"
    if not token_file.exists():
        return {"error": "not running in the cluster"}
    try:
        r = httpx.get(f"https://kubernetes.default.svc/apis/apps/v1/namespaces/{TRITON_NAMESPACE}/deployments/{TRITON_DEPLOYMENT}",
                      headers={"Authorization": f"Bearer {token_file.read_text().strip()}"},
                      verify=str(SA_DIR / "ca.crt"), timeout=5)
    except httpx.HTTPError as e:
        return {"error": str(e)}
    if r.status_code == 404:
        return {"error": "Triton chưa được deploy (chưa có release nào)"}
    if r.status_code != 200:
        return {"error": f"Kubernetes API HTTP {r.status_code}"}
    d = r.json()
    image = d["spec"]["template"]["spec"]["containers"][0]["image"]
    return {"tag": image.rsplit(":", 1)[-1], "image": image, "replicas": d["spec"].get("replicas", 0),
            "ready": d.get("status", {}).get("readyReplicas", 0)}


def github_token() -> str | None:
    try:
        token = GITHUB_TOKEN_FILE.read_text().strip()
    except OSError:
        return None
    return token or None


def github_headers() -> dict:
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token := github_token():
        h["Authorization"] = f"Bearer {token}"
    return h


def recent_runs(workflow: str) -> list[dict]:
    cached = _runs_cache.get(workflow)
    if cached and cached[0] > time.time():
        return cached[1]
    try:
        r = httpx.get(f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{WORKFLOWS[workflow]}/runs",
                      params={"per_page": 5}, headers=github_headers(), timeout=10)
        runs = r.json().get("workflow_runs", []) if r.status_code == 200 else []
    except httpx.HTTPError:
        runs = []
    _runs_cache[workflow] = (time.time() + 8, runs)
    return runs


def run_steps(run_id: int) -> list[dict]:
    """Steps (name, status) of a running workflow, for the live progress box."""
    cached = _steps_cache.get(run_id)
    if cached and cached[0] > time.time():
        return cached[1]
    steps: list[dict] = []
    try:
        r = httpx.get(f"https://api.github.com/repos/{GITHUB_REPO}/actions/runs/{run_id}/jobs",
                      headers=github_headers(), timeout=10)
        if r.status_code == 200:
            steps = [s for job in r.json().get("jobs", []) for s in job.get("steps", [])]
    except httpx.HTTPError:
        pass
    _steps_cache[run_id] = (time.time() + 8, steps)
    return steps


TITLE_RE = re.compile(r"^(?P<wf>release|benchmark) (?P<model>\S+) v(?P<ver>\d+)(?: \((?P<by>[^)]*)\))?$")


def describe(workflow: str, r: dict) -> dict:
    """A GitHub run in the portal's terms; run-name is '<workflow> <model> v<N> (<requested_by>)'."""
    title = r.get("display_title") or r.get("name") or workflow
    m = TITLE_RE.match(title)
    actor = (r.get("triggering_actor") or r.get("actor") or {}).get("login", "")
    return {"id": r.get("id"), "workflow": m["wf"] if m else workflow, "title": title,
            "version": int(m["ver"]) if m else None, "by": m["by"] if m and m["by"] else actor,
            "url": r.get("html_url", ""), "status": r.get("status", ""), "conclusion": r.get("conclusion") or "",
            "created": r.get("created_at"), "started": r.get("run_started_at") or r.get("created_at"),
            "updated": r.get("updated_at")}


def collect_runs() -> list[dict]:
    seen, runs = set(), []
    for wf in WORKFLOWS:
        for r in recent_runs(wf):
            d = describe(wf, r)
            key = d["id"] or (d["title"], d["created"])
            if key not in seen:
                seen.add(key)
                runs.append(d)
    runs.sort(key=lambda d: d["created"] or "", reverse=True)
    for d in runs:
        if d["status"] in ACTIVE_STATUSES and d["id"]:
            d["steps"] = run_steps(d["id"])
    return runs


def dispatch(workflow: str, inputs: dict) -> None:
    if not github_token():
        raise HTTPException(503, "Portal chưa có GitHub token (Secret portal/portal-github): chỉ xem được, không trigger được.")
    r = httpx.post(f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{WORKFLOWS[workflow]}/dispatches",
                   json={"ref": "main", "inputs": inputs}, headers=github_headers(), timeout=15)
    if r.status_code != 204:
        raise HTTPException(502, f"GitHub workflow_dispatch {workflow}: HTTP {r.status_code} {r.text[:300]}")
    _runs_cache.pop(workflow, None)


# ------------------------------------------------------------------ formatting

def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pct(v) -> str:
    x = num(v)
    return "–" if x is None else f"{x * 100:.2f}"


def thousands(v) -> str:
    x = num(v)
    return "–" if x is None else f"{x:,.0f}"


def fixed(v, digits: int = 2) -> str:
    x = num(v)
    return "–" if x is None else f"{x:.{digits}f}"


def parse_time(v) -> datetime | None:
    if not v:
        return None
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v, UTC)
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def when(v) -> str:
    dt = parse_time(v)
    return dt.astimezone(LOCAL_TZ).strftime("%d/%m %H:%M") if dt else "–"


def ago(v) -> str:
    dt = parse_time(v)
    if not dt:
        return ""
    s = int((datetime.now(UTC) - dt).total_seconds())
    if s < 60:
        return "vừa xong"
    if s < 3600:
        return f"{s // 60} phút trước"
    if s < 86400:
        return f"{s // 3600} giờ trước"
    return f"{s // 86400} ngày trước"


def duration(start, end=None) -> str:
    a, b = parse_time(start), (parse_time(end) if end else datetime.now(UTC))
    if not a or not b:
        return ""
    s = max(0, int((b - a).total_seconds()))
    if s < 60:
        return f"{s} giây"
    if s < 3600:
        return f"{s // 60} phút {s % 60} giây"
    return f"{s // 3600} giờ {s % 3600 // 60} phút"


def short_k(v: float) -> str:
    if v < 1000:
        return f"{v:.0f}"
    return f"{v / 1000:.1f}".rstrip("0").rstrip(".") + "k"


def nice_ceil(v: float) -> float:
    if v <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    return next(m * e for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v <= m * e)


# ------------------------------------------------------------------ page pieces

ICONS = {
    "check": '<path d="m5 12 5 5 9-10"/>',
    "ext": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
    "moon": '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z"/>',
    "sun": ('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2'
            'M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
}


def icon(name: str) -> str:
    return f'<svg class="ic i-{name}" viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


def variant_of(tags: dict) -> str:
    """The `variant` tag; older versions without it get it from model_version_id (resnet18-<variant>-<precision>-vN)."""
    v = (tags.get("variant") or "").strip().lower()
    if v:
        return v
    parts = (tags.get("model_version_id") or "").split("-")
    return parts[1].lower() if len(parts) > 3 else ""


def precision_of(tags: dict) -> str:
    return (tags.get("target_precision") or "").strip().upper()


def is_placeholder(mv: dict) -> bool:
    return variant_of(mv["tags"]) == "placeholder"


def benchmarked(mv: dict) -> bool:
    return num(mv["tags"].get("benchmark.max_images_per_s")) is not None


def short_label(mv: dict) -> str:
    t = mv["tags"]
    return " · ".join(x for x in (f"v{mv['version']}", precision_of(t), variant_of(t)) if x)


def sdot(state: str) -> str:
    return f'<span class="sd {state}" aria-hidden="true"></span>'


def run_title(d: dict) -> str:
    return f'{WF_LABEL.get(d["workflow"], d["workflow"])} v{d["version"]}' if d["version"] is not None else d["title"]


def who(d: dict) -> str:
    by = d.get("by") or ""
    if by.startswith("portal:"):
        return f'{esc(by[len("portal:"):])} <span class="muted">qua Portal</span>'
    return f'{esc(by)} <span class="muted">qua GitHub</span>' if by else ""


def heading(title: str, aside: str = "", anchor: str = "") -> str:
    ident = f' id="{anchor}"' if anchor else ""
    return f'<div class="sec-head"><h2{ident}>{title}</h2>{f"<div class=aside>{aside}</div>" if aside else ""}</div>'


# Steps of release.yml / benchmark.yml as the audience sees them: GitHub step-name prefix, label,
# pipeline stage (STAGES). Other steps before the first of these fold into "Chuẩn bị"; the rest are hidden.
MAIN_STEPS = (
    ("Build TensorRT Engine", "Release: build TensorRT engine trên GPU L4", 2),
    ("Release the Model version", "Release: TensorRT engine → ECR (bỏ qua nếu đã có)", 2),
    ("Pin the Serving image tag", "Deploy: GitOps → Argo CD → Triton", 3),
    ("Serve it", "Bật Triton với version này (GitOps → Argo CD)", 3),
    ("Benchmark (", "Đo hiệu năng: smoke test + Perf Analyzer", 4),
    ("Free the GPU", "Tắt Triton, trả GPU", 4),
)
PREP_STEP = ("Chuẩn bị: runner, đăng nhập AWS (OIDC), kết nối EKS", 2)
HIDDEN_STEPS = ("Check out the GitOps repo", "Post ", "Complete job")


def checklist(steps: list[dict]) -> list[tuple[str, str, int]]:
    """Fold GitHub steps into a few readable ones: (label, done | now | todo, pipeline stage)."""
    prep: list[str] = []
    items: list[tuple[str, str, int]] = []
    for s in steps:
        name, status = s.get("name", ""), s.get("status", "")
        main = next((m for m in MAIN_STEPS if name.startswith(m[0])), None)
        if main:
            items.append((main[1], status, main[2]))
        elif not items and not name.startswith(HIDDEN_STEPS):
            prep.append(status)
    if prep:
        if all(x == "completed" for x in prep):
            st = "completed"
        elif any(x in ("in_progress", "completed") for x in prep):
            st = "in_progress"
        else:
            st = "queued"
        items.insert(0, (PREP_STEP[0], st, PREP_STEP[1]))
    out = [(label, "done" if st == "completed" else "now" if st == "in_progress" else "todo", stage)
           for label, st, stage in items]
    if not any(s == "now" for _, s, _ in out):  # between two steps: the next one is about to start
        nxt = next((i for i, (_, s, _) in enumerate(out) if s == "todo"), None)
        if nxt is not None:
            out[nxt] = (out[nxt][0], "now", out[nxt][2])
    return out


def current_stage(active: list[dict]) -> int:
    stages = [stage for d in active for _, s, stage in checklist(d.get("steps", [])) if s == "now"]
    return max(stages) if stages else (2 if active else 0)


STAGES = ("Đăng ký", "Release", "Deploy", "Benchmark", "Theo dõi")


def pipeline(stage: int) -> str:
    """Where the running workflow is in the platform flow (shown only while something runs)."""
    out = []
    for i, name in enumerate(STAGES, 1):
        cls = "now" if i == stage else ("done" if stage and i < stage else "")
        out.append(f'<li{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}><span class="fl-i">{i}</span>{name}</li>')
    return f'<ol class="flow">{"".join(out)}</ol>'


# The five groups of variants the Charter (§3) asks for: name, what it is, match(variant, precision).
PLAN = (
    ("Baseline FP32", "ResNet-18 train từ đầu, ONNX FP32", lambda v, p: v == "baseline" and p == "FP32"),
    ("TensorRT FP16", "Baseline, engine build ở FP16", lambda v, p: v == "baseline" and p == "FP16"),
    ("PTQ INT8", "Baseline, calibration từ ảnh train", lambda v, p: v == "baseline" and p == "INT8"),
    ("Knowledge distillation", "Student học từ teacher", lambda v, p: v.startswith(("distil", "kd"))),
    ("Structured pruning", "Kiến trúc nhỏ hơn, đã fine-tune", lambda v, p: v.startswith("prun")),
)


def plan_table(versions: list[dict]) -> str:
    rows, n_bench, n_reg = [], 0, 0
    for name, desc, match in PLAN:
        hits = [mv for mv in versions if match(variant_of(mv["tags"]), precision_of(mv["tags"]))]
        done = [mv for mv in hits if benchmarked(mv)]
        if done:
            state, label, ref = "ok", "Đã benchmark", done[0]
        elif hits:
            state, label, ref = "reg", "Đã đăng ký, chưa benchmark", hits[0]
        else:
            state, label, ref = "todo", "Chưa có", None
        n_bench += state == "ok"
        n_reg += state != "todo"
        t = ref["tags"] if ref else {}
        link = f'<a class="mono" href="#mv-{ref["version"]}">v{ref["version"]}</a>' if ref else '<span class="muted">–</span>'
        rows.append(f'<tr class="plan {state}"><td><b>{name}</b></td><td class="muted hide-sm">{desc}</td>'
                    f'<td>{sdot(state)}{label}</td><td>{link}</td>'
                    f'<td class="n">{pct(t.get("offline_top1_accuracy")) + " %" if ref else "–"}</td>'
                    f'<td class="n">{thousands(t.get("benchmark.max_images_per_s")) if ref else "–"}</td></tr>')
    total = len(PLAN)
    aside = f'<b>{n_bench}/{total}</b> đã benchmark · <b>{n_reg}/{total}</b> đã đăng ký'
    return (f'<section>{heading("Tiến độ theo kế hoạch", aside)}<div class="panel tw"><table>'
            '<thead><tr><th>Nhóm variant (Charter §3)</th><th class="hide-sm">Yêu cầu</th><th>Trạng thái</th><th>Version</th>'
            '<th class="n">Top-1 offline</th><th class="n">Throughput tối đa (ảnh/s)</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></section>')


def summary(serving: dict, versions: list[dict], active: list[dict], runs: list[dict], pending: bool) -> str:
    """One row of facts at the top: what Triton serves, its numbers, and what is running."""
    if "error" in serving:
        state, label, sub, mv, tag = "off", "Không rõ", esc(serving["error"]), None, ""
    else:
        tag, replicas, ready = serving.get("tag", ""), serving.get("replicas", 0), serving.get("ready", 0)
        mv = next((m for m in versions if m["tags"].get("model_version_id") == tag), None)
        if ready:
            state, label = "ok", "Đang phục vụ"
            sub = f"{ready}/{replicas} pod sẵn sàng · NVIDIA L4 · triton.serving:8000"
        elif replicas:
            state, label = "warn", "Đang khởi động"
            sub = f"{ready}/{replicas} pod sẵn sàng · đang bật node L4 (5–10 phút)"
        else:
            state, label, sub = "off", "Đang tắt", "replicas 0 · GPU đã trả, không tốn tiền"
    t = mv["tags"] if mv else {}
    model = (f'<a class="mono" href="#mv-{mv["version"]}">{esc(tag)}</a>' if mv else f'<span class="mono">{esc(tag) or "–"}</span>')
    model_sub = esc(short_label(mv)) if mv else "không có trong registry"
    perf = (f'{pct(t.get("offline_top1_accuracy"))} %' if t.get("offline_top1_accuracy") else "–")
    perf_sub = (f'{thousands(t.get("benchmark.max_images_per_s"))} ảnh/s tối đa · p95 {fixed(t.get("benchmark.p95_ms_c1_b1"))} ms'
                if mv and benchmarked(mv) else "chưa benchmark")
    if active:
        act, act_sub = f'{sdot("run")}{len(active)} đang chạy', esc(", ".join(run_title(d) for d in active))
    elif pending:
        act, act_sub = f'{sdot("run")}Đang gửi', "chờ GitHub Actions nhận yêu cầu"
    else:
        act = "Không có tác vụ"
        act_sub = (f'gần nhất: <a href="{esc(runs[0]["url"])}">{esc(run_title(runs[0]))}</a> · '
                   f'{status_text(runs[0])} · {esc(ago(runs[0]["created"]))}') if runs else "chưa có lần chạy nào"
    cells = (("Triton đang phục vụ", f"{sdot(state)}{label}", sub), ("Model version", model, model_sub),
             ("Top-1 offline", perf, perf_sub), ("Tác vụ", act, act_sub))
    return '<div class="summary">' + "".join(
        f'<div class="cell"><div class="k">{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for k, v, s in cells) + "</div>"


CHECK_MARK = {"done": icon("check"), "now": '<span class="spin sm"></span>', "todo": ""}


def job_block(d: dict) -> str:
    items = checklist(d.get("steps", []))
    if items:
        done = sum(1 for _, s, _ in items if s == "done")
        now = any(s == "now" for _, s, _ in items)
        width = int(100 * (done + (0.5 if now else 0)) / len(items))
        lis = "".join(f'<li class="{s}"><span class="ck">{CHECK_MARK[s]}</span>{esc(label)}</li>' for label, s, _ in items)
        body = f'<div class="bar"><span style="width:{width}%"></span></div><ol class="checklist">{lis}</ol>'
    else:
        body = f'<div class="queued">{icon("clock")}Đang xếp hàng: chờ tác vụ trước chạy xong (Release và Benchmark chạy lần lượt).</div>'
    return (f'<div class="job"><div class="job-top"><span class="spin"></span><b>{esc(run_title(d))}</b>'
            f'<span class="job-sub">{who(d)} · bắt đầu {esc(when(d["started"]))} · đã chạy {esc(duration(d["started"]))}</span>'
            f'<a class="job-link" href="{esc(d["url"])}">Log {icon("ext")}</a></div>{body}</div>')


def status_text(d: dict) -> str:
    c = d["conclusion"]
    if c == "success":
        return '<span class="ok">thành công</span>'
    if c in ("failure", "timed_out"):
        return '<span class="bad">lỗi</span>'
    return esc({"cancelled": "đã huỷ"}.get(c, c or d["status"]))


def activity_panel(active: list[dict], stage: int) -> str:
    if not active:
        return ""
    aside = "Release và Benchmark chạy lần lượt trên GitHub Actions"
    return (f'<section>{heading("Đang chạy", aside)}<div class="panel">{pipeline(stage)}'
            f'{"".join(job_block(d) for d in active)}</div></section>')


def version_row(mv: dict, serving: dict, busy: dict | None, can_trigger: bool, queue: bool) -> str:
    t, v = mv["tags"], mv["version"]
    mvid = t.get("model_version_id") or f"{REGISTERED_MODEL} v{v}"
    ph = is_placeholder(mv)
    pinned = bool(t.get("model_version_id")) and serving.get("tag") == t.get("model_version_id")
    if busy:
        status = f'<span class="spin sm"></span>Đang {esc(WF_LABEL.get(busy["workflow"], busy["workflow"]).lower())}'
    elif pinned and serving.get("ready"):
        status = f'{sdot("ok")}Đang phục vụ'
    elif pinned:
        status = f'{sdot("off")}Gắn với Triton (đang tắt)'
    else:
        status = '<span class="muted">–</span>'
    kind = f'{precision_of(t)} · {variant_of(t)}' if variant_of(t) else precision_of(t)
    bench = (f'{thousands(t.get("benchmark.max_images_per_s"))}<div class="s">p95 {fixed(t.get("benchmark.p95_ms_c1_b1"))} ms · '
             f'{esc(when(t.get("benchmark.at")))}</div>' if benchmarked(mv) else '<span class="muted">chưa đo</span>')
    smoke, top1 = num(t.get("benchmark.smoke_top1")), num(t.get("offline_top1_accuracy"))
    if smoke is not None and top1 is not None:
        delta = abs(smoke - top1) * 100
        check = (f'<span class="ok">Triton khớp offline</span><div class="s">Δ {delta:.2f} pp</div>' if delta <= 0.5
                 else f'<span class="bad">Triton lệch offline</span><div class="s">Δ {delta:.2f} pp</div>')
    else:
        check = '<span class="muted">–</span>'

    disabled = "" if can_trigger else ' disabled title="Chưa cấu hình GitHub token"'
    queued = "\n\nĐang có tác vụ khác chạy: yêu cầu này sẽ xếp hàng và chạy sau." if queue else ""
    release_q = (f"Release v{v} ({mvid})?\n\nBuild TensorRT engine trên GPU L4, đẩy image lên ECR rồi Argo CD deploy "
                 f"lên Triton (khoảng 10–30 phút).{queued}")
    bench_q = (f"Benchmark v{v} ({mvid})?\n\nBật Triton trên GPU L4, chạy smoke test và Perf Analyzer (12 cấu hình × 3 lần đo): "
               f"khoảng 30–45 phút, tốn khoảng $1 tiền GPU. Xong tự tắt GPU, trừ khi chọn “Giữ Triton chạy”.{queued}")
    actions = (f'<div class="btns">'
               f'<form method="post" action="actions/release" data-confirm="{esc(release_q)}"><input type="hidden" name="version" value="{v}">'
               f'<button class="btn primary"{disabled}><span>Release</span></button></form>'
               f'<form method="post" action="actions/benchmark" id="bench-{v}" data-confirm="{esc(bench_q)}"><input type="hidden" name="version" value="{v}">'
               f'<button class="btn"{disabled}><span>Benchmark</span></button></form></div>'
               f'<label class="keep" title="Giữ Triton chạy sau benchmark để gọi thử (GPU vẫn tính tiền)">'
               f'<input type="checkbox" name="keep_serving" value="true" form="bench-{v}">Giữ Triton chạy sau benchmark</label>')
    attrs = f' id="mv-{v}" data-version="{v}"' + (' data-kind="placeholder"' if ph else "")
    return (f'<tr class="mv{" serving" if pinned else ""}"{attrs}>'
            f'<td class="vcell"><a class="mono vnum" href="{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}/versions/{v}" '
            f'title="Mở trong MLflow">v{v}</a></td>'
            f'<td class="idcell"><div class="mono">{esc(mvid)}</div><div class="s">{esc(kind)}{" · " if kind else ""}đăng ký {esc(when(mv["created"]))}</div></td>'
            f'<td data-l="Trạng thái"><div>{status}</div></td>'
            f'<td class="n" data-l="Top-1 offline"><div>{pct(t.get("offline_top1_accuracy"))} %</div></td>'
            f'<td class="n" data-l="Throughput tối đa"><div>{bench}</div></td><td data-l="Smoke test"><div>{check}</div></td>'
            f'<td class="act">{actions}</td></tr>')


def versions_table(versions: list[dict], serving: dict, busy: dict[int, dict], can_trigger: bool, queue: bool) -> str:
    ordered = [mv for mv in versions if not is_placeholder(mv)] + [mv for mv in versions if is_placeholder(mv)]
    if not ordered:
        body = '<p class="empty">Chưa có Model version nào. Đăng ký bằng <code>scripts/register_model_version.py</code>.</p>'
    else:
        rows = "".join(version_row(mv, serving, busy.get(mv["version"]), can_trigger, queue) for mv in ordered)
        body = ('<div class="panel tw"><table class="versions"><thead><tr><th>Version</th><th>Model version</th><th>Trạng thái</th>'
                '<th class="n">Top-1 offline</th><th class="n">Throughput tối đa (ảnh/s)</th><th>Smoke test</th><th></th></tr></thead>'
                f'<tbody>{rows}</tbody></table></div>')
        if any(is_placeholder(mv) for mv in ordered):
            body += ('<p class="foot">Placeholder: chỉ để thử pipeline, không đưa vào report và không dùng để so sánh. '
                     'Xếp cuối bảng.</p>')
    aside = f'{len(versions)} version trong registry <code>{esc(REGISTERED_MODEL)}</code>'
    return f'<section id="versions">{heading("Model versions", aside)}{body}</section>'


def baseline_ref(versions: list[dict]) -> dict | None:
    """The reference for Δ and speed-ups: the newest benchmarked baseline FP32."""
    return next((mv for mv in versions if variant_of(mv["tags"]) == "baseline" and precision_of(mv["tags"]) == "FP32"
                 and benchmarked(mv)), None)


def compare(versions: list[dict]) -> str:
    rows_src = [mv for mv in versions if num(mv["tags"].get("offline_top1_accuracy")) is not None or benchmarked(mv)]
    if not rows_src:
        return ""
    rows_src = [mv for mv in rows_src if not is_placeholder(mv)] + [mv for mv in rows_src if is_placeholder(mv)]
    base = baseline_ref(versions)
    b_top1 = num(base["tags"].get("offline_top1_accuracy")) if base else None
    b_tp = num(base["tags"].get("benchmark.max_images_per_s")) if base else None
    max_tp = max((num(mv["tags"].get("benchmark.max_images_per_s")) or 0 for mv in rows_src), default=0) or 1
    rows = []
    for mv in rows_src:
        t, ph = mv["tags"], is_placeholder(mv)
        top1, tp = num(t.get("offline_top1_accuracy")), num(t.get("benchmark.max_images_per_s"))
        p95, vram = num(t.get("benchmark.p95_ms_c1_b1")), num(t.get("benchmark.gpu_vram_peak_mib"))
        if mv is base:
            delta = speed = '<span class="ref">mốc</span>'
        elif ph or not base:
            delta = speed = '<span class="muted">–</span>'
        else:
            if top1 is not None and b_top1 is not None:
                d = (top1 - b_top1) * 100
                delta = f'<span class="delta {"up" if d >= 0 else "flat" if d > -1 else "down"}">{d:+.2f} pp</span>'
            else:
                delta = '<span class="muted">–</span>'
            speed = f'<span class="speed">×{tp / b_tp:.2f}</span>' if tp and b_tp else '<span class="muted">–</span>'
        thr = (f'<div class="hbar"><span style="width:{tp / max_tp * 100:.1f}%"></span></div>{tp:,.0f}' if tp
               else '<span class="muted">chưa đo</span>')
        rows.append(f'<tr{" class=ph" if ph else ""}><td><span class="mono">v{mv["version"]}</span> '
                    f'<span class="muted">{esc(precision_of(t))} · {esc(variant_of(t))}</span></td>'
                    f'<td class="n">{f"{top1 * 100:.2f} %" if top1 is not None else "–"}</td><td class="n">{delta}</td>'
                    f'<td class="n thr">{thr}</td><td class="n">{speed}</td>'
                    f'<td class="n">{f"{p95:.2f}" if p95 is not None else "–"}</td>'
                    f'<td class="n">{f"{vram:,.0f}" if vram is not None else "–"}</td></tr>')
    aside = (f"Δ và × so với baseline FP32 v{base['version']}" if base else "Chưa có baseline FP32 đã benchmark để so sánh")
    return (f'<section>{heading("So sánh các version", aside + " · placeholder không so sánh")}<div class="panel tw"><table>'
            '<thead><tr><th>Version</th><th class="n">Top-1 offline</th><th class="n">Δ Top-1</th>'
            '<th class="n">Throughput tối đa (ảnh/s)</th><th class="n">× baseline</th><th class="n">p95 c1·b1 (ms)</th>'
            f'<th class="n">VRAM đỉnh (MiB)</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>')


N_COLORS = 6  # --c1 … --c6 in CSS (categorical palette, light and dark)


def series_colors(versions: list[dict]) -> dict[int, str]:
    """One stable colour per version across all charts; placeholders are grey."""
    colors, i = {}, 0
    for mv in sorted(versions, key=lambda m: m["version"]):
        if is_placeholder(mv):
            colors[mv["version"]] = "var(--c0)"
        else:
            colors[mv["version"]] = f"var(--c{i % N_COLORS + 1})"
            i += 1
    return colors


def line_chart(title: str, subtitle: str, series: list[tuple[str, str, list[tuple[int, float]], bool]], tick, value) -> str:
    """Inline SVG line chart over the concurrency axis (log2), one line per Model version (dashed = placeholder)."""
    values = [v for _, _, pts, _ in series for _, v in pts]
    if not values:
        return ""
    w, h, left, right, top, bottom = 600, 260, 52, 16, 12, 42
    ymax = nice_ceil(max(values) * 1.08)
    lo, hi = math.log2(CONCURRENCY[0]), math.log2(CONCURRENCY[-1])

    def x(c: float) -> float:
        return left + (math.log2(c) - lo) / (hi - lo) * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - v / ymax) * (h - top - bottom)

    parts = []
    for i in range(5):
        val = ymax * i / 4
        parts.append(f'<line class="gl{" base" if i == 0 else ""}" x1="{left}" x2="{w - right}" y1="{y(val):.1f}" y2="{y(val):.1f}"/>'
                     f'<text class="yl" x="{left - 8}" y="{y(val) + 4:.1f}">{esc(tick(val))}</text>')
    for c in CONCURRENCY:
        parts.append(f'<text class="xl" x="{x(c):.1f}" y="{h - bottom + 18}">{c}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 4}">concurrency</text>')
    for label, color, pts, dashed in series:
        if not pts:
            continue
        points = " ".join(f"{x(c):.1f},{y(v):.1f}" for c, v in pts)
        parts.append(f'<polyline class="ln{" dash" if dashed else ""}" points="{points}" style="stroke:{color}"/>')
        for c, v in pts:
            parts.append(f'<circle class="pt" cx="{x(c):.1f}" cy="{y(v):.1f}" r="3" style="fill:{color}">'
                         f'<title>{esc(label)} · concurrency {c}: {esc(value(v))}</title></circle>')
    legend = "".join(f'<span><i class="{"dash" if dashed else ""}" style="--c:{color}"></i>{esc(label)}</span>'
                     for label, color, pts, dashed in series if pts)
    return (f'<figure class="chart"><figcaption><b>{esc(title)}</b><span>{esc(subtitle)}</span></figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">{"".join(parts)}</svg>'
            f'<div class="legend">{legend}</div></figure>')


def tradeoff_svg(pts: list[tuple[dict, float, float]], colors: dict[int, str], w: int, h: int, cls: str) -> str:
    left, right, top, bottom = 52, 24, 12, 42
    xmax = nice_ceil(max(tp for _, _, tp in pts) * 1.12)
    ymin = max(0.0, math.floor(min(a for _, a, _ in pts) / 10) * 10 - 10)
    ymax = 100.0

    def x(v: float) -> float:
        return left + v / xmax * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - (v - ymin) / (ymax - ymin)) * (h - top - bottom)

    parts = []
    for i in range(5):
        val = ymin + (ymax - ymin) * i / 4
        parts.append(f'<line class="gl{" base" if i == 0 else ""}" x1="{left}" x2="{w - right}" y1="{y(val):.1f}" y2="{y(val):.1f}"/>'
                     f'<text class="yl" x="{left - 8}" y="{y(val) + 4:.1f}">{val:.0f}%</text>')
        xv = xmax * i / 4
        parts.append(f'<text class="xl" x="{x(xv):.1f}" y="{h - bottom + 18}">{esc(short_k(xv))}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 4}">throughput tối đa (ảnh/s)</text>')
    for mv, a, tp in sorted(pts, key=lambda p: p[0]["version"]):
        cx, cy, color, ph = x(tp), y(a), colors.get(mv["version"], "var(--c1)"), is_placeholder(mv)
        anchor, dx = ("end", -10) if cx > w * 0.62 else ("start", 10)
        parts.append(f'<circle class="dot-pt{" ph" if ph else ""}" cx="{cx:.1f}" cy="{cy:.1f}" r="{5 if w >= 900 else 7}" style="--c:{color}">'
                     f'<title>{esc(short_label(mv))}: Top-1 {a:.2f}% · {tp:,.0f} ảnh/s</title></circle>'
                     f'<text class="pl{" ph" if ph else ""}" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}">'
                     f'{esc(short_label(mv))}</text>')
    return f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="Top-1 so với throughput">{"".join(parts)}</svg>'


def tradeoff_chart(versions: list[dict], colors: dict[int, str]) -> str:
    """Accuracy vs maximum throughput, one point per benchmarked version: the compression trade-off."""
    pts = [(mv, num(mv["tags"].get("offline_top1_accuracy")), num(mv["tags"].get("benchmark.max_images_per_s")))
           for mv in versions]
    pts = [(mv, a * 100, tp) for mv, a, tp in pts if a is not None and tp]
    if not pts:
        return ""
    return (f'<figure class="chart"><figcaption><b>Top-1 so với throughput</b><span>mỗi điểm là một version · '
            f'trên cùng bên phải là tốt nhất</span></figcaption>'
            f'{tradeoff_svg(pts, colors, 1100, 230, "only-wide")}{tradeoff_svg(pts, colors, 600, 380, "only-narrow")}</figure>')


def charts(versions: list[dict], metrics: dict[int, dict[str, float]]) -> str:
    colors = series_colors(versions)
    throughput, latency = [], []
    benchmarked_mv = sorted((mv for mv in versions if metrics.get(mv["version"])),
                            key=lambda mv: (is_placeholder(mv), mv["version"]))
    for mv in benchmarked_mv:
        m, ph = metrics[mv["version"]], is_placeholder(mv)
        label, color = short_label(mv), colors[mv["version"]]
        throughput.append((label, color, [(c, m[f"c{c}_b8.images_per_s"]) for c in CONCURRENCY if f"c{c}_b8.images_per_s" in m], ph))
        latency.append((label, color, [(c, m[f"c{c}_b1.p95_latency_ms"]) for c in CONCURRENCY if f"c{c}_b1.p95_latency_ms" in m], ph))
    trade = tradeoff_chart(versions, colors)
    if not trade and not any(pts for _, _, pts, _ in throughput + latency):
        return ""
    a = line_chart("Throughput", "ảnh/s · batch 8", throughput, short_k, lambda v: f"{v:,.0f} ảnh/s")
    b = line_chart("Latency p95", "ms · batch 1", latency, lambda v: f"{v:.3g}", lambda v: f"{v:.2f} ms")
    cells = (f'<div class="panel pad wide">{trade}</div>' if trade else "") + "".join(f'<div class="panel pad">{c}</div>' for c in (a, b) if c)
    aside = "Perf Analyzer trên NVIDIA L4 · trung bình 3 lần đo mỗi điểm · nét đứt: placeholder"
    return f'<section>{heading("Kết quả benchmark", aside)}<div class="charts">{cells}</div></section>'


def timeline(runs: list[dict]) -> str:
    if not runs:
        return '<tr><td colspan="5" class="muted">Chưa có lần chạy nào.</td></tr>'
    items = []
    for d in runs[:8]:
        if d["status"] in ACTIVE_STATUSES:
            st = "run"
            label = "Đang chạy" if d["status"] == "in_progress" else "Đang xếp hàng"
            dur = duration(d["started"])
        else:
            c = d["conclusion"]
            st = "ok" if c == "success" else ("off" if c in ("cancelled", "skipped") else "bad")
            label = {"success": "Thành công", "failure": "Lỗi", "cancelled": "Đã huỷ", "skipped": "Bỏ qua",
                     "timed_out": "Quá giờ"}.get(c, c or d["status"])
            dur = duration(d["started"], d["updated"])
        items.append(f'<tr class="{st}"><td>{sdot(st)}{esc(label)}</td><td><a href="{esc(d["url"])}">{esc(run_title(d))}</a></td>'
                     f'<td>{who(d)}</td><td class="nowrap">{esc(when(d["created"]))} <span class="muted">· {esc(ago(d["created"]))}</span></td>'
                     f'<td class="n">{esc(dur)}</td></tr>')
    return "".join(items)


# ------------------------------------------------------------------ page

# Neutral greys, one accent (links, primary button, running state); green / amber / red only for status.
# Series colours --c1 … --c6 are a categorical palette checked for contrast on both backgrounds.
LIGHT_VARS = ("--bg:#f4f4f4;--surface:#fff;--surface-2:#f7f7f7;--line:#e0e0e0;--line-2:#c6c6c6;--fg:#161616;"
              "--muted:#525252;--faint:#8d8d8d;--accent:#0f62fe;--accent-fg:#fff;--accent-hover:#0050e6;--link:#0f62fe;"
              "--hi:#edf5ff;--ok:#198038;--warn:#b28600;--bad:#da1e28;--c0:#a8a8a8;"
              "--c1:#0f62fe;--c2:#198038;--c3:#8a3ffc;--c4:#eb6200;--c5:#007d79;--c6:#da1e28;color-scheme:light")
DARK_VARS = ("--bg:#121212;--surface:#1c1c1c;--surface-2:#222;--line:#333;--line-2:#4a4a4a;--fg:#f4f4f4;"
             "--muted:#c6c6c6;--faint:#8d8d8d;--accent:#4589ff;--accent-fg:#fff;--accent-hover:#5c97ff;--link:#78a9ff;"
             "--hi:#1b2534;--ok:#42be65;--warn:#f1c21b;--bad:#ff8389;--c0:#6f6f6f;"
             "--c1:#4589ff;--c2:#42be65;--c3:#a56eff;--c4:#ff832b;--c5:#08bdba;--c6:#ff8389;color-scheme:dark")
SANS = '"IBM Plex Sans",-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif'
MONO = '"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'
CSS = (
    f":root{{{LIGHT_VARS}}}"
    f":root[data-theme=dark]{{{DARK_VARS}}}"
    f"@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{{DARK_VARS}}}}}"
    """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 SANS;font-feature-settings:"tnum"}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
code{font:12.5px MONO;background:var(--surface-2);border:1px solid var(--line);border-radius:3px;padding:0 4px}
.mono{font-family:MONO;font-size:13px}
.muted{color:var(--muted)}span.ok{color:var(--ok)}span.bad{color:var(--bad)}.nowrap{white-space:nowrap}
.ic{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:1.75;stroke-linecap:round;stroke-linejoin:round}
.wrap{max-width:1240px;margin:0 auto;padding:0 24px}

/* top bar: always dark, like most internal consoles */
.top{background:#161616;color:#f4f4f4;border-bottom:1px solid var(--line)}
.top-in{display:flex;align-items:center;gap:28px;height:48px}
.brand{font-weight:600;white-space:nowrap;color:#f4f4f4}.brand span{color:#6f6f6f;font-weight:400;margin:0 6px}.brand em{font-style:normal;font-weight:400}
.links{display:flex;gap:2px;flex:1;min-width:0;overflow-x:auto;scrollbar-width:none}
.links a{color:#c6c6c6;padding:0 10px;height:48px;display:flex;align-items:center;white-space:nowrap}
.links a:hover{color:#fff;background:#262626;text-decoration:none}
.me{display:flex;align-items:center;gap:14px;color:#c6c6c6;font-size:13px;white-space:nowrap}
.me .env{font-family:MONO;font-size:12px;color:#8d8d8d}
.tbtn{background:none;border:0;color:#c6c6c6;width:32px;height:32px;border-radius:4px;display:grid;place-items:center;cursor:pointer}
.tbtn:hover{background:#262626;color:#fff}
.i-sun{display:none}
:root[data-theme=dark] .i-sun{display:block}:root[data-theme=dark] .i-moon{display:none}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .i-sun{display:block}:root:not([data-theme=light]) .i-moon{display:none}}

/* page header */
.page-head{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;padding:24px 0 16px}
.crumb{font-size:12px;color:var(--muted);margin-bottom:2px}
h1{font-size:22px;line-height:1.25;font-weight:600;margin:0}
.meta{color:var(--muted);font-size:13px;margin-top:4px}
.head-r{display:flex;align-items:center;gap:12px;font-size:12px;color:var(--muted);white-space:nowrap}
.countdown{font-variant-numeric:tabular-nums}

main{padding-bottom:32px}
section{margin-top:28px}
.sec-head{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:8px}
h2{font-size:15px;font-weight:600;margin:0}
.aside{font-size:12px;color:var(--muted);text-align:right}.aside b{color:var(--fg);font-weight:600}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:4px}
.panel.pad{padding:16px}
.tw{overflow-x:auto}
.foot{font-size:12px;color:var(--muted);margin:8px 0 0}
.empty{background:var(--surface);border:1px dashed var(--line-2);border-radius:4px;padding:24px;color:var(--muted);margin:0}

/* notices */
.flash{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:4px;
  padding:10px 14px;margin-bottom:8px;font-size:13px}
.flash b{font-weight:600;margin-right:6px}.flash.ok{border-left-color:var(--ok)}.flash.bad{border-left-color:var(--bad)}
.flash.info{border-left-color:var(--faint)}

/* summary strip */
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:var(--surface);border:1px solid var(--line);border-radius:4px}
.cell{padding:14px 16px;min-width:0}.cell+.cell{border-left:1px solid var(--line)}
.cell .k{font-size:12px;color:var(--muted)}
.cell .v{font-size:17px;font-weight:600;margin-top:4px;display:flex;align-items:center;gap:8px;min-width:0}
.cell .v .mono{font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cell .s{font-size:12px;color:var(--muted);margin-top:2px;overflow:hidden;text-overflow:ellipsis}

/* status dot */
.sd{display:inline-block;width:8px;height:8px;border-radius:50%;flex:none;margin-right:7px;vertical-align:1px;background:var(--faint)}
.cell .sd{margin-right:0}
.sd.ok{background:var(--ok)}.sd.warn,.sd.reg{background:var(--warn)}.sd.run{background:var(--accent)}.sd.bad{background:var(--bad)}
.sd.todo{background:none;box-shadow:inset 0 0 0 1.5px var(--line-2)}

/* tables */
table{width:100%;border-collapse:collapse;font-size:13px}
th{font-size:12px;font-weight:500;color:var(--muted);text-align:left;background:var(--surface-2);padding:8px 12px;
  border-bottom:1px solid var(--line);white-space:nowrap}
td{padding:10px 12px;border-top:1px solid var(--line);vertical-align:top}
tbody tr:first-child td{border-top:0}
th.n,td.n{text-align:right;font-variant-numeric:tabular-nums}
td .s{font-size:12px;color:var(--muted);margin-top:1px}
tr.plan.todo td{color:var(--muted)}tr.plan.todo b{font-weight:500}
tr.plan td b{font-weight:600}
tr.ph td{color:var(--muted)}
.versions td{vertical-align:middle}
.versions .vnum{font-weight:600}
tr.mv.serving td{background:var(--hi)}tr.mv.serving td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
td.act{width:1%;white-space:nowrap}
.btns{display:flex;gap:6px}.btns form{margin:0}
.keep{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);margin-top:6px;cursor:pointer}
.keep input{margin:0;accent-color:var(--accent)}
.ref{display:inline-block;font-size:11px;line-height:16px;padding:0 5px;border:1px solid var(--line-2);border-radius:3px;color:var(--muted)}
.delta.up{color:var(--ok)}.delta.flat{color:var(--muted)}.delta.down{color:var(--bad)}
.speed{font-weight:600}
td.thr{white-space:nowrap}
.hbar{display:inline-block;width:72px;height:6px;background:var(--surface-2);border:1px solid var(--line);margin-right:10px;vertical-align:1px}
.hbar span{display:block;height:100%;background:var(--accent)}
tr.ph .hbar span{background:var(--c0)}

/* buttons */
.btn{font:inherit;font-size:13px;font-weight:500;height:30px;padding:0 12px;border-radius:4px;border:1px solid var(--line-2);
  background:var(--surface);color:var(--fg);cursor:pointer;white-space:nowrap}
.btn:hover{background:var(--surface-2)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-fg)}
.btn.primary:hover{background:var(--accent-hover);border-color:var(--accent-hover)}
.btn:disabled{opacity:.45;cursor:not-allowed}.btn.sending{opacity:.6;cursor:progress}
.btn:focus-visible,.tbtn:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:1px}

/* running job */
.flow{list-style:none;margin:0;padding:12px 16px;display:flex;flex-wrap:wrap;gap:4px 0;border-bottom:1px solid var(--line);font-size:13px;color:var(--faint)}
.flow li{display:flex;align-items:center}
.flow li+li::before{content:"";width:28px;height:1px;background:var(--line-2);margin:0 10px}
.fl-i{width:18px;height:18px;border-radius:50%;border:1px solid var(--line-2);display:grid;place-items:center;font-size:11px;margin-right:7px}
.flow li.done{color:var(--muted)}.flow li.done .fl-i{border-color:var(--ok);color:var(--ok)}
.flow li.now{color:var(--fg);font-weight:600}.flow li.now .fl-i{border-color:var(--accent);background:var(--accent);color:#fff}
.job{padding:14px 16px}.job+.job{border-top:1px solid var(--line)}
.job-top{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.job-sub{color:var(--muted);font-size:12px}
.job-link{margin-left:auto;display:flex;align-items:center;gap:4px;font-size:13px}.job-link .ic{width:13px;height:13px}
.bar{height:3px;background:var(--surface-2);margin:12px 0 10px}.bar span{display:block;height:100%;background:var(--accent)}
.checklist{list-style:none;margin:0;padding:0;display:grid;gap:5px;font-size:13px}
.checklist li{display:flex;align-items:center;gap:9px;color:var(--faint)}
.checklist li.done{color:var(--muted)}.checklist li.now{color:var(--fg);font-weight:500}
.ck{width:16px;height:16px;display:grid;place-items:center;flex:none;border-radius:50%;box-shadow:inset 0 0 0 1.5px var(--line-2)}
.checklist li.done .ck{box-shadow:none;color:var(--ok)}.checklist li.now .ck{box-shadow:none}
.ck .ic{width:14px;height:14px;stroke-width:2.25}
.queued{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;margin-top:10px}
.spin{width:14px;height:14px;border-radius:50%;border:2px solid var(--line-2);border-top-color:var(--accent);display:inline-block;
  flex:none;animation:spin .8s linear infinite;vertical-align:-2px}
.spin.sm{width:12px;height:12px;margin-right:7px}.ck .spin.sm{margin:0}
@keyframes spin{to{transform:rotate(360deg)}}

/* charts */
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.charts .wide{grid-column:1/-1}
.chart{margin:0}
.chart figcaption{display:flex;align-items:baseline;gap:8px;margin-bottom:8px;font-size:13px}
.chart figcaption b{font-weight:600}.chart figcaption span{color:var(--muted);font-size:12px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.gl{stroke:var(--line);stroke-width:1}.gl.base{stroke:var(--line-2)}
.yl,.xl,.al,.pl{font-family:SANS;font-size:11px;fill:var(--faint)}
.yl{text-anchor:end}.xl,.al{text-anchor:middle}.al{fill:var(--muted)}
.pl{fill:var(--muted);font-size:12px}.pl.ph{fill:var(--faint)}
.ln{fill:none;stroke-width:1.75;stroke-linejoin:round}.ln.dash{stroke-dasharray:5 4}
.pt{stroke:var(--surface);stroke-width:1.5}
.dot-pt{fill:var(--c);stroke:var(--surface);stroke-width:2}.dot-pt.ph{fill-opacity:.55}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:8px;font-size:12px;color:var(--muted)}
.legend span{display:flex;align-items:center;gap:6px}
.legend i{width:14px;height:0;border-top:2px solid var(--c)}.legend i.dash{border-top-style:dashed}
.only-narrow{display:none!important}

/* history */
.history td{white-space:nowrap}

footer{display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-top:32px;padding-top:12px;
  border-top:1px solid var(--line);color:var(--faint);font-size:12px}

@media (max-width:1000px){
  .summary{grid-template-columns:repeat(2,minmax(0,1fr))}
  .cell:nth-child(3){border-left:0}.cell:nth-child(n+3){border-top:1px solid var(--line)}
  .me .env{display:none}
}
@media (max-width:760px){
  .wrap{padding:0 14px}
  .hide-sm{display:none}
  .top-in{gap:8px}.brand span,.brand em{display:none}
  .links a{padding:0 7px;font-size:13px}
  .me .uname{display:none}
  .page-head{flex-direction:column;align-items:flex-start;padding-top:18px}
  h1{font-size:18px}
  .sec-head{flex-direction:column;gap:2px}.aside{text-align:left}
  .summary{grid-template-columns:1fr}.cell+.cell{border-left:0;border-top:1px solid var(--line)}
  .charts{grid-template-columns:1fr}
  .only-wide{display:none!important}.only-narrow{display:block!important}
  .tw table:not(.versions){min-width:560px}
  .chart figcaption{flex-direction:column;gap:0}
  /* charts are drawn 600 units wide: larger text in SVG units keeps labels readable once scaled down */
  .yl,.xl,.al{font-size:19px}.pl{font-size:21px}.ln{stroke-width:2.5}
  /* model versions: one block per version instead of a wide table */
  table.versions,table.versions tbody,table.versions tr,table.versions td{display:block}
  table.versions thead{display:none}
  table.versions tr{border-top:1px solid var(--line);padding:10px 14px}
  table.versions tbody tr:first-child{border-top:0}
  table.versions td{border:0;padding:3px 0;display:flex;justify-content:space-between;align-items:baseline;gap:12px;text-align:right}
  table.versions td[data-l]::before{content:attr(data-l);color:var(--muted);font-size:12px;text-align:left}
  table.versions td.vcell{display:inline-flex;margin-right:8px}
  table.versions td.idcell{display:inline-block;text-align:left}
  table.versions td.act{display:block;width:auto;text-align:left;padding-top:8px}
  tr.mv.serving td:first-child{box-shadow:none}tr.mv.serving{box-shadow:inset 3px 0 0 var(--accent);background:var(--hi)}
  .btns .btn{flex:1}
}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
""".replace("MONO", MONO).replace("SANS", SANS)
)

THEME_JS = 'try{var t=localStorage.getItem("portal-theme");if(t)document.documentElement.dataset.theme=t}catch(e){}'
PAGE_JS = """(function(){
var root=document.documentElement,btn=document.getElementById("theme");
if(btn)btn.addEventListener("click",function(){
  var dark=root.dataset.theme?root.dataset.theme==="dark":matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme=dark?"light":"dark";
  try{localStorage.setItem("portal-theme",root.dataset.theme)}catch(e){}
});
document.querySelectorAll("form[data-confirm]").forEach(function(f){
  f.addEventListener("submit",function(e){
    if(!window.confirm(f.dataset.confirm)){e.preventDefault();return}
    var b=f.querySelector("button");
    if(b){b.classList.add("sending");var s=b.querySelector("span");if(s)s.textContent="Đang gửi…"}
  });
});
var every=parseInt(document.body.dataset.refresh||"0",10);
if(every>0){
  var left=every,el=document.getElementById("countdown");
  setInterval(function(){
    if(document.querySelector(".keep input:checked,.btn.sending")){left=every;if(el)el.textContent="Tạm dừng tự cập nhật";return}
    left-=1;if(el)el.textContent="Tự cập nhật sau "+left+" giây";
    if(left<=0)location.replace(location.pathname);
  },1000);
}
})();"""
FAVICON = "data:image/svg+xml," + quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#161616"/>'
    '<circle cx="16" cy="16" r="7" fill="none" stroke="#fff" stroke-width="3"/></svg>')


def render(user: str, versions: list[dict], serving: dict, runs: list[dict], metrics: dict[int, dict[str, float]],
           can_trigger: bool, msg: str, err: str) -> str:
    active = [d for d in runs if d["status"] in ACTIVE_STATUSES]
    busy: dict[int, dict] = {}
    for d in active:
        if d["version"] is not None:
            busy.setdefault(d["version"], d)
    starting = "error" not in serving and serving.get("replicas", 0) != serving.get("ready", 0)
    refresh = REFRESH_S if (active or starting or msg) else 0

    flash = ""
    if msg:
        flash += f'<div class="flash ok"><b>Đã gửi yêu cầu.</b>{esc(msg)}</div>'
    if err:
        flash += f'<div class="flash bad"><b>Có lỗi.</b>{esc(err)}</div>'
    if not can_trigger:
        flash += ('<div class="flash info"><b>Chế độ chỉ xem.</b>Portal chưa có GitHub token (Secret portal/portal-github) '
                  'nên các nút Release và Benchmark đang tắt.</div>')
    countdown = f'<span class="countdown" id="countdown">Tự cập nhật sau {refresh} giây</span>' if refresh else ""
    refresh_attr = f' data-refresh="{refresh}"' if refresh else ""
    mlflow_model = f"{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}"
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(REGISTERED_MODEL)} · Apollo Model Portal</title><link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<script>{THEME_JS}</script><style>{CSS}</style></head><body{refresh_attr}>
<header class="top"><div class="wrap top-in">
<div class="brand">Apollo<span>/</span><em>Model Portal</em></div>
<nav class="links"><a href="{esc(MLFLOW_PUBLIC_URL)}">MLflow</a><a href="{esc(GRAFANA_URL)}">Grafana</a><a href="{esc(ARGOCD_URL)}">Argo CD</a><a href="https://github.com/{esc(GITHUB_REPO)}/actions"><span class="hide-sm">GitHub&nbsp;</span>Actions</a></nav>
<div class="me"><span class="env">dev · ap-northeast-2</span><span class="uname">{esc(user)}</span><button id="theme" class="tbtn" type="button" title="Đổi giao diện sáng / tối" aria-label="Đổi giao diện sáng / tối">{icon("moon")}{icon("sun")}</button></div>
</div></header>
<main class="wrap">
<div class="page-head"><div><div class="crumb">Model Registry</div><h1>{esc(REGISTERED_MODEL)}</h1>
<div class="meta">ResNet-18 · CIFAR-10 · Triton Inference Server trên NVIDIA L4 · EKS apollo-mlops</div></div>
<div class="head-r">{countdown}<a href="{mlflow_model}">Mở trong MLflow</a></div></div>
{flash}{summary(serving, versions, active, runs, bool(msg))}
{activity_panel(active, current_stage(active))}
{plan_table(versions)}
{versions_table(versions, serving, busy, can_trigger, bool(active))}
{compare(versions)}{charts(versions, metrics)}
<section>{heading("Lịch sử chạy", "Release và Benchmark gần đây · giờ Việt Nam (UTC+7)")}<div class="panel tw"><table class="history">
<thead><tr><th>Kết quả</th><th>Tác vụ</th><th>Người chạy</th><th>Thời điểm</th><th class="n">Thời lượng</th></tr></thead>
<tbody>{timeline(runs)}</tbody></table></div></section>
<footer><span>Apollo · AIO MLOps 2026</span><span>Dữ liệu đọc trực tiếp từ MLflow Registry, GitHub Actions và Kubernetes mỗi lần tải trang</span></footer>
</main><script>{PAGE_JS}</script></body></html>"""


# ------------------------------------------------------------------ routes

@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok"


@app.get("/", response_class=HTMLResponse)
def index(msg: str = "", err: str = "", creds: HTTPBasicCredentials = Depends(current_user)) -> str:
    try:
        versions = model_versions(creds)
    except httpx.HTTPError as e:
        versions, err = [], err or f"Không đọc được MLflow registry: {e}"
    metrics = {mv["version"]: benchmark_metrics(mv["tags"]["benchmark.run_id"], creds)
               for mv in versions if mv["tags"].get("benchmark.run_id")}
    return render(creds.username, versions, serving_now(), collect_runs(), metrics, github_token() is not None, msg, err)


def _trigger(workflow: str, version: int, creds: HTTPBasicCredentials, extra: dict | None = None) -> RedirectResponse:
    if version not in {mv["version"] for mv in model_versions(creds)}:
        raise HTTPException(404, f"{REGISTERED_MODEL} v{version} không có trong registry")
    inputs = {"model_name": REGISTERED_MODEL, "model_version": str(version), "requested_by": f"portal:{creds.username}", **(extra or {})}
    try:
        dispatch(workflow, inputs)
    except HTTPException as e:
        return RedirectResponse("./?" + urlencode({"err": e.detail}), status_code=303)
    msg = f"{WF_LABEL[workflow]} v{version} đã được gửi tới GitHub Actions. Tiến độ hiện ở khung bên phải sau vài giây."
    return RedirectResponse("./?" + urlencode({"msg": msg}), status_code=303)


@app.post("/actions/release", dependencies=[Depends(same_origin)])
def release(version: int = Form(...), creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _trigger("release", version, creds)


@app.post("/actions/benchmark", dependencies=[Depends(same_origin)])
def benchmark(version: int = Form(...), keep_serving: str = Form("false"),
              creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _trigger("benchmark", version, creds, {"keep_serving": "true" if keep_serving == "true" else "false"})
