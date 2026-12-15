"""Model Portal: pick a Model version from the MLflow registry and trigger a release or a benchmark.

Architecture box "Model Portal (FastAPI): pick version, trigger a release". The portal holds no
state of its own:

- Login = an MLflow account (HTTP Basic, checked against MLflow); registry reads use the caller's
  own credentials, so MLflow permissions apply as they do in the MLflow UI.
- "Serving now" = the Triton Deployment in namespace `serving` (in-cluster ServiceAccount, read-only).
- Release / Benchmark = GitHub Actions workflow_dispatch (release.yml / benchmark.yml) with a
  fine-grained token (Actions: read and write on this repo only), mounted from Secret portal-github.
  Without that Secret the portal is read-only.

The page is made for demos: serving status, progress against the five variant groups of the Charter,
the pipeline, live progress of running workflows (the page reloads itself while something runs), one
card per Model version with its benchmark numbers (placeholders flagged and last), a comparison against
the newest benchmarked baseline FP32, and charts drawn from the benchmark runs in MLflow (experiment
"benchmark"): accuracy vs throughput, throughput and p95 latency vs concurrency.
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
    "box": '<path d="M21 8 12 3 3 8l9 5 9-5Z"/><path d="M3 8v8l9 5 9-5V8"/><path d="M12 13v8"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5 9-5Z"/><path d="m3 13 9 5 9-5"/>',
    "gauge": '<path d="M4.9 19a9 9 0 1 1 14.2 0"/><path d="m12 14 4-5"/>',
    "pulse": '<path d="M3 12h4l3 8 4-16 3 8h4"/>',
    "play": '<path d="M7 4.5v15l12-7.5-12-7.5Z"/>',
    "check": '<path d="m5 12 5 5 9-10"/>',
    "x": '<path d="M6 6l12 12M18 6 6 18"/>',
    "ext": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
    "moon": '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z"/>',
    "sun": ('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2'
            'M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    "github": ('<path d="M9 19c-4 1.5-4-2-6-2.5M15 21v-3.5c0-1 .1-1.4-.5-2 2.8-.3 5.5-1.4 5.5-6a4.6 4.6 0 0 0-1.3-3.2 '
               '4.2 4.2 0 0 0-.1-3.2s-1.1-.3-3.5 1.3a12 12 0 0 0-6.2 0C6.5 2.8 5.4 3.1 5.4 3.1a4.2 4.2 0 0 0-.1 3.2A4.6 '
               '4.6 0 0 0 4 9.5c0 4.6 2.7 5.7 5.5 6-.6.6-.6 1.2-.5 2V21"/>'),
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "zap": '<path d="M13 3 4 14h7l-1 7 9-11h-7l1-7Z"/>',
    "grid": ('<rect x="4" y="4" width="6" height="6" rx="1"/><rect x="14" y="4" width="6" height="6" rx="1"/>'
             '<rect x="4" y="14" width="6" height="6" rx="1"/><rect x="14" y="14" width="6" height="6" rx="1"/>'),
    "share": '<circle cx="6.5" cy="7" r="3"/><circle cx="17.5" cy="17" r="2.5"/><path d="m9 9.5 6.4 5.6"/>',
    "scissors": ('<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M20 4 8.1 15.9M14.5 14.5 20 20'
                 'M8.1 8.1 12 12"/>'),
}
FILLED_ICONS = {"play"}
# Brand mark: a planet and its orbit (Apollo).
MARK = ('<svg viewBox="0 0 32 32" aria-hidden="true"><circle cx="16" cy="16" r="6" fill="currentColor"/>'
        '<ellipse cx="16" cy="16" rx="13.5" ry="5.5" fill="none" stroke="currentColor" stroke-width="2" '
        'transform="rotate(-25 16 16)" opacity=".6"/></svg>')


def icon(name: str) -> str:
    cls = "ic f" if name in FILLED_ICONS else "ic"
    return f'<svg class="{cls} i-{name}" viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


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


def prec_chip(precision: str) -> str:
    if not precision:
        return ""
    cls = {"FP32": "p-fp32", "FP16": "p-fp16", "INT8": "p-int8"}.get(precision.upper(), "p-other")
    return f'<span class="chip {cls}">{esc(precision)}</span>'


def variant_chip(tags: dict) -> str:
    v = variant_of(tags)
    return f'<span class="chip{" ph" if v == "placeholder" else ""}">{esc(v)}</span>' if v else ""


def stat(label: str, value: str, unit: str, cls: str = "stat") -> str:
    small = f"<small>{esc(unit)}</small>" if unit and value != "–" else ""
    return f'<div class="{cls}"><div class="k">{esc(label)}</div><div class="v">{esc(value)}{small}</div></div>'


def short_label(mv: dict) -> str:
    t = mv["tags"]
    return " · ".join(x for x in (f"v{mv['version']}", precision_of(t), variant_of(t)) if x)


def run_title(d: dict) -> str:
    return f'{WF_LABEL.get(d["workflow"], d["workflow"])} v{d["version"]}' if d["version"] is not None else d["title"]


def who(d: dict) -> str:
    by = d.get("by") or ""
    if by.startswith("portal:"):
        return f'{icon("user")}{esc(by[len("portal:"):])} qua Portal'
    return f'{icon("github")}{esc(by)} qua GitHub' if by else ""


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


STAGES = (
    ("box", "Đăng ký", "Model version (ONNX + meta.yaml) vào MLflow Registry"),
    ("chip", "Release", "Build TensorRT engine trên GPU L4, image lên ECR"),
    ("layers", "Deploy", "GitOps → Argo CD → NVIDIA Triton"),
    ("gauge", "Benchmark", "Smoke test + Perf Analyzer, kết quả vào MLflow"),
    ("pulse", "Theo dõi", "Grafana: throughput, latency, GPU"),
)


def pipeline(stage: int) -> str:
    out = []
    for i, (ic, name, desc) in enumerate(STAGES, 1):
        cls = "now" if i == stage else ("done" if stage and i < stage else "")
        attr = f' class="{cls}"' if cls else ""
        mark = icon("check") if cls == "done" else icon(ic)
        out.append(f'<li{attr}><span class="st-dot">{mark}</span><div class="st-n"><span class="st-i">{i}</span>{name}</div>'
                   f'<div class="st-d">{desc}</div></li>')
    return "".join(out)


# The five groups of variants the Charter (§3) asks for: icon, name, what it is, match(variant, precision).
PLAN = (
    ("box", "Baseline FP32", "ResNet-18 train từ đầu, ONNX FP32", lambda v, p: v == "baseline" and p == "FP32"),
    ("zap", "TensorRT FP16", "Baseline, engine build ở FP16", lambda v, p: v == "baseline" and p == "FP16"),
    ("grid", "PTQ INT8", "Baseline + calibration từ ảnh train", lambda v, p: v == "baseline" and p == "INT8"),
    ("share", "Knowledge distillation", "Student học từ teacher", lambda v, p: v.startswith(("distil", "kd"))),
    ("scissors", "Structured pruning", "Kiến trúc nhỏ hơn, đã fine-tune", lambda v, p: v.startswith("prun")),
)


def plan_progress(versions: list[dict]) -> str:
    tiles, n_bench, n_reg = [], 0, 0
    for ic, name, desc, match in PLAN:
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
        link = f'<a href="#mv-{ref["version"]}">v{ref["version"]}</a>' if ref else ""
        tiles.append(f'<div class="plan {state}"><div class="plan-ic">{icon(ic)}</div><div class="plan-n">{name}</div>'
                     f'<div class="plan-d">{desc}</div><div class="plan-s"><span class="badge {state}">{label}</span>{link}</div></div>')
    total = len(PLAN)
    meter = (f'<div class="meter" role="img" aria-label="{n_bench}/{total} đã benchmark, {n_reg}/{total} đã đăng ký">'
             f'<span class="ok" style="width:{n_bench / total * 100:.0f}%"></span>'
             f'<span class="reg" style="width:{(n_reg - n_bench) / total * 100:.0f}%"></span></div>')
    return (f'<section><div class="sec-head"><h2>Tiến độ theo kế hoạch</h2><p>Các nhóm variant bắt buộc (Charter §3) · '
            f'<b>{n_bench}/{total}</b> đã benchmark · <b>{n_reg}/{total}</b> đã đăng ký</p></div>'
            f'{meter}<div class="plans">{"".join(tiles)}</div></section>')


def serving_card(serving: dict, versions: list[dict]) -> str:
    head = f'<div class="card-k">{icon("chip")}Triton đang phục vụ</div>'
    if "error" in serving:
        return (f'<div class="card serve off"><div class="serve-top">{head}</div><div class="serve-id">–</div>'
                f'<p class="serve-note">{esc(serving["error"])}</p></div>')
    tag, replicas, ready = serving.get("tag", ""), serving.get("replicas", 0), serving.get("ready", 0)
    mv = next((m for m in versions if m["tags"].get("model_version_id") == tag), None)
    t = mv["tags"] if mv else {}
    if ready:
        state, label, note = "on", "Đang phục vụ", "Trên GPU NVIDIA L4 · endpoint trong cluster: triton.serving:8000"
    elif replicas:
        state, label, note = "starting", "Đang khởi động", "Đang bật node GPU L4 và tải image Triton (khoảng 5–10 phút)."
    else:
        state, label, note = "off", "Đang tắt", ("Replicas 0: đã trả GPU nên không tốn tiền. Benchmark bật lại GPU, "
                                                 "chọn “Giữ Triton chạy” để Triton chạy tiếp sau khi đo.")
    chips = (f'<div class="chips"><a class="chip" href="#mv-{mv["version"]}">v{mv["version"]}</a>'
             f'{prec_chip(precision_of(t))}{variant_chip(t)}</div>') if mv else ""
    stats = (stat("Top-1 offline", pct(t.get("offline_top1_accuracy")), "%")
             + stat("Throughput tối đa", thousands(t.get("benchmark.max_images_per_s")), "ảnh/s")
             + stat("Latency p95 · c1 b1", fixed(t.get("benchmark.p95_ms_c1_b1")), "ms"))
    return (f'<div class="card serve {state}"><div class="serve-top">{head}<span class="pill">{ready}/{replicas} pod sẵn sàng</span></div>'
            f'<div class="serve-state"><span class="dot {state}"></span>{label}</div>'
            f'<div class="serve-id">{esc(tag)}</div>{chips}<p class="serve-note">{esc(note)}</p>'
            f'<div class="stats">{stats}</div></div>')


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
            f'<span class="wf {esc(d["workflow"])}">{esc(d["workflow"])}</span></div>'
            f'<div class="job-sub">{who(d)} · bắt đầu {esc(when(d["started"]))} · đã chạy {esc(duration(d["started"]))}</div>'
            f'{body}<a class="job-link" href="{esc(d["url"])}">Xem log trên GitHub Actions {icon("ext")}</a></div>')


def status_text(d: dict) -> str:
    c = d["conclusion"]
    if c == "success":
        return '<span class="ok">thành công</span>'
    if c in ("failure", "timed_out"):
        return '<span class="bad">lỗi</span>'
    return esc({"cancelled": "đã huỷ"}.get(c, c or d["status"]))


def activity_card(active: list[dict], runs: list[dict], pending: bool, refresh: int) -> str:
    note = f'<span class="countdown" id="countdown">Tự cập nhật sau {refresh} giây</span>' if refresh else ""
    head = f'<div class="card-k">{icon("pulse")}{"Đang chạy" if active else "Hoạt động"}{note}</div>'
    if active:
        return f'<div class="card act">{head}{"".join(job_block(d) for d in active)}</div>'
    if pending:
        body = '<div class="idle"><span class="spin"></span>Đang chờ GitHub Actions nhận yêu cầu…</div>'
    else:
        body = (f'<div class="idle"><span class="idle-ic">{icon("check")}</span>Không có tác vụ nào đang chạy</div>'
                '<p class="hint">Chọn một version bên dưới: <b>Release</b> để deploy lên Triton, '
                '<b>Benchmark</b> để đo hiệu năng trên GPU L4.</p>')
    if runs:
        d = runs[0]
        body += (f'<div class="last"><span class="muted">Lần chạy gần nhất</span><a href="{esc(d["url"])}">{esc(run_title(d))}</a>'
                 f'<span>{status_text(d)} · {esc(ago(d["created"]))}</span></div>')
    return f'<div class="card act">{head}{body}</div>'


def version_card(mv: dict, serving: dict, busy: dict | None, can_trigger: bool, queue: bool) -> str:
    t, v = mv["tags"], mv["version"]
    mvid = t.get("model_version_id") or f"{REGISTERED_MODEL} v{v}"
    ph = is_placeholder(mv)
    pinned = bool(t.get("model_version_id")) and serving.get("tag") == t.get("model_version_id")
    chips = prec_chip(precision_of(t)) + variant_chip(t)
    if pinned and serving.get("ready"):
        chips += '<span class="chip live"><span class="dot on"></span>Đang phục vụ</span>'
    elif pinned:
        chips += '<span class="chip">Gắn với Triton (đang tắt)</span>'
    if busy:
        chips += f'<span class="chip busy"><span class="spin sm"></span>Đang {esc(WF_LABEL.get(busy["workflow"], busy["workflow"]).lower())}</span>'

    tiles = stat("Top-1 offline", pct(t.get("offline_top1_accuracy")), "%", "tile")
    if benchmarked(mv):
        tiles += (stat("Throughput tối đa", thousands(t.get("benchmark.max_images_per_s")), "ảnh/s", "tile")
                  + stat("Latency p95 · c1 b1", fixed(t.get("benchmark.p95_ms_c1_b1")), "ms", "tile")
                  + stat("VRAM đỉnh", thousands(t.get("benchmark.gpu_vram_peak_mib")), "MiB", "tile"))
    else:
        tiles += '<div class="nobench">Chưa benchmark. Bấm <b>Benchmark</b> để đo throughput và latency trên GPU L4.</div>'
    note = (f'<div class="ph-note">{icon("info")}<span>Placeholder: chỉ để thử pipeline, không đưa vào report '
            'và không dùng để so sánh.</span></div>') if ph else ""

    meta = [f"Đăng ký {esc(when(mv['created']))}"]
    if t.get("benchmark.at"):
        meta.append(f"Benchmark {esc(when(t['benchmark.at']))}")
    smoke, top1 = num(t.get("benchmark.smoke_top1")), num(t.get("offline_top1_accuracy"))
    if smoke is not None and top1 is not None:
        delta = abs(smoke - top1) * 100
        if delta <= 0.5:
            meta.append(f'<span class="ok">{icon("check")} Triton khớp offline (Δ {delta:.2f} pp)</span>')
        else:
            meta.append(f'<span class="bad">{icon("x")} Triton lệch offline {delta:.2f} pp</span>')
    meta.append(f'<a href="{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}/versions/{v}">MLflow {icon("ext")}</a>')

    disabled = "" if can_trigger else ' disabled title="Chưa cấu hình GitHub token"'
    queued = "\n\nĐang có tác vụ khác chạy: yêu cầu này sẽ xếp hàng và chạy sau." if queue else ""
    release_q = (f"Release v{v} ({mvid})?\n\nBuild TensorRT engine trên GPU L4, đẩy image lên ECR rồi Argo CD deploy "
                 f"lên Triton (khoảng 10–30 phút).{queued}")
    bench_q = (f"Benchmark v{v} ({mvid})?\n\nBật Triton trên GPU L4, chạy smoke test và Perf Analyzer (12 cấu hình × 3 lần đo): "
               f"khoảng 30–45 phút, tốn khoảng $1 tiền GPU. Xong tự tắt GPU, trừ khi chọn “Giữ Triton chạy”.{queued}")
    kind = ' data-kind="placeholder"' if ph else ""
    return (f'<article class="mv{" serving" if pinned else ""}" id="mv-{v}" data-version="{v}"{kind}>'
            f'<div class="mv-head"><div class="mv-v">v{v}</div><div class="mv-title"><div class="mv-id">{esc(mvid)}</div>'
            f'<div class="chips">{chips}</div></div></div>{note}<div class="tiles">{tiles}</div>'
            f'<div class="mv-meta">{"".join(f"<span>{m}</span>" for m in meta)}</div>'
            f'<div class="mv-act"><div class="btns">'
            f'<form method="post" action="actions/release" data-confirm="{esc(release_q)}"><input type="hidden" name="version" value="{v}">'
            f'<button class="btn primary"{disabled}>{icon("play")}<span>Release</span></button></form>'
            f'<form method="post" action="actions/benchmark" id="bench-{v}" data-confirm="{esc(bench_q)}"><input type="hidden" name="version" value="{v}">'
            f'<button class="btn"{disabled}>{icon("gauge")}<span>Benchmark</span></button></form></div>'
            f'<label class="keep"><input type="checkbox" name="keep_serving" value="true" form="bench-{v}">'
            f'Giữ Triton chạy sau benchmark (để demo gọi thử)</label>'
            f'</div></article>')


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
    rows = ['<div class="cmp-row head"><div>Version</div><div>Top-1 offline</div><div class="r">Δ Top-1</div>'
            '<div>Throughput tối đa (ảnh/s)</div><div class="r">So với baseline</div><div class="r">p95 c1·b1</div>'
            '<div class="r">VRAM đỉnh</div></div>']
    for mv in rows_src:
        t, ph = mv["tags"], is_placeholder(mv)
        top1, tp = num(t.get("offline_top1_accuracy")), num(t.get("benchmark.max_images_per_s"))
        p95, vram = num(t.get("benchmark.p95_ms_c1_b1")), num(t.get("benchmark.gpu_vram_peak_mib"))
        acc = (f'<div class="bar acc"><span style="width:{top1 * 100:.1f}%"></span></div><div class="cmp-v">{top1 * 100:.2f}%</div>'
               if top1 is not None else '<div class="bar acc"></div><div class="cmp-v muted">–</div>')
        thr = (f'<div class="bar"><span style="width:{tp / max_tp * 100:.1f}%"></span></div><div class="cmp-v">{tp:,.0f}</div>'
               if tp else '<div class="bar"></div><div class="cmp-v muted">chưa đo</div>')
        if mv is base:
            delta = speed = '<span class="ref">mốc so sánh</span>'
        elif ph or not base:
            delta = speed = '<span class="muted">–</span>'
        else:
            if top1 is not None and b_top1 is not None:
                d = (top1 - b_top1) * 100
                delta = f'<span class="delta {"up" if d >= 0 else "flat" if d > -1 else "down"}">{d:+.2f} pp</span>'
            else:
                delta = '<span class="muted">–</span>'
            speed = f'<span class="speed">×{tp / b_tp:.2f}</span>' if tp and b_tp else '<span class="muted">–</span>'
        rows.append(f'<div class="cmp-row{" ph" if ph else ""}"><div class="cmp-l"><b>v{mv["version"]}</b>'
                    f'{prec_chip(precision_of(t))}{variant_chip(t)}</div>'
                    f'<div class="cmp-b" data-l="Top-1 offline">{acc}</div><div class="r" data-l="Δ Top-1">{delta}</div>'
                    f'<div class="cmp-b" data-l="Throughput tối đa">{thr}</div><div class="r" data-l="So với baseline">{speed}</div>'
                    f'<div class="r num" data-l="p95 c1·b1">{f"{p95:.2f} ms" if p95 is not None else "–"}</div>'
                    f'<div class="r num" data-l="VRAM đỉnh">{f"{vram:,.0f} MiB" if vram is not None else "–"}</div></div>')
    hint = (f"Δ và × tính so với baseline FP32 v{base['version']}" if base else "Chưa có baseline FP32 đã benchmark để so sánh")
    return (f'<section><div class="sec-head"><h2>So sánh các version</h2><p>{hint} · placeholder không so sánh</p></div>'
            f'<div class="card flush cmp">{"".join(rows)}</div></section>')


PALETTE = ("#0d9488", "#6366f1", "#d97706", "#e11d48", "#0284c7", "#9333ea")
PLACEHOLDER_COLOR = "#94a3b8"


def series_colors(versions: list[dict]) -> dict[int, str]:
    """One stable colour per version across all charts; placeholders are grey."""
    colors, i = {}, 0
    for mv in sorted(versions, key=lambda m: m["version"]):
        if is_placeholder(mv):
            colors[mv["version"]] = PLACEHOLDER_COLOR
        else:
            colors[mv["version"]] = PALETTE[i % len(PALETTE)]
            i += 1
    return colors


def line_chart(title: str, subtitle: str, series: list[tuple[str, str, list[tuple[int, float]], bool]], tick, value) -> str:
    """Inline SVG line chart over the concurrency axis (log2), one line per Model version (dashed = placeholder)."""
    values = [v for _, _, pts, _ in series for _, v in pts]
    if not values:
        return ""
    w, h, left, right, top, bottom = 600, 280, 56, 18, 16, 46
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
                     f'<text class="yl" x="{left - 10}" y="{y(val) + 4:.1f}">{esc(tick(val))}</text>')
    for c in CONCURRENCY:
        parts.append(f'<text class="xl" x="{x(c):.1f}" y="{h - bottom + 20}">{c}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 6}">Số request đồng thời (concurrency)</text>')
    for label, color, pts, dashed in series:
        if not pts:
            continue
        points = " ".join(f"{x(c):.1f},{y(v):.1f}" for c, v in pts)
        if not dashed:
            area = f"M{x(pts[0][0]):.1f},{y(0):.1f} L{points.replace(' ', ' L')} L{x(pts[-1][0]):.1f},{y(0):.1f} Z"
            parts.append(f'<path class="area" d="{area}" style="fill:{color}"/>')
        parts.append(f'<polyline class="ln{" dash" if dashed else ""}" points="{points}" style="stroke:{color}"/>')
        for c, v in pts:
            parts.append(f'<circle class="pt" cx="{x(c):.1f}" cy="{y(v):.1f}" r="4" style="fill:{color}">'
                         f'<title>{esc(label)} · concurrency {c}: {esc(value(v))}</title></circle>')
    legend = "".join(f'<span><i class="{"dash" if dashed else ""}" style="--c:{color}"></i>{esc(label)}</span>'
                     for label, color, pts, dashed in series if pts)
    return (f'<figure class="chart"><figcaption><b>{esc(title)}</b><span>{esc(subtitle)}</span></figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">{"".join(parts)}</svg>'
            f'<div class="legend">{legend}</div></figure>')


def tradeoff_svg(pts: list[tuple[dict, float, float]], colors: dict[int, str], w: int, h: int, cls: str) -> str:
    left, right, top, bottom = 60, 30, 18, 48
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
                     f'<text class="yl" x="{left - 10}" y="{y(val) + 4:.1f}">{val:.0f}%</text>')
        xv = xmax * i / 4
        parts.append(f'<text class="xl" x="{x(xv):.1f}" y="{h - bottom + 20}">{esc(short_k(xv))}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 6}">Throughput tối đa (ảnh/s)</text>')
    for mv, a, tp in sorted(pts, key=lambda p: p[0]["version"]):
        cx, cy, color, ph = x(tp), y(a), colors.get(mv["version"], PALETTE[0]), is_placeholder(mv)
        anchor, dx = ("end", -14) if cx > w * 0.62 else ("start", 14)
        parts.append(f'<circle class="dot-pt{" ph" if ph else ""}" cx="{cx:.1f}" cy="{cy:.1f}" r="{8 if w >= 1000 else 10}" style="--c:{color}">'
                     f'<title>{esc(short_label(mv))}: Top-1 {a:.2f}% · {tp:,.0f} ảnh/s</title></circle>'
                     f'<text class="pl{" ph" if ph else ""}" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}">'
                     f'{esc(short_label(mv))}</text>')
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="Độ chính xác so với tốc độ">'
            f'{"".join(parts)}</svg>')


def tradeoff_chart(versions: list[dict], colors: dict[int, str]) -> str:
    """Accuracy vs maximum throughput, one point per benchmarked version: the compression trade-off."""
    pts = [(mv, num(mv["tags"].get("offline_top1_accuracy")), num(mv["tags"].get("benchmark.max_images_per_s")))
           for mv in versions]
    pts = [(mv, a * 100, tp) for mv, a, tp in pts if a is not None and tp]
    if not pts:
        return ""
    return (f'<figure class="chart"><figcaption><b>Độ chính xác so với tốc độ</b><span>mỗi điểm là một version · '
            f'càng lên trên, sang phải càng tốt ↗</span></figcaption>'
            f'{tradeoff_svg(pts, colors, 1000, 300, "only-wide")}{tradeoff_svg(pts, colors, 600, 400, "only-narrow")}</figure>')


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
    a = line_chart("Throughput", "ảnh/giây · batch 8 · càng cao càng tốt", throughput, short_k, lambda v: f"{v:,.0f} ảnh/s")
    b = line_chart("Latency p95", "mili-giây · batch 1 · càng thấp càng tốt", latency, lambda v: f"{v:.3g}", lambda v: f"{v:.2f} ms")
    cells = (f'<div class="card wide">{trade}</div>' if trade else "") + "".join(f'<div class="card">{c}</div>' for c in (a, b) if c)
    return (f'<section><div class="sec-head"><h2>Kết quả benchmark</h2><p>Perf Analyzer trên GPU NVIDIA L4 · mỗi điểm là '
            f'trung bình 3 lần đo · rê chuột lên điểm để xem số · nét đứt là placeholder</p></div>'
            f'<div class="charts">{cells}</div></section>')


def timeline(runs: list[dict]) -> str:
    if not runs:
        return '<li class="empty">Chưa có lần chạy nào.</li>'
    items = []
    for d in runs[:8]:
        if d["status"] in ACTIVE_STATUSES:
            st, mark = "run", '<span class="spin sm"></span>'
            label = "Đang chạy" if d["status"] == "in_progress" else "Đang xếp hàng"
            dur = "đã chạy " + duration(d["started"])
        else:
            c = d["conclusion"]
            st = "ok" if c == "success" else ("muted" if c in ("cancelled", "skipped") else "bad")
            mark = icon("check") if st == "ok" else icon("x")
            label = {"success": "Thành công", "failure": "Lỗi", "cancelled": "Đã huỷ", "skipped": "Bỏ qua",
                     "timed_out": "Quá giờ"}.get(c, c or d["status"])
            dur = duration(d["started"], d["updated"])
        sub = " · ".join(x for x in (who(d), esc(when(d["created"])), esc(ago(d["created"])), esc(dur)) if x)
        items.append(f'<li class="{st}"><span class="tl-ic">{mark}</span><div class="tl-main">'
                     f'<a href="{esc(d["url"])}">{esc(run_title(d))}</a><span class="wf {esc(d["workflow"])}">{esc(d["workflow"])}</span>'
                     f'<div class="tl-sub">{sub}</div></div><span class="tl-st {st}">{esc(label)}</span></li>')
    return "".join(items)


LIGHT_VARS = ("--bg:#f4f5f7;--surface:#fff;--surface-2:#f8f9fa;--fg:#0d1117;--muted:#5c6573;--faint:#9aa3af;"
              "--line:#e3e6ea;--line-2:#eceef1;--accent:#0f766e;--accent-fg:#fff;--accent-ink:#0f766e;--accent-soft:#e1f3ef;"
              "--ok:#15803d;--ok-soft:#e5f4e9;--warn:#b45309;--warn-soft:#fbf0de;--bad:#dc2626;--bad-soft:#fdecec;"
              "--shadow:0 1px 2px rgba(13,17,23,.04),0 6px 18px rgba(13,17,23,.04);--moon:inline;--sun:none;color-scheme:light")
DARK_VARS = ("--bg:#0b0e13;--surface:#12161d;--surface-2:#171c24;--fg:#e8ecf1;--muted:#98a2b3;--faint:#5f6b7c;"
             "--line:#252c37;--line-2:#1c222b;--accent:#2dd4bf;--accent-fg:#042521;--accent-ink:#5eead4;--accent-soft:#0e2a27;"
             "--ok:#4ade80;--ok-soft:#10261a;--warn:#fbbf24;--warn-soft:#2a2110;--bad:#f87171;--bad-soft:#2c1517;"
             "--shadow:0 1px 2px rgba(0,0,0,.3);--moon:none;--sun:inline;color-scheme:dark")
MONO = '"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'
CSS = (
    ":root{" + LIGHT_VARS + "}"
    "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){" + DARK_VARS + "}}"
    ":root[data-theme=dark]{" + DARK_VARS + "}"
    """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 "Be Vietnam Pro",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
a{color:var(--accent-ink);text-decoration:none}a:hover{text-decoration:underline}
code{font:12.5px MONO;background:var(--surface-2);border:1px solid var(--line);border-radius:6px;padding:1px 6px}
b{font-weight:650}
.ic{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;flex:none}
.ic.f{fill:currentColor;stroke:none}
.ok{color:var(--ok)}.bad{color:var(--bad)}.muted{color:var(--muted)}
.wrap{max-width:1200px;margin:0 auto;padding-left:24px;padding-right:24px}

.top{position:sticky;top:0;z-index:10;background:color-mix(in srgb,var(--bg) 84%,transparent);backdrop-filter:saturate(1.3) blur(14px);-webkit-backdrop-filter:saturate(1.3) blur(14px);border-bottom:1px solid var(--line)}
.top-in{display:flex;align-items:center;gap:8px 16px;flex-wrap:wrap;min-height:62px;padding-top:9px;padding-bottom:9px}
.brand{display:flex;align-items:center;gap:11px;margin-right:auto;min-width:0}
.mark{width:36px;height:36px;border-radius:10px;display:grid;place-items:center;background:#0d1117;color:#5eead4;box-shadow:inset 0 0 0 1px rgba(255,255,255,.08);flex:none}
.mark svg{width:24px;height:24px}
.name{font-weight:700;font-size:16px;letter-spacing:-.015em;line-height:1.25}
.name span{color:var(--muted);font-weight:500}
.sub{font-size:12.5px;color:var(--muted);line-height:1.3}
.links{display:flex;flex-wrap:wrap;gap:2px}
.links a{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border-radius:8px;color:var(--muted);font-size:13.5px;font-weight:500;white-space:nowrap}
.links a:hover{background:var(--surface);color:var(--fg);text-decoration:none}
.links .ic{width:16px;height:16px}
.who{display:flex;align-items:center;gap:8px}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:500;padding:4px 10px;border-radius:99px;border:1px solid var(--line);background:var(--surface);color:var(--fg);white-space:nowrap}
.pill .ic{width:14px;height:14px;color:var(--muted)}
.icon-btn{border:1px solid var(--line);background:var(--surface);color:var(--fg);width:34px;height:34px;border-radius:9px;display:grid;place-items:center;cursor:pointer;padding:0}
.icon-btn:hover{background:var(--surface-2)}.icon-btn .ic{width:17px;height:17px}
.i-moon{display:var(--moon)}.i-sun{display:var(--sun)}

main{padding-top:28px;padding-bottom:56px}
section{margin-top:40px}
.sec-head{display:flex;align-items:baseline;justify-content:space-between;gap:4px 16px;flex-wrap:wrap;margin-bottom:14px}
h2{font-size:18px;font-weight:700;margin:0;letter-spacing:-.015em}
.sec-head p{margin:0;color:var(--muted);font-size:13.5px}
.sec-head p b{color:var(--fg)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:20px 22px;box-shadow:var(--shadow);min-width:0}
.card.flush{padding:2px 22px}
.card-k{display:flex;align-items:center;gap:8px;font-size:12px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.card-k .ic{width:16px;height:16px}

.hero{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:16px;margin-top:0}
.serve{position:relative;overflow:hidden;--state:var(--faint)}
.serve::before{content:"";position:absolute;inset:0 auto 0 0;width:4px;background:var(--state)}
.serve.on{--state:var(--ok);background:linear-gradient(180deg,color-mix(in srgb,var(--ok) 6%,var(--surface)),var(--surface) 45%)}
.serve.starting{--state:var(--warn);background:linear-gradient(180deg,color-mix(in srgb,var(--warn) 6%,var(--surface)),var(--surface) 45%)}
.serve-top{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.serve-state{display:flex;align-items:center;gap:9px;margin-top:18px;font-weight:650;font-size:14.5px;color:var(--state)}
.serve.off .serve-state{color:var(--muted)}
.serve-id{font:600 28px/1.2 MONO;letter-spacing:-.035em;margin:6px 0 12px;word-break:break-all}
.serve-note{color:var(--muted);font-size:13.5px;margin:12px 0 0;max-width:62ch}
.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;margin-top:20px;background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.stat{background:var(--surface-2);padding:12px 14px;min-width:0}
.stat .k,.tile .k{font-size:12px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.stat .v,.tile .v{font-size:22px;font-weight:700;letter-spacing:-.025em;font-variant-numeric:tabular-nums;white-space:nowrap;line-height:1.3}
.stat .v small,.tile .v small{font-size:12px;font-weight:500;color:var(--muted);margin-left:4px;letter-spacing:0}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;background:var(--faint);flex:none}
.dot.on{background:var(--ok);animation:pulse 2s infinite}
.dot.starting{background:var(--warn);animation:pulse-warn 1.4s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--ok) 55%,transparent)}70%,100%{box-shadow:0 0 0 8px transparent}}
@keyframes pulse-warn{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--warn) 55%,transparent)}70%,100%{box-shadow:0 0 0 8px transparent}}
.spin{width:16px;height:16px;border-radius:50%;border:2.5px solid color-mix(in srgb,var(--accent) 22%,transparent);border-top-color:var(--accent);display:inline-block;animation:spin .8s linear infinite;flex:none}
.spin.sm{width:12px;height:12px;border-width:2px}
@keyframes spin{to{transform:rotate(360deg)}}

.act{display:flex;flex-direction:column}
.countdown{margin-left:auto;font-weight:500;letter-spacing:0;text-transform:none;font-size:12px}
.idle{display:flex;align-items:center;gap:10px;margin-top:18px;font-weight:650;font-size:16px}
.idle-ic{width:28px;height:28px;border-radius:50%;display:grid;place-items:center;background:var(--ok-soft);color:var(--ok)}
.idle-ic .ic{width:16px;height:16px;stroke-width:2.6}
.hint{color:var(--muted);font-size:13.5px;margin:10px 0 0}
.last{display:flex;flex-wrap:wrap;gap:2px 8px;align-items:baseline;margin-top:auto;padding-top:14px;border-top:1px solid var(--line);font-size:13px}
.act .last{margin-top:18px}
.last a{font-weight:600}
.job{border:1px solid var(--line);background:var(--surface-2);border-radius:12px;padding:14px 16px;margin-top:14px}
.job-top{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.job-top b{font-size:15.5px}
.job-sub{font-size:12.5px;color:var(--muted);margin:4px 0 12px}
.job-sub .ic,.tl-sub .ic{width:13px;height:13px;vertical-align:-2px;margin-right:3px}
.bar{height:6px;border-radius:99px;background:var(--line-2);overflow:hidden}
.bar>span{display:block;height:100%;border-radius:99px;background:var(--accent)}
.checklist{list-style:none;margin:12px 0 0;padding:0;display:grid;gap:8px}
.checklist li{display:flex;align-items:center;gap:9px;font-size:13.5px;color:var(--muted)}
.checklist li.done{color:var(--fg)}.checklist li.now{color:var(--fg);font-weight:600}
.ck{width:20px;height:20px;border-radius:50%;display:grid;place-items:center;border:1.5px solid var(--line);flex:none;background:var(--surface)}
li.done .ck{background:var(--ok);border-color:var(--ok);color:#fff}li.done .ck .ic{width:12px;height:12px;stroke-width:3.2}
li.now .ck{border-color:color-mix(in srgb,var(--accent) 45%,transparent)}
.queued{display:flex;gap:8px;align-items:center;font-size:13.5px;color:var(--muted)}
.job-link{display:inline-flex;align-items:center;gap:5px;margin-top:12px;font-size:13px;font-weight:600}.job-link .ic{width:14px;height:14px}

.steps-card{padding:22px 22px 18px}
.steps{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(5,minmax(0,1fr))}
.steps li{position:relative;padding-right:16px;min-width:0}
.steps li::after{content:"";position:absolute;top:17px;left:46px;right:10px;height:2px;border-radius:2px;background:var(--line)}
.steps li:last-child::after{display:none}
.steps li.done::after{background:var(--ok)}
.st-dot{position:relative;z-index:1;width:36px;height:36px;border-radius:50%;display:grid;place-items:center;background:var(--surface);border:1.5px solid var(--line);color:var(--muted)}
.st-dot .ic{width:17px;height:17px}
.steps li.done .st-dot{background:var(--ok);border-color:var(--ok);color:#fff}
.steps li.done .st-dot .ic{stroke-width:3}
.steps li.now .st-dot{background:var(--accent);border-color:var(--accent);color:var(--accent-fg);animation:glow 1.6s ease-in-out infinite}
@keyframes glow{0%,100%{box-shadow:0 0 0 0 color-mix(in srgb,var(--accent) 30%,transparent)}50%{box-shadow:0 0 0 7px color-mix(in srgb,var(--accent) 12%,transparent)}}
.st-n{font-weight:650;font-size:14px;margin-top:10px;display:flex;align-items:baseline;gap:6px}
.st-i{font:600 11.5px MONO;color:var(--faint)}
.st-d{font-size:12.5px;color:var(--muted);line-height:1.45;margin-top:2px}

.meter{display:flex;height:8px;border-radius:99px;background:var(--line-2);overflow:hidden;margin:0 0 14px}
.meter span{display:block;height:100%}.meter .ok{background:var(--ok)}.meter .reg{background:var(--warn)}
.plans{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}
.plan{display:flex;flex-direction:column;gap:2px;background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:14px;box-shadow:var(--shadow);min-width:0}
.plan.todo{background:transparent;border-style:dashed;box-shadow:none}
.plan-ic{width:34px;height:34px;border-radius:9px;display:grid;place-items:center;background:var(--surface-2);color:var(--faint);border:1px solid var(--line);margin-bottom:10px}
.plan-ic .ic{width:17px;height:17px}
.plan.ok .plan-ic{background:var(--ok-soft);color:var(--ok);border-color:transparent}
.plan.reg .plan-ic{background:var(--warn-soft);color:var(--warn);border-color:transparent}
.plan-n{font-weight:650;font-size:14px;line-height:1.35}
.plan.todo .plan-n{color:var(--muted)}
.plan-d{font-size:12.5px;color:var(--muted);line-height:1.45}
.plan-s{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:auto;padding-top:12px;font-size:12.5px}
.plan-s a{font:600 12.5px MONO}
.badge{font-size:11.5px;font-weight:600;padding:2px 8px;border-radius:6px;background:var(--surface-2);color:var(--muted);border:1px solid var(--line)}
.badge.ok{background:var(--ok-soft);color:var(--ok);border-color:transparent}.badge.reg{background:var(--warn-soft);color:var(--warn);border-color:transparent}

.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr));gap:16px}
.mv{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:18px;box-shadow:var(--shadow);display:flex;flex-direction:column;gap:14px;min-width:0;scroll-margin-top:84px}
.mv.serving{border-color:color-mix(in srgb,var(--ok) 55%,var(--line));box-shadow:0 0 0 3px color-mix(in srgb,var(--ok) 12%,transparent),var(--shadow)}
.mv[data-kind=placeholder]{background:var(--surface-2);box-shadow:none}
.mv:target{outline:2px solid var(--accent);outline-offset:2px}
.mv-head{display:flex;gap:12px;align-items:flex-start;min-width:0}
.mv-v{font:700 15px/1 MONO;color:var(--accent-ink);background:var(--accent-soft);border-radius:9px;padding:10px;flex:none}
.mv[data-kind=placeholder] .mv-v{color:var(--muted);background:var(--line-2)}
.mv-title{min-width:0;flex:1}
.mv-id{font:600 14px/1.35 MONO;word-break:break-all;margin:1px 0 7px}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{--c:var(--muted);display:inline-flex;align-items:center;gap:6px;font-size:12px;font-weight:600;padding:2px 9px;border-radius:99px;color:var(--c);background:color-mix(in srgb,var(--c) 10%,transparent);border:1px solid color-mix(in srgb,var(--c) 22%,transparent);white-space:nowrap}
a.chip:hover{text-decoration:none;border-color:var(--c)}
.p-fp32{--c:#64748b}.p-fp16{--c:#2563eb}.p-int8{--c:#c2410c}.p-other{--c:#7c3aed}
:root[data-theme=dark] .p-fp32{--c:#94a3b8}:root[data-theme=dark] .p-fp16{--c:#60a5fa}:root[data-theme=dark] .p-int8{--c:#fb923c}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .p-fp32{--c:#94a3b8}:root:not([data-theme=light]) .p-fp16{--c:#60a5fa}:root:not([data-theme=light]) .p-int8{--c:#fb923c}}
.chip.live{--c:var(--ok)}.chip.busy{--c:var(--accent)}.chip.ph{border-style:dashed}
.ph-note{display:flex;gap:8px;align-items:flex-start;font-size:12.5px;color:var(--muted);border:1px dashed var(--line);border-radius:10px;padding:8px 10px;background:var(--surface)}
.ph-note .ic{width:15px;height:15px;margin-top:2px}
.tiles{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.tile{background:var(--surface);padding:10px 12px;min-width:0}
.mv[data-kind=placeholder] .tile{background:var(--surface-2)}
.mv[data-kind=placeholder] .tile .v{color:var(--muted)}
.nobench{grid-column:1/-1;background:var(--surface);font-size:13px;color:var(--muted);padding:10px 12px}
.mv-meta{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12.5px;color:var(--muted)}
.mv-meta .ic{width:13px;height:13px;vertical-align:-2px}
.mv-act{display:flex;flex-direction:column;gap:10px;margin-top:auto;padding-top:14px;border-top:1px solid var(--line)}
.btns{display:flex;gap:10px}.btns form{flex:1;min-width:0}.btns .btn{width:100%;justify-content:center}
form{margin:0}
.btn{font:inherit;font-weight:600;font-size:14px;display:inline-flex;align-items:center;gap:7px;padding:9px 16px;border-radius:10px;border:1px solid var(--line);background:var(--surface);color:var(--fg);cursor:pointer;transition:background .15s,border-color .15s,transform .08s}
.btn .ic{width:15px;height:15px}
.btn:hover:not(:disabled){border-color:var(--faint)}
.btn:active:not(:disabled){transform:translateY(1px)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-fg)}
.btn.primary:hover:not(:disabled){background:color-mix(in srgb,var(--accent) 88%,#000);border-color:transparent}
.btn:disabled{opacity:.45;cursor:not-allowed}.btn.sending{opacity:.7;pointer-events:none}
.btn:focus-visible,.icon-btn:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.keep{display:inline-flex;align-items:center;gap:7px;font-size:13px;color:var(--muted);cursor:pointer;user-select:none}
.keep input{width:16px;height:16px;margin:0;accent-color:var(--accent)}
.empty{color:var(--muted);padding:18px 0}

.cmp-row{display:grid;grid-template-columns:minmax(170px,1.15fr) minmax(0,1.3fr) 100px minmax(0,1.45fr) 104px 88px 92px;gap:16px;align-items:center;padding:13px 0;border-bottom:1px solid var(--line)}
.cmp-row:last-child{border-bottom:0}
.cmp-row.head{font-size:11.5px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);padding:13px 0 10px}
.cmp-row.ph{color:var(--muted)}.cmp-row.ph .bar>span{background:var(--faint)}
.cmp-row .r{text-align:right}
.cmp-l{display:flex;align-items:center;gap:6px;flex-wrap:wrap}.cmp-l b{font:700 14px MONO;margin-right:2px}
.cmp-b{display:flex;align-items:center;gap:10px;min-width:0}.cmp-b .bar{flex:1;height:8px}
.bar.acc>span{background:var(--ok)}
.cmp-v{min-width:70px;text-align:right;font-weight:650;font-size:13.5px;font-variant-numeric:tabular-nums;white-space:nowrap}
.num{font-size:13.5px;font-variant-numeric:tabular-nums;white-space:nowrap}
.ref{font-size:11.5px;font-weight:600;color:var(--accent-ink);background:var(--accent-soft);padding:2px 8px;border-radius:6px;white-space:nowrap}
.delta,.speed{font-weight:650;font-size:13.5px;font-variant-numeric:tabular-nums;white-space:nowrap}
.delta.up,.speed{color:var(--ok)}.delta.flat{color:var(--muted)}.delta.down{color:var(--bad)}

.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.charts .wide{grid-column:1/-1}
.chart{margin:0}
.chart figcaption{display:flex;align-items:baseline;gap:4px 10px;flex-wrap:wrap;margin-bottom:10px}.chart figcaption b{font-size:15px}.chart figcaption span{color:var(--muted);font-size:12.5px}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.chart .gl{stroke:var(--line-2);stroke-width:1}.chart .gl.base{stroke:var(--line)}
.chart .yl,.chart .xl,.chart .al,.chart .pl{fill:var(--muted);font-size:11.5px;font-family:inherit}
.chart .yl{text-anchor:end}.chart .xl,.chart .al{text-anchor:middle}
.chart .area{opacity:.07}
.chart .ln{fill:none;stroke-width:2.5;stroke-linejoin:round;stroke-linecap:round}
.chart .ln.dash{stroke-dasharray:6 5;stroke-width:2}
.chart .pt{stroke:var(--surface);stroke-width:2}
.chart .pt:hover{r:6.5}
.chart .dot-pt{fill:var(--c);stroke:var(--surface);stroke-width:3}
.chart .dot-pt.ph{fill:var(--surface);stroke:var(--c);stroke-width:2.5;stroke-dasharray:4 3}
.chart .pl{fill:var(--fg);font-size:13px;font-weight:600}.chart .pl.ph{fill:var(--muted);font-weight:500}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12.5px;color:var(--muted);margin-top:10px}
.legend i{display:inline-block;width:14px;height:0;border-top:3px solid var(--c);border-radius:2px;margin-right:7px;vertical-align:3px}
.legend i.dash{border-top-style:dashed}
.chart svg.only-narrow{display:none}

.timeline{list-style:none;margin:0;padding:0}
.timeline li{display:flex;align-items:center;gap:14px;padding:13px 0;border-bottom:1px solid var(--line)}
.timeline li:last-child{border-bottom:0}
.tl-ic{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;flex:none;background:var(--surface-2);color:var(--muted)}
.tl-ic .ic{width:15px;height:15px;stroke-width:2.6}
li.ok .tl-ic{background:var(--ok-soft);color:var(--ok)}li.bad .tl-ic{background:var(--bad-soft);color:var(--bad)}li.run .tl-ic{background:var(--accent-soft)}
.tl-main{flex:1;min-width:0}.tl-main a{font-weight:600;color:var(--fg)}
.tl-sub{font-size:12.5px;color:var(--muted)}
.wf{--c:#0f766e;font-size:10.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;padding:2px 7px;border-radius:6px;margin-left:8px;color:var(--c);background:color-mix(in srgb,var(--c) 12%,transparent);vertical-align:1px}
.wf.benchmark{--c:#7c3aed}
:root[data-theme=dark] .wf{--c:#5eead4}:root[data-theme=dark] .wf.benchmark{--c:#c4b5fd}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .wf{--c:#5eead4}:root:not([data-theme=light]) .wf.benchmark{--c:#c4b5fd}}
.tl-st{font-size:12.5px;font-weight:650;white-space:nowrap}
.tl-st.ok{color:var(--ok)}.tl-st.bad{color:var(--bad)}.tl-st.run{color:var(--accent-ink)}.tl-st.muted{color:var(--muted)}
.flash{display:flex;gap:12px;align-items:flex-start;padding:13px 16px;border-radius:12px;border:1px solid var(--line);background:var(--surface);margin-bottom:16px;font-size:14px}
.flash .ic{width:19px;height:19px;margin-top:1px}
.flash.ok{background:var(--ok-soft);border-color:color-mix(in srgb,var(--ok) 30%,transparent)}.flash.ok .ic{color:var(--ok)}
.flash.bad{background:var(--bad-soft);border-color:color-mix(in srgb,var(--bad) 30%,transparent)}.flash.bad .ic{color:var(--bad)}
.flash.info{background:var(--warn-soft);border-color:color-mix(in srgb,var(--warn) 30%,transparent)}.flash.info .ic{color:var(--warn)}
footer{margin-top:48px;padding-top:20px;border-top:1px solid var(--line);display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px 16px;font-size:12.5px;color:var(--muted)}

@media (max-width:1080px){.plans{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media (max-width:960px){.hero,.charts{grid-template-columns:minmax(0,1fr)}
.steps{grid-template-columns:minmax(0,1fr)}
.steps li{display:grid;grid-template-columns:36px minmax(0,1fr);column-gap:14px;padding:0 0 16px}
.steps li:last-child{padding-bottom:0}
.steps li::after{top:42px;bottom:4px;left:17px;right:auto;width:2px;height:auto}
.st-dot{grid-row:1/span 2}.st-n{margin-top:7px}}
@media (max-width:820px){.cmp-row{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 16px}.cmp-row.head{display:none}.cmp-l{grid-column:1/-1}
.cmp-row .r{text-align:left}.cmp-row [data-l]{display:flex;flex-direction:column;align-items:stretch;gap:3px}
.cmp-row [data-l]::before{content:attr(data-l);font-size:11px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
.cmp-b{flex-direction:row}.cmp-row .cmp-b[data-l]{display:grid;grid-template-columns:minmax(0,1fr) auto;column-gap:10px}.cmp-row .cmp-b[data-l]::before{grid-column:1/-1}}
@media (max-width:640px){.wrap{padding-left:16px;padding-right:16px}.plans{grid-template-columns:repeat(2,minmax(0,1fr))}
.top{position:static}.sub,.pill.env{display:none}
.links{order:3;width:100%;flex-wrap:nowrap;justify-content:space-between;overflow-x:auto;margin:0 -8px;scrollbar-width:none}.links::-webkit-scrollbar{display:none}
.links a{padding:6px 8px;font-size:13px}
.chart svg.only-wide{display:none}.chart svg.only-narrow{display:block}
.stats{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}.stats .stat:last-child{grid-column:1/-1}
.serve-id{font-size:21px}.card{padding:18px}.card.flush{padding:2px 18px}
.chart .yl,.chart .xl,.chart .al{font-size:18px}.chart .pl{font-size:22px}.chart .ln{stroke-width:4}.timeline li{align-items:flex-start}}
@media (max-width:360px){.plans{grid-template-columns:minmax(0,1fr)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
""".replace("MONO", MONO)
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
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="8" fill="#0d1117"/>'
    '<circle cx="16" cy="16" r="5.5" fill="#5eead4"/><ellipse cx="16" cy="16" rx="12" ry="5" fill="none" stroke="#5eead4" '
    'stroke-width="2" transform="rotate(-25 16 16)" opacity=".6"/></svg>')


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
        flash += f'<div class="flash ok">{icon("check")}<div><b>Đã gửi yêu cầu</b><div>{esc(msg)}</div></div></div>'
    if err:
        flash += f'<div class="flash bad">{icon("x")}<div><b>Có lỗi</b><div>{esc(err)}</div></div></div>'
    if not can_trigger:
        flash += (f'<div class="flash info">{icon("info")}<div><b>Chế độ chỉ xem</b><div>Portal chưa có GitHub token '
                  '(Secret portal/portal-github) nên chưa bấm được Release / Benchmark.</div></div></div>')
    ordered = [mv for mv in versions if not is_placeholder(mv)] + [mv for mv in versions if is_placeholder(mv)]
    cards = "".join(version_card(mv, serving, busy.get(mv["version"]), can_trigger, bool(active)) for mv in ordered)
    if not cards:
        cards = '<div class="empty">Chưa có Model version nào. Đăng ký bằng <code>scripts/register_model_version.py</code>.</div>'
    n_ph = sum(1 for mv in versions if is_placeholder(mv))
    count = f"{len(versions)} version trong registry <code>{esc(REGISTERED_MODEL)}</code>" + (f" · {n_ph} placeholder xếp cuối" if n_ph else "")
    refresh_attr = f' data-refresh="{refresh}"' if refresh else ""
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Apollo Model Portal</title><link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap">
<script>{THEME_JS}</script><style>{CSS}</style></head><body{refresh_attr}>
<header class="top"><div class="wrap top-in">
<div class="brand"><div class="mark">{MARK}</div><div><div class="name">Apollo <span>Model Portal</span></div><div class="sub">ResNet-18 · CIFAR-10 · Triton trên GPU L4 (AWS EKS)</div></div></div>
<nav class="links"><a href="{esc(MLFLOW_PUBLIC_URL)}">{icon("box")}MLflow</a><a href="{esc(GRAFANA_URL)}">{icon("pulse")}Grafana</a><a href="{esc(ARGOCD_URL)}">{icon("layers")}Argo CD</a><a href="https://github.com/{esc(GITHUB_REPO)}/actions">{icon("github")}Actions</a></nav>
<div class="who"><span class="pill env"><span class="dot on"></span>dev · Seoul</span><span class="pill">{icon("user")}{esc(user)}</span><button id="theme" class="icon-btn" type="button" title="Đổi giao diện sáng / tối" aria-label="Đổi giao diện sáng / tối">{icon("moon")}{icon("sun")}</button></div>
</div></header>
<main class="wrap">{flash}
<section class="hero">{serving_card(serving, versions)}{activity_card(active, runs, bool(msg), refresh)}</section>
{plan_progress(versions)}
<section><div class="sec-head"><h2>Luồng triển khai</h2><p>Từ model đã train đến Triton trên GPU, mỗi bước chạy tự động bằng GitHub Actions</p></div><div class="card steps-card"><ol class="steps">{pipeline(current_stage(active))}</ol></div></section>
<section id="versions"><div class="sec-head"><h2>Model versions</h2><p>{count}</p></div><div class="grid">{cards}</div></section>
{compare(versions)}{charts(versions, metrics)}
<section><div class="sec-head"><h2>Lịch sử chạy</h2><p>Release và Benchmark gần đây · giờ Việt Nam (UTC+7)</p></div><div class="card flush"><ul class="timeline">{timeline(runs)}</ul></div></section>
<footer><span>Apollo · AIO MLOps 2026</span><span>Dữ liệu lấy trực tiếp từ MLflow Registry, GitHub Actions và Kubernetes</span></footer>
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
