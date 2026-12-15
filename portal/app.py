"""Model Portal: pick a Model version from the MLflow registry and trigger a release or a benchmark.

Architecture box "Model Portal (FastAPI): pick version, trigger a release". The portal holds no
state of its own:

- Login = an MLflow account (HTTP Basic, checked against MLflow); registry reads use the caller's
  own credentials, so MLflow permissions apply as they do in the MLflow UI. PORTAL_OPERATORS (comma-
  separated MLflow usernames) limits who may press Release / Benchmark; empty = every MLflow user.
- "Serving now" = the Triton Deployment and its pods in namespace `serving`; the hardware panel reads
  the cluster's nodes (in-cluster ServiceAccount, read-only) and the GPU metrics that the DCGM exporter
  writes to Mimir (live values and the last 30 days).
- Release / Benchmark = GitHub Actions workflow_dispatch (release.yml / benchmark.yml) with a
  fine-grained token (Actions: read and write on this repo only), mounted from Secret portal-github.
  Without that Secret the portal is read-only.

The page is laid out like an operations console: little text, icons and tool logos (logos.py), details
in tooltips. From the top: the stack, a summary strip (what Triton serves, its numbers, what is running),
the deployment flow (each step opens its tool; live checklist while a workflow runs, and the page reloads
itself), the hardware (GPU meters, node pools), progress against the five variant groups of the Charter,
one row per Model version with its benchmark numbers, the difference to the newest benchmarked baseline
FP32 and the actions (placeholders last), charts drawn from the benchmark runs in MLflow (experiment
"benchmark": Top-1 vs throughput, then throughput, p95 latency and GPU utilisation vs concurrency) and
the run history.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

import httpx
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from starlette.exceptions import HTTPException as StarletteHTTPException

from logos import LOGOS

MLFLOW_URL = os.environ.get("MLFLOW_URL", "http://mlflow.mlflow.svc.cluster.local")
MLFLOW_PUBLIC_URL = os.environ.get("MLFLOW_PUBLIC_URL", "https://mlflow.3-39-32-158.sslip.io")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "https://grafana.3-39-32-158.sslip.io")
ARGOCD_URL = os.environ.get("ARGOCD_URL", "https://argocd.3-39-32-158.sslip.io")
MIMIR_URL = os.environ.get("MIMIR_URL", "http://mimir.monitoring.svc:9009/prometheus")
REGISTERED_MODEL = os.environ.get("REGISTERED_MODEL", "resnet18-cifar10")
GITHUB_REPO = os.environ.get("GITHUB_REPO", "YouttyLe-DSAI/AIO-MLOPS-Apollo")
GITHUB_TOKEN_FILE = Path(os.environ.get("GITHUB_TOKEN_FILE", "/var/run/secrets/portal-github/token"))
TRITON_NAMESPACE = os.environ.get("TRITON_NAMESPACE", "serving")
TRITON_DEPLOYMENT = os.environ.get("TRITON_DEPLOYMENT", "triton")
GPU_NODE_MAX = int(os.environ.get("GPU_NODE_MAX", "2"))  # node group gpu-l4 (Terraform var.gpu_node_max)
PORTAL_OPERATORS = frozenset(u.strip() for u in os.environ.get("PORTAL_OPERATORS", "").split(",") if u.strip())
SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
WORKFLOWS = {"release": "release.yml", "benchmark": "benchmark.yml"}
WF_LABEL = {"release": "Release", "benchmark": "Benchmark"}
ACTIVE_STATUSES = {"queued", "in_progress", "waiting", "requested", "pending"}
CONCURRENCY = (1, 2, 4, 8, 16, 32)  # benchmark matrix (infra/benchmark/benchmark.yaml)
LOCAL_TZ = timezone(timedelta(hours=7), "ICT")  # giờ Việt Nam (no daylight saving)
REFRESH_S = 10  # page reload interval while a workflow runs
PENDING_S = 90  # after a click, keep reloading until the run shows up on GitHub
TIMEOUT = httpx.Timeout(8.0, connect=3.0)
AUTH_TTL_S = 60
TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")  # image tags (serving/fetch_model.py)
MLFLOW_DOWN = "MLflow tạm thời không phản hồi, thử lại sau ít phút"

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Apollo Model Portal", docs_url=None, redoc_url=None, openapi_url=None)
security = HTTPBasic(realm="Apollo Model Portal (MLflow account)")
_auth_cache: dict[str, float] = {}  # HMAC(user:password) -> expiry
_AUTH_SALT = os.urandom(32)  # per process: the cache keys are useless outside this pod
_runs_cache: dict[str, tuple[float, list, str | None]] = {}  # workflow -> (expiry, runs, error)
_steps_cache: dict[int, tuple[float, list]] = {}
_metrics_cache: dict[str, dict[str, float]] = {}  # benchmark run_id -> metrics (a finished run never changes)
_metrics_failed: dict[str, float] = {}  # run_id -> retry after
_hw_cache: dict[str, tuple[float, object]] = {}
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="portal")


# ------------------------------------------------------------------ auth and headers

def _key(creds: HTTPBasicCredentials) -> str:
    return hmac.new(_AUTH_SALT, f"{creds.username}:{creds.password}".encode(), "sha256").hexdigest()


def current_user(creds: HTTPBasicCredentials = Depends(security)) -> HTTPBasicCredentials:
    key = _key(creds)
    if _auth_cache.get(key, 0) > time.time():
        return creds
    try:
        r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/registered-models/search", params={"max_results": 1},
                      auth=(creds.username, creds.password), timeout=TIMEOUT)
    except httpx.HTTPError as e:
        log.warning("MLflow login check failed: %s", e)
        raise HTTPException(503, MLFLOW_DOWN) from e
    if r.status_code in (401, 403):
        raise HTTPException(401, "Sai tài khoản MLflow", headers={"WWW-Authenticate": 'Basic realm="Apollo Model Portal"'})
    if r.status_code != 200:
        log.warning("MLflow login check: HTTP %s", r.status_code)
        raise HTTPException(503, MLFLOW_DOWN)
    _auth_cache[key] = time.time() + AUTH_TTL_S
    return creds


def may_trigger(user: str) -> bool:
    return not PORTAL_OPERATORS or user in PORTAL_OPERATORS


def same_origin(request: Request) -> None:
    """Basic auth is sent automatically by the browser, so POSTs must come from this page (CSRF)."""
    source = request.headers.get("origin") or request.headers.get("referer") or ""
    if urlsplit(source).netloc != request.headers.get("host"):
        raise HTTPException(403, "cross-site request refused")


@app.exception_handler(StarletteHTTPException)
async def friendly_errors(request: Request, exc: StarletteHTTPException):
    """Browsers get a one-line page instead of raw JSON (the 401 login prompt is left as it is)."""
    if exc.status_code == 401 or "text/html" not in request.headers.get("accept", ""):
        return await http_exception_handler(request, exc)
    body = (f'<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Apollo Model Portal</title><body style="font:15px/1.5 system-ui,sans-serif;margin:15vh auto;max-width:560px;'
            f'padding:0 20px;color:#161616"><p style="color:#525252;margin:0">HTTP {exc.status_code}</p>'
            f'<p style="font-size:18px;margin:4px 0 16px">{esc(exc.detail)}</p><a href="/" style="color:#0f62fe">← Về Portal</a></body></html>')
    return HTMLResponse(body, status_code=exc.status_code, headers=getattr(exc, "headers", None))


# ------------------------------------------------------------------ data sources: MLflow

def model_versions(creds: HTTPBasicCredentials) -> list[dict]:
    r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/model-versions/search",
                  params={"filter": f"name='{REGISTERED_MODEL}'", "max_results": 200},
                  auth=(creds.username, creds.password), timeout=TIMEOUT)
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
    if _metrics_failed.get(run_id, 0) > time.time():
        return {}
    try:
        r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/runs/get", params={"run_id": run_id},
                      auth=(creds.username, creds.password), timeout=TIMEOUT)
        ok = r.status_code == 200
        raw = r.json().get("run", {}).get("data", {}).get("metrics", []) if ok else []
    except (httpx.HTTPError, ValueError):
        ok, raw = False, []
    if not ok:
        _metrics_failed[run_id] = time.time() + 60
        return {}
    metrics = {m["key"]: x for m in raw if (x := num(m.get("value"))) is not None}
    _metrics_cache[run_id] = metrics
    return metrics


# ------------------------------------------------------------------ data sources: Kubernetes

def k8s(path: str) -> tuple[int, dict | None]:
    """GET on the Kubernetes API with the pod's ServiceAccount: (HTTP status, body); status 0 when unreachable."""
    token_file = SA_DIR / "token"
    if not token_file.exists():
        return 0, None
    try:
        r = httpx.get(f"https://kubernetes.default.svc{path}", headers={"Authorization": f"Bearer {token_file.read_text().strip()}"},
                      verify=str(SA_DIR / "ca.crt"), timeout=httpx.Timeout(5.0, connect=3.0))
        return r.status_code, (r.json() if r.status_code == 200 else None)
    except (httpx.HTTPError, ValueError) as e:
        log.warning("Kubernetes API %s: %s", path, e)
        return 0, None


def serving_now() -> dict:
    """Image tag, desired and ready replicas of the Triton Deployment ({"error": ...} when unreadable)."""
    code, d = k8s(f"/apis/apps/v1/namespaces/{TRITON_NAMESPACE}/deployments/{TRITON_DEPLOYMENT}")
    if code == 404:
        return {"error": "Triton chưa được deploy (chưa có release nào)"}
    if d is None:
        return {"error": "Không đọc được Kubernetes" + (f" (HTTP {code})" if code else "")}
    image = d["spec"]["template"]["spec"]["containers"][0]["image"]
    return {"tag": image.rsplit(":", 1)[-1], "image": image, "replicas": d["spec"].get("replicas", 0),
            "ready": d.get("status", {}).get("readyReplicas", 0)}


def triton_pods() -> list[dict] | None:
    """Each Triton pod's progress, to say why Triton is still starting; None when not readable."""
    _, d = k8s(f"/api/v1/namespaces/{TRITON_NAMESPACE}/pods?" + urlencode({"labelSelector": f"app.kubernetes.io/name={TRITON_DEPLOYMENT}"}))
    if d is None:
        return None
    pods = []
    for p in d.get("items", []):
        st = p.get("status", {})
        cs = (st.get("containerStatuses") or [{}])[0]
        sched = next((c for c in st.get("conditions", []) if c.get("type") == "PodScheduled"), {})
        pods.append({"phase": st.get("phase", ""), "waiting": (cs.get("state") or {}).get("waiting", {}).get("reason", ""),
                     "ready": bool(cs.get("ready")), "scheduled": sched.get("status") == "True",
                     "node": p.get("spec", {}).get("nodeName", "")})
    return pods


def cluster_nodes() -> list[dict] | None:
    """The cluster's nodes (needs ClusterRole portal-node-reader); None when not readable."""
    cached = _hw_cache.get("nodes")
    if cached and cached[0] > time.time():
        return cached[1]
    _, d = k8s("/api/v1/nodes")
    nodes = None
    if d is not None:
        nodes = []
        for n in d.get("items", []):
            lb, st = n["metadata"].get("labels", {}), n.get("status", {})
            nodes.append({"name": n["metadata"]["name"], "role": lb.get("role", ""),
                          "type": lb.get("node.kubernetes.io/instance-type", ""),
                          "capacity": lb.get("eks.amazonaws.com/capacityType", ""), "zone": lb.get("topology.kubernetes.io/zone", ""),
                          "ready": any(c.get("type") == "Ready" and c.get("status") == "True" for c in st.get("conditions", [])),
                          "created": n["metadata"].get("creationTimestamp")})
    _hw_cache["nodes"] = (time.time() + 15, nodes)
    return nodes


# ------------------------------------------------------------------ data sources: GPU metrics (Mimir)

# DCGM exporter 4.x series. While Triton runs, each GPU appears twice (once more with the pod's labels),
# so every query takes max by UUID. One request each for live values and history: label_replace tags
# every value with its key.
GPU_LIVE = {
    "util": "DCGM_FI_DEV_GPU_UTIL_RATIO", "tensor": "DCGM_FI_PROF_TENSOR_UTIL_RATIO",
    "fb_used": "DCGM_FI_DEV_FB_USED_BYTES", "fb_total": "DCGM_FI_DEV_FB_CAPACITY_BYTES",
    "temp": "DCGM_FI_DEV_GPU_TEMP_CELSIUS", "power": "DCGM_FI_DEV_BOARD_POWER_WATTS",
    "sm": "DCGM_FI_DEV_SM_CLOCK_HERTZ",
}
GPU_HISTORY = {  # the last 30 days (Mimir retention)
    "util": "max_over_time(DCGM_FI_DEV_GPU_UTIL_RATIO[30d])",
    "tensor": "max_over_time(DCGM_FI_PROF_TENSOR_UTIL_RATIO[30d])",
    "fb_used": "max_over_time(DCGM_FI_DEV_FB_USED_BYTES[30d])",
    "fb_total": "last_over_time(DCGM_FI_DEV_FB_CAPACITY_BYTES[30d])",
    "temp": "max_over_time(DCGM_FI_DEV_GPU_TEMP_CELSIUS[30d])",
    "power": "max_over_time(DCGM_FI_DEV_BOARD_POWER_WATTS[30d])",
    "sm": "max_over_time(DCGM_FI_DEV_SM_CLOCK_HERTZ[30d])",
    "samples": 'count_over_time(DCGM_FI_DEV_GPU_TEMP_CELSIUS{container=""}[30d])',
    "last_seen": 'max_over_time(timestamp(DCGM_FI_DEV_GPU_TEMP_CELSIUS{container=""})[30d:1m])',
}
GPU_INFO = "max by (UUID, modelName, DCGM_FI_SYSTEM_DRIVER_VERSION, hostname) (last_over_time(DCGM_FI_DEV_GPU_TEMP_CELSIUS[{w}]))"
SCRAPE_S = 15  # Alloy scrape interval: one DCGM sample stands for 15 s of GPU time


def prom_query(query: str) -> list[dict] | None:
    """Instant query on Mimir's Prometheus API; None when Mimir cannot be read."""
    try:
        r = httpx.get(f"{MIMIR_URL}/api/v1/query", params={"query": query}, timeout=httpx.Timeout(6.0, connect=2.0))
        return r.json().get("data", {}).get("result", []) if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError) as e:
        log.warning("Mimir query failed: %s", e)
        return None


def _tagged(exprs: dict[str, str], info_window: str) -> str:
    parts = [f'label_replace(max by (UUID) ({e}),"k","{k}","","")' for k, e in exprs.items()]
    parts.append(f'label_replace({GPU_INFO.replace("{w}", info_window)},"k","info","","")')
    return " or ".join(parts)


def _per_gpu(rows: list[dict]) -> dict[str, dict]:
    gpus: dict[str, dict] = {}
    for x in rows:
        m = x.get("metric", {})
        g = gpus.setdefault(m.get("UUID", "?"), {})
        if m.get("k") == "info":
            g.update(model=m.get("modelName", ""), driver=m.get("DCGM_FI_SYSTEM_DRIVER_VERSION", ""), node=m.get("hostname", ""))
        elif m.get("k"):
            g[m["k"]] = num((x.get("value") or [0, None])[1])
    return gpus


def gpu_status() -> dict:
    """GPUs reporting right now and a summary of the last 30 days: {"gpus": [...], "history": {...}, "error": ...}."""
    cached = _hw_cache.get("gpu")
    if cached and cached[0] > time.time():
        return cached[1]
    live = prom_query(_tagged({k: f"last_over_time({m}[2m])" for k, m in GPU_LIVE.items()}, "2m"))
    hist = _hw_cache.get("gpu_history")
    if hist and hist[0] > time.time():
        history = hist[1]
    else:
        rows = prom_query(_tagged(GPU_HISTORY, "30d"))
        history = None if rows is None else _history(_per_gpu(rows))
        _hw_cache["gpu_history"] = (time.time() + (300 if rows is not None else 30), history)
    out = {"gpus": sorted(_per_gpu(live or []).values(), key=lambda g: g.get("node", "")),
           "history": history, "error": None if live is not None else "Không đọc được Mimir"}
    _hw_cache["gpu"] = (time.time() + 8, out)
    return out


def _history(per: dict[str, dict]) -> dict:
    if not per:
        return {"gpus": 0}

    def peak(k: str) -> float | None:
        vals = [g[k] for g in per.values() if g.get(k) is not None]
        return max(vals) if vals else None
    last = max(per.values(), key=lambda g: g.get("last_seen") or 0)
    out = {k: peak(k) for k in ("util", "tensor", "fb_used", "fb_total", "temp", "power", "sm", "last_seen")}
    out.update(gpus=len(per), hours=sum(g.get("samples") or 0 for g in per.values()) * SCRAPE_S / 3600,
               model=last.get("model", ""), driver=last.get("driver", ""))
    return out


# ------------------------------------------------------------------ data sources: GitHub Actions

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


def github_error(status: int) -> str:
    return {401: "token GitHub sai hoặc hết hạn", 403: "hết lượt gọi GitHub API hoặc token thiếu quyền",
            404: "không thấy workflow"}.get(status, "GitHub lỗi") + f" (HTTP {status})"


def recent_runs(workflow: str) -> tuple[list[dict], str | None]:
    """The last runs of a workflow and an error text; on error the last good list is kept."""
    cached = _runs_cache.get(workflow)
    if cached and cached[0] > time.time():
        return cached[1], cached[2]
    runs, error = None, None
    try:
        r = httpx.get(f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{WORKFLOWS[workflow]}/runs",
                      params={"per_page": 5}, headers=github_headers(), timeout=TIMEOUT)
        if r.status_code == 200:
            runs = r.json().get("workflow_runs", [])
        else:
            error = github_error(r.status_code)
    except (httpx.HTTPError, ValueError) as e:
        log.warning("GitHub runs of %s: %s", workflow, e)
        error = "GitHub không phản hồi"
    if runs is None:
        runs = cached[1] if cached else []
    _runs_cache[workflow] = (time.time() + 8, runs, error)
    return runs, error


def run_steps(run_id: int) -> list[dict]:
    """Steps (name, status, conclusion) of a running workflow, for the live checklist."""
    cached = _steps_cache.get(run_id)
    if cached and cached[0] > time.time():
        return cached[1]
    steps: list[dict] = []
    try:
        r = httpx.get(f"https://api.github.com/repos/{GITHUB_REPO}/actions/runs/{run_id}/jobs",
                      headers=github_headers(), timeout=TIMEOUT)
        if r.status_code == 200:
            steps = [s for job in r.json().get("jobs", []) for s in job.get("steps", [])]
    except (httpx.HTTPError, ValueError):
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


def collect_runs() -> tuple[list[dict], str | None]:
    seen, runs, errors = set(), [], []
    for wf in WORKFLOWS:
        wf_runs, error = recent_runs(wf)
        if error:
            errors.append(error)
        for r in wf_runs:
            d = describe(wf, r)
            key = d["id"] or (d["title"], d["created"])
            if key not in seen:
                seen.add(key)
                runs.append(d)
    runs.sort(key=lambda d: d["created"] or "", reverse=True)
    for d in runs:
        if d["status"] in ACTIVE_STATUSES and d["id"]:
            d["steps"] = run_steps(d["id"])
    return runs, (errors[0] if errors else None)


class Refused(Exception):
    """A request the portal did not send: a short code for the page, and GitHub's HTTP status if any."""

    def __init__(self, code: str, status: int = 0):
        super().__init__(code)
        self.code, self.status = code, status


def dispatch(workflow: str, inputs: dict) -> None:
    if not github_token():
        raise Refused("token")
    try:
        r = httpx.post(f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{WORKFLOWS[workflow]}/dispatches",
                       json={"ref": "main", "inputs": inputs}, headers=github_headers(), timeout=TIMEOUT)
    except httpx.HTTPError as e:
        log.warning("workflow_dispatch %s: %s", workflow, e)
        raise Refused("network") from e
    if r.status_code != 204:
        log.warning("workflow_dispatch %s: HTTP %s %s", workflow, r.status_code, r.text[:300])
        raise Refused("github", r.status_code)
    _runs_cache.pop(workflow, None)


# ------------------------------------------------------------------ formatting

def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def pct(v, unit: str = " %") -> str:
    x = num(v)
    return "–" if x is None else f"{x * 100:.2f}{unit}"


def thousands(v) -> str:
    x = num(v)
    return "–" if x is None else f"{x:,.0f}"


def fixed(v, digits: int = 2) -> str:
    x = num(v)
    return "–" if x is None else f"{x:.{digits}f}"


def parse_time(v) -> datetime | None:
    if not v:
        return None
    try:
        if isinstance(v, (int, float)):
            return datetime.fromtimestamp(v, UTC)
        dt = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except (ValueError, OverflowError, OSError):
        return None


def when(v) -> str:
    dt = parse_time(v)
    try:
        return dt.astimezone(LOCAL_TZ).strftime("%d/%m %H:%M") if dt else "–"
    except (ValueError, OverflowError):
        return "–"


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
    if not v > 0 or not math.isfinite(v):
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    return next(m * e for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v <= m * e)


# ------------------------------------------------------------------ page pieces

# UI icons: 24×24 strokes in the text colour. Brand logos live in logos.py.
ICONS = {
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    "x": '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
    "ban": '<circle cx="12" cy="12" r="8.5"/><path d="m6 6 12 12"/>',
    "alert": '<path d="M12 3.5 2.5 20h19L12 3.5Z"/><path d="M12 10v4.5M12 17.5h.01"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
    "ext": '<path d="M14 4h6v6M20 4l-9 9"/><path d="M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>',
    "moon": '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z"/>',
    "sun": ('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2'
            'M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
    "rocket": ('<path d="M12 2.5c2.9 1.9 4.5 5.2 4.5 9V15h-9v-3.5c0-3.8 1.6-7.1 4.5-9Z"/><circle cx="12" cy="9.5" r="1.75"/>'
               '<path d="M7.5 11.5 5 14v4l2.5-1.5M16.5 11.5 19 14v4l-2.5-1.5M10.5 18l1.5 3.5 1.5-3.5"/>'),
    "gauge": '<path d="M3.5 17a8.5 8.5 0 1 1 17 0"/><path d="m12 17 4-5.5"/><path d="M6.6 11.3l1 .6M12 6.4v1.2M17.4 11.3l-1 .6"/>',
    "lock": '<rect x="5" y="11" width="14" height="9" rx="1.5"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    "target": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.5"/><circle cx="12" cy="12" r="1"/>',
    "chip": ('<rect x="6" y="6" width="12" height="12" rx="1.5"/><path d="M9.5 9.5h5v5h-5z"/>'
             '<path d="M9 2.5V6M15 2.5V6M9 18v3.5M15 18v3.5M2.5 9H6M2.5 15H6M18 9h3.5M18 15h3.5"/>'),
    "images": '<rect x="3.5" y="5" width="17" height="14" rx="1.5"/><circle cx="9" cy="10" r="1.6"/><path d="m4 17.5 5-4.5 4 3.5 3-2.5 4 3.5"/>',
    "cloud": '<path d="M7 18.5h10.5a4 4 0 0 0 .5-7.97A6 6 0 0 0 6.6 11 3.75 3.75 0 0 0 7 18.5Z"/>',
    "power": '<path d="M12 3v8"/><path d="M6.4 6.4a8 8 0 1 0 11.2 0"/>',
    "user": '<circle cx="12" cy="8.5" r="3.5"/><path d="M5 20c.8-3.6 3.6-5.5 7-5.5s6.2 1.9 7 5.5"/>',
    "refresh": '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3"/><path d="M19.5 4v4h-4"/>',
    "pause": '<path d="M9 6v12M15 6v12"/>',
    "flask": '<path d="M9.5 3.5h5M10.5 3.5V9L5.2 18.6A1.6 1.6 0 0 0 6.6 21h10.8a1.6 1.6 0 0 0 1.4-2.4L13.5 9V3.5"/><path d="M7.5 15h9"/>',
    "portal": ('<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><path d="M3.5 9h17"/>'
               '<path d="M6.5 6.75h.01M9 6.75h.01M11.5 6.75h.01"/><path d="m10 12.5 4.5 2-2 .5-.5 2Z"/>'),
    "pulse": '<path d="M3 12h4l2.5-6 5 12 2.5-6h4"/>',
    "bolt": '<path d="M13 2.5 5.5 13.5H12l-1 8 7.5-11H12l1-8Z"/>',
    "thermo": '<path d="M10 14.5V5a2 2 0 0 1 4 0v9.5a4 4 0 1 1-4 0Z"/><path d="M12 9v7"/>',
    "mem": ('<rect x="3" y="7" width="18" height="10" rx="1.5"/><path d="M7 10.5v3M10.5 10.5v3M14 10.5v3M17.5 10.5v3'
            'M6 17v2.5M18 17v2.5"/>'),
    "tensor": '<path d="M12 3 4 7.5v9L12 21l8-4.5v-9Z"/><path d="M4 7.5 12 12l8-4.5M12 12v9"/>',
    "wave": '<path d="M2.5 12c2 0 2-6 4-6s2 12 4 12 2-12 4-12 2 12 4 12 1.5-6 3.5-6"/>',
    "server": ('<rect x="4" y="4" width="16" height="7" rx="1.5"/><rect x="4" y="13" width="16" height="7" rx="1.5"/>'
               '<path d="M8 7.5h.01M8 16.5h.01"/>'),
}
WF_ICON = {"release": "rocket", "benchmark": "gauge"}


def icon(name: str, label: str = "") -> str:
    aria = f' role="img" aria-label="{esc(label)}"' if label else ' aria-hidden="true"'
    return f'<svg class="ic i-{name}" viewBox="0 0 24 24"{aria}>{ICONS[name]}</svg>'


def logo(slug: str, named: bool = True) -> str:
    """A brand logo; named=False when a visible label next to it already says what it is."""
    title, color, d = LOGOS[slug]
    aria = f' role="img" aria-label="{title}"><title>{title}</title>' if named else ' aria-hidden="true">'
    return f'<svg class="lg lg-{slug}" viewBox="0 0 24 24" style="--b:{color}"{aria}<path d="{d}"/></svg>'


def vh(text: str) -> str:
    """Text for screen readers only."""
    return f'<span class="vh">{esc(text)}</span>'


def variant_of(tags: dict) -> str:
    """The `variant` tag; older versions without it get it from model_version_id (resnet18-<variant>-<precision>-vN)."""
    v = (tags.get("variant") or "").strip().lower()
    if v:
        return v
    parts = (tags.get("model_version_id") or "").split("-")
    return "-".join(parts[1:-2]).lower() if len(parts) > 3 else ""


def precision_of(tags: dict) -> str:
    return (tags.get("target_precision") or "").strip().upper()


def safe(text: str) -> str:
    """A tag value fit for plain-text places such as confirm dialogs ('' when it is not tag-shaped)."""
    return text if TAG_RE.match(text) else ""


def mvid_of(mv: dict) -> str:
    """The model_version_id tag when it is a valid image tag ('' otherwise: it is also Triton's image tag)."""
    return safe((mv["tags"].get("model_version_id") or "").strip())


def is_placeholder(mv: dict) -> bool:
    return variant_of(mv["tags"]) == "placeholder"


def bench_status(mv: dict) -> str:
    """completed | partial | failed | ... of the latest benchmark ('' when never benchmarked)."""
    t = mv["tags"]
    if not t.get("benchmark.run_id") and num(t.get("benchmark.max_images_per_s")) is None:
        return ""
    return (t.get("benchmark.status") or "completed").strip().lower()


def benchmarked(mv: dict) -> bool:
    return num(mv["tags"].get("benchmark.max_images_per_s")) is not None and bench_status(mv) in ("completed", "partial")


def short_label(mv: dict) -> str:
    t = mv["tags"]
    return " · ".join(x for x in (f"v{mv['version']}", precision_of(t), variant_of(t)) if x)


def prec(p: str) -> str:
    return f'<span class="pc pc-{esc(p.lower())}">{esc(p)}</span>' if p else ""


PH_TIP = "Placeholder: chỉ để thử pipeline, không đưa vào report và không dùng để so sánh"


def kind(mv: dict) -> str:
    """Precision chip and variant, or the placeholder badge."""
    t = mv["tags"]
    if is_placeholder(mv):
        return f'{prec(precision_of(t))}<span class="tag" title="{PH_TIP}">{icon("flask")}placeholder</span>'
    return f'{prec(precision_of(t))}<span>{esc(variant_of(t))}</span>'


def sdot(state: str) -> str:
    return f'<span class="sd {state}" aria-hidden="true"></span>'


def run_title(d: dict) -> str:
    return f'{WF_LABEL.get(d["workflow"], d["workflow"])} v{d["version"]}' if d["version"] is not None else d["title"]


def run_name(d: dict) -> str:
    return f'{icon(WF_ICON.get(d["workflow"], "gauge"))}{esc(run_title(d))}'


def who(d: dict) -> str:
    by = d.get("by") or ""
    if not by:
        return ""
    portal = by.startswith("portal:")
    name = by[len("portal:"):] if portal else by
    via, mark = ("qua Portal", icon("portal", "Portal")) if portal else ("qua GitHub", logo("github"))
    return f'<span class="who" title="{esc(name)} {via}">{icon("user")}{esc(name)}<span class="src">{mark}</span></span>'


def run_state(d: dict) -> tuple[str, str]:
    if d["status"] in ACTIVE_STATUSES:
        return "run", "Đang chạy" if d["status"] == "in_progress" else "Đang xếp hàng"
    c = d["conclusion"]
    label = {"success": "Thành công", "failure": "Lỗi", "cancelled": "Đã huỷ", "skipped": "Bỏ qua",
             "timed_out": "Quá giờ"}.get(c, c or d["status"])
    return ("ok" if c == "success" else "off" if c in ("cancelled", "skipped") else "bad"), label


def run_badge(d: dict) -> str:
    st, label = run_state(d)
    waiting = st == "run" and d["status"] != "in_progress"
    if st == "run":
        inner = icon("clock") if waiting else '<span class="spin sm"></span>'
    else:
        inner = icon({"ok": "check", "bad": "x", "off": "ban"}[st])
    return (f'<span class="rb {st}{" wait" if waiting else ""}" role="img" title="{esc(label)}" aria-label="{esc(label)}">'
            f'{inner}</span>')


def heading(title: str, aside: str = "", anchor: str = "") -> str:
    ident = f' id="{anchor}"' if anchor else ""
    side = f'<div class="aside">{aside}</div>' if aside else ""
    return f'<div class="sec-head"><h2{ident}>{title}</h2>{side}</div>'


# Steps of release.yml / benchmark.yml as the audience sees them: GitHub step-name prefix, short label,
# details (tooltip), pipeline stage (flow_nodes). Steps before the first of these fold into "Chuẩn bị";
# the rest are hidden.
MAIN_STEPS = (
    ("Build TensorRT Engine", "Build engine", "Build TensorRT engine và image Serving trên GPU L4, đẩy lên ECR", 2),
    ("Release the Model version", "Build engine", "Build TensorRT engine trên GPU L4, đẩy lên ECR (bỏ qua nếu đã có)", 2),
    ("Pin the Serving image tag", "Gắn vào Triton", "Ghi tag vào GitOps, Argo CD deploy Triton", 3),
    ("Serve it", "Bật Triton", "Ghi tag + replicas 1 vào GitOps, Argo CD bật Triton trên GPU L4", 3),
    ("Benchmark (", "Đo hiệu năng", "Smoke test + Perf Analyzer (12 cấu hình × 3 lần đo), ghi vào MLflow", 4),
    ("Free the GPU", "Tắt GPU", "replicas 0: Cluster Autoscaler trả node L4", 4),
)
PREP_STEP = ("Chuẩn bị", "Runner, đăng nhập AWS (OIDC), kết nối EKS", 2)
HIDDEN_STEPS = ("Check out the GitOps repo", "Post ", "Complete job")
STEP_WORD = {"done": "xong", "now": "đang chạy", "todo": "chưa chạy", "bad": "lỗi", "skip": "bỏ qua"}


def _step_state(status: str, conclusion: str) -> str:
    if status == "completed":
        if conclusion in ("failure", "timed_out", "startup_failure"):
            return "bad"
        return "skip" if conclusion in ("skipped", "cancelled") else "done"
    return "now" if status == "in_progress" else "todo"


def checklist(steps: list[dict]) -> list[tuple[str, str, int, str]]:
    """Fold GitHub steps into a few readable ones: (label, done | now | todo | bad | skip, pipeline stage, details)."""
    prep: list[str] = []
    items: list[tuple[str, str, int, str]] = []
    for s in steps:
        name, state = s.get("name", ""), _step_state(s.get("status", ""), s.get("conclusion") or "")
        main = next((m for m in MAIN_STEPS if name.startswith(m[0])), None)
        if main:
            items.append((main[1], state, main[3], main[2]))
        elif not items and not name.startswith(HIDDEN_STEPS):
            prep.append(state)
    if prep:
        if "bad" in prep:
            st = "bad"
        elif all(x in ("done", "skip") for x in prep):
            st = "done"
        elif any(x in ("now", "done") for x in prep):
            st = "now"
        else:
            st = "todo"
        items.insert(0, (PREP_STEP[0], st, PREP_STEP[2], PREP_STEP[1]))
    if not any(s in ("now", "bad") for _, s, _, _ in items):  # between two steps: the next one is about to start
        nxt = next((i for i, (_, s, _, _) in enumerate(items) if s == "todo"), None)
        if nxt is not None:
            items[nxt] = (items[nxt][0], "now", items[nxt][2], items[nxt][3])
    return items


def current_stage(active: list[dict]) -> int:
    stages = []
    for d in active:
        items = checklist(d.get("steps", []))
        now = [stage for _, s, stage, _ in items if s in ("now", "bad")]
        stages.append(max(now) if now else (items[-1][2] if items else 2))
    return max(stages) if stages else 0


def flow_nodes() -> tuple[tuple[str, str, str, str], ...]:
    """The platform flow: label, tooltip, mark, where it lives (each step opens its tool)."""
    wf = f"https://github.com/{GITHUB_REPO}/actions/workflows"
    return (("Đăng ký", "MLflow Model Registry", logo("mlflow", False), f"{MLFLOW_PUBLIC_URL}/#/models/{REGISTERED_MODEL}"),
            ("Release", "GitHub Actions: build TensorRT engine trên L4, đẩy image lên ECR", icon("rocket"), f"{wf}/release.yml"),
            ("Deploy", "Argo CD đồng bộ Triton từ GitOps", logo("argo", False), ARGOCD_URL),
            ("Benchmark", "GitHub Actions: smoke test + Perf Analyzer trên Triton", icon("gauge"), f"{wf}/benchmark.yml"),
            ("Theo dõi", "Dashboard GPU và Triton trên Grafana", logo("grafana", False), f"{GRAFANA_URL}/d/apollo-triton"))


def pipeline(stage: int) -> str:
    out = []
    for i, (name, tip, mark, url) in enumerate(flow_nodes(), 1):
        st = "now" if i == stage else ("done" if stage and i < stage else "")
        badge = '<span class="spin sm"></span>' if st == "now" else (icon("check") if st == "done" else "")
        word = vh(f" ({STEP_WORD[st]})") if st else ""
        current = ' aria-current="step"' if st == "now" else ""
        out.append(f'<li class="node{" " + st if st else ""}"{current}><a href="{esc(url)}" title="{esc(tip)}">'
                   f'<span class="nm">{mark}<span class="nb">{badge}</span></span><span class="nl">{name}{word}</span></a></li>')
    return f'<ol class="flow">{"".join(out)}</ol>'


# The five groups of variants the Charter (§3) asks for: name, logo, what it is, match(variant, precision).
# Variant names follow CONTRIBUTING §5 (baseline, distillation, pruning, ptq-int8).
PLAN = (
    ("Baseline FP32", "onnx", "ResNet-18 train từ đầu, ONNX FP32", lambda v, p: v == "baseline" and p == "FP32"),
    ("TensorRT FP16", "nvidia", "Baseline, engine build ở FP16", lambda v, p: v == "baseline" and p == "FP16"),
    ("PTQ INT8", "nvidia", "Post-training quantization INT8, calibration từ ảnh train",
     lambda v, p: p == "INT8" and (v == "baseline" or v.startswith(("ptq", "int8", "quant")))),
    ("Distillation", "pytorch", "Knowledge distillation: student học từ teacher", lambda v, p: v.startswith(("distil", "kd"))),
    ("Pruning", "pytorch", "Structured pruning: kiến trúc nhỏ hơn, đã fine-tune", lambda v, p: v.startswith("prun")),
)
TILE_STATE = {"ok": "Đã benchmark", "reg": "Đã đăng ký, chưa benchmark", "todo": "Chưa có"}


def plan_progress(versions: list[dict]) -> str:
    tiles, n_bench, n_reg = [], 0, 0
    for name, mark, desc, match in PLAN:
        hits = [mv for mv in versions if match(variant_of(mv["tags"]), precision_of(mv["tags"]))]
        done = [mv for mv in hits if benchmarked(mv)]
        if done:
            state, ref, badge = "ok", done[0], f'<span class="rb ok">{icon("check")}</span>'
        elif hits:
            state, ref, badge = "reg", hits[0], sdot("reg")
        else:
            state, ref, badge = "todo", None, sdot("todo")
        n_bench += state == "ok"
        n_reg += state != "todo"
        if ref:
            t = ref["tags"]
            tp = f'{thousands(t.get("benchmark.max_images_per_s"))}/s' if state == "ok" else "chưa đo"
            nums = f'<a href="#mv-{ref["version"]}">v{ref["version"]}</a> · {pct(t.get("offline_top1_accuracy"))} · {tp}'
        else:
            nums = "–"
        tiles.append(f'<li class="plan {state}" title="{esc(desc)} · {TILE_STATE[state]}"><div class="pt-top">{logo(mark, False)}'
                     f'<span class="pt-st" role="img" aria-label="{TILE_STATE[state]}">{badge}</span></div><b>{name}</b>'
                     f'<div class="pt-n">{nums}</div></li>')
    total = len(PLAN)
    aside = f'<b>{n_bench}/{total}</b> đã benchmark · <b>{n_reg}/{total}</b> đã đăng ký'
    return (f'<section>{heading("Tiến độ theo kế hoạch", aside, "plan")}'
            f'<ol class="plan-row" aria-labelledby="plan">{"".join(tiles)}</ol></section>')


# ------------------------------------------------------------------ summary, flow, hardware

def pod_reason(pods: list[dict] | None) -> tuple[str, str] | None:
    """Why Triton is not ready yet, from its pod: (warn | bad, short text)."""
    if not pods:
        return None
    p = pods[0]
    if p["waiting"] in ("CrashLoopBackOff", "ImagePullBackOff", "ErrImagePull", "CreateContainerError",
                        "CreateContainerConfigError", "InvalidImageName"):
        return "bad", p["waiting"]
    if not p["scheduled"]:
        return "warn", "chờ node GPU L4 (2–5 phút)"
    if p["waiting"] in ("ContainerCreating", "PodInitializing"):
        return "warn", "đang tải image Triton"
    if p["phase"] == "Running" and not p["ready"]:
        return "warn", "đang nạp model"
    return None


def triton_state(serving: dict, pods: list[dict] | None) -> tuple[str, str, str]:
    """(ok | warn | bad | off, label, details) of the Triton Deployment."""
    if "error" in serving:
        return "off", "Không rõ", serving["error"]
    replicas, ready = serving.get("replicas", 0), serving.get("ready", 0)
    if not replicas:
        return "off", "Đang tắt", "GPU đã tắt, không tốn tiền"
    if ready:
        return "ok", "Đang phục vụ", f"{ready}/{replicas} pod · GPU L4"
    reason = pod_reason(pods)
    if reason and reason[0] == "bad":
        return "bad", "Lỗi khởi động", reason[1]
    return "warn", "Đang khởi động", reason[1] if reason else "đang bật GPU (5–10 phút)"


def serving_version(versions: list[dict], serving: dict) -> dict | None:
    """The newest Model version whose model_version_id is the image tag Triton is pinned to."""
    tag = serving.get("tag")
    if "error" in serving or not tag:
        return None
    return next((mv for mv in versions if mvid_of(mv) == tag), None)


def summary(serving: dict, pods: list[dict] | None, versions: list[dict], active: list[dict], runs: list[dict],
            gh_error: str | None, pending: bool) -> str:
    """One row of facts at the top: what Triton serves, its numbers, and what is running."""
    state, label, sub = triton_state(serving, pods)
    mv, tag = serving_version(versions, serving), serving.get("tag", "")
    off = "error" not in serving and not serving.get("replicas", 0)
    if mv:
        model = f'<a href="#mv-{mv["version"]}">v{mv["version"]}</a><span class="tags">{kind(mv)}</span>'
        model_sub = f'<span class="mono" title="{esc(tag)}">{esc(tag)}</span>'
    else:
        model = "–"
        model_sub = (f'<span class="mono" title="{esc(tag)} · không có trong registry">{esc(tag)}</span>' if tag
                     else "chưa release")
    t = mv["tags"] if mv else {}
    perf = pct(t.get("offline_top1_accuracy"))
    perf_sub = (f'{thousands(t.get("benchmark.max_images_per_s"))} ảnh/s · p95 {fixed(t.get("benchmark.p95_ms_c1_b1"))} ms'
                if mv and benchmarked(mv) else "chưa benchmark")
    if active:
        act, act_sub = f'{sdot("run")}{len(active)} đang chạy', " · ".join(run_name(d) for d in active)
    elif pending:
        act, act_sub = f'{sdot("run")}Đang gửi', "chờ GitHub Actions nhận"
    elif gh_error and not runs:
        act, act_sub = f'{sdot("warn")}GitHub lỗi', esc(gh_error)
    else:
        act = "Không có"
        act_sub = (f'{run_badge(runs[0])}<a href="{esc(runs[0]["url"])}">{esc(run_title(runs[0]))}</a>'
                   f'<span>{esc(ago(runs[0]["created"]))}</span>') if runs else "chưa chạy lần nào"
    if gh_error and (active or runs):
        act_sub += f'<span class="warn-i" title="{esc(gh_error)}">{icon("alert", "GitHub lỗi")}</span>'
    cells = ((logo("nvidia", False), "Triton", f"{sdot(state)}{label}", esc(sub)),
             (logo("mlflow", False), "Gắn với Triton" if off else "Model version", model, model_sub),
             (icon("target"), "Top-1 offline", perf, perf_sub),
             (logo("githubactions", False), "Tác vụ", act, act_sub))
    return '<div class="summary">' + "".join(
        f'<div class="cell"><div class="k">{m}{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for m, k, v, s in cells) + "</div>"


CHECK_MARK = {"done": icon("check"), "now": '<span class="spin sm"></span>', "todo": "", "bad": icon("x"), "skip": icon("ban")}


def job_block(d: dict) -> str:
    items = checklist(d.get("steps", []))
    if items:
        lis = "".join(f'<li class="{s}" title="{esc(tip)}"{" aria-current=step" if s == "now" else ""}>'
                      f'<span class="ck">{CHECK_MARK[s]}</span>{esc(label)}{vh(f" ({STEP_WORD[s]})")}</li>'
                      for label, s, _, tip in items)
        body = f'<ol class="checklist">{lis}</ol>'
    else:
        body = (f'<div class="queued" title="Release và Benchmark chạy lần lượt (FIFO): chờ tác vụ trước xong">'
                f'{icon("clock")}Đang xếp hàng</div>')
    mark = '<span class="spin"></span>' if d["status"] == "in_progress" else icon("clock")
    return (f'<div class="job"><div class="job-top">{mark}<b>{run_name(d)}</b>{who(d)}'
            f'<span class="job-sub" title="bắt đầu {esc(when(d["started"]))}">{icon("clock")}{esc(duration(d["started"]))}</span>'
            f'<a class="job-link" href="{esc(d["url"])}">{logo("github", False)}Log</a></div>{body}</div>')


def flow_panel(active: list[dict], stage: int) -> str:
    return (f'<section>{heading("Luồng triển khai", "", "flow")}<div class="panel">{pipeline(stage)}'
            f'{"".join(job_block(d) for d in active)}</div></section>')


# NVIDIA's datasheet figures for the GPU this project uses (dense, without sparsity).
GPU_SPECS = {
    "NVIDIA L4": {"chips": ("Ada Lovelace", "24 GB GDDR6", "300 GB/s", "72 W"), "tdp": 72.0, "sm_max": 2.04e9,
                  "tip": "Tensor core: FP16 121 TFLOPS · INT8 242 TOPS (không sparsity) · FP32 30,3 TFLOPS"},
}


def gb(v_bytes) -> str:
    x = num(v_bytes)
    return "–" if x is None else f"{x / 1e9:.1f}"


def meter(ic: str, label: str, value: str, unit: str, frac: float | None, tip: str, hot: bool = False) -> str:
    bar = ("" if frac is None else
           f'<div class="mbar{" hot" if hot else ""}"><span style="width:{max(0.0, min(1.0, frac)) * 100:.0f}%"></span></div>')
    return (f'<div class="meter" title="{esc(tip)}"><div class="k">{icon(ic)}{label}</div>'
            f'<div class="v">{value}<small>{unit}</small></div>{bar}</div>')


def gpu_meters(g: dict, spec: dict) -> str:
    """Six meters for one GPU: live values, or the 30-day peaks."""
    util, tensor, temp = num(g.get("util")), num(g.get("tensor")), num(g.get("temp"))
    used, total, power, clock = num(g.get("fb_used")), num(g.get("fb_total")), num(g.get("power")), num(g.get("sm"))
    limit, sm_max = spec.get("tdp"), spec.get("sm_max")
    return "".join((
        meter("pulse", "GPU", fixed(None if util is None else util * 100, 0), "%", util, "% thời gian GPU có kernel chạy (DCGM)"),
        meter("tensor", "Tensor core", fixed(None if tensor is None else tensor * 100, 0), "%", tensor,
              "% chu kỳ Tensor core bận: FP16 / INT8 chạy trên Tensor core (DCGM)"),
        meter("mem", "VRAM", gb(used), f"/ {gb(total)} GB", used / total if used is not None and total else None,
              "Bộ nhớ GPU đang dùng / tổng"),
        meter("bolt", "Công suất", fixed(power, 0), f"/ {limit:.0f} W" if limit else "W",
              power / limit if power is not None and limit else None, "Công suất board / giới hạn"),
        meter("thermo", "Nhiệt độ", fixed(temp, 0), "°C", None if temp is None else temp / 90,
              "Nhiệt độ GPU; L4 hạ xung quanh 90 °C", hot=temp is not None and temp >= 80),
        meter("wave", "Xung SM", fixed(None if clock is None else clock / 1e9, 2), "GHz",
              clock / sm_max if clock is not None and sm_max else None, "Xung nhân SM (L4 tối đa 2,04 GHz)"),
    ))


NODE_POOLS = (  # label role=… of the EKS node groups (infra/terraform/environments/dev/foundation)
    ("gpu", "GPU L4", "Node GPU: tự bật khi Release / Benchmark, tắt khi xong"),
    ("loadgen", "Load gen", "Node chạy Perf Analyzer: chỉ bật khi Benchmark"),
    ("system", "Hệ thống", "MLflow, Argo CD, Grafana, Mimir, Portal"),
)


def pools(nodes: list[dict] | None) -> str:
    rows = []
    for role, name, tip in NODE_POOLS:
        mine = [n for n in nodes or [] if n["role"] == role]
        cap = {"gpu": GPU_NODE_MAX, "loadgen": 1}.get(role, len(mine) or 1)
        dots = "".join(f'<i class="{("on" + ("" if mine[i]["ready"] else " wait")) if i < len(mine) else ""}"></i>'
                       for i in range(max(cap, len(mine))))
        kinds = (sorted({n["type"] for n in mine if n["type"]})
                 + sorted({n["capacity"].lower().replace("_", "-") for n in mine if n["capacity"]}))
        detail = " · ".join(kinds) if mine else ("tắt" if nodes is not None else "")
        mark = {"gpu": logo("nvidia", False), "loadgen": icon("gauge"), "system": logo("kubernetes", False)}[role]
        count = "–" if nodes is None else f"{len(mine)}"
        limit = f"/{cap}" if role in ("gpu", "loadgen") and nodes is not None else ""
        rows.append(f'<li title="{esc(tip)}">{mark}<span class="pn">{name}</span><span class="dots" aria-hidden="true">{dots}</span>'
                    f'<b class="pcount">{count}<small>{limit}</small></b><span class="pd mono">{esc(detail)}</span></li>')
    note = "" if nodes is not None else '<p class="hw-none muted">Chưa đọc được danh sách node.</p>'
    return (f'<div class="panel pools"><div class="hw-head">{icon("server")}<b>Node EKS</b>'
            f'<span class="muted" title="AWS ap-northeast-2 · cluster apollo-mlops">{icon("cloud")}Seoul</span></div>'
            f'<ul>{"".join(rows)}</ul>{note}</div>')


def hardware(gpu: dict, nodes: list[dict] | None) -> str:
    """The GPU (live, or the last 30 days when off; from DCGM via Mimir) and the cluster's node pools."""
    live, hist = gpu.get("gpus") or [], gpu.get("history") or {}
    model = (live[0].get("model") if live else hist.get("model")) or "NVIDIA L4"
    spec = GPU_SPECS.get(model, {})
    gpu_nodes = {n["name"]: n for n in nodes or [] if n["role"] == "gpu"}
    if live:
        state = f'<span class="pill ok">{sdot("ok")}{len(live)} GPU đang chạy</span>'
    elif gpu_nodes:
        state = (f'<span class="pill warn" title="Node GPU đã có, DCGM chưa gửi số đo (1–3 phút sau khi node lên)">'
                 f'{sdot("warn")}Đang bật</span>')
    elif gpu.get("error"):
        state = f'<span class="pill" title="{esc(gpu["error"])}">{icon("alert")}Không rõ</span>'
    else:
        last = hist.get("last_seen")
        state = (f'<span class="pill" title="Node GPU tự bật khi Release / Benchmark và tắt khi xong">{icon("power")}Tắt</span>'
                 + (f'<span class="muted hw-last" title="{esc(when(last))} (giờ Việt Nam)">bật lần cuối {esc(ago(last))}</span>'
                    if last else ""))
    chips = "".join(f'<span class="chip">{esc(c)}</span>' for c in spec.get("chips", ()))
    head = (f'<div class="hw-head">{logo("nvidia", False)}<b title="{esc(spec.get("tip", ""))}">{esc(model)}</b>{state}'
            f'<span class="spec" title="{esc(spec.get("tip", ""))}">{chips}</span></div>')
    if live:
        rows = ""
        for g in live:
            n = gpu_nodes.get(g.get("node", ""), {})
            where = " · ".join(x for x in (n.get("type"), (n.get("capacity") or "").lower().replace("_", "-"), n.get("zone")) if x)
            rows += (f'<div class="mcap">{icon("server")}<span class="mono">{esc(where or g.get("node", "").split(".")[0])}</span></div>'
                     f'<div class="meters">{gpu_meters(g, spec)}</div>')
    elif hist.get("gpus"):
        rows = (f'<div class="mcap" title="Giá trị lớn nhất của mỗi chỉ số trong 30 ngày qua">{icon("clock")}Đỉnh 30 ngày</div>'
                f'<div class="meters peak">{gpu_meters(hist, spec)}</div>')
    else:
        unread = gpu.get("error") or gpu.get("history") is None
        rows = f'<p class="hw-none muted">{"Không đọc được số đo GPU." if unread else "Chưa có số đo GPU trong 30 ngày qua."}</p>'
    foot = []
    if hist.get("gpus"):
        foot.append(f'<span title="Số lần node GPU được bật và tổng giờ chạy trong 30 ngày qua">{icon("clock")}'
                    f'30 ngày: {hist["gpus"]} lần bật · {fixed(hist.get("hours"), 1)} giờ GPU</span>')
    driver = (live[0].get("driver") if live else hist.get("driver")) or ""
    if driver:
        foot.append(f'<span class="mono" title="NVIDIA driver">driver {esc(driver)}</span>')
    foot.append(f'<a href="{esc(GRAFANA_URL)}/d/apollo-triton" title="Dashboard GPU và Triton">{logo("grafana", False)}Grafana{icon("ext")}</a>')
    return f'<div class="panel gpu">{head}{rows}<div class="hw-foot">{"".join(foot)}</div></div>{pools(nodes)}'


def hardware_section(gpu: dict, nodes: list[dict] | None, poll: bool) -> str:
    aside = f'<span title="DCGM exporter → Mimir, 15 giây một mẫu">{icon("pulse")}DCGM · 15 s</span>'
    attr = ' data-live="1"' if poll and gpu.get("gpus") else ""
    return f'<section>{heading("Phần cứng", aside, "hw")}<div class="hw" id="hw-body"{attr}>{hardware(gpu, nodes)}</div></section>'


# ------------------------------------------------------------------ model versions

def baseline_ref(versions: list[dict]) -> dict | None:
    """The reference for Δ and speed-ups: the newest benchmarked baseline FP32."""
    return next((mv for mv in versions if variant_of(mv["tags"]) == "baseline" and precision_of(mv["tags"]) == "FP32"
                 and benchmarked(mv)), None)


def last_finished(runs: list[dict]) -> dict[int, dict]:
    """The most recent finished run of each version."""
    out: dict[int, dict] = {}
    for d in runs:  # newest first
        if d["version"] is not None and d["status"] not in ACTIVE_STATUSES:
            out.setdefault(d["version"], d)
    return out


EPOCH = datetime.min.replace(tzinfo=UTC)


def version_row(mv: dict, ctx: dict) -> str:
    t, v = mv["tags"], mv["version"]
    mvid, ph = mvid_of(mv), is_placeholder(mv)
    busy, base = ctx["busy"].get(v), ctx["base"]
    pinned = ctx["serving_mv"] is mv
    pills = []
    if busy:
        verb = WF_LABEL.get(busy["workflow"], busy["workflow"]).lower()
        pills.append(f'<span class="pill run"><span class="spin sm"></span>Đang {esc(verb)}</span>' if busy["status"] == "in_progress"
                     else f'<span class="pill run">{icon("clock")}Chờ {esc(verb)}</span>')
    if pinned:
        state, label, _ = ctx["triton"]
        label = "Triton tắt" if state == "off" else label
        pills.append(f'<span class="pill {state}" title="Triton đang gắn với version này">{sdot(state)}{esc(label)}</span>')
    last = ctx["last"].get(v)
    if last and last["conclusion"] not in ("success", "cancelled", "skipped") and (
            last["workflow"] == "release" or (parse_time(last["created"]) or EPOCH) > (parse_time(t.get("benchmark.at")) or EPOCH)):
        pills.append(f'<a class="pill bad" href="{esc(last["url"])}" title="{esc(run_title(last))} lỗi · {esc(when(last["created"]))}">'
                     f'{icon("x")}{esc(WF_LABEL.get(last["workflow"], ""))} lỗi</a>')

    top1, tp = num(t.get("offline_top1_accuracy")), num(t.get("benchmark.max_images_per_s"))
    status, good = bench_status(mv), benchmarked(mv)
    b_top1 = num(base["tags"].get("offline_top1_accuracy")) if base else None
    b_tp = num(base["tags"].get("benchmark.max_images_per_s")) if base else None
    if mv is base:
        delta = speed = '<div class="sub"><span class="ref" title="Mốc so sánh: baseline FP32 mới nhất đã benchmark">mốc</span></div>'
    else:
        delta = speed = ""
        if not ph and top1 is not None and b_top1 is not None:
            d = (top1 - b_top1) * 100
            cls = "up" if d >= 0 else "flat" if d > -1 else "down"
            delta = f'<div class="sub delta {cls}" title="so với mốc v{base["version"]}">{d:+.2f} pp</div>'
        if not ph and tp and b_tp and good:
            speed = f'<div class="sub speed" title="so với mốc v{base["version"]}">×{tp / b_tp:.2f}</div>'
    if good:
        mark = ("" if status == "completed" else
                f' <span class="warn-i" title="Benchmark partial: một số điểm đo lỗi">{icon("alert", "partial")}</span>')
        bench = f'<span title="đo {esc(when(t.get("benchmark.at")))}">{thousands(tp)}</span>{mark}'
    elif status:
        bench = (f'<span class="bad-i" title="Benchmark gần nhất: {esc(status)} · {esc(when(t.get("benchmark.at")))}">'
                 f'{icon("x", "lỗi")}</span>')
    else:
        bench = '<span class="muted" title="chưa benchmark">–</span>'
    p95 = num(t.get("benchmark.p95_ms_c1_b1")) if good else None
    vram = num(t.get("benchmark.gpu_vram_peak_mib")) if good else None
    smoke = num(t.get("benchmark.smoke_top1"))
    if smoke is not None and top1 is not None:
        gap = abs(smoke - top1) * 100
        check = (f'<span class="smoke ok" title="Triton khớp offline · Δ {gap:.2f} pp">{icon("check", "khớp")}</span>' if gap <= 0.5 else
                 f'<span class="smoke bad" title="Triton lệch offline · Δ {gap:.2f} pp">{icon("x", "lệch")}{gap:.2f} pp</span>')
    else:
        check = '<span class="muted" title="chưa có smoke test">–</span>'

    attrs = f' id="mv-{v}" data-version="{v}"' + (' data-kind="placeholder"' if ph else "")
    return (f'<tr class="mv{" serving" if pinned else ""}{" ph" if ph else ""}"{attrs}>'
            f'<td class="vcell"><a class="vnum" href="{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}/versions/{v}" '
            f'title="Mở v{v} trong MLflow">v{v}</a></td>'
            f'<td class="idcell"><div class="mono" title="đăng ký {esc(when(mv["created"]))}">{esc(mvid) or "–"}</div>'
            f'<div class="tags">{kind(mv)}{"".join(pills)}</div></td>'
            f'<td class="n" data-l="Top-1"><div>{pct(top1)}{delta}</div></td>'
            f'<td class="n" data-l="ảnh/s tối đa"><div>{bench}{speed}</div></td>'
            f'<td class="n" data-l="p95 · c1"><div>{f"{p95:.2f} ms" if p95 is not None else "–"}</div></td>'
            f'<td class="n" data-l="VRAM"><div>{f"{vram:,.0f} MiB" if vram is not None else "–"}</div></td>'
            f'<td data-l="Smoke test"><div>{check}</div></td><td class="act">{actions(mv, ctx)}</td></tr>')


def actions(mv: dict, ctx: dict) -> str:
    """Release, Benchmark and the keep-GPU toggle; a row with a running job shows its log instead."""
    t, v = mv["tags"], mv["version"]
    busy = ctx["busy"].get(v)
    if busy:
        return (f'<div class="btns"><a class="btn" href="{esc(busy["url"])}" aria-label="Log {esc(run_title(busy))}">'
                f'{logo("github", False)}<span>Log</span></a></div>')
    if ctx["can_trigger"]:
        dis, rel_tip, bench_tip = "", "Build engine TensorRT, gắn vào Triton", "Đo throughput, latency trên GPU L4"
        keep_tip = "Giữ GPU chạy sau Benchmark để gọi thử (vẫn tính tiền)"
    else:
        dis, rel_tip = " disabled", ctx["why_not"]
        bench_tip = keep_tip = rel_tip
    label = " · ".join(x for x in (f"v{v}", safe(precision_of(t)), safe(variant_of(t))) if x)
    serving_mv, state = ctx["serving_mv"], ctx["triton"][0]
    switch = (f"\nTriton: v{serving_mv['version']} → v{v}" if serving_mv and serving_mv is not mv
              else "" if serving_mv else f"\nTriton: → v{v}")
    wait = "\nĐang có tác vụ chạy: yêu cầu này chờ tới lượt." if ctx["queue"] else ""
    release_q = (f"Release {label}?\n\nBuild TensorRT engine trên GPU L4 → ECR → gắn vào Triton (10–30 phút)."
                 + (switch if state != "off" else "\nTriton đang tắt: chỉ build và gắn tag, chưa bật GPU phục vụ.") + wait)
    bench_q = f"Benchmark {label}?\n\nBật GPU L4 → smoke test → Perf Analyzer 12 cấu hình (30–45 phút, ~$1 GPU).{switch}{wait}"
    return (f'<div class="btns">'
            f'<form method="post" action="actions/release" data-confirm="{esc(release_q)}"><input type="hidden" name="version" value="{v}">'
            f'<button class="btn"{dis} title="{esc(rel_tip)}" aria-label="Release v{v}">{icon("rocket")}<span>Release</span></button></form>'
            f'<form method="post" action="actions/benchmark" id="bench-{v}" data-confirm="{esc(bench_q)}" '
            f'data-keep-on="Sau khi xong: GIỮ GPU chạy (vẫn tính tiền)." data-keep-off="Sau khi xong: tắt GPU.">'
            f'<input type="hidden" name="version" value="{v}">'
            f'<button class="btn"{dis} title="{esc(bench_tip)}" aria-label="Benchmark v{v}">{icon("gauge")}<span>Benchmark</span></button></form>'
            f'<label class="keep" title="{esc(keep_tip)}"><input type="checkbox" name="keep_serving" value="true" form="bench-{v}" '
            f'aria-label="Giữ GPU sau Benchmark v{v}"{dis}>{icon("power")}</label></div>')


def versions_table(versions: list[dict], ctx: dict, registry_error: str | None) -> str:
    ordered = [mv for mv in versions if not is_placeholder(mv)] + [mv for mv in versions if is_placeholder(mv)]
    base = ctx["base"]
    if registry_error:
        body = (f'<p class="empty bad" title="{esc(registry_error)}">{icon("x")}Không đọc được MLflow registry.'
                f' <a href="{esc(MLFLOW_PUBLIC_URL)}">Mở MLflow</a></p>')
    elif not ordered:
        body = '<p class="empty">Chưa có Model version nào. Đăng ký bằng <code>scripts/register_model_version.py</code>.</p>'
    else:
        rows = "".join(version_row(mv, ctx) for mv in ordered)
        body = ('<div class="panel tw"><table class="versions" aria-labelledby="versions-h"><thead><tr><th>Version</th><th>ID</th>'
                '<th class="n" title="Top-1 offline trên tập test CIFAR-10; dòng dưới: chênh so với mốc">Top-1</th>'
                '<th class="n" title="Throughput tối đa trên L4; dòng dưới: gấp mấy lần mốc">ảnh/s tối đa</th>'
                '<th class="n" title="p95 latency, concurrency 1, batch 1">p95 · c1</th>'
                '<th class="n" title="VRAM lớn nhất khi benchmark">VRAM</th>'
                f'<th title="Top-1 qua Triton so với offline">Smoke</th><th>{vh("Thao tác")}</th></tr></thead>'
                f'<tbody>{rows}</tbody></table></div>')
    ref = ""
    if ordered:
        ref = (f' · mốc <a href="#mv-{base["version"]}">v{base["version"]}</a>' if base
               else ' · <span title="Δ và × cần một baseline FP32 đã benchmark">chưa có mốc</span>')
    aside = f'{logo("mlflow", False)}<code>{esc(REGISTERED_MODEL)}</code> · {len(versions)} version{ref}'
    return f'<section id="versions">{heading("Model versions", aside, "versions-h")}{body}</section>'


# ------------------------------------------------------------------ charts

N_COLORS = 6  # --c1 … --c6 in CSS (categorical palette, light and dark)


def series_colors(versions: list[dict], metrics: dict[int, dict[str, float]]) -> dict[int, str]:
    """One stable colour per charted version (oldest first); placeholders and anything past six are grey."""
    colors, i = {}, 0
    for mv in sorted(versions, key=lambda m: m["version"]):
        if is_placeholder(mv):
            colors[mv["version"]] = "var(--c0)"
        elif benchmarked(mv) or metrics.get(mv["version"]):
            colors[mv["version"]] = f"var(--c{i + 1})" if i < N_COLORS else "var(--c0)"
            i += 1
    return colors


def line_chart(title: str, subtitle: str, series: list[tuple[str, str, list[tuple[int, float]], bool]], tick, value,
               ymax: float | None = None) -> str:
    """Inline SVG line chart over the concurrency axis (log2), one line per Model version (dashed = placeholder)."""
    values = [v for _, _, pts, _ in series for _, v in pts]
    if not values:
        return ""
    w, h, left, right, top, bottom = 420, 250, 46, 12, 12, 42
    ymax = ymax or nice_ceil(max(values) * 1.08)
    lo, hi = math.log2(CONCURRENCY[0]), math.log2(CONCURRENCY[-1])

    def x(c: float) -> float:
        return left + (math.log2(c) - lo) / (hi - lo) * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - min(v, ymax) / ymax) * (h - top - bottom)

    parts = []
    for i in range(5):
        val = ymax * i / 4
        parts.append(f'<line class="gl{" base" if i == 0 else ""}" x1="{left}" x2="{w - right}" y1="{y(val):.1f}" y2="{y(val):.1f}"/>'
                     f'<text class="yl" x="{left - 7}" y="{y(val) + 4:.1f}">{esc(tick(val))}</text>')
    for c in CONCURRENCY:
        parts.append(f'<text class="xl" x="{x(c):.1f}" y="{h - bottom + 18}">{c}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 4}">concurrency</text>')
    drawn = [(label, color, pts, dashed) for label, color, pts, dashed in series if pts]
    for label, color, pts, dashed in drawn:
        points = " ".join(f"{x(c):.1f},{y(v):.1f}" for c, v in pts)
        parts.append(f'<polyline class="ln{" dash" if dashed else ""}" points="{points}" style="stroke:{color}"/>')
        for c, v in pts:
            parts.append(f'<circle class="pt" cx="{x(c):.1f}" cy="{y(v):.1f}" r="3" style="fill:{color}">'
                         f'<title>{esc(label)} · concurrency {c}: {esc(value(v))}</title></circle>')
    legend = "".join(f'<span><i class="{"dash" if dashed else ""}" style="--c:{color}"></i>{esc(label)}</span>'
                     for label, color, _, dashed in drawn)
    said = "; ".join(f"{label}: tối đa {value(max(v for _, v in pts))}" for label, _, pts, _ in drawn)
    return (f'<figure class="chart"><figcaption><b>{esc(title)}</b><span>{esc(subtitle)}</span></figcaption>'
            f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)} theo concurrency. {esc(said)}">{"".join(parts)}</svg>'
            f'<div class="legend">{legend}</div></figure>')


def tradeoff_svg(pts: list[tuple[dict, float, float]], colors: dict[int, str], w: int, h: int, cls: str) -> str:
    left, right, top, bottom = 52, 24, 12, 42
    xmax = nice_ceil(max(tp for _, _, tp in pts) * 1.12)
    ymin = max(0.0, math.floor(min(a for _, a, _ in pts)) - 1)
    ymax = min(100.0, math.ceil(max(a for _, a, _ in pts)) + 1)
    if ymax - ymin < 2:
        ymin = max(0.0, ymax - 2)
    step = (ymax - ymin) / 4

    def x(v: float) -> float:
        return left + v / xmax * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - (v - ymin) / (ymax - ymin)) * (h - top - bottom)

    parts = []
    for i in range(5):
        val = ymin + step * i
        parts.append(f'<line class="gl{" base" if i == 0 else ""}" x1="{left}" x2="{w - right}" y1="{y(val):.1f}" y2="{y(val):.1f}"/>'
                     f'<text class="yl" x="{left - 8}" y="{y(val) + 4:.1f}">{val:.{0 if step >= 1 else 1}f}%</text>')
        xv = xmax * i / 4
        parts.append(f'<text class="xl" x="{x(xv):.1f}" y="{h - bottom + 18}">{esc(short_k(xv))}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 4}">ảnh/s tối đa</text>')
    for mv, a, tp in sorted(pts, key=lambda p: p[0]["version"]):
        cx, cy, color = x(tp), y(a), colors.get(mv["version"], "var(--c1)")
        anchor, dx = ("end", -10) if cx > w * 0.7 else ("start", 10)
        parts.append(f'<circle class="dot-pt" cx="{cx:.1f}" cy="{cy:.1f}" r="{5 if w >= 900 else 7}" style="--c:{color}">'
                     f'<title>{esc(short_label(mv))}: Top-1 {a:.2f}% · {tp:,.0f} ảnh/s</title></circle>'
                     f'<text class="pl" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}">v{mv["version"]}</text>')
    said = "; ".join(f"{short_label(mv)}: {a:.2f}%, {tp:,.0f} ảnh/s" for mv, a, tp in pts)
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="Top-1 so với throughput. {esc(said)}">'
            f'{"".join(parts)}</svg>')


def tradeoff_chart(versions: list[dict], colors: dict[int, str]) -> str:
    """Accuracy vs maximum throughput, one point per benchmarked real version: the compression trade-off."""
    pts = [(mv, num(mv["tags"].get("offline_top1_accuracy")), num(mv["tags"].get("benchmark.max_images_per_s")))
           for mv in versions if not is_placeholder(mv) and benchmarked(mv)]
    pts = [(mv, a * 100, tp) for mv, a, tp in pts if a is not None and 0 <= a <= 1 and tp]
    if not pts:
        return ""
    return (f'<figure class="chart"><figcaption><b>Top-1 so với throughput</b><span title="Mỗi điểm là một version đã benchmark '
            f'(không tính placeholder); càng lên trên và sang phải càng tốt">↗ càng tốt</span></figcaption>'
            f'{tradeoff_svg(pts, colors, 1100, 230, "only-wide")}{tradeoff_svg(pts, colors, 600, 380, "only-narrow")}</figure>')


def charts(versions: list[dict], metrics: dict[int, dict[str, float]]) -> str:
    colors = series_colors(versions, metrics)
    throughput, latency, gpu = [], [], []
    charted = sorted((mv for mv in versions if metrics.get(mv["version"])), key=lambda mv: (is_placeholder(mv), mv["version"]))
    for mv in charted:
        m, ph = metrics[mv["version"]], is_placeholder(mv)
        label, color = short_label(mv), colors.get(mv["version"], "var(--c0)")

        def series(key: str) -> list[tuple[int, float]]:
            return [(c, m[f"c{c}_{key}"]) for c in CONCURRENCY if f"c{c}_{key}" in m]
        throughput.append((label, color, series("b8.images_per_s"), ph))
        latency.append((label, color, series("b1.p95_latency_ms"), ph))
        gpu.append((label, color, series("b8.gpu_util_mean_pct"), ph))
    trade = tradeoff_chart(versions, colors)
    small = [line_chart("Throughput", "ảnh/s · batch 8", throughput, short_k, lambda v: f"{v:,.0f} ảnh/s"),
             line_chart("Latency p95", "ms · batch 1", latency, lambda v: f"{v:.3g}", lambda v: f"{v:.2f} ms"),
             line_chart("GPU util", "% · batch 8", gpu, lambda v: f"{v:.0f}", lambda v: f"{v:.0f} %", ymax=100.0)]
    small = [c for c in small if c]
    if not trade and not small:
        return ""
    cells = (f'<div class="panel pad wide">{trade}</div>' if trade else "") + "".join(f'<div class="panel pad">{c}</div>' for c in small)
    aside = (f'<span title="Perf Analyzer trên NVIDIA L4, trung bình 3 lần đo mỗi điểm; nét đứt là placeholder">'
             f'{logo("nvidia", False)}Perf Analyzer · L4</span>')
    return f'<section>{heading("Kết quả benchmark", aside, "charts")}<div class="charts">{cells}</div></section>'


def timeline(runs: list[dict], gh_error: str | None) -> str:
    items = []
    if gh_error:
        items.append(f'<tr class="gh-err"><td class="bcell"><span class="warn-i">{icon("alert")}</span></td>'
                     f'<td colspan="4">{esc(gh_error)}{" · danh sách dưới có thể đã cũ" if runs else ""}</td></tr>')
    elif not runs:
        return '<tr><td colspan="5" class="muted">Chưa có lần chạy nào.</td></tr>'
    for d in runs[:8]:
        active = d["status"] in ACTIVE_STATUSES
        dur = duration(d["started"]) if active else duration(d["started"], d["updated"])
        name = (f'<a class="rn" href="{esc(d["url"])}" title="Mở log trên GitHub">{icon(WF_ICON.get(d["workflow"], "gauge"))}'
                f'{esc(WF_LABEL.get(d["workflow"], d["title"]))}</a>')
        if d["version"] is not None:
            name += f' <a href="#mv-{d["version"]}" title="Xem dòng v{d["version"]}">v{d["version"]}</a>'
        items.append(f'<tr><td class="bcell">{run_badge(d)}</td><td>{name}</td>'
                     f'<td class="whocell">{who(d)}</td><td title="{esc(when(d["created"]))} (giờ Việt Nam)">{esc(ago(d["created"]))}</td>'
                     f'<td class="n">{esc(dur)}</td></tr>')
    return "".join(items)


# ------------------------------------------------------------------ page

# Neutral greys, one accent (links, focus, running state); green / amber / red only for status.
# Series colours --c1 … --c6 are a categorical palette checked for contrast on both backgrounds.
# --warn is amber for text (AA on the surface), --warn-bg the brighter amber for dots and bars.
LIGHT_VARS = ("--bg:#f4f4f4;--surface:#fff;--surface-2:#f7f7f7;--line:#e0e0e0;--line-2:#c6c6c6;--fg:#161616;"
              "--muted:#525252;--faint:#6f6f6f;--accent:#0f62fe;--link:#0f62fe;--on-status:#fff;"
              "--hi:#edf5ff;--ok:#198038;--warn:#8e6a00;--warn-bg:#d2a106;--bad:#da1e28;--c0:#8d8d8d;"
              "--c1:#0f62fe;--c2:#198038;--c3:#8a3ffc;--c4:#eb6200;--c5:#007d79;--c6:#da1e28;color-scheme:light")
DARK_VARS = ("--bg:#121212;--surface:#1c1c1c;--surface-2:#222;--line:#333;--line-2:#4a4a4a;--fg:#f4f4f4;"
             "--muted:#c6c6c6;--faint:#8d8d8d;--accent:#4589ff;--link:#78a9ff;--on-status:#161616;"
             "--hi:#1b2534;--ok:#42be65;--warn:#f1c21b;--warn-bg:#f1c21b;--bad:#ff8389;--c0:#6f6f6f;"
             "--c1:#4589ff;--c2:#42be65;--c3:#a56eff;--c4:#ff832b;--c5:#08bdba;--c6:#ff8389;color-scheme:dark")
DARK_EXTRA = ".lg-onnx{fill:#5b8def}"  # the ONNX blue is too dark on a dark background
SANS = '"IBM Plex Sans",-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif'
MONO = '"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'
CSS = (
    f":root{{{LIGHT_VARS}}}"
    f":root[data-theme=dark]{{{DARK_VARS}}}:root[data-theme=dark] {DARK_EXTRA}"
    f"@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{{DARK_VARS}}}:root:not([data-theme=light]) {DARK_EXTRA}}}"
    """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 SANS;font-feature-settings:"tnum"}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
code{font:12.5px MONO;background:var(--surface-2);border:1px solid var(--line);border-radius:3px;padding:0 4px}
.mono{font-family:MONO;font-size:13px}
.muted{color:var(--muted)}
.vh{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0}
.ic{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:1.75;stroke-linecap:round;stroke-linejoin:round;vertical-align:-3px}
.lg{width:16px;height:16px;flex:none;fill:var(--b,currentColor);vertical-align:-3px}
.warn-i{color:var(--warn);display:inline-flex;cursor:help}.bad-i{color:var(--bad);display:inline-flex;cursor:help}
.warn-i .ic,.bad-i .ic{width:14px;height:14px}
.wrap{max-width:1240px;margin:0 auto;padding:0 24px}

/* top bar: always dark, like most internal consoles */
.top{background:#161616;color:#f4f4f4;border-bottom:1px solid var(--line)}
.top-in{display:flex;align-items:center;gap:28px;height:48px}
.brand{display:flex;align-items:center;gap:8px;font-weight:600;white-space:nowrap;color:#f4f4f4}
.brand svg{width:20px;height:20px}.brand em{font-style:normal;font-weight:400;color:#a8a8a8}
.links{display:flex;gap:2px;flex:1;min-width:0;overflow-x:auto;scrollbar-width:none}
.links a{color:#c6c6c6;padding:0 10px;height:48px;display:flex;align-items:center;gap:7px;white-space:nowrap}
.links a:hover{color:#fff;background:#262626;text-decoration:none}
.links a:focus-visible,.tbtn:focus-visible{outline:2px solid #78a9ff;outline-offset:-2px}
.links .lg-github{fill:#c6c6c6}
.me{display:flex;align-items:center;gap:12px;color:#c6c6c6;font-size:13px;white-space:nowrap}
.me .uname{display:flex;align-items:center;gap:6px}
.tbtn{background:none;border:0;color:#c6c6c6;width:32px;height:32px;border-radius:4px;display:grid;place-items:center;cursor:pointer}
.tbtn:hover{background:#262626;color:#fff}
.i-sun{display:none}
:root[data-theme=dark] .i-sun{display:block}:root[data-theme=dark] .i-moon{display:none}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .i-sun{display:block}:root:not([data-theme=light]) .i-moon{display:none}}

/* page header */
.page-head{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;padding:22px 0 14px}
h1{font-size:22px;line-height:1.25;font-weight:600;margin:0}
.stack{display:flex;flex-wrap:wrap;gap:6px 18px;margin-top:8px;font-size:13px;color:var(--muted)}
.stack span{display:inline-flex;align-items:center;gap:6px;cursor:help}
.head-r{display:flex;align-items:center;gap:10px;font-size:12px;color:var(--muted);white-space:nowrap}
.cd{display:inline-flex;align-items:center;gap:5px;height:30px;padding:0 9px;border:1px solid var(--line-2);border-radius:4px;
  background:var(--surface);color:var(--muted);font:inherit;font-size:12px;font-variant-numeric:tabular-nums;cursor:pointer}
.cd:hover{background:var(--surface-2)}.cd .ic{width:14px;height:14px}.cd .i-pause{display:none}
.cd[aria-pressed=true]{color:var(--accent);border-color:var(--accent)}
.cd[aria-pressed=true] .i-refresh{display:none}.cd[aria-pressed=true] .i-pause{display:block}
.lbtn{display:inline-flex;align-items:center;gap:6px;height:30px;padding:0 10px;border:1px solid var(--line-2);border-radius:4px;
  background:var(--surface);color:var(--fg);font-size:13px}
.lbtn:hover{background:var(--surface-2);text-decoration:none}.lbtn .i-ext{width:13px;height:13px;color:var(--faint)}

main{padding-bottom:32px}
section{margin-top:26px}
h2[id]{scroll-margin-top:12px}tr[id]{scroll-margin-top:12px}
.sec-head{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:8px}
h2{font-size:15px;font-weight:600;margin:0}
.aside{font-size:12px;color:var(--muted);text-align:right;display:flex;align-items:center;gap:6px}
.aside b{color:var(--fg);font-weight:600}.aside span{display:inline-flex;align-items:center;gap:6px}.aside span[title]{cursor:help}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:4px}
.panel.pad{padding:16px}
.tw{overflow-x:auto}
.empty{display:flex;align-items:center;gap:8px;flex-wrap:wrap;background:var(--surface);border:1px dashed var(--line-2);border-radius:4px;
  padding:24px;color:var(--muted);margin:0}
.empty.bad{border:1px solid var(--line);border-left:3px solid var(--bad);color:var(--fg)}.empty.bad .ic{color:var(--bad)}

/* notices */
.flash{display:flex;align-items:center;gap:8px;background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--accent);
  border-radius:4px;padding:8px 12px;margin-bottom:8px;font-size:13px}
.flash b{font-weight:600}.flash.ok{border-left-color:var(--ok)}.flash.ok .ic{color:var(--ok)}
.flash.bad{border-left-color:var(--bad)}.flash.bad .ic{color:var(--bad)}.flash.info{border-left-color:var(--faint)}
.flash[title]{cursor:help}

/* summary strip */
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:var(--surface);border:1px solid var(--line);border-radius:4px}
.cell{padding:14px 16px;min-width:0}.cell+.cell{border-left:1px solid var(--line)}
.cell .k{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:7px}
.cell .v{font-size:17px;font-weight:600;margin-top:6px;display:flex;align-items:center;gap:8px;min-width:0;flex-wrap:wrap}
.cell .v .tags{font-weight:400}
.cell .s{font-size:12px;color:var(--muted);margin-top:3px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}
.cell .s .mono{font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:100%}
.cell .s .ic{width:14px;height:14px}

/* status dot, run badge, chips */
.sd{display:inline-block;width:8px;height:8px;border-radius:50%;flex:none;margin-right:7px;vertical-align:1px;background:var(--faint)}
.cell .sd,.pt-st .sd{margin-right:0}
.sd.ok{background:var(--ok)}.sd.warn,.sd.reg{background:var(--warn-bg)}.sd.run{background:var(--accent)}.sd.bad{background:var(--bad)}
.sd.todo{background:none;box-shadow:inset 0 0 0 1.5px var(--line-2)}
.rb{width:18px;height:18px;border-radius:50%;display:inline-grid;place-items:center;flex:none;vertical-align:middle;cursor:help}
.rb .ic{width:12px;height:12px;stroke-width:3}
.rb.ok{background:var(--ok);color:var(--on-status)}.rb.bad{background:var(--bad);color:var(--on-status)}
.rb.off{color:var(--faint)}.rb.off .ic{width:18px;height:18px;stroke-width:1.75}.rb .spin.sm{margin:0;width:14px;height:14px}
.rb.wait{color:var(--accent)}.rb.wait .ic{width:18px;height:18px;stroke-width:1.75}
.tags{display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.tags b{color:var(--fg);font-weight:600;font-size:13px}
.pc{font:600 11px/17px MONO;padding:0 5px;border-radius:3px;border:1px solid var(--line-2);color:var(--muted)}
.pc-fp16{color:var(--c1);border-color:currentColor}.pc-int8{color:var(--c3);border-color:currentColor}
.tag{display:inline-flex;align-items:center;gap:4px;font-size:11px;line-height:17px;color:var(--muted);border:1px dashed var(--line-2);
  border-radius:3px;padding:0 5px;cursor:help}
.tag .ic{width:12px;height:12px}
.pill{display:inline-flex;align-items:center;white-space:nowrap;font-size:12px;line-height:18px;padding:0 8px;border-radius:10px;
  border:1px solid var(--line-2);color:var(--muted)}
.pill.ok{color:var(--ok);border-color:currentColor}.pill.run{color:var(--accent);border-color:currentColor}
.pill.warn{color:var(--warn);border-color:currentColor}.pill.bad{color:var(--bad);border-color:currentColor}
a.pill:hover{text-decoration:none;background:var(--surface-2)}
.pill .sd{margin-right:5px}.pill .spin.sm{margin-right:5px}.pill .ic{width:13px;height:13px;margin-right:4px}
.pill[title]{cursor:help}
.who{display:inline-flex;align-items:center;gap:5px;cursor:help;white-space:nowrap;vertical-align:middle}
.who>.ic{width:14px;height:14px;color:var(--faint)}
.src{display:inline-flex;opacity:.8}.src .lg,.src .ic{width:14px;height:14px}

/* deployment flow: equal columns, connectors drawn between the step boxes */
.flow{list-style:none;margin:0;padding:18px 12px 14px;display:grid;grid-template-columns:repeat(5,minmax(0,1fr))}
.node{position:relative;display:flex;justify-content:center}
.node::after{content:"";position:absolute;top:22px;left:calc(50% + 32px);right:calc(-50% + 32px);height:2px;background:var(--line)}
.node:last-child::after{display:none}.node.done::after{background:var(--ok)}
.node a{display:flex;flex-direction:column;align-items:center;gap:6px;color:var(--muted);text-decoration:none;min-width:0}
.nm{position:relative;width:44px;height:44px;border:1px solid var(--line);border-radius:8px;display:grid;place-items:center;background:var(--surface)}
.nm .lg,.nm .ic{width:22px;height:22px}
.node a:hover .nm{border-color:var(--line-2);background:var(--surface-2)}
.nb{position:absolute;top:-7px;right:-7px;width:18px;height:18px;border-radius:50%;display:grid;place-items:center}
.nb:empty{display:none}
.node.done .nb{background:var(--ok);color:var(--on-status)}.nb .ic{width:11px;height:11px;stroke-width:3}
.node.now .nm{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.node.now .nb{background:var(--surface)}.nb .spin.sm{margin:0}
.nl{font-size:12px;white-space:nowrap}.node.now .nl{color:var(--fg);font-weight:600}

/* hardware */
.hw{display:grid;grid-template-columns:minmax(0,2.3fr) minmax(0,1fr);gap:12px;align-items:start}
.hw-head{display:flex;align-items:center;gap:10px;padding:11px 16px;flex-wrap:wrap;border-bottom:1px solid var(--line)}
.hw-head>.lg,.hw-head>.ic{width:20px;height:20px}.hw-head b{font-size:14px;font-weight:600;cursor:help}
.hw-head .muted{display:inline-flex;align-items:center;gap:5px;font-size:12px;cursor:help}.hw-head .muted .ic{width:14px;height:14px}
.spec{display:flex;flex-wrap:wrap;gap:4px;margin-left:auto;cursor:help}
.chip{font:11px/18px MONO;padding:0 6px;border:1px solid var(--line);border-radius:3px;color:var(--muted);background:var(--surface-2)}
.mcap{display:flex;align-items:center;gap:6px;padding:9px 16px 0;font-size:12px;color:var(--muted)}.mcap .ic{width:14px;height:14px}
.mcap[title]{cursor:help}.mcap .mono{font-size:12px}
.meters{display:grid;grid-template-columns:repeat(6,minmax(0,1fr))}
.meter{padding:8px 16px 13px;cursor:help;min-width:0}
.meter .k{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);white-space:nowrap}.meter .k .ic{width:14px;height:14px}
.meter .v{font:600 19px/1.2 MONO;margin-top:5px;white-space:nowrap}
.meter .v small{font:400 12px SANS;color:var(--muted);margin-left:4px}
.mbar{height:4px;background:var(--line);border-radius:2px;margin-top:8px;overflow:hidden}
.mbar span{display:block;height:100%;background:var(--accent)}.mbar.hot span{background:var(--warn-bg)}
.meters.peak .v{color:var(--muted)}.meters.peak .mbar span{background:var(--c0)}
.hw-foot{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;padding:9px 16px;border-top:1px solid var(--line);font-size:12px;color:var(--muted)}
.hw-foot span,.hw-foot a{display:inline-flex;align-items:center;gap:6px}.hw-foot span[title]{cursor:help}
.hw-foot .ic{width:14px;height:14px}.hw-foot a{margin-left:auto}.hw-foot .i-ext{width:12px;height:12px;color:var(--faint)}
.hw-none{margin:0;padding:14px 16px;font-size:13px}
.pools ul{list-style:none;margin:0;padding:2px 0}
.pools li{display:grid;grid-template-columns:20px minmax(0,1fr) auto 36px;column-gap:10px;row-gap:1px;align-items:center;padding:8px 16px;cursor:help}
.pools li+li{border-top:1px solid var(--line)}
.pools li>.lg,.pools li>.ic{width:18px;height:18px;grid-row:1/3}
.pn{font-weight:500;font-size:13px}.pcount{font:600 15px MONO;text-align:right}.pcount small{font-weight:400;font-size:12px;color:var(--muted)}
.pd{grid-column:2/5;font-size:11.5px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dots{display:inline-flex;gap:3px}.dots i{width:9px;height:9px;border-radius:2px;box-shadow:inset 0 0 0 1.5px var(--line-2)}
.dots i.on{background:var(--ok);box-shadow:none}.dots i.on.wait{background:var(--warn-bg)}

/* plan */
.plan-row{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px}
.plan{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:12px 14px;cursor:help;min-width:0}
.pt-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.plan .pt-top .lg{width:20px;height:20px}
.plan b{display:block;font-weight:600;font-size:13px}
.pt-n{font-size:12px;color:var(--muted);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.plan.todo{background:none;border-style:dashed}.plan.todo .pt-top .lg{filter:grayscale(1);opacity:.4}
.plan.todo b{color:var(--muted);font-weight:500}

/* tables */
table{width:100%;border-collapse:collapse;font-size:13px}
th{font-size:12px;font-weight:500;color:var(--muted);text-align:left;background:var(--surface-2);padding:8px 12px;
  border-bottom:1px solid var(--line);white-space:nowrap}
th[title]{cursor:help}
td{padding:10px 12px;border-top:1px solid var(--line);vertical-align:middle}
tbody tr:first-child td{border-top:0}
th.n,td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.ph td{color:var(--muted)}
.versions .vnum{font-weight:600}
.idcell .mono{font-size:12.5px}.idcell .tags{margin-top:4px}
td.n .sub{font-size:11.5px;color:var(--muted);margin-top:1px}
tr.mv.serving td{background:var(--hi)}tr.mv.serving td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
.smoke{display:inline-flex;align-items:center;gap:5px;cursor:help;white-space:nowrap;vertical-align:middle}
.smoke .ic{width:16px;height:16px;stroke-width:2.5}.smoke.ok{color:var(--ok)}.smoke.bad{color:var(--bad)}
td.act{width:1%;white-space:nowrap}
.btns{display:flex;align-items:center;gap:6px}.btns form{margin:0}
.keep{position:relative;display:inline-grid;place-items:center;width:30px;height:30px;flex:none;border:1px solid var(--line-2);border-radius:4px;
  color:var(--muted);background:var(--surface);cursor:pointer}
.keep input{position:absolute;inset:0;opacity:0;width:100%;height:100%;margin:0;cursor:pointer}
.keep:hover{background:var(--surface-2)}
.keep:has(input:checked){color:var(--accent);border-color:var(--accent);background:var(--hi)}
.keep:has(input:focus-visible){outline:2px solid var(--accent);outline-offset:1px}
.keep:has(input:disabled){opacity:.45;cursor:not-allowed}.keep input:disabled{cursor:not-allowed}
.ref{display:inline-block;font-size:11px;line-height:16px;padding:0 5px;border:1px solid var(--line-2);border-radius:3px;color:var(--muted)}
.delta.up{color:var(--ok)}.delta.flat{color:var(--muted)}.delta.down{color:var(--bad)}
td.n .speed{color:var(--fg);font-weight:600}
.history td{white-space:nowrap}.history td.bcell{width:1%;padding-right:0}
.rn{display:inline-flex;align-items:center;gap:7px;vertical-align:middle}.rn .ic{color:var(--muted)}
tr.gh-err td{color:var(--warn)}

/* buttons */
.btn{display:inline-flex;align-items:center;gap:6px;font:inherit;font-size:13px;font-weight:500;height:30px;padding:0 11px;
  border-radius:4px;border:1px solid var(--line-2);background:var(--surface);color:var(--fg);cursor:pointer;white-space:nowrap}
.btn .ic,.btn .lg{width:16px;height:16px}.btn .i-rocket,.btn .i-gauge{color:var(--accent)}
.btn:hover{background:var(--surface-2);border-color:var(--accent);text-decoration:none}
a.btn{color:var(--fg)}
.btn:disabled{opacity:.45;cursor:not-allowed;border-color:var(--line-2);background:var(--surface)}.btn:disabled .ic{color:inherit}
.btn.sending{opacity:.6;cursor:progress}
.btn:focus-visible,.cd:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:1px}

/* running job */
.job{padding:14px 20px;border-top:1px solid var(--line)}
.job-top{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.job-top b{display:inline-flex;align-items:center;gap:7px}.job-top>.i-clock{color:var(--accent)}
.job-sub{display:inline-flex;align-items:center;gap:5px;color:var(--muted);font-size:12px;cursor:help}.job-sub .ic{width:14px;height:14px}
.job-link{margin-left:auto;display:inline-flex;align-items:center;gap:6px;font-size:13px;padding:4px 0}
.checklist{list-style:none;margin:12px 0 0;padding:0;display:flex;flex-wrap:wrap;gap:6px 22px;font-size:13px}
.checklist li{display:flex;align-items:center;gap:7px;color:var(--faint);cursor:help}
.checklist li.done{color:var(--muted)}.checklist li.now{color:var(--fg);font-weight:500}.checklist li.bad{color:var(--bad);font-weight:500}
.ck{width:16px;height:16px;display:grid;place-items:center;flex:none;border-radius:50%;box-shadow:inset 0 0 0 1.5px var(--line-2)}
.checklist li.done .ck,.checklist li.now .ck,.checklist li.bad .ck,.checklist li.skip .ck{box-shadow:none}
.checklist li.done .ck{color:var(--ok)}
.ck .ic{width:14px;height:14px;stroke-width:2.25}
.queued{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;margin-top:10px;cursor:help}
.spin{width:14px;height:14px;border-radius:50%;border:2px solid var(--line-2);border-top-color:var(--accent);display:inline-block;
  flex:none;animation:spin .8s linear infinite;vertical-align:-2px}
.spin.sm{width:12px;height:12px;margin-right:7px}.ck .spin.sm{margin:0}
@keyframes spin{to{transform:rotate(360deg)}}

/* charts */
.charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.charts .wide{grid-column:1/-1}
.chart{margin:0}
.chart figcaption{display:flex;align-items:baseline;gap:8px;margin-bottom:8px;font-size:13px}
.chart figcaption b{font-weight:600}.chart figcaption span{color:var(--muted);font-size:12px}
.chart figcaption span[title]{cursor:help}
.chart svg{display:block;width:100%;height:auto;overflow:visible}
.gl{stroke:var(--line);stroke-width:1}.gl.base{stroke:var(--line-2)}
.yl,.xl,.al,.pl{font-family:SANS;font-size:12px;fill:var(--faint)}
.yl{text-anchor:end}.xl,.al{text-anchor:middle}.al{fill:var(--muted)}
.pl{fill:var(--muted);font-size:13px;font-weight:600}
.ln{fill:none;stroke-width:1.75;stroke-linejoin:round}.ln.dash{stroke-dasharray:5 4}
.pt{stroke:var(--surface);stroke-width:1.5}
.dot-pt{fill:var(--c);stroke:var(--surface);stroke-width:2}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:8px;font-size:12px;color:var(--muted)}
.legend span{display:flex;align-items:center;gap:6px}
.legend i{width:14px;height:0;border-top:2px solid var(--c)}.legend i.dash{border-top-style:dashed}
.only-narrow{display:none!important}

footer{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-top:32px;padding-top:12px;
  border-top:1px solid var(--line);color:var(--faint);font-size:12px}
footer .src-list{display:inline-flex;align-items:center;gap:8px}

@media (max-width:1180px){
  .summary{grid-template-columns:repeat(2,minmax(0,1fr))}
  .cell:nth-child(3){border-left:0}.cell:nth-child(n+3){border-top:1px solid var(--line)}
  .charts{grid-template-columns:repeat(2,minmax(0,1fr))}
  .charts .wide:nth-last-child(4){grid-column:auto}  /* four charts: 2 × 2, the trade-off chart in its compact form */
  .charts .wide:nth-last-child(4) .only-wide{display:none!important}.charts .wide:nth-last-child(4) .only-narrow{display:block!important}
  .charts .wide:nth-last-child(4) .only-narrow :is(.yl,.xl,.al){font-size:15px}.charts .wide:nth-last-child(4) .only-narrow .pl{font-size:17px}
}
@media (max-width:1000px){
  .links a span{display:none}
  .hw{grid-template-columns:1fr}.meters{grid-template-columns:repeat(3,minmax(0,1fr))}
  .plan{padding:10px 12px}.pt-n{white-space:normal}
  /* model versions: one block per version instead of a wide table */
  table.versions,table.versions tbody,table.versions tr,table.versions td{display:block}
  table.versions thead{display:none}
  table.versions tr{border-top:1px solid var(--line);padding:10px 14px}
  table.versions tbody tr:first-child{border-top:0}
  table.versions td{border:0;padding:3px 0;display:flex;justify-content:space-between;align-items:baseline;gap:12px;text-align:right}
  table.versions td[data-l]::before{content:attr(data-l);color:var(--muted);font-size:12px;text-align:left}
  table.versions tr{display:grid;grid-template-columns:auto minmax(0,1fr);column-gap:10px}
  table.versions td:not(.vcell):not(.idcell){grid-column:1/-1}
  table.versions td.vcell{display:block}
  table.versions td.idcell{display:block;text-align:left;min-width:0}
  table.versions td.idcell .mono{overflow-wrap:anywhere}
  table.versions td.act{display:block;width:auto;text-align:left;padding-top:8px}
  table.versions td.n .sub{display:inline;margin-left:8px}
  tr.mv.serving td:first-child{box-shadow:none}tr.mv.serving{box-shadow:inset 3px 0 0 var(--accent);background:var(--hi)}
  .btns form{flex:1}.btns .btn{width:100%;justify-content:center}
}
@media (max-width:760px){
  .wrap{padding:0 14px}
  .top-in{gap:10px}.brand em{display:none}
  .links a{padding:0 10px}.links .lg{width:18px;height:18px}
  .me .uname span{display:none}
  .page-head{flex-direction:column;align-items:flex-start;padding-top:18px}
  h1{font-size:19px}
  .stack{gap:6px 14px;font-size:12px}
  .sec-head{flex-direction:column;gap:2px}.aside{text-align:left;flex-wrap:wrap}
  .summary{grid-template-columns:1fr}.cell+.cell{border-left:0;border-top:1px solid var(--line)}
  .meters{grid-template-columns:repeat(2,minmax(0,1fr))}.spec{margin-left:0;width:100%}.meter{padding:8px 14px 12px}
  .hw-head,.hw-foot,.mcap{padding-left:14px;padding-right:14px}.pools li{padding:8px 14px}
  .plan-row{grid-template-columns:1fr;gap:0;border:1px solid var(--line);border-radius:4px;background:var(--surface)}
  .plan{display:grid;grid-template-columns:20px minmax(0,1fr) auto;column-gap:10px;align-items:center;border:0;border-radius:0;padding:9px 14px}
  .plan+.plan{border-top:1px solid var(--line)}.plan.todo{border-style:solid;background:none}
  .pt-top{display:contents}.plan .pt-top .lg{grid-row:1/3}.pt-st{grid-column:3;grid-row:1/3}
  .plan b{grid-column:2}.pt-n{grid-column:2;white-space:nowrap}
  .flow{padding:16px 4px 12px}.nm{width:40px;height:40px}.nm .lg,.nm .ic{width:20px;height:20px}
  .node::after{top:20px;left:calc(50% + 26px);right:calc(-50% + 26px)}.nl{font-size:11px}
  .job{padding:12px 14px}.checklist{flex-direction:column;gap:6px}
  .charts{grid-template-columns:1fr}
  .only-wide{display:none!important}.only-narrow{display:block!important}
  .tw table:not(.versions){min-width:480px}
  .history .whocell,.history th:nth-child(3){display:none}
  .chart figcaption{flex-direction:column;gap:0}
  /* line charts are drawn 420 units wide, the trade-off chart 600: larger text in SVG units stays readable */
  .yl,.xl,.al{font-size:14px}.chart .only-narrow .yl,.chart .only-narrow .xl,.chart .only-narrow .al{font-size:19px}
  .chart .only-narrow .pl{font-size:21px}.ln{stroke-width:2.25}
  .btn,.keep{height:44px}.keep{width:44px}
  .vnum{display:inline-flex;align-items:center;min-height:44px;min-width:44px}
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
    var q=f.dataset.confirm,keep=f.id&&document.querySelector('input[form="'+f.id+'"]');
    if(keep)q+="\\n"+(keep.checked?f.dataset.keepOn:f.dataset.keepOff);
    if(!window.confirm(q)){e.preventDefault();return}
    var b=f.querySelector("button");
    if(b){b.classList.add("sending");var s=b.querySelector("span");if(s)s.textContent="Đang gửi…"}
  });
});
var every=parseInt(document.body.dataset.refresh||"0",10),cd=document.getElementById("countdown");
if(every>0&&cd){
  var left=every,label=cd.querySelector("span"),paused=false;
  cd.addEventListener("click",function(){
    paused=!paused;cd.setAttribute("aria-pressed",paused?"true":"false");left=every;
    label.textContent=paused?"tạm dừng":left+" s";
    cd.title=paused?"Tiếp tục tự cập nhật":"Tạm dừng tự cập nhật";
  });
  setInterval(function(){
    if(paused)return;
    if(document.querySelector(".keep input:checked,.btn.sending")){left=every;label.textContent="chờ";return}
    left-=1;label.textContent=left+" s";
    if(left<=0)location.reload();
  },1000);
}
var hw=document.getElementById("hw-body");
if(hw&&hw.dataset.live&&!(every>0)){
  setInterval(function(){
    if(document.visibilityState!=="visible")return;
    fetch("hw",{credentials:"same-origin"}).then(function(r){return r.ok?r.text():null})
      .then(function(t){if(t)hw.innerHTML=t}).catch(function(){});
  },10000);
}
})();"""


def _csp_hash(script: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(script.encode()).digest()).decode() + "'"


SECURITY_HEADERS = {
    "Content-Security-Policy": (f"default-src 'none'; script-src {_csp_hash(THEME_JS)} {_csp_hash(PAGE_JS)}; "
                                "style-src 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                                "img-src data:; connect-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"),
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(SECURITY_HEADERS)
    if response.headers.get("content-type", "").startswith("text/html"):
        response.headers["Cache-Control"] = "no-store"
    return response


MARK = ('<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="2.5"/>'
        '<circle cx="12" cy="12" r="2.5" fill="currentColor"/></svg>')
FAVICON = "data:image/svg+xml," + quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#161616"/>'
    '<circle cx="16" cy="16" r="8" fill="none" stroke="#fff" stroke-width="3"/><circle cx="16" cy="16" r="3" fill="#4589ff"/></svg>')


def stack() -> str:
    """What the model and the platform are made of, as logos; details on hover."""
    items = ((logo("pytorch", False), "ResNet-18", "Model ResNet-18, train bằng PyTorch"),
             (icon("images"), "CIFAR-10", "Dataset CIFAR-10: 10 lớp, ảnh 32×32"),
             (logo("onnx", False), "ONNX", "Model xuất ra ONNX, rồi build thành engine TensorRT"),
             (logo("nvidia", False), "TensorRT · Triton", "Engine TensorRT, phục vụ bằng NVIDIA Triton Inference Server"),
             (icon("chip"), "L4", "GPU NVIDIA L4 (g6.xlarge), chỉ bật khi cần"),
             (logo("kubernetes", False), "EKS", "Kubernetes: cluster EKS apollo-mlops"),
             (icon("cloud"), "Seoul", "AWS ap-northeast-2"))
    return '<div class="stack">' + "".join(f'<span title="{esc(tip)}">{m}{esc(label)}</span>' for m, label, tip in items) + "</div>"


OK_TEXT = {"release": "Đã gửi Release", "benchmark": "Đã gửi Benchmark"}
ERR_TEXT = {"token": "Chỉ xem: Portal chưa có GitHub token", "denied": "Tài khoản này chỉ được xem",
            "mlflow": "Không đọc được MLflow, thử lại sau", "dup": "Version này đang chạy tác vụ đó rồi",
            "github": "GitHub từ chối yêu cầu", "network": "Không gọi được GitHub, thử lại sau"}


def flash_html(flash: dict, can_trigger: bool, why_not: str) -> str:
    out, ver = "", f' v{flash["v"]}' if flash["v"] else ""
    if flash["ok"]:
        out += (f'<div class="flash ok" role="status">{icon("check")}<b>{OK_TEXT[flash["ok"]]}{ver}</b>'
                f'<a href="#flow">Xem tiến độ</a></div>')
    if flash["err"]:
        detail = f' title="HTTP {flash["s"]}"' if flash["s"] else ""
        out += f'<div class="flash bad" role="alert"{detail}>{icon("x")}<b>{ERR_TEXT[flash["err"]]}</b></div>'
    if not can_trigger and flash["err"] not in ("token", "denied"):
        out += f'<div class="flash info">{icon("lock")}<b>Chế độ chỉ xem</b><span class="muted">{esc(why_not)}</span></div>'
    return out


def render(user: str, data: dict, flash: dict) -> str:
    versions, serving, runs = data["versions"], data["serving"], data["runs"]
    active = sorted((d for d in runs if d["status"] in ACTIVE_STATUSES),
                    key=lambda d: (d["status"] != "in_progress", d["created"] or ""))
    busy: dict[int, dict] = {}
    for d in active:
        if d["version"] is not None:
            busy.setdefault(d["version"], d)
    token = github_token() is not None
    can_trigger = token and may_trigger(user)
    why_not = "thiếu GitHub token" if not token else "tài khoản này chỉ được xem"
    starting = "error" not in serving and serving.get("replicas", 0) > serving.get("ready", 0)
    pending = flash["pending"] and not active
    refresh = REFRESH_S if (active or starting or pending) else 0
    ctx = {"busy": busy, "can_trigger": can_trigger, "why_not": why_not, "queue": bool(active),
           "triton": triton_state(serving, data["pods"]), "serving_mv": serving_version(versions, serving),
           "base": baseline_ref(versions), "last": last_finished(runs)}

    countdown = (f'<button id="countdown" class="cd" type="button" aria-pressed="false" title="Tạm dừng tự cập nhật">'
                 f'{icon("refresh")}{icon("pause")}<span>{refresh} s</span>{vh("tự cập nhật")}</button>') if refresh else ""
    refresh_attr = f' data-refresh="{refresh}"' if refresh else ""
    gh = f"https://github.com/{esc(GITHUB_REPO)}"
    registry_error = data["registry_error"]
    nav = "".join(f'<a href="{esc(url)}" title="{label}" aria-label="{label}">{logo(slug, False)}<span>{short}</span></a>'
                  for url, slug, label, short in ((MLFLOW_PUBLIC_URL, "mlflow", "MLflow", "MLflow"),
                                                  (GRAFANA_URL, "grafana", "Grafana", "Grafana"),
                                                  (ARGOCD_URL, "argo", "Argo CD", "Argo CD"),
                                                  (f"{gh}/actions", "github", "GitHub Actions", "Actions")))
    body = (summary(serving, data["pods"], versions, active, runs, data["gh_error"], pending)
            + flow_panel(active, current_stage(active))
            + hardware_section(data["gpu"], data["nodes"], poll=not refresh)
            + ("" if registry_error else plan_progress(versions))
            + versions_table(versions, ctx, registry_error)
            + ("" if registry_error else charts(versions, data["metrics"])))
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(REGISTERED_MODEL)} · Apollo Model Portal</title><link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<script>{THEME_JS}</script><style>{CSS}</style></head><body{refresh_attr}>
<header class="top"><div class="wrap top-in">
<div class="brand">{MARK}Apollo<em>Model Portal</em></div>
<nav class="links" aria-label="Công cụ">{nav}</nav>
<div class="me"><span class="uname" title="Đăng nhập bằng tài khoản MLflow">{icon("user")}<span>{esc(user)}</span></span><button id="theme" class="tbtn" type="button" title="Sáng / tối" aria-label="Đổi giao diện sáng / tối">{icon("moon")}{icon("sun")}</button></div>
</div></header>
<main class="wrap">
<div class="page-head"><div><h1>{esc(REGISTERED_MODEL)}</h1>{stack()}</div>
<div class="head-r">{countdown}<a class="lbtn" href="{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}">{logo("mlflow", False)}MLflow{icon("ext")}</a></div></div>
{flash_html(flash, can_trigger, why_not)}{body}
<section>{heading("Lịch sử chạy", "giờ Việt Nam (UTC+7)", "history-h")}<div class="panel tw"><table class="history" aria-labelledby="history-h">
<thead><tr><th>{vh("Kết quả")}</th><th>Tác vụ</th><th>Người chạy</th><th>Lúc</th><th class="n">Thời lượng</th></tr></thead>
<tbody>{timeline(runs, data["gh_error"])}</tbody></table></div></section>
<footer><span>Apollo · AIO MLOps 2026</span><span class="src-list" title="Dữ liệu đọc trực tiếp mỗi lần tải trang">Dữ liệu từ {logo("mlflow")}{logo("github")}{logo("kubernetes")}{logo("grafana")}</span></footer>
</main><script>{PAGE_JS}</script></body></html>"""


# ------------------------------------------------------------------ routes

@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok"


def _int(v: str) -> int | None:
    return int(v) if v.isdigit() and len(v) < 11 else None


def load(creds: HTTPBasicCredentials) -> dict:
    """Everything the page shows, fetched in parallel (each source fails on its own)."""
    jobs = {"versions": _pool.submit(model_versions, creds), "serving": _pool.submit(serving_now),
            "pods": _pool.submit(triton_pods), "runs": _pool.submit(collect_runs),
            "gpu": _pool.submit(gpu_status), "nodes": _pool.submit(cluster_nodes)}
    registry_error = None
    try:
        versions = jobs["versions"].result()
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("MLflow registry: %s", e)
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 401:
            _auth_cache.pop(_key(creds), None)
        versions, registry_error = [], f"HTTP {status}" if status else "MLflow không phản hồi"
    metrics_jobs = {mv["version"]: _pool.submit(benchmark_metrics, mv["tags"]["benchmark.run_id"], creds)
                    for mv in versions if mv["tags"].get("benchmark.run_id")}

    def get(name: str, fallback):  # one broken source must not take the page down
        try:
            return jobs[name].result()
        except Exception:
            log.exception("portal source %s", name)
            return fallback
    runs, gh_error = get("runs", ([], "GitHub lỗi"))
    return {"versions": versions, "registry_error": registry_error,
            "serving": get("serving", {"error": "Không đọc được Kubernetes"}), "pods": get("pods", None),
            "runs": runs, "gh_error": gh_error, "gpu": get("gpu", {"gpus": [], "history": None, "error": "Không đọc được Mimir"}),
            "nodes": get("nodes", None), "metrics": {v: f.result() for v, f in metrics_jobs.items()}}


@app.get("/", response_class=HTMLResponse)
def index(ok: str = "", e: str = "", v: str = "", s: str = "", t: str = "",
          creds: HTTPBasicCredentials = Depends(current_user)) -> str:
    sent = _int(t)
    pending = ok in OK_TEXT and sent is not None and 0 <= time.time() - sent <= PENDING_S
    flash = {"ok": ok if pending else "",  # an old or hand-made link shows no "sent" notice
             "err": e if e in ERR_TEXT else "", "v": _int(v), "s": _int(s), "pending": pending}
    return render(creds.username, load(creds), flash)


@app.get("/hw", response_class=HTMLResponse)
def hardware_fragment(creds: HTTPBasicCredentials = Depends(current_user)) -> str:
    """The hardware panel alone, for the page's live refresh while a GPU runs."""
    return hardware(gpu_status(), cluster_nodes())


def _trigger(workflow: str, version: int, creds: HTTPBasicCredentials, extra: dict | None = None) -> RedirectResponse:
    def back(**q) -> RedirectResponse:  # the routes live under /actions/: "../" is the page, also behind a path prefix
        return RedirectResponse("../?" + urlencode(q), status_code=303)

    if not may_trigger(creds.username):
        return back(e="denied")
    if not github_token():
        return back(e="token")
    try:
        known = {mv["version"] for mv in model_versions(creds)}
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("MLflow registry during %s: %s", workflow, e)
        return back(e="mlflow")
    if version not in known:
        raise HTTPException(404, f"{REGISTERED_MODEL} v{version} không có trong registry")
    runs, _ = collect_runs()
    if any(d["version"] == version and d["workflow"] == workflow and d["status"] in ACTIVE_STATUSES for d in runs):
        return back(e="dup", v=version)
    inputs = {"model_name": REGISTERED_MODEL, "model_version": str(version), "requested_by": f"portal:{creds.username}", **(extra or {})}
    try:
        dispatch(workflow, inputs)
    except Refused as r:
        return back(e=r.code, **({"s": r.status} if r.status else {}))
    log.info("dispatch %s v%s by %s", workflow, version, creds.username)
    return back(ok=workflow, v=version, t=int(time.time()))


@app.post("/actions/release", dependencies=[Depends(same_origin)])
def release(version: int = Form(...), creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _trigger("release", version, creds)


@app.post("/actions/benchmark", dependencies=[Depends(same_origin)])
def benchmark(version: int = Form(...), keep_serving: str = Form("false"),
              creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _trigger("benchmark", version, creds, {"keep_serving": "true" if keep_serving == "true" else "false"})
