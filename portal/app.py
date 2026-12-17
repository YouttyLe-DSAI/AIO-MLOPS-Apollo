"""Model Portal: pick a Model version from the MLflow registry and trigger a release or a benchmark.

Architecture box "Model Portal (FastAPI): pick version, trigger a release". The portal holds no
state of its own:

- Login = an MLflow account (HTTP Basic, checked against MLflow); registry reads use the caller's
  own credentials, so MLflow permissions apply as they do in the MLflow UI. PORTAL_OPERATORS (comma-
  separated MLflow usernames) limits who may press Release / Benchmark; empty = every MLflow user.
- "Serving now" = the Triton Deployment and its pods in namespace `serving`; the hardware panel reads
  the cluster's nodes (in-cluster ServiceAccount, read-only) and the GPU metrics that the DCGM exporter
  writes to Mimir (live values and the last 30 days).
- Cost = billing.py: the month's AWS bill (Budgets, Cost Explorer; Pod Identity role, read-only) and an
  hourly estimate from the running nodes and volumes at AWS's public prices.
- Release / Benchmark = GitHub Actions workflow_dispatch (release.yml / benchmark.yml) with a
  fine-grained token (Actions: read and write on this repo only), mounted from Secret portal-github.
  Without that Secret the portal is read-only. serve.yml turns Triton on / off the same way.
- Logs = /runs/<id>: GitHub's log of a finished run; while it runs, the Jobs' output from Loki.
- The same data and actions as JSON for scripts and the CLI (apollo.py): api.py, under /api.

The page is laid out like an operations console: little text, icons and tool logos (logos.py), details
in tooltips. From the top: the stack, a summary strip (what Triton serves, its numbers, what is running),
the deployment flow (each step leads to its section; live checklist while a workflow runs, and the page reloads
itself), the hardware (GPU meters, node pools), the cost (this month against the budget, cost per day, what the
running nodes cost per hour), progress against the five variant groups of the Charter,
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
import json
import logging
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote, urlencode, urlsplit

import httpx
from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from starlette.exceptions import HTTPException as StarletteHTTPException

import billing
import dev
import publish
from logos import LOGOS

MLFLOW_URL = os.environ.get("MLFLOW_URL", "http://mlflow.mlflow.svc.cluster.local")
MLFLOW_PUBLIC_URL = os.environ.get("MLFLOW_PUBLIC_URL", "https://mlflow.3-39-32-158.sslip.io")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "https://grafana.3-39-32-158.sslip.io")
ARGOCD_URL = os.environ.get("ARGOCD_URL", "https://argocd.3-39-32-158.sslip.io")
LOKI_URL = os.environ.get("LOKI_URL", "http://loki.monitoring.svc:3100")
MIMIR_URL = os.environ.get("MIMIR_URL", "http://mimir.monitoring.svc:9009/prometheus")
REGISTERED_MODEL = os.environ.get("REGISTERED_MODEL", "resnet18-cifar10")  # shown first when Triton serves nothing known
GITHUB_REPO = os.environ.get("GITHUB_REPO", "YouttyLe-DSAI/AIO-MLOPS-Apollo")
GITHUB_TOKEN_FILE = Path(os.environ.get("GITHUB_TOKEN_FILE", "/var/run/secrets/portal-github/token"))
TRITON_NAMESPACE = os.environ.get("TRITON_NAMESPACE", "serving")
TRITON_DEPLOYMENT = os.environ.get("TRITON_DEPLOYMENT", "triton")
GPU_NODE_MAX = int(os.environ.get("GPU_NODE_MAX", "2"))  # node group gpu-l4 (Terraform var.gpu_node_max)
PORTAL_OPERATORS = frozenset(u.strip() for u in os.environ.get("PORTAL_OPERATORS", "").split(",") if u.strip())
PORTAL_ADMINS = frozenset(u.strip() for u in os.environ.get("PORTAL_ADMINS", "").split(",") if u.strip())  # may replace the GitHub token
GIT_SHA = os.environ.get("GIT_SHA", "")  # the commit this image was built from
SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
WORKFLOWS = {"release": "release.yml", "benchmark": "benchmark.yml", "serve": "serve.yml",
             "compress": "compress.yml", "data": "data.yml", "train": "train.yml"}
WF_LABEL = {"release": "Release", "benchmark": "Benchmark"}
ACTIVE_STATUSES = {"queued", "in_progress", "waiting", "requested", "pending"}
CONCURRENCY = (1, 2, 4, 8, 16, 32)  # benchmark matrix (infra/benchmark/benchmark.yaml)
LOCAL_TZ = timezone(timedelta(hours=7), "ICT")  # giờ Việt Nam (no daylight saving)
REFRESH_S = 10  # page reload interval while a workflow runs
PENDING_S = 90  # after a click, keep reloading until the run shows up on GitHub
TIMEOUT = httpx.Timeout(8.0, connect=3.0)
AUTH_TTL_S = 60
TAG_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")  # image tags (serving/fetch_model.py)
MODEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")  # model names release.yml / benchmark.yml accept
MLFLOW_DOWN = "MLflow tạm thời không phản hồi, thử lại sau ít phút"

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Apollo Model Portal", docs_url=None, redoc_url=None, openapi_url=None)
security = HTTPBasic(realm="Apollo Model Portal (MLflow account)")
_auth_cache: dict[str, float] = {}  # HMAC(user:password) -> expiry
_AUTH_SALT = os.urandom(32)  # per process: the cache keys are useless outside this pod
_runs_cache: dict[str, tuple[float, list, str | None]] = {}  # workflow -> (expiry, runs, error)
_steps_cache: dict[tuple[int, int], tuple[float, list]] = {}  # (run id, attempt)
_log_cache: dict[tuple[int, int], list[str]] = {}  # (run id, attempt) -> log of a finished run
_metrics_cache: dict[str, dict[str, float]] = {}  # benchmark run_id -> metrics (a finished run never changes)
_metrics_failed: dict[str, float] = {}  # run_id -> retry after
_hw_cache: dict[str, tuple[float, object]] = {}
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="portal")
_steps_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="steps")  # GitHub jobs API, one call per run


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

def _mlflow(path: str, creds: HTTPBasicCredentials, params: dict) -> dict:
    r = httpx.get(f"{MLFLOW_URL}/api/2.0/mlflow/{path}", params=params, auth=(creds.username, creds.password), timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def _version(raw: dict, model: str = "") -> dict:
    tags = {t["key"]: t["value"] for t in raw.get("tags", [])}
    return {"model": raw.get("name") or model, "version": int(raw["version"]),
            "created": int(raw.get("creation_timestamp", 0)) // 1000, "status": raw.get("status", ""), "tags": tags}


def model_versions(creds: HTTPBasicCredentials, model: str) -> list[dict]:
    """The versions of one registered model, newest first. `model` must match MODEL_RE (it goes into the filter)."""
    d = _mlflow("model-versions/search", creds, {"filter": f"name='{model}'", "max_results": 200})
    return sorted((_version(mv, model) for mv in d.get("model_versions", [])), key=lambda m: m["version"], reverse=True)


def registry(creds: HTTPBasicCredentials) -> list[dict]:
    """Every registered model the caller may read, with its versions (newest first); sorted by name."""
    models: dict[str, dict] = {}

    def pages(path: str, size: int):
        token = None
        for _ in range(20):
            d = _mlflow(path, creds, {"max_results": size, **({"page_token": token} if token else {})})
            yield d
            token = d.get("next_page_token")
            if not token:
                return
    for d in pages("registered-models/search", 100):
        for m in d.get("registered_models", []):
            models[m["name"]] = {"name": m["name"], "description": m.get("description") or "",
                                 "updated": int(m.get("last_updated_timestamp", 0)) // 1000, "versions": []}
    for d in pages("model-versions/search", 1000):
        for raw in d.get("model_versions", []):
            mv = _version(raw)
            models.setdefault(mv["model"], {"name": mv["model"], "description": "", "updated": 0, "versions": []})["versions"].append(mv)
    for m in models.values():
        m["versions"].sort(key=lambda mv: mv["version"], reverse=True)
    return sorted(models.values(), key=lambda m: m["name"].lower())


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


QUANTITY_RE = re.compile(r"^(\d+(?:\.\d+)?)(Ki|Mi|Gi|Ti|k|M|G|T)?$")
QUANTITY_UNIT = {"Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, None: 1}


def cluster_volumes() -> float | None:
    """Total size of the persistent volumes (EBS, billed per GiB) in GiB; None when not readable."""
    cached = _hw_cache.get("volumes")
    if cached and cached[0] > time.time():
        return cached[1]
    _, d = k8s("/api/v1/persistentvolumes")
    total = None
    if d is not None:
        total = 0.0
        for pv in d.get("items", []):
            m = QUANTITY_RE.match(str(pv.get("spec", {}).get("capacity", {}).get("storage", "")))
            if m:
                total += float(m.group(1)) * QUANTITY_UNIT[m.group(2)] / 2**30
    _hw_cache["volumes"] = (time.time() + 300, total)
    return total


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

_new_token: dict[str, object] = {"value": None, "until": 0.0}  # a token just replaced, until the mounted file follows


def github_token() -> str | None:
    if _new_token["value"] and _new_token["until"] > time.time():
        return _new_token["value"]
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
        dev.remember_expiry(getattr(r, "headers", None))
        if r.status_code == 200:
            runs = r.json().get("workflow_runs", [])
        elif r.status_code == 404 and workflow in ("data", "train"):
            runs = []  # these files are not on main yet
        else:
            error = github_error(r.status_code)
    except (httpx.HTTPError, ValueError) as e:
        log.warning("GitHub runs of %s: %s", workflow, e)
        error = "GitHub không phản hồi"
    if runs is None:
        runs = cached[1] if cached else []
    _runs_cache[workflow] = (time.time() + 8, runs, error)
    return runs, error


def run_steps(run_id: int, finished: bool = False, attempt: int = 1) -> list[dict]:
    """Steps (name, status, conclusion, started_at, completed_at) of a run's latest attempt: the live checklist
    and the cost estimate.

    Kept 8 s while the run is going; once it is finished, a day (its steps no longer change; a re-run is a new
    attempt, so a new key), or 10 minutes after a failed call so a broken token does not cost 8 calls per page.
    """
    key = (run_id, attempt)
    cached = _steps_cache.get(key)
    if cached and cached[0] > time.time():
        return cached[1]
    steps: list[dict] = []
    ok = False
    try:
        r = httpx.get(f"https://api.github.com/repos/{GITHUB_REPO}/actions/runs/{run_id}/jobs",
                      headers=github_headers(), timeout=TIMEOUT)
        ok = r.status_code == 200
        if ok:
            steps = [s for job in r.json().get("jobs", []) for s in job.get("steps", [])]
    except (httpx.HTTPError, ValueError):
        ok = False
    _steps_cache[key] = (time.time() + (8 if not finished else 86400 if ok else 600), steps)
    if len(_steps_cache) > 200:  # forget the oldest runs
        for k in sorted(_steps_cache, key=lambda k: _steps_cache[k][0])[:50]:
            _steps_cache.pop(k, None)
    return steps


HISTORY_N = 8  # runs in the history table
SERVE_RE = re.compile(r"^serve (?P<action>on|off)(?: \((?P<by>[^)]*)\))?$")
SERVE_TITLE = {"on": "Bật Triton", "off": "Tắt Triton"}
COMPRESS_RE = re.compile(r"^compress (?P<action>all|fp16|int8|pruned|distilled)(?: \((?P<by>[^)]*)\))?$")
# What compress.yml builds from the baseline: name and time on the L4 (run of 2026-12-17, plus a few minutes to start the GPU)
COMPRESS = {"fp16": ("FP16", "khoảng 5 phút"), "int8": ("INT8", "khoảng 10 phút"), "pruned": ("Pruning", "khoảng 10 phút"),
            "distilled": ("Distillation", "khoảng 2 giờ, gồm train teacher ResNet-50"), "all": ("Tất cả", "khoảng 2 giờ")}
TRAIN_RE = re.compile(r"^train (?P<action>trial|full) seed (?P<seed>\d+)(?: \((?P<by>[^)]*)\))?$")
TRAIN = {"trial": ("Chạy thử", "3 epoch"), "full": ("Đầy đủ", "100 epoch")}
DATA_RE = re.compile(r"^(?P<action>data)(?: \((?P<by>[^)]*)\))?$")
ACTION_RE = {"serve": SERVE_RE, "compress": COMPRESS_RE, "train": TRAIN_RE, "data": DATA_RE}
BUILDS = ("compress", "train")  # workflows that make a model on the L4: one at a time (concurrency group compress-dev)
TITLE_RE = re.compile(r"^(?P<wf>release|benchmark) (?P<model>\S+) v(?P<ver>\d+)(?: \((?P<by>[^)]*)\))?$")


def describe(workflow: str, r: dict) -> dict:
    """A GitHub run in the portal's terms; run-name is '<workflow> <model> v<N> (<requested_by>)'."""
    title = r.get("display_title") or r.get("name") or workflow
    m = TITLE_RE.match(title)
    sv = ACTION_RE[workflow].match(title) if workflow in ACTION_RE else None
    if sv:
        title = {"serve": lambda: SERVE_TITLE[sv["action"]], "compress": lambda: f'Tạo {COMPRESS[sv["action"]][0]}',
                 "train": lambda: f'Train {TRAIN[sv["action"]][0].lower()} · seed {sv["seed"]}', "data": lambda: "Kiểm tra dữ liệu"}[workflow]()
    actor = (r.get("triggering_actor") or r.get("actor") or {}).get("login", "")
    attempt = r.get("run_attempt")
    return {"id": r.get("id"), "attempt": attempt if isinstance(attempt, int) and attempt > 0 else 1,
            "workflow": m["wf"] if m else workflow, "title": title,
            "action": sv["action"] if sv else None, "model": m["model"] if m else None,
            "version": int(m["ver"]) if m else None, "by": (m or sv)["by"] if (m or sv) and (m or sv)["by"] else actor,
            "url": r.get("html_url", ""), "status": r.get("status", ""), "conclusion": r.get("conclusion") or "",
            "created": r.get("created_at"), "started": r.get("run_started_at") or r.get("created_at"),
            "updated": r.get("updated_at")}


def run_info(run_id: int) -> dict | None:
    """One run of the portal's workflows, described; None when it does not exist or belongs to another workflow.
    Raises Refused when GitHub cannot be read."""
    try:
        r = httpx.get(f"https://api.github.com/repos/{GITHUB_REPO}/actions/runs/{run_id}", headers=github_headers(), timeout=TIMEOUT)
        raw = r.json() if r.status_code == 200 else {}
    except (httpx.HTTPError, ValueError) as e:
        log.warning("GitHub run %s: %s", run_id, e)
        raise Refused("network") from e
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        raise Refused("github_read", r.status_code)
    file = str(raw.get("path", "")).split("@")[0].rsplit("/", 1)[-1]
    wf = next((k for k, f in WORKFLOWS.items() if f == file), None)
    if wf is None:
        return None
    d = describe(wf, raw)
    d["steps"] = run_steps(run_id, d["status"] not in ACTIVE_STATUSES, d["attempt"])
    return d


LOG_NOISE = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ?|\x1b\[[0-9;]*[A-Za-z]", re.M)  # GitHub's timestamps, ANSI colours
LOG_LINES = 5000


def run_log(d: dict) -> tuple[list[str], str, str | None]:
    """(lines, source, error) of one run. GitHub hands out a log only when the job is finished; until then the
    output of the Jobs in namespace `release` comes from Loki (release and benchmark go one at a time, compress too)."""
    if d["status"] in ACTIVE_STATUSES:
        return (*live_log(d), None) if d["workflow"] != "serve" and d["status"] == "in_progress" else ([], "github", None)
    key = (d["id"], d["attempt"])
    if key in _log_cache:
        return _log_cache[key], "github", None
    base = f"https://api.github.com/repos/{GITHUB_REPO}/actions"
    try:
        r = httpx.get(f"{base}/runs/{d['id']}/jobs", headers=github_headers(), timeout=TIMEOUT)
        jobs = r.json().get("jobs", []) if r.status_code == 200 else []
        if r.status_code != 200:
            return [], "github", github_error(r.status_code)
        lines: list[str] = []
        for job in jobs:  # the log itself lives on another host: httpx drops the token on that redirect
            r = httpx.get(f"{base}/jobs/{job['id']}/logs", headers=github_headers(), timeout=httpx.Timeout(20.0, connect=3.0),
                          follow_redirects=True)
            if r.status_code in (404, 410):
                return [], "github", "GitHub không còn giữ log của lần chạy này"
            if r.status_code != 200:
                return [], "github", github_error(r.status_code)
            lines += [x.replace("##[group]", "▸ ", 1) for x in LOG_NOISE.sub("", r.text).splitlines() if x != "##[endgroup]"]
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("GitHub log of run %s: %s", d["id"], e)
        return [], "github", "GitHub không phản hồi"
    lines = lines[-LOG_LINES:]
    if len(_log_cache) >= 20:
        _log_cache.pop(next(iter(_log_cache)))
    _log_cache[key] = lines
    return lines, "github", None


def live_log(d: dict) -> tuple[list[str], str]:
    # A model may be built next to a release or a benchmark, so each run only reads its own containers.
    # GitHub's run_started_at counts the time in the queue, when the Jobs still belong to the run before: use the first step
    begun = [t for st in d.get("steps") or [] if (t := parse_time(st.get("started_at")))]
    if not begun:
        return [], "loki"
    start = min(begun)
    try:
        r = httpx.get(f"{LOKI_URL}/loki/api/v1/query_range", timeout=httpx.Timeout(6.0, connect=2.0),
                      params={"query": '{namespace="release", container%s}' % (
                                  f'="{d["workflow"]}"' if d["workflow"] in ("compress", "data", "train") else '!~"compress|data|train"'), "start": str(int(start.timestamp()) * 10**9), "limit": 500,
                              "direction": "backward"})
        streams = r.json().get("data", {}).get("result", []) if r.status_code == 200 else []
    except (httpx.HTTPError, ValueError) as e:
        log.warning("Loki: %s", e)
        streams = []
    rows = sorted(((int(ts), f'[{s.get("stream", {}).get("container", "")}] {line}') for s in streams for ts, line in s.get("values", [])),
                  key=lambda x: x[0])
    return [LOG_NOISE.sub("", line) for _, line in rows], "loki"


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
    shown = [d for i, d in enumerate(runs) if d["id"] and (i < HISTORY_N or d["status"] in ACTIVE_STATUSES)]
    for d, steps in zip(shown, _steps_pool.map(
            lambda d: run_steps(d["id"], d["status"] not in ACTIVE_STATUSES, d["attempt"]), shown)):
        d["steps"] = steps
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
    "chev": '<path d="m6.5 9.5 5.5 5.5 5.5-5.5"/>',
    "layers": '<path d="m12 3.5 8.5 4.5-8.5 4.5L3.5 8 12 3.5Z"/><path d="m3.5 12 8.5 4.5 8.5-4.5M3.5 16l8.5 4.5 8.5-4.5"/>',
    "coin": ('<circle cx="12" cy="12" r="8.5"/><path d="M14.8 9.4c-.4-1-1.5-1.6-2.8-1.6-1.6 0-2.8.8-2.8 2.1 0 2.9 5.8 1.6 5.8 4.4'
             ' 0 1.3-1.3 2.1-3 2.1-1.4 0-2.6-.7-3-1.7M12 6v1.8M12 16.4V18"/>'),
    "trend": '<path d="m3.5 17.5 6-6 4 4 7-7.5"/><path d="M15.5 8h5v5"/>',
    "calendar": '<rect x="4" y="5.5" width="16" height="14" rx="1.5"/><path d="M4 10h16M8.5 3.5v4M15.5 3.5v4"/>',
    "wallet": '<path d="M4 7.5A1.5 1.5 0 0 1 5.5 6H18v3"/><rect x="4" y="9" width="16.5" height="10" rx="1.5"/><path d="M16.5 14h.01"/>',
    "terminal": '<rect x="3.5" y="4.5" width="17" height="15" rx="1.5"/><path d="m7 9.5 3 2.5-3 2.5M12.5 15H17"/>',
    "upload": '<path d="M12 15.5V4M7.5 8.5 12 4l4.5 4.5"/><path d="M4 15v3.5A1.5 1.5 0 0 0 5.5 20h13a1.5 1.5 0 0 0 1.5-1.5V15"/>',
    "key": '<circle cx="8" cy="15.5" r="4"/><path d="m11 12.5 8.5-8.5M16 7.5l3 3M13.5 10l2 2"/>',
    "copy": '<rect x="8.5" y="8.5" width="11" height="11" rx="1.5"/><path d="M15.5 8.5V6A1.5 1.5 0 0 0 14 4.5H6A1.5 1.5 0 0 0 4.5 6v8A1.5 1.5 0 0 0 6 15.5h2.5"/>',
    "branch": '<circle cx="6.5" cy="5.5" r="2"/><circle cx="6.5" cy="18.5" r="2"/><circle cx="17.5" cy="8" r="2"/><path d="M6.5 7.5v9M17.5 10c0 4-5 4-9.5 6.5"/>',
    "code": '<path d="m8.5 7-5 5 5 5M15.5 7l5 5-5 5"/>',
    "server": ('<rect x="4" y="4" width="16" height="7" rx="1.5"/><rect x="4" y="13" width="16" height="7" rx="1.5"/>'
               '<path d="M8 7.5h.01M8 16.5h.01"/>'),
}
WF_ICON = {"release": "rocket", "benchmark": "gauge", "serve": "power", "compress": "layers", "data": "images", "train": "flask"}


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
# details (tooltip), pipeline stage (FLOW_NODES). Steps before the first of these fold into "Chuẩn bị";
# the rest are hidden.
MAIN_STEPS = (
    ("Build TensorRT Engine", "Build engine", "Build TensorRT engine và image Serving trên GPU L4, đẩy lên ECR", 4),
    ("Release the Model version", "Build engine", "Build TensorRT engine trên GPU L4, đẩy lên ECR (bỏ qua nếu đã có)", 4),
    ("Pin the Serving image tag", "Gắn vào Triton", "Ghi tag vào GitOps, Argo CD deploy Triton", 5),
    ("Serve it", "Bật Triton", "Ghi tag + replicas 1 vào GitOps, Argo CD bật Triton trên GPU L4", 5),
    ("Benchmark (", "Đo hiệu năng", "Smoke test + Perf Analyzer (12 cấu hình × 3 lần đo), ghi vào MLflow", 6),
    ("Build and register the variants", "Tạo và đăng ký", "Tạo model trên GPU L4, đo Top-1, đăng ký vào MLflow", 3),
    ("Check and publish the dataset", "Kiểm tra và lưu version", "Tải CIFAR-10, chia tập, 8 phép kiểm tra, lưu vào MLflow", 1),
    ("Train and register the baseline", "Train và đăng ký", "Train trên GPU L4, xuất ONNX, cổng chất lượng, đăng ký vào MLflow", 2),
    ("Set Triton replicas", "Ghi vào GitOps", "Đổi replicas trong GitOps, Argo CD bật / tắt Triton", 5),
    ("Free the GPU", "Tắt GPU", "replicas 0: Cluster Autoscaler trả node L4", 6),
)
PREP_STEP = ("Chuẩn bị", "Runner, đăng nhập AWS (OIDC), kết nối EKS", 4)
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


OWN_STAGE = {"data": 1, "train": 2, "compress": 3}  # FLOW_NODES


def current_stage(active: list[dict]) -> int:
    stages = []
    for d in active:
        if d.get("workflow") in OWN_STAGE:  # data or a new version is being made: nothing is released
            stages.append(OWN_STAGE[d["workflow"]])
            continue
        items = checklist(d.get("steps", []))
        now = [stage for _, s, stage, _ in items if s in ("now", "bad")]
        stages.append(max(now) if now else (items[-1][2] if items else PREP_STEP[2]))
    return max(stages) if stages else 0


def mlflow_model_url(model: str, version: int | None = None) -> str:
    return f"{MLFLOW_PUBLIC_URL}/#/models/{quote(model, safe='')}" + (f"/versions/{version}" if version is not None else "")


def run_url(d: dict) -> str:
    """The portal's own page of a run (steps and log)."""
    return f"runs/{d['id']}" if d.get("id") else d["url"]


def page_url(model: str, anchor: str = "") -> str:
    """This page showing `model` (relative, so it also works behind a path prefix)."""
    return "?" + urlencode({"m": model}) + (f"#{anchor}" if anchor else "")


FLOW_NODES = (  # the platform flow: label, tooltip, mark, the section of this page that shows it
    ("Dữ liệu", "CIFAR-10: chia tập, kiểm tra, lưu version", icon("images"), "#training"),
    ("Train", "Train baseline ResNet-18 trên GPU L4", logo("pytorch", False), "#training"),
    ("Đăng ký", "MLflow Model Registry: các version đã đăng ký", logo("mlflow", False), "#versions"),
    ("Release", "Build TensorRT engine trên L4, đẩy image lên ECR: bấm Release ở dòng của version", icon("rocket"), "#versions"),
    ("Deploy", "Argo CD đồng bộ Triton từ GitOps", logo("argo", False), "#triton"),
    ("Benchmark", "Smoke test + Perf Analyzer trên Triton: kết quả đo", icon("gauge"), "#charts"),
    ("Theo dõi", "GPU và node đang chạy", logo("grafana", False), "#hw"),
)


def pipeline(stage: int) -> str:
    out = []
    for i, (name, tip, mark, url) in enumerate(FLOW_NODES, 1):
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
    ("Baseline FP32", "onnx", "Model train từ đầu, ONNX FP32", lambda v, p: v == "baseline" and p == "FP32"),
    ("TensorRT FP16", "nvidia", "Baseline, engine build ở FP16", lambda v, p: v == "baseline" and p == "FP16"),
    ("PTQ INT8", "nvidia", "Post-training quantization INT8, calibration từ ảnh train",
     lambda v, p: p == "INT8" and (v == "baseline" or v.startswith(("ptq", "int8", "quant")))),
    ("Distillation", "pytorch", "Knowledge distillation: student học từ teacher", lambda v, p: v.startswith(("distil", "kd"))),
    ("Pruning", "pytorch", "Structured pruning: kiến trúc nhỏ hơn, đã fine-tune", lambda v, p: v.startswith("prun")),
)
TILE_STATE = {"ok": "Đã benchmark", "reg": "Đã đăng ký, chưa benchmark", "todo": "Chưa có"}


def plan_counts(versions: list[dict]) -> tuple[int, int]:
    """(variant groups benchmarked, variant groups registered) out of the five in PLAN."""
    hits = [[mv for mv in versions if match(variant_of(mv["tags"]), precision_of(mv["tags"]))] for *_, match in PLAN]
    return sum(any(benchmarked(mv) for mv in h) for h in hits), sum(bool(h) for h in hits)


PLAN_COMPRESS = {"TensorRT FP16": "fp16", "PTQ INT8": "int8", "Distillation": "distilled", "Pruning": "pruned"}


def plan_progress(versions: list[dict], model: str, ctx: dict) -> str:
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
        act = ""
        if state == "todo" and name in PLAN_COMPRESS and model == REGISTERED_MODEL and any(
                variant_of(mv["tags"]) == "baseline" and precision_of(mv["tags"]) == "FP32" for mv in versions):
            act = workspace.compress_form(PLAN_COMPRESS[name], ctx, "Tạo")
        tiles.append(f'<li class="plan {state}" title="{esc(desc)} · {TILE_STATE[state]}"><div class="pt-top">{logo(mark, False)}'
                     f'<span class="pt-st" role="img" aria-label="{TILE_STATE[state]}">{badge}</span></div><b>{name}</b>'
                     f'<div class="pt-n">{nums}</div>{act}</li>')
    total = len(PLAN)
    aside = f'<code>{esc(model)}</code> · <b>{n_bench}/{total}</b> đã benchmark · <b>{n_reg}/{total}</b> đã đăng ký'
    return (f'<section>{heading("Tiến độ theo kế hoạch", aside, "plan")}'
            f'<ol class="plan-row" aria-labelledby="plan">{"".join(tiles)}</ol></section>')


HANDOFF_URL = f"https://github.com/{GITHUB_REPO}/blob/main/docs/handoff-checklist.md"
COND_STATE = {"ok": "Đạt", "part": "Đạt một phần", "no": "Chưa đạt", "manual": "Cần người xác nhận"}
SMOKE_PP = 0.5  # infra/benchmark/benchmark.yaml smoke_test.tolerance_pp


def conditions(versions: list[dict]) -> list[dict]:
    """The Charter's success criteria (§9) checked against what the registry holds: {"id", "name", "state", "detail"}.
    Only facts the platform can see count as ok; the rest says that a person has to confirm it."""
    real = [mv for mv in versions if not is_placeholder(mv)]
    done = [mv for mv in real if benchmarked(mv)]
    n, total = len(done), len(PLAN)
    groups = [(name, any(match(variant_of(mv["tags"]), precision_of(mv["tags"])) for mv in done)) for name, *_, match in PLAN]
    missing = [name for name, ok in groups if not ok]

    def share(good: int) -> str:  # over the benchmarked versions
        return "no" if not n or not good else "ok" if good == n else "part"

    def smoke_ok(t: dict) -> bool:
        a, b = num(t.get("benchmark.smoke_top1")), num(t.get("offline_top1_accuracy"))
        return a is not None and b is not None and abs(a - b) * 100 <= SMOKE_PP + 1e-9
    smoke = sum(smoke_ok(mv["tags"]) for mv in done)
    full = sum(bench_status(mv) == "completed" for mv in done)
    trace = sum(bool(mv["tags"].get("benchmark.run_id") and mvid_of(mv)) for mv in done)
    int8 = [mv for mv in real if precision_of(mv["tags"]) == "INT8"]
    calib = sum((mv["tags"].get("dataset.calibration_source") or "").strip().lower().startswith("train") for mv in int8)
    pruned = [mv for mv in real if variant_of(mv["tags"]).startswith("prun")]
    none = "chưa có version nào được benchmark"
    smaller = [(a, b) for mv in pruned if (a := num(mv["tags"].get("compression.params"))) and (b := num(mv["tags"].get("compression.baseline_params")))
               and a < b and (num(mv["tags"].get("compression.macs")) or math.inf) < (num(mv["tags"].get("compression.baseline_macs")) or 0)]
    return [
        {"id": "variants", "name": "Đủ các nhóm variant", "state": "ok" if not missing else "part" if len(missing) < total else "no",
         "detail": f"{total - len(missing)}/{total}" + (f" · thiếu {', '.join(missing)}" if missing else "")},
        {"id": "quality", "name": "Kiểm tra chất lượng trước khi đo", "state": share(smoke),
         "detail": f"{smoke}/{n} version qua smoke test (lệch ≤ {SMOKE_PP} pp)" if n else none},
        {"id": "repeats", "name": "Warm-up và 3 lần đo mỗi điểm", "state": share(full),
         "detail": f"{full}/{n} version đo đủ ma trận" if n else none},
        {"id": "calibration", "name": "Calibration không lấy từ test", "state": "no" if not int8 else "ok" if calib == len(int8) else "manual",
         "detail": f"{calib}/{len(int8)} version INT8 ghi nguồn từ ảnh train" if int8 else "chưa có version INT8"},
        {"id": "pruning", "name": "Pruning có kiến trúc nhỏ hơn", "state": "no" if not pruned else "ok" if len(smaller) == len(pruned) else "manual",
         "detail": "chưa có version pruning" if not pruned else "cần bảng params / FLOPs trước và sau" if len(smaller) < len(pruned)
         else " · ".join(f"{b / 1e6:.1f} → {a / 1e6:.1f} triệu tham số (−{100 * (1 - a / b):.0f} %)" for a, b in smaller)},
        {"id": "trace", "name": "Số liệu truy vết được", "state": share(trace),
         "detail": f"{trace}/{n} version có MLflow run và dữ liệu thô" if n else none},
        {"id": "rerun", "name": "Người khác chạy lại được", "state": "manual", "detail": "cần biên bản chạy lại theo README"},
        {"id": "report", "name": "Report và slides", "state": "manual", "detail": "report 10–20 trang, slides khoảng 30 trang"},
    ]


def conditions_section(versions: list[dict]) -> str:
    rows, items = [], conditions(versions)
    marks = {"ok": icon("check"), "part": icon("alert"), "no": icon("x"), "manual": icon("user")}
    for c in items:
        label = COND_STATE[c["state"]]
        rows.append(f'<li class="{c["state"]}"><span class="cm" role="img" title="{label}" aria-label="{label}">{marks[c["state"]]}</span>'
                    f'<b>{esc(c["name"])}</b><span class="cd2">{esc(c["detail"])}</span></li>')
    n = sum(c["state"] == "ok" for c in items)
    aside = f'<b>{n}/{len(items)}</b> đạt · <a href="{esc(HANDOFF_URL)}" title="Đối chiếu đầy đủ với Project Handbook">Chi tiết{icon("ext")}</a>'
    return f'<section>{heading("Điều kiện nghiệm thu", aside, "conditions")}<ul class="panel conds" aria-labelledby="conditions">{"".join(rows)}</ul></section>'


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


def serving_version(versions: list[dict], serving: dict, runs: list[dict] | None = None) -> dict | None:
    """The Model version whose model_version_id is the image tag Triton is pinned to. Should two versions share
    the tag (another model reused it), the one the latest successful run released or benchmarked wins."""
    tag = serving.get("tag")
    if "error" in serving or not tag:
        return None
    found = [mv for mv in versions if mvid_of(mv) == tag]
    if len(found) > 1:
        for d in runs or []:  # newest first
            if d["status"] == "completed" and d["conclusion"] == "success":
                hit = next((mv for mv in found if mv["model"] == d.get("model") and mv["version"] == d["version"]), None)
                if hit:
                    return hit
    return found[0] if found else None


def model_label(d: dict, selected: str, multi: bool) -> str:
    """The run's model next to its name: always with several models, else only when it is not the one shown."""
    m = d.get("model")
    return f'<span class="rmodel mono">{esc(m)}</span>' if m and (multi or m != selected) else ""


def summary(serving: dict, pods: list[dict] | None, versions: list[dict], active: list[dict], runs: list[dict],
            gh_error: str | None, pending: bool, cost: tuple[str, str, str, str], multi: bool = False,
            selected: str = "") -> str:
    """One row of facts at the top: what Triton serves, its numbers, what is running and what it costs."""
    state, label, sub = triton_state(serving, pods)
    mv, tag = serving_version(versions, serving, runs), serving.get("tag", "")
    off = "error" not in serving and not serving.get("replicas", 0)
    if mv:
        model = f'<a href="{esc(page_url(mv["model"], f"mv-{mv["version"]}"))}">v{mv["version"]}</a><span class="tags">{kind(mv)}</span>'
        shown = mv["model"] if multi else tag
        model_sub = f'<span class="mono" title="{esc(mv["model"])} · {esc(tag)}">{esc(shown)}</span>'
    else:
        model = "–"
        model_sub = (f'<span class="mono" title="{esc(tag)} · không có trong registry">{esc(tag)}</span>' if tag
                     else "chưa release")
    t = mv["tags"] if mv else {}
    perf = pct(t.get("offline_top1_accuracy"))
    perf_sub = (f'{thousands(t.get("benchmark.max_images_per_s"))} ảnh/s · p95 {fixed(t.get("benchmark.p95_ms_c1_b1"))} ms'
                if mv and benchmarked(mv) else "chưa benchmark")
    if active:
        act = f'{sdot("run")}{len(active)} đang chạy'
        act_sub = " · ".join(run_name(d) + model_label(d, selected, multi) for d in active)
    elif pending:
        act, act_sub = f'{sdot("run")}Đang gửi', "chờ GitHub Actions nhận"
    elif gh_error and not runs:
        act, act_sub = f'{sdot("warn")}GitHub lỗi', esc(gh_error)
    else:
        act = "Không có"
        act_sub = (f'{run_badge(runs[0])}<a href="{esc(run_url(runs[0]))}">{esc(run_title(runs[0]))}</a>'
                   f'{model_label(runs[0], selected, multi)}<span>{esc(ago(runs[0]["created"]))}</span>') if runs else "chưa chạy lần nào"
    if gh_error and (active or runs):
        act_sub += f'<span class="warn-i" title="{esc(gh_error)}">{icon("alert", "GitHub lỗi")}</span>'
    cells = ((logo("nvidia", False), "Triton", f"{sdot(state)}{label}", esc(sub)),
             (logo("mlflow", False), "Gắn với Triton" if off else "Model version", model, model_sub),
             (icon("target"), "Top-1 offline", perf, perf_sub),
             (logo("githubactions", False), "Tác vụ", act, act_sub), cost)
    return '<div class="summary" id="triton">' + "".join(
        f'<div class="cell"><div class="k">{m}{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for m, k, v, s in cells) + "</div>"


CHECK_MARK = {"done": icon("check"), "now": '<span class="spin sm"></span>', "todo": "", "bad": icon("x"), "skip": icon("ban")}


def job_block(d: dict, multi: bool = False, selected: str = "") -> str:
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
    rmodel = model_label(d, selected, multi)
    return (f'<div class="job"><div class="job-top">{mark}<b>{run_name(d)}</b>{rmodel}{who(d)}'
            f'<span class="job-sub" title="bắt đầu {esc(when(d["started"]))}">{icon("clock")}{esc(duration(d["started"]))}</span>'
            f'<a class="job-link" href="{esc(run_url(d))}">{icon("terminal")}Log</a></div>{body}</div>')


def power_button(serving: dict, can_trigger: bool, why_not: str, active: list[dict]) -> str:
    """Turn Triton on (with the version pinned now) or off; nothing while the Deployment cannot be read."""
    if "error" in serving or not serving.get("tag"):
        return ""
    on = not serving.get("replicas", 0)  # what the button does
    going = any(d["workflow"] == "serve" for d in active)
    why = why_not if not can_trigger else "Đang có yêu cầu bật / tắt chạy" if going else ""
    wait = "\nĐang có tác vụ chạy: yêu cầu này chờ tới lượt." if active else ""
    q = (f"Bật Triton với {safe(serving['tag'])}?\n\nGPU L4 chạy tới khi bạn tắt: khoảng $1/giờ. Sẵn sàng sau 5–10 phút.{wait}" if on else
         f"Tắt Triton?\n\nNgừng phục vụ model; node GPU L4 tự tắt sau khoảng 10 phút.{wait}")
    tip = why or ("Bật Triton và GPU L4 (khoảng $1/giờ tới khi tắt)" if on else "Tắt Triton, trả GPU L4")
    return (f'<form class="pw" method="post" action="actions/serve" data-confirm="{esc(q)}">'
            f'<input type="hidden" name="action" value="{"on" if on else "off"}">'
            f'<button class="btn"{" disabled" if why else ""} title="{esc(tip)}">{icon("power")}<span>{"Bật" if on else "Tắt"} Triton</span></button></form>')


def flow_panel(active: list[dict], stage: int, model: str, multi: bool = False) -> str:
    return (f'<section>{heading("Luồng triển khai", "", "flow")}<div class="panel">{pipeline(stage)}'
            f'{"".join(job_block(d, multi, model) for d in active)}</div></section>')


# NVIDIA's datasheet figures for the GPU this project uses (dense, without sparsity).
GPU_SPECS = {
    "NVIDIA L4": {"chips": ("Ada Lovelace", "24 GB GDDR6", "300 GB/s", "72 W"), "tdp": 72.0, "sm_max": 2.04e9,
                  "tip": "Tensor core: FP16 121 TFLOPS · INT8 242 TOPS (không sparsity) · FP32 30,3 TFLOPS"},
}


def gb(v_bytes) -> str:
    x = num(v_bytes)
    return "–" if x is None else f"{x / 1e9:.1f}"


def meter(ic: str, label: str, value: str, unit: str, frac: float | None, tip: str, hot: bool | str = False) -> str:
    """hot: True (amber bar: high) or "bad" (red value and bar: over the limit)."""
    level = "bad" if hot == "bad" else "hot" if hot else ""
    bar = ("" if frac is None else
           f'<div class="mbar{" " + level if level else ""}"><span style="width:{max(0.0, min(1.0, frac)) * 100:.0f}%"></span></div>')
    return (f'<div class="meter{" bad" if level == "bad" else ""}" title="{esc(tip)}"><div class="k">{icon(ic)}{label}</div>'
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


# ------------------------------------------------------------------ cost

COST_GROUPS = (  # billing.GROUPS: key, label, colour, what it covers
    ("ec2", "EC2", "var(--c1)", "Máy EC2: node hệ thống (spot), GPU L4, load gen"),
    ("eks", "EKS", "var(--c3)", "Control plane EKS: $0.10/giờ"),
    ("disk", "EC2 khác", "var(--c5)", "EC2 - Other: ổ EBS của node và PVC, snapshot, truyền dữ liệu giữa AZ"),
    ("net", "Mạng", "var(--c4)", "Load balancer và địa chỉ IPv4 công khai"),
    ("other", "Khác", "var(--c0)", "S3 (artifact MLflow), ECR (image), CloudWatch, …"),
)
PRICE_TIP = (f"Giá công khai AWS Seoul (12/2026): g6.xlarge {billing.ON_DEMAND_HOUR['g6.xlarge']:.4f} $/giờ, "
             f"c6i.2xlarge {billing.ON_DEMAND_HOUR['c6i.2xlarge']:.3f} $/giờ, m5.large spot ~{billing.SPOT_HOUR['m5.large']:.3f} $/giờ, "
             f"EKS {billing.EKS_HOUR:.2f} $/giờ, NLB {billing.NLB_HOUR:.4f} $/giờ, IPv4 {billing.IPV4_HOUR:.3f} $/giờ, "
             f"gp3 {billing.GP3_GB_MONTH:.4f} $/GB-tháng. Giá spot thay đổi theo giờ.")
NO_BILLING_TIP = ("Portal cần quyền đọc AWS Budgets và Cost Explorer: Pod Identity cho ServiceAccount portal/portal "
                  "(Terraform foundation, pod_identity_portal), rồi khởi động lại Portal")


def usd(v, digits: int = 2) -> str:
    x = num(v)
    if x is None:
        return "–"
    if round(x, digits) == 0:
        x = 0.0  # never "-$0.00"
    return f"−${-x:,.{digits}f}" if x < 0 else f"${x:,.{digits}f}"


def usd_h(v) -> str:
    """A cost per hour: cents need a third digit."""
    x = num(v)
    return "–" if x is None else f"${x:.3f}" if x < 0.1 else f"${x:,.2f}"


def cost_bars(days: dict, end: date, w: int, h: int, cls: str, every: int) -> str:
    """Stacked bars: cost per day and service group over the 30 days before `end` (Cost Explorer)."""
    span = [end - timedelta(days=30 - i) for i in range(30)]
    totals = [sum(days.get(d, {}).values()) for d in span]  # net: credits and refunds are negative
    stacked = [sum(max(0.0, v) for v in days.get(d, {}).values()) for d in span]
    if max(stacked) < 0.005:
        return ""
    left, right, top, bottom = 46, 6, 14, 24
    ymax = nice_ceil(max(stacked) * 1.1)
    slot = (w - left - right) / len(span)
    bw = max(2.0, slot * 0.7)

    def y(v: float) -> float:
        return top + (1 - v / ymax) * (h - top - bottom)

    parts = []
    for i in range(3):
        val = ymax * i / 2
        parts.append(f'<line class="gl{" base" if i == 0 else ""}" x1="{left}" x2="{w - right}" y1="{y(val):.1f}" y2="{y(val):.1f}"/>'
                     f'<text class="yl" x="{left - 7}" y="{y(val) + 4:.1f}">'
                     f'{esc(usd(val, 0 if ymax >= 4 and float(val).is_integer() else 2 if ymax < 4 else 1))}</text>')
    for i, d in enumerate(span):
        x0, groups, acc, rects = left + i * slot, days.get(d, {}), 0.0, []
        for k, _, color, _ in COST_GROUPS:
            v = groups.get(k, 0.0)
            if v > 0:
                hgt = max(0.6, y(acc) - y(acc + v))
                rects.append(f'<rect{" class=sep" if hgt > 2.5 else ""} x="{x0 + (slot - bw) / 2:.1f}" y="{y(acc + v):.1f}" '
                             f'width="{bw:.1f}" height="{hgt:.1f}" style="fill:{color}"/>')
                acc += v
        tip = f"{d:%d/%m}: {usd(totals[i])}" + "".join(f" · {label} {usd(groups[k])}" for k, label, _, _ in COST_GROUPS
                                                      if abs(groups.get(k, 0)) >= 0.005)
        parts.append(f'<g class="bar"><title>{esc(tip)}</title><rect class="hit" x="{x0:.1f}" y="{top}" width="{slot:.1f}" '
                     f'height="{h - top - bottom}"/>{"".join(rects)}</g>')
        if d.day == 1 and i:
            at_end = x0 > left + (w - left - right) * 0.8  # keep the label inside: left of the line near the right edge
            parts.append(f'<line class="mb" x1="{x0:.1f}" x2="{x0:.1f}" y1="{top - 10}" y2="{h - bottom}"/>'
                         f'<text class="ml" x="{x0 - 4 if at_end else x0 + 4:.1f}" y="{top - 2}"'
                         f'{" style=text-anchor:end" if at_end else ""}>tháng {d.month}</text>')
        if (len(span) - 1 - i) % every == 0:
            last = i == len(span) - 1
            parts.append(f'<text class="xl" x="{w - right if last else x0 + slot / 2:.1f}" y="{h - 6}"'
                         f'{" style=text-anchor:end" if last else ""}>{d:%d/%m}</text>')
    peak = max(range(len(span)), key=lambda i: totals[i])
    said = f"tổng {usd(sum(totals))}, cao nhất {usd(totals[peak])} ngày {span[peak]:%d/%m}"
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="Chi phí mỗi ngày, 30 ngày qua: {esc(said)}">'
            f'{"".join(parts)}</svg>')


def month_numbers(b: dict, today: date) -> dict:
    """This month and last month from the bill: Budgets for the month so far and the forecast, Cost Explorer per day."""
    budget, days = b.get("budget") or {}, b.get("days") or {}
    if budget.get("month") != f"{today:%Y-%m}":  # read last month (cache, or AWS not refreshed yet): not this month's
        budget = {"limit": budget.get("limit")}
    prev = today.replace(day=1) - timedelta(days=1)
    this = [v for d, v in days.items() if (d.year, d.month) == (today.year, today.month)]
    groups = {k: sum(v.get(k, 0.0) for v in this) for k, *_ in COST_GROUPS}
    actual, source = budget.get("actual"), "budgets"
    if actual is None and this:
        actual, source = sum(groups.values()), "ce"  # Cost Explorer: up to yesterday
    last = [v for d, v in days.items() if (d.year, d.month) == (prev.year, prev.month)]
    span = {today - timedelta(days=i) for i in range(1, 31)}
    seen = {k for d, v in days.items() if d in span for k, x in v.items() if x > 0}
    return {"actual": actual, "source": source, "forecast": budget.get("forecast"), "limit": budget.get("limit"),
            "groups": groups, "seen": seen, "last": sum(sum(v.values()) for v in last) if last else None, "prev": prev,
            "read": budget.get("read")}


def budget_state(m: dict) -> tuple[str, str] | None:
    actual, forecast, limit = m["actual"], m["forecast"], m["limit"]
    if not limit or actual is None:
        return None
    if actual > limit:
        return "bad", "Vượt ngân sách"
    if forecast is not None and forecast > limit:
        return "warn", "Dự báo vượt ngân sách"
    return "ok", "Trong ngân sách"


def cost_month(b: dict, today: date) -> str:
    """This month against the budget, last month, and the cost per day (the AWS bill)."""
    m = month_numbers(b, today)
    title = f'<b>Tháng {today.month}/{today.year}</b>'
    if m["actual"] is None and not b.get("days"):
        why = b.get("error") or "AWS chưa có số liệu"
        return (f'<div class="panel bill"><div class="hw-head">{icon("calendar")}{title}</div>'
                f'<p class="hw-none muted">{icon("alert")}Không đọc được chi phí AWS: {esc(why)}.</p></div>')
    state = budget_state(m)
    pill = f'<span class="pill {state[0]}">{sdot(state[0])}{state[1]}</span>' if state else ""
    stale = (f'<span class="warn-i" title="{esc(b["error"])} · số liệu dưới là lần đọc trước">{icon("alert", "Số liệu cũ")}</span>'
             if b.get("stale") else
             f'<span class="warn-i" title="{esc(b["error"])} · một phần số liệu không đọc được">{icon("alert", "Thiếu số liệu")}</span>'
             if b.get("error") else "")
    actual, forecast, limit = m["actual"], m["forecast"], m["limit"]
    left = None if limit is None or actual is None else limit - actual
    meters = "".join((
        meter("coin", "Đã dùng", usd(actual), f"/ {usd(limit, 0)}" if limit else "",
              actual / limit if limit and actual is not None else None,
              "Chi phí AWS ở Seoul từ đầu tháng " + ("(AWS Budgets)" if m["source"] == "budgets" else
                                                       "tới hết hôm qua (Cost Explorer; AWS Budgets chưa có số)"),
              hot="bad" if limit and actual is not None and actual > limit else False),
        meter("trend", "Dự báo", usd(forecast), "cả tháng", forecast / limit if limit and forecast is not None else None,
              "AWS dự báo chi phí cả tháng theo mức dùng hiện tại", hot=bool(limit and forecast is not None and forecast > limit)),
        (meter("wallet", "Vượt", usd(-left), f"{-left / limit * 100:.0f} %", None,
               f"Đã vượt ngân sách {usd(limit, 0)}/tháng (AWS Budgets)", hot="bad") if limit and left is not None and left < 0 else
         meter("wallet", "Còn lại", usd(left), f"{left / limit * 100:.0f} %" if limit and left is not None else "", None,
               f"Ngân sách {usd(limit, 0)}/tháng (AWS Budgets), email cảnh báo khi vượt ngưỡng")),
        meter("calendar", f"Tháng {m['prev'].month}", usd(m["last"]), "", None, "Tổng chi phí tháng trước (Cost Explorer)"),
    ))
    days, end = b.get("days") or {}, today
    chart = ""
    if days:
        bars = cost_bars(days, end, 760, 170, "only-wide", 7) + cost_bars(days, end, 420, 230, "only-narrow", 10)
        legend = "".join(f'<span title="{esc(tip)}"><i class="sq" style="--c:{color}"></i>{label}'
                         f'{f" <b>{usd(m['groups'][k])}</b>" if abs(m["groups"].get(k, 0)) >= 0.005 else ""}</span>'
                         for k, label, color, tip in COST_GROUPS if k in m["seen"] or abs(m["groups"].get(k, 0)) >= 0.005)
        legend = f'<span class="lk">Từ đầu tháng</span>{legend}' if "<b>" in legend else legend
        if bars:
            chart = (f'<div class="cbars"><div class="mcap" title="Cost Explorer, chi phí theo ngày (UTC); hôm nay chưa có">'
                     f'{icon("calendar")}30 ngày qua</div>{bars}<div class="legend" title="Màu theo dịch vụ; số: từ đầu tháng">{legend}</div></div>')
    read = f' · đọc {esc(ago(m["read"]))}' if m["read"] else ""
    foot = [f'<span title="AWS cập nhật số liệu tối đa 3 lần mỗi ngày (Budgets) và mỗi ngày một lần (Cost Explorer); Portal đọc lại '
            f'mỗi giờ và mỗi 6 giờ (Cost Explorer: $0.01 một lần gọi)">{icon("clock")}Budgets · Cost Explorer{read}</span>',
            f'<a href="https://console.aws.amazon.com/costmanagement/home#/cost-explorer" title="AWS Billing and Cost Management">'
            f'{icon("cloud")}AWS Billing{icon("ext")}</a>']
    return (f'<div class="panel bill"><div class="hw-head">{icon("calendar")}{title}{pill}{stale}</div>'
            f'<div class="meters k4">{meters}</div>{chart}<div class="hw-foot">{"".join(foot)}</div></div>')


def cost_now(rate: dict | None, nodes: list[dict] | None, gpu_hours: float | None, billed: bool = True) -> str:
    """What the running nodes, volumes and the fixed parts cost per hour (estimate at public prices)."""
    nobill = ("" if billed else f'<span class="muted nobill" title="{esc(NO_BILLING_TIP)}">{icon("lock")}Chưa nối hoá đơn AWS</span>')
    head = (f'<div class="hw-head">{icon("bolt")}<b>Lúc này</b>'
            f'<span class="muted" title="{esc(PRICE_TIP)}">ước tính</span>{nobill}</div>')
    if rate is None:
        return f'<div class="panel now" id="rate">{head}<p class="hw-none muted">Chưa đọc được danh sách node.</p></div>'
    rows = []
    for role, name, tip in NODE_POOLS:
        mine = [n for n in nodes or [] if n["role"] == role]
        cost = rate["pools"].get(role, 0.0)
        mark = {"gpu": logo("nvidia", False), "loadgen": icon("gauge"), "system": logo("kubernetes", False)}[role]
        detail = f"{len(mine)} node" if mine else "tắt"
        hot = " hot" if role in ("gpu", "loadgen") and mine else ""
        value = usd_h(cost) if mine else "–"
        if role in rate.get("unpriced", ()):
            value = (f'{usd_h(cost)}+?' if cost else "?") + f'<span class="warn-i" title="Thiếu giá cho loại máy của pool này">{icon("alert")}</span>'
        rows.append(f'<li class="{hot.strip()}" title="{esc(tip)}">{mark}<span class="pn">{name}<small>{detail}</small></span>'
                    f'<b class="mono">{value}</b></li>')
    base = rate["base"]
    gb = rate.get("volumes_gb")
    base_tip = (f"EKS control plane {usd_h(base['eks'])}/giờ · load balancer + IP {usd_h(base['nlb'])}/giờ · "
                + (f"PVC {gb:.0f} GiB {usd_h(base['storage'])}/giờ" if gb is not None else "PVC: chưa đọc được"))
    rows.append(f'<li title="{esc(base_tip)}">{icon("cloud")}<span class="pn">Nền<small>EKS · LB · ổ&nbsp;đĩa</small></span>'
                f'<b class="mono">{usd_h(sum(base.values()))}</b></li>')
    unknown = (f'<span class="warn-i" title="Chưa có giá cho {esc(", ".join(rate["unknown"]))}: không tính vào tổng">'
               f'{icon("alert", "Thiếu giá")}</span>') if rate["unknown"] else ""
    total = rate["total"]
    always = total - rate["pools"].get("gpu", 0.0) - rate["pools"].get("loadgen", 0.0)  # GPU and load gen switch off by themselves
    proj = (f'<span class="muted" title="Phần luôn chạy (node hệ thống + nền) nhân ra ngày, tháng; GPU và load gen tự tắt nên không tính">'
            f'{"luôn chạy " if always < total - 0.0005 else ""}≈ {usd(always * 24, 0)}/ngày · {usd(always * billing.HOURS_PER_MONTH, 0)}/tháng</span>')
    big = f'<div class="burn" title="{esc(PRICE_TIP)}"><b>{usd_h(total)}</b><small>/giờ</small>{unknown}{proj}</div>'
    foot = ""
    if gpu_hours:
        gpu_rate = billing.node_hour({"type": billing.GPU_TYPE, "role": "gpu"}) or 0.0
        foot = (f'<div class="hw-foot"><span title="Giờ GPU đo bằng DCGM (Mimir) × giá on-demand g6.xlarge">{logo("nvidia", False)}'
                f'GPU 30 ngày: {gpu_hours:.1f} giờ ≈ {usd(gpu_hours * gpu_rate)}</span></div>')
    return f'<div class="panel now" id="rate">{head}{big}<ul class="rate">{"".join(rows)}</ul>{foot}</div>'


def cost_section(b: dict, nodes: list[dict] | None, volumes: float | None, gpu: dict, today: date) -> str:
    aside = (f'<span title="Toàn bộ chi phí AWS ở ap-northeast-2 (chỉ Apollo chạy ở Seoul), USD, chưa gồm thuế">'
             f'{icon("cloud")}AWS Seoul · USD</span>')
    hours, rate = (gpu.get("history") or {}).get("hours"), billing.hourly(nodes, volumes)
    if not b.get("connected"):  # no AWS bill yet: the estimate alone, across the page
        return (f'<section>{heading("Chi phí", aside, "cost")}<div class="cost solo">'
                f'{cost_now(rate, nodes, hours, billed=False)}</div></section>')
    return (f'<section>{heading("Chi phí", aside, "cost")}<div class="cost">{cost_month(b, today)}'
            f'{cost_now(rate, nodes, hours)}</div></section>')


def cost_cell(b: dict, rate: dict | None, today: date) -> tuple[str, str, str, str]:
    """The summary strip's cost cell: the month so far against the budget, or the hourly estimate."""
    now = f'≈ {usd_h(rate["total"])}/giờ lúc này' if rate else ""
    m = month_numbers(b, today) if b.get("connected") else None
    if m and m["actual"] is not None:
        state = budget_state(m)
        warn = (f'<span class="{"bad-i" if state[0] == "bad" else "warn-i"}" title="{state[1]}">{icon("alert", state[1])}</span>'
                if state and state[0] != "ok" else "")
        limit = f'<small>/ {usd(m["limit"], 0)}</small>' if m["limit"] else ""
        if b.get("stale") and not warn:
            warn = f'<span class="warn-i" title="{esc(b["error"])} · số liệu là lần đọc trước">{icon("alert", "Số liệu cũ")}</span>'
        return icon("coin"), f"Chi phí tháng {today.month}", f'<a href="#cost">{usd(m["actual"])}</a>{limit}{warn}', now
    if rate:
        return icon("coin"), "Chi phí", f'<a href="#cost">≈ {usd_h(rate["total"])}</a><small>/giờ</small>', "ước tính lúc này"
    return icon("coin"), "Chi phí", "–", "chưa đọc được"


# ------------------------------------------------------------------ model versions

def baseline_ref(versions: list[dict]) -> dict | None:
    """The reference for Δ and speed-ups: the benchmarked baseline FP32 the variants were built from, else the newest.
    A baseline that is trained again later must not move the numbers of the variants."""
    good = [mv for mv in versions if variant_of(mv["tags"]) == "baseline" and precision_of(mv["tags"]) == "FP32" and benchmarked(mv)]
    used = {mv["tags"].get("source.baseline") for mv in versions}
    return next((mv for mv in good if mvid_of(mv) in used), good[0] if good else None)


def last_finished(runs: list[dict]) -> dict[tuple[str, int], dict]:
    """The most recent finished run of each (model, version)."""
    out: dict[tuple[str, int], dict] = {}
    for d in runs:  # newest first
        if d["version"] is not None and d.get("model") and d["status"] not in ACTIVE_STATUSES:
            out.setdefault((d["model"], d["version"]), d)
    return out


EPOCH = datetime.min.replace(tzinfo=UTC)


def version_row(mv: dict, ctx: dict) -> str:
    t, v = mv["tags"], mv["version"]
    mvid, ph = mvid_of(mv), is_placeholder(mv)
    busy, base = ctx["busy"].get((mv["model"], v)), ctx["base"]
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
    clash = clashes(mv, ctx["owners"])
    if clash:
        pills.append(f'<span class="pill warn" title="{esc(clash_text(clash))}">{icon("alert")}ID trùng</span>')
    last = ctx["last"].get((mv["model"], v))
    if last and last["conclusion"] not in ("success", "cancelled", "skipped") and (
            last["workflow"] == "release" or (parse_time(last["created"]) or EPOCH) > (parse_time(t.get("benchmark.at")) or EPOCH)):
        pills.append(f'<a class="pill bad" href="{esc(run_url(last))}" title="{esc(run_title(last))} lỗi · {esc(when(last["created"]))}">'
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
            f'<td class="vcell"><a class="vnum" href="{esc(mlflow_model_url(mv["model"], v))}" '
            f'title="Mở v{v} trong MLflow">v{v}</a></td>'
            f'<td class="idcell"><div class="mono" title="đăng ký {esc(when(mv["created"]))}">{esc(mvid) or "–"}</div>'
            f'<div class="tags">{kind(mv)}{"".join(pills)}</div></td>'
            f'<td class="n" data-l="Top-1"><div>{pct(top1)}{delta}</div></td>'
            f'<td class="n" data-l="ảnh/s tối đa"><div>{bench}{speed}</div></td>'
            f'<td class="n" data-l="p95 · c1"><div>{f"{p95:.2f} ms" if p95 is not None else "–"}</div></td>'
            f'<td class="n" data-l="VRAM"><div>{f"{vram:,.0f} MiB" if vram is not None else "–"}</div></td>'
            f'<td data-l="Smoke test"><div>{check}</div></td><td class="act">{actions(mv, ctx)}</td></tr>')


BENCH_WHY = "Benchmark hiện chỉ đo được CIFAR-10 (input 3×32×32, 10 lớp): cần sửa infra/benchmark/ cho dataset này"


def bench_mismatch(tags: dict) -> str:
    """Why benchmark.py cannot measure this version ('' when it can): it feeds CIFAR-10 test images (3×32×32) and
    checks 10 logits. Versions without these tags are assumed to be CIFAR-10 (the contract's default)."""
    n = (tags.get("num_classes") or "").strip()
    if n and n != "10":
        return BENCH_WHY
    shape = (tags.get("input.shape") or "").strip()
    if shape:
        try:
            dims = json.loads(shape)
        except ValueError:
            dims = None
        if not isinstance(dims, list) or dims[1:] != [3, 32, 32]:
            return BENCH_WHY
    dataset = re.sub(r"[^a-z0-9]", "", (tags.get("dataset.name") or "").lower())
    return BENCH_WHY if dataset and dataset != "cifar10" else ""


def owners_of(versions: list[dict]) -> dict[str, set[str]]:
    """model_version_id → the models that use it (it is also the image tag in the shared ECR repo)."""
    out: dict[str, set[str]] = {}
    for mv in versions:
        if mvid_of(mv):
            out.setdefault(mvid_of(mv), set()).add(mv["model"])
    return out


def clashes(mv: dict, owners: dict[str, set[str]]) -> list[str]:
    """The other models whose versions use this version's model_version_id."""
    return sorted(owners.get(mvid_of(mv), set()) - {mv["model"]}) if mvid_of(mv) else []


def clash_text(others: list[str]) -> str:
    return (f"model_version_id trùng với {', '.join(others)}: Release sẽ dùng nhầm engine của model đó "
            "(tag image trên ECR dùng chung). Đăng ký lại với model_version_id khác")


def actions(mv: dict, ctx: dict) -> str:
    """Release, Benchmark and the keep-GPU toggle; a row with a running job shows its log instead."""
    t, v, model = mv["tags"], mv["version"], mv["model"]
    busy = ctx["busy"].get((model, v))
    if busy:
        return (f'<div class="btns"><a class="btn" href="{esc(run_url(busy))}" aria-label="Log {esc(run_title(busy))}">'
                f'{icon("terminal")}<span>Log</span></a></div>')
    named = MODEL_RE.match(model) is not None
    clash = clashes(mv, ctx["owners"])
    if not ctx["can_trigger"]:
        why = ctx["why_not"]
    elif not named:
        why = "Tên model chỉ được có chữ, số, . _ - (yêu cầu của workflow)"
    elif clash:
        why = clash_text(clash)
    else:
        why = ""
    no_bench = why or bench_mismatch(t)
    rel_dis, bench_dis = (" disabled" if why else ""), (" disabled" if no_bench else "")
    rel_tip = why or "Build engine TensorRT, gắn vào Triton"
    bench_tip = no_bench or "Đo throughput, latency trên GPU L4"
    keep_tip = no_bench or "Giữ GPU chạy sau Benchmark để gọi thử (vẫn tính tiền)"
    who_ = f"{model} " if named and ctx["multi"] else ""
    label = who_ + " · ".join(x for x in (f"v{v}", safe(precision_of(t)), safe(variant_of(t))) if x)
    serving_mv, state = ctx["serving_mv"], ctx["triton"][0]

    def name_of(x: dict) -> str:
        return (f"{x['model']} v{x['version']}" if ctx["multi"] and MODEL_RE.match(x["model"]) else f"v{x['version']}")
    switch = (f"\nTriton: {name_of(serving_mv)} → {name_of(mv)}" if serving_mv and serving_mv is not mv
              else "" if serving_mv else f"\nTriton: → {name_of(mv)}")
    wait = "\nĐang có tác vụ chạy: yêu cầu này chờ tới lượt." if ctx["queue"] else ""
    release_q = (f"Release {label}?\n\nBuild TensorRT engine trên GPU L4 → ECR → gắn vào Triton (10–30 phút)."
                 + (switch if state != "off" else "\nTriton đang tắt: chỉ build và gắn tag, chưa bật GPU phục vụ.") + wait)
    bench_q = f"Benchmark {label}?\n\nBật GPU L4 → smoke test → Perf Analyzer 12 cấu hình (30–45 phút, ~$1 GPU).{switch}{wait}"
    return (f'<div class="btns">'
            f'<form method="post" action="actions/release" data-confirm="{esc(release_q)}"><input type="hidden" name="version" value="{v}">'
            f'<input type="hidden" name="model" value="{esc(model)}">'
            f'<button class="btn"{rel_dis} title="{esc(rel_tip)}" aria-label="Release v{v}">{icon("rocket")}<span>Release</span></button></form>'
            f'<form method="post" action="actions/benchmark" id="bench-{v}" data-confirm="{esc(bench_q)}" '
            f'data-keep-on="Sau khi xong: GIỮ GPU chạy (vẫn tính tiền)." data-keep-off="Sau khi xong: tắt GPU.">'
            f'<input type="hidden" name="version" value="{v}"><input type="hidden" name="model" value="{esc(model)}">'
            f'<button class="btn"{bench_dis} title="{esc(bench_tip)}" aria-label="Benchmark v{v}">{icon("gauge")}<span>Benchmark</span></button></form>'
            f'<label class="keep" title="{esc(keep_tip)}"><input type="checkbox" name="keep_serving" value="true" form="bench-{v}" '
            f'aria-label="Giữ GPU sau Benchmark v{v}"{bench_dis}>{icon("power")}</label></div>')


def versions_table(versions: list[dict], ctx: dict, registry_error: str | None) -> str:
    model = ctx["model"]
    ordered = [mv for mv in versions if not is_placeholder(mv)] + [mv for mv in versions if is_placeholder(mv)]
    base = ctx["base"]
    if registry_error:
        body = (f'<p class="empty bad" title="{esc(registry_error)}">{icon("x")}Không đọc được MLflow registry.'
                f' <a href="{esc(MLFLOW_PUBLIC_URL)}">Mở MLflow</a></p>')
    elif not ordered:
        body = (f'<p class="empty">Chưa có Model version nào. Đăng ký bằng <code>scripts/register_model_version.py '
                f'--name {esc(model)}</code>.</p>')
    else:
        rows = "".join(version_row(mv, ctx) for mv in ordered)
        body = ('<div class="panel tw"><table class="versions" aria-labelledby="versions-h"><thead><tr><th>Version</th><th>ID</th>'
                f'<th class="n" title="Top-1 offline trên tập test {esc(ctx["dataset"] or "của dataset")}; dòng dưới: chênh so với mốc">Top-1</th>'
                '<th class="n" title="Throughput tối đa trên L4; dòng dưới: gấp mấy lần mốc">ảnh/s tối đa</th>'
                '<th class="n" title="p95 latency, concurrency 1, batch 1">p95 · c1</th>'
                '<th class="n" title="VRAM lớn nhất khi benchmark">VRAM</th>'
                f'<th title="Top-1 qua Triton so với offline">Smoke</th><th>{vh("Thao tác")}</th></tr></thead>'
                f'<tbody>{rows}</tbody></table></div>')
    ref = ""
    if ordered:
        ref = (f' · mốc <a href="#mv-{base["version"]}">v{base["version"]}</a>' if base
               else ' · <span title="Δ và × cần một baseline FP32 đã benchmark">chưa có mốc</span>')
    aside = f'{logo("mlflow", False)}<code>{esc(model)}</code> · {len(versions)} version{ref}'
    return f'<section id="versions">{heading("Model versions", aside, "versions-h")}{body}</section>'


# ------------------------------------------------------------------ models

ARCH_NAMES = {"resnet": "ResNet", "mobilenetv": "MobileNetV", "mobilenet": "MobileNet", "efficientnet": "EfficientNet",
              "vgg": "VGG", "densenet": "DenseNet", "vit": "ViT", "convnext": "ConvNeXt", "regnet": "RegNet"}


def arch_name(raw: str) -> str:
    """The `source.arch` tag as people write it: resnet18 → ResNet-18, mobilenetv2 → MobileNetV2."""
    low = raw.strip().lower()
    for key in sorted(ARCH_NAMES, key=len, reverse=True):
        if low.startswith(key):
            rest, name = low[len(key):].lstrip("-_"), ARCH_NAMES[key]
            return name + (("" if name.endswith("V") else "-") + rest.upper() if rest else "")
    return raw.strip()


def model_card(m: dict) -> dict:
    """What the models table says about one registered model (from its versions' tags)."""
    real = [mv for mv in m["versions"] if not is_placeholder(mv)]
    t = (real or m["versions"] or [{"tags": {}}])[0]["tags"]
    top1 = [x for mv in real if (x := num(mv["tags"].get("offline_top1_accuracy"))) is not None and 0 <= x <= 1]
    tp = [num(mv["tags"].get("benchmark.max_images_per_s")) for mv in real if benchmarked(mv)]
    n_bench, n_reg = plan_counts(real)
    return {"arch": arch_name(t.get("source.arch") or ""), "dataset": (t.get("dataset.name") or "").strip(),
            "classes": t.get("num_classes") or "", "shape": t.get("input.shape") or "", "real": len(real),
            "ph": len(m["versions"]) - len(real), "top1": max(top1) if top1 else None, "tp": max(tp) if tp else None,
            "bench": n_bench, "reg": n_reg,
            "updated": max([m.get("updated") or 0] + [mv["created"] for mv in m["versions"]])}


def progress_dots(n_bench: int, n_reg: int) -> str:
    total = len(PLAN)
    dots = "".join(f'<i class="{"on" if i < n_bench else "on wait" if i < n_reg else ""}"></i>' for i in range(total))
    return (f'<span class="prog" title="{n_bench}/{total} nhóm variant đã benchmark · {n_reg}/{total} đã đăng ký">'
            f'<span class="dots" aria-hidden="true">{dots}</span>{n_bench}/{total}</span>')


def models_section(models: list[dict], selected: str, ctx: dict) -> str:
    """Every registered model, one row each; the selected one is shown below (plan, versions, charts)."""
    serving_mv, (state, label, _) = ctx["serving_mv"], ctx["triton"]
    rows = []
    for m in models:
        c, name, cur = model_card(m), m["name"], m["name"] == selected
        pills = []
        if serving_mv is not None and serving_mv["model"] == name:
            word = "Triton tắt" if state == "off" else label
            pills.append(f'<span class="pill {state}" title="Triton đang gắn với {esc(name)} v{serving_mv["version"]}">'
                         f'{sdot(state)}{esc(word)} · v{serving_mv["version"]}</span>')
        if any(mm == name for mm, _ in ctx["busy"]):
            pills.append('<span class="pill run"><span class="spin sm"></span>Đang chạy</span>')
        link = (f'<a href="{esc(page_url(name))}" title="{esc(m["description"] or name)}"'
                f'{" aria-current=true" if cur else ""}>{esc(name)}</a>')
        arch = " · ".join(x for x in (c["arch"], c["dataset"]) if x)
        shape = " · ".join(x for x in ((f'{c["classes"]} lớp' if c["classes"] else ""), c["shape"]) if x)
        ph = (f' <span class="muted" title="{PH_TIP}">+{c["ph"]} {icon("flask")}</span>' if c["ph"] else "")
        upd = (f'<td data-l="Cập nhật" title="{esc(when(c["updated"]))} (giờ Việt Nam)">{esc(ago(c["updated"]))}</td>'
               if c["updated"] else '<td data-l="Cập nhật">–</td>')
        rows.append(f'<tr{" class=cur" if cur else ""}><td class="mname"><div class="mn">{logo("pytorch", False)}<div>{link}'
                    f'{f"""<div class="tags">{"".join(pills)}</div>""" if pills else ""}</div></div></td>'
                    f'<td data-l="Kiến trúc"><div>{esc(arch) or "–"}{f"""<div class="sub mono">{esc(shape)}</div>""" if shape else ""}</div></td>'
                    f'<td class="n" data-l="Version"><span>{c["real"]}{ph}</span></td>'
                    f'<td data-l="Tiến độ">{progress_dots(c["bench"], c["reg"])}</td>'
                    f'<td class="n" data-l="Top-1 tốt nhất">{pct(c["top1"])}</td>'
                    f'<td class="n" data-l="ảnh/s tối đa">{thousands(c["tp"])}</td>'
                    f'{upd}</tr>')
    if not rows:
        rows.append('<tr><td colspan="7" class="muted">Chưa có model nào trong MLflow registry.</td></tr>')
    hint = ("Thêm model: đăng ký version đầu tiên bằng scripts/register_model_version.py --name <tên-model> "
            "(cùng hợp đồng meta.yaml; model_version_id phải khác mọi model khác vì là tag image trên ECR)")
    aside = f'<span title="{esc(hint)}">{logo("mlflow", False)}{len(models)} model · MLflow registry</span>'
    return (f'<section>{heading("Models", aside, "models")}<div class="panel tw"><table class="models" aria-labelledby="models">'
            f'<thead><tr><th>Model</th><th title="source.arch · dataset.name; dòng dưới: số lớp, input">Kiến trúc · dataset</th>'
            f'<th class="n" title="Số Model version (không tính placeholder)">Version</th>'
            f'<th title="5 nhóm variant theo Charter §3">Tiến độ</th><th class="n">Top-1 tốt nhất</th><th class="n">ảnh/s tối đa</th>'
            f'<th>Cập nhật</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>')


def model_switcher(models: list[dict], selected: str) -> str:
    """The page title; with several models, a menu to switch between them."""
    if len(models) < 2:
        return f"<h1>{esc(selected)}</h1>"
    items = "".join(f'<li><a href="{esc(page_url(m["name"]))}"{" aria-current=page" if m["name"] == selected else ""}>'
                    f'{logo("pytorch", False)}<span>{esc(m["name"])}</span><small>{len(m["versions"])} version</small></a></li>'
                    for m in models)
    return (f'<details class="msw"><summary title="Đổi model"><h1>{esc(selected)}</h1>{icon("chev")}{vh("Đổi model")}</summary>'
            f'<ul>{items}</ul></details>')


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
    ticks = round(ymax - ymin) if 2 < ymax - ymin <= 6 else 4  # whole percents while there are few of them
    step = (ymax - ymin) / ticks

    def x(v: float) -> float:
        return left + v / xmax * (w - left - right)

    def y(v: float) -> float:
        return top + (1 - (v - ymin) / (ymax - ymin)) * (h - top - bottom)

    parts = []
    for i in range(ticks + 1):
        val = ymin + step * i
        parts.append(f'<line class="gl{" base" if i == 0 else ""}" x1="{left}" x2="{w - right}" y1="{y(val):.1f}" y2="{y(val):.1f}"/>'
                     f'<text class="yl" x="{left - 8}" y="{y(val) + 4:.1f}">{val:.{0 if float(step).is_integer() else 1}f}%</text>')
    for i in range(5):
        xv = xmax * i / 4
        parts.append(f'<text class="xl" x="{x(xv):.1f}" y="{h - bottom + 18}">{esc(short_k(xv))}</text>')
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 4}">ảnh/s tối đa</text>')
    dots = [(x(tp), y(a)) for _, a, tp in pts]
    taken: list[tuple[float, float]] = []  # centres of the labels drawn so far

    def free(lx: float, ly: float, own: tuple[float, float]) -> bool:
        return (not any(abs(lx - ox) < 26 and abs(ly - oy) < 15 for ox, oy in taken)
                and not any(abs(lx - ox) < 16 and abs(ly - oy) < 11 for ox, oy in dots if (ox, oy) != own))
    for mv, a, tp in sorted(pts, key=lambda p: p[0]["version"]):
        cx, cy, color = x(tp), y(a), colors.get(mv["version"], "var(--c1)")
        sides = [("end", -10, -20), ("start", 10, 20)] if cx > w * 0.7 else [("start", 10, 20), ("end", -10, -20)]
        anchor, dx, mid = next((s for s in sides if free(cx + s[2], cy, (cx, cy))), sides[0])
        taken.append((cx + mid, cy))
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


def timeline(runs: list[dict], gh_error: str | None, multi: bool = False, selected: str = "",
             names: set[str] | None = None) -> str:
    items = []
    if gh_error:
        items.append(f'<tr class="gh-err"><td class="bcell"><span class="warn-i">{icon("alert")}</span></td>'
                     f'<td colspan="5">{esc(gh_error)}{" · danh sách dưới có thể đã cũ" if runs else ""}</td></tr>')
    elif not runs:
        return '<tr><td colspan="6" class="muted">Chưa có lần chạy nào.</td></tr>'
    for d in runs[:HISTORY_N]:
        active = d["status"] in ACTIVE_STATUSES
        dur = duration(d["started"]) if active else duration(d["started"], d["updated"])
        name = (f'<a class="rn" href="{esc(run_url(d))}" title="Các bước và log">{icon(WF_ICON.get(d["workflow"], "gauge"))}'
                f'{esc(WF_LABEL.get(d["workflow"], d["title"]))}</a>')
        if d["version"] is not None:
            if d.get("model") and d["model"] in (names or ()):
                target, tip = page_url(d["model"], f'mv-{d["version"]}'), f'Xem dòng v{d["version"]}'
            else:  # a model this account cannot see (or no longer registered): the run itself
                target, tip = run_url(d), "Các bước và log (model không có trong registry bạn xem được)"
            name += f' <a href="{esc(target)}" title="{esc(tip)}">v{d["version"]}</a>'
        name += model_label(d, selected, multi)
        est = run_estimate(d)
        cost = f"≈ {usd(est)}" if est else "–"
        items.append(f'<tr><td class="bcell">{run_badge(d)}</td><td>{name}</td>'
                     f'<td class="whocell">{who(d)}</td><td title="{esc(when(d["created"]))} (giờ Việt Nam)">{esc(ago(d["created"]))}</td>'
                     f'<td class="n">{esc(dur)}</td><td class="n muted">{esc(cost)}</td></tr>')
    return "".join(items)


RUN_COST_TIP = ("Ước tính theo giá on-demand AWS Seoul: node GPU L4 từ lúc bắt đầu build / bật Triton tới lúc xong, "
                "node load gen trong bước đo, mỗi node thêm 10 phút chờ tắt. Không tính lúc xếp hàng, thời gian giữ GPU sau "
                "Benchmark, và phí truyền dữ liệu giữa hai AZ")
GPU_STEPS = ("Build TensorRT Engine", "Release the Model version", "Serve it", "Build and register the variants", "Train and register the baseline")  # the L4 node is needed from the first


def run_estimate(d: dict) -> float | None:
    """Cost of one run from its steps' times (run_cost); None when no GPU step started or the steps are unknown."""
    if d["workflow"] not in WORKFLOWS:
        return None
    steps, now = d.get("steps") or [], datetime.now(UTC)

    def times(prefix: str) -> list[tuple[datetime, datetime | None]]:
        out = []
        for st in steps:
            start = parse_time(st.get("started_at")) if st.get("name", "").startswith(prefix) else None
            if start and st.get("conclusion") != "skipped":
                out.append((start, parse_time(st.get("completed_at")) if st.get("status") == "completed" else None))
        return out
    gpu = sorted((t for p in GPU_STEPS for t in times(p)), key=lambda t: t[0])
    if not gpu:
        return None
    if d["workflow"] == "benchmark":
        free = times("Free the GPU")
        end = free[0][1] if free and free[0][1] else (parse_time(d["updated"]) if d["status"] == "completed" else None)
    else:
        end = max((e for _, e in gpu if e), default=None) if all(e for _, e in gpu) else None
    gpu_s = ((end or now) - gpu[0][0]).total_seconds()
    bench = times("Benchmark (")
    load_s = sum(((e or now) - b).total_seconds() for b, e in bench)
    return billing.run_cost(gpu_s, load_s, gpu_tail=end is not None, loadgen_tail=bool(bench) and all(e for _, e in bench))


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
h1{font-size:22px;line-height:1.25;font-weight:600;margin:0;overflow-wrap:anywhere}
.page-head>div{min-width:0}.msw summary{max-width:100%}.msw summary h1{min-width:0}  /* long model names wrap */
.aside code{overflow-wrap:anywhere;min-width:0}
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
.aside{font-size:12px;color:var(--muted);text-align:right;display:flex;align-items:center;gap:6px;flex-wrap:wrap;justify-content:flex-end;min-width:0}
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
.summary{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));background:var(--surface);border:1px solid var(--line);border-radius:4px}
.cell{padding:14px 16px;min-width:0}.cell+.cell{border-left:1px solid var(--line)}
.cell .k{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:7px}
.cell .v{font-size:17px;font-weight:600;margin-top:6px;display:flex;align-items:center;gap:8px;min-width:0;flex-wrap:wrap}
.cell .v .tags{font-weight:400}
.cell .s{font-size:12px;color:var(--muted);margin-top:3px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}
.cell .s .mono{font-size:12px;overflow-wrap:anywhere;max-width:100%}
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
.flow{list-style:none;margin:0;padding:18px 12px 14px;display:grid;grid-template-columns:repeat(7,minmax(0,1fr))}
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
.mbar.bad span{background:var(--bad)}.meter.bad .v{color:var(--bad)}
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

/* cost */
.cost{display:grid;grid-template-columns:minmax(0,2.3fr) minmax(0,1fr);gap:12px;align-items:start}
.meters.k4{grid-template-columns:repeat(4,minmax(0,1fr))}
.hw-none .ic{width:15px;height:15px;margin-right:6px;vertical-align:-3px}.hw-none[title]{cursor:help}
.cbars{padding:0 16px 4px}.cbars .mcap{padding:4px 0 6px}
.cbars svg{display:block;width:100%;height:auto;overflow:visible}
.cbars .bar rect.sep{stroke:var(--surface);stroke-width:.75}  /* a hairline between stacked services (colour-blind safe) */
.bar .hit{fill:transparent}.bar:hover .hit{fill:var(--surface-2)}
.mb{stroke:var(--line-2);stroke-dasharray:3 3}.ml{font-family:SANS;font-size:11px;fill:var(--muted)}
.legend i.sq{width:10px;height:10px;border:0;border-radius:2px;background:var(--c)}
.legend b{font-weight:600;color:var(--fg);font-family:MONO;font-size:12px}.legend span[title]{cursor:help}
.legend .lk{font-size:11px;text-transform:uppercase;letter-spacing:.04em}
.burn{padding:12px 16px 4px;display:flex;flex-wrap:wrap;align-items:baseline;column-gap:6px;cursor:help}
.burn b{font:600 26px/1.15 MONO}.burn small{font-size:13px;color:var(--muted)}
.burn .muted{flex-basis:100%;font-size:12px;margin-top:2px}
.rate{list-style:none;margin:6px 0 0;padding:0}
.rate li{display:grid;grid-template-columns:20px minmax(0,1fr) auto;column-gap:10px;align-items:center;padding:8px 16px;
  border-top:1px solid var(--line);cursor:help}
.rate li>.lg,.rate li>.ic{width:18px;height:18px}
.rate .pn small{display:block;font-size:11.5px;font-weight:400;color:var(--muted)}
.rate b{font-size:13.5px;font-weight:600;text-align:right}
.rate li.hot b{color:var(--warn)}.rate li.hot{box-shadow:inset 3px 0 0 var(--warn-bg)}
.cell .v small{font-size:12px;font-weight:400;color:var(--muted)}
.nobill{margin-left:auto}
.cost.solo{grid-template-columns:1fr}
.cost.solo .now{display:grid;grid-template-columns:minmax(220px,1fr) minmax(0,3fr)}
.cost.solo .hw-head,.cost.solo .hw-foot{grid-column:1/-1}
.cost.solo .burn{padding:14px 16px;align-content:center}
.cost.solo .rate{margin:0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}
.cost.solo .rate li{border-top:0;border-left:1px solid var(--line);padding:14px 16px}
.cost.solo .rate .pn small{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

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
.rmodel{margin-left:8px;font-size:12px;color:var(--muted);overflow-wrap:anywhere}
.cell .s .rmodel,.job-top .rmodel{margin-left:0}  /* flex rows: the gap already spaces it */
/* models */
.mn{display:flex;align-items:center;gap:10px}.mn .lg{width:20px;height:20px;flex:none}
.mname a{font-weight:600;overflow-wrap:anywhere}.mname .tags{display:flex;margin-top:4px}.mname .pill{white-space:normal}
.mn>div{min-width:0}
.models td .sub{font-size:11.5px;color:var(--muted);margin-top:2px}
tr.cur td{background:var(--hi)}tr.cur td:first-child{box-shadow:inset 3px 0 0 var(--accent)}tr.cur .mname a{color:var(--fg)}
.prog{display:inline-flex;align-items:center;gap:8px;white-space:nowrap;font-variant-numeric:tabular-nums;cursor:help}
details.msw{position:relative}
.msw summary{list-style:none;display:inline-flex;align-items:center;gap:6px;cursor:pointer;border-radius:4px}
.msw summary::-webkit-details-marker{display:none}
.msw summary:hover h1{color:var(--accent)}
.msw summary .ic{width:18px;height:18px;color:var(--muted);transition:transform .15s}
.msw[open] summary .ic{transform:rotate(180deg)}
.msw ul{position:absolute;z-index:20;top:calc(100% + 6px);left:0;min-width:300px;max-width:calc(100vw - 32px);margin:0;padding:4px;
  list-style:none;background:var(--surface);border:1px solid var(--line-2);border-radius:4px;box-shadow:0 6px 20px rgba(0,0,0,.14)}
.msw li a{display:flex;align-items:center;gap:8px;padding:8px 10px;border-radius:3px;color:var(--fg);font-size:13px}
.msw li a:hover{background:var(--surface-2);text-decoration:none}
.msw li a[aria-current]{background:var(--hi);font-weight:600}
.msw li .lg{width:16px;height:16px;flex:none}.msw li span{overflow-wrap:anywhere}
.msw small{margin-left:auto;padding-left:12px;color:var(--muted);font-weight:400;white-space:nowrap}

/* buttons */
.btn{display:inline-flex;align-items:center;gap:6px;font:inherit;font-size:13px;font-weight:500;height:30px;padding:0 11px;
  border-radius:4px;border:1px solid var(--line-2);background:var(--surface);color:var(--fg);cursor:pointer;white-space:nowrap}
.btn .ic,.btn .lg{width:16px;height:16px}.btn .i-rocket,.btn .i-gauge{color:var(--accent)}
.btn:hover{background:var(--surface-2);border-color:var(--accent);text-decoration:none}
a.btn{color:var(--fg)}
.btn:disabled{opacity:.45;cursor:not-allowed;border-color:var(--line-2);background:var(--surface)}.btn:disabled .ic{color:inherit}
.btn.sending{opacity:.6;cursor:progress}
.pw{margin:0}.pw .i-power{color:var(--accent)}
.conds{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
.conds li{display:grid;grid-template-columns:20px minmax(0,1fr);column-gap:10px;align-items:start;padding:10px 16px;border-top:1px solid var(--line);font-size:13px}
.conds li:nth-child(-n+2){border-top:0}.conds li:nth-child(even){border-left:1px solid var(--line)}
.conds b{font-weight:500}.cd2{grid-column:2;color:var(--muted);font-size:12px}.cm .ic{width:18px;height:18px}
.conds .ok .cm{color:var(--ok)}.conds .part .cm{color:var(--warn)}.conds .no .cm{color:var(--bad)}.conds .manual .cm{color:var(--faint)}
.runmeta{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;font-size:13px;color:var(--muted);padding:12px 16px}
.runmeta .ic{width:15px;height:15px}.run-steps{padding:0 16px 14px}.run-steps .checklist{margin-top:0}
.logbox{margin:0;padding:14px 16px;max-height:70vh;overflow:auto;font:12px/1.55 MONO;white-space:pre-wrap;overflow-wrap:anywhere;tab-size:4}
.logbox .err{color:var(--bad)}
.aside a .i-ext{width:13px;height:13px;margin-left:3px}
.btn:focus-visible,.cd:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:1px}

/* what can be done here, one card per step */
.tabs{position:sticky;top:0;z-index:15;background:var(--surface);border-bottom:1px solid var(--line)}
.tabs .wrap{display:flex;gap:2px;overflow-x:auto;scrollbar-width:none}
.tabs a{display:flex;align-items:center;gap:6px;height:40px;padding:0 12px;color:var(--muted);font-size:13px;white-space:nowrap;border-bottom:2px solid transparent}
.tabs a:hover{color:var(--fg);text-decoration:none;border-bottom-color:var(--line-2)}.tabs .ic{width:16px;height:16px}
.tabs a:last-child{margin-left:auto}
h2[id],tr[id],section[id],.devp[id]{scroll-margin-top:52px}
.dos{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.do{background:var(--surface);border:1px solid var(--line);border-radius:4px;padding:14px;min-width:0;display:flex;flex-direction:column}
.do-h{display:flex;align-items:center;gap:8px;font-size:14px}.do-h .ic{width:20px;height:20px;color:var(--accent)}.do-h b{font-weight:600}
.do>p{margin:4px 0 12px;font-size:12px;color:var(--muted);flex:1}
.do form{display:flex;flex-wrap:wrap;gap:6px;margin:0}.do select{flex:1 1 100%;min-width:0}.do form .btn{flex:1;justify-content:center}
select,input[type=password],.up input{font:inherit;font-size:13px;height:30px;padding:0 8px;border:1px solid var(--line-2);border-radius:4px;background:var(--surface);color:var(--fg);min-width:0}
select:disabled{opacity:.5}select:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.btn .i-layers,.btn .i-upload,.btn .i-key,.do .btn .i-flask,.do .btn .i-check{color:var(--accent)}.btn.sm{height:26px;padding:0 9px;font-size:12px}.btn.sm .ic,.btn.sm .lg{width:14px;height:14px}
.seed{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted)}.seed input{width:64px;font:inherit;font-size:13px;padding:5px 6px;border:1px solid var(--line-2);border-radius:3px;background:var(--surface);color:var(--fg)}
.dt{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:8px;align-items:start}
.split{display:flex;gap:2px;height:12px;margin:14px 14px 8px}.split i{border-radius:2px}.sp-train{background:var(--c1)}.sp-validation{background:var(--c4)}.sp-test{background:var(--c5)}
.split-l,.dchecks{list-style:none;margin:0;padding:0 14px;font-size:12px}.split-l{display:flex;flex-wrap:wrap;gap:4px 16px;color:var(--muted)}.split-l b{color:var(--fg);font-weight:600}
.split-l i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:6px}.dchecks{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:6px 12px;padding:12px 14px 14px}
.dchecks li{display:flex;align-items:center;gap:8px;cursor:help}.trains small.mono{display:block;font-size:11px;color:var(--muted)}
.btn.dis{opacity:.45;pointer-events:none}.do .pw .btn,.do .up>summary{width:100%;justify-content:center}.do .pw{display:block}
.up>summary{list-style:none}.up>summary::-webkit-details-marker{display:none}
.do .up form{flex-flow:column nowrap;gap:8px;margin-top:10px}.do .up form .btn{flex:none;width:100%}.dos:has(details[open]){align-items:start}.up label{display:grid;gap:3px;font-size:12px;color:var(--muted)}
.up input{width:100%}.up input[type=file]{padding:3px;height:auto;font-size:12px}.up form .btn{justify-content:center}
.up progress{width:100%;height:6px;accent-color:var(--accent)}.up-msg{margin:0;font-size:12px;color:var(--muted)}.up-msg:empty{display:none}.up-msg.bad{color:var(--bad)}
.plan form{margin:8px 0 0}
.flash.warn{border-left-color:var(--warn-bg)}.flash.warn .ic{color:var(--warn)}

/* developers */
.zone{margin-top:44px;padding-top:22px;border-top:2px solid var(--line-2)}
.zone-h{display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap}.zone-h>.ic{width:22px;height:22px;color:var(--muted)}
.zone-h h2{font-size:18px}.zone-l{display:flex;gap:6px;flex-wrap:wrap;margin-left:auto}
.devg{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start}
.devp{padding-bottom:10px;min-width:0}.devp h3{display:flex;align-items:center;gap:8px;margin:0;padding:11px 16px;font-size:14px;font-weight:600;border-bottom:1px solid var(--line)}
.devp h3 .pill,.devp h3 small{margin-left:auto;font-weight:400;color:var(--muted)}.devp h3 .pill.ok{color:var(--ok)}.devp h3 .pill.warn{color:var(--warn)}.devp h3 .pill.bad{color:var(--bad)}
.devp h4{margin:12px 16px 4px;font-size:12px;font-weight:500;color:var(--muted)}.devp .pad{margin:0;padding:10px 16px 2px;font-size:12.5px}
.push{list-style:none;margin:0;padding:10px 16px 0;counter-reset:n;display:grid;gap:10px;font-size:13px}
.push>li{counter-increment:n;display:grid;grid-template-columns:22px 110px minmax(0,1fr);gap:8px;align-items:center}
.push>li::before{content:counter(n);width:20px;height:20px;border-radius:50%;display:grid;place-items:center;font:600 11px MONO;background:var(--surface-2);border:1px solid var(--line-2)}
.push b{font-weight:500}.push .btn{justify-self:start}.push li>small{grid-column:3}.push form{display:flex;gap:6px;margin:0}.push form input{flex:1}.push form .btn{height:30px}
.cmd{display:flex;align-items:center;gap:4px;min-width:0}.cmd code{flex:1;min-width:0;padding:4px 8px;overflow-x:auto;white-space:nowrap;scrollbar-width:none}
.copy{flex:none;width:28px;height:28px;display:grid;place-items:center;border:1px solid var(--line);border-radius:4px;background:var(--surface);color:var(--muted);cursor:pointer}
.copy:hover{color:var(--fg);border-color:var(--line-2)}.copy .ic{width:14px;height:14px}.copy.ok{color:var(--ok)}
.cmds{display:grid;gap:6px;padding:12px 16px 0}.apis{margin:0;padding:2px 16px 0;display:flex;flex-wrap:wrap;gap:6px}
.after,.acts{list-style:none;margin:0;padding:0 16px;font-size:12.5px}.after li{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:10px;padding:5px 0;align-items:center}
.after code{background:none;border:0;padding:0;overflow-wrap:anywhere}.after span{color:var(--muted)}
.acts li{display:grid;grid-template-columns:20px minmax(0,1fr);column-gap:8px;padding:7px 0;align-items:center}.acts li+li{border-top:1px solid var(--line)}
.acts li.muted{display:block}.acts a{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--fg);font-size:13px}.acts small{grid-column:2;color:var(--muted);font-size:11.5px}.acts .mono{font-size:11.5px}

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

@media (min-width:1001px) and (max-width:1180px){
  .cbars .only-wide :is(.yl,.xl,.ml){font-size:13px}  /* the 760-unit chart is drawn smaller in the narrower column */
}
@media (max-width:1180px){
  .summary{grid-template-columns:repeat(6,minmax(0,1fr))}  /* five cells: three, then two */
  .cell{grid-column:span 2}.cell:nth-child(n+4){grid-column:span 3;border-top:1px solid var(--line)}.cell:nth-child(4){border-left:0}
  .charts{grid-template-columns:repeat(2,minmax(0,1fr))}
  .charts .wide:nth-last-child(4){grid-column:auto}  /* four charts: 2 × 2, the trade-off chart in its compact form */
  .charts .wide:nth-last-child(4) .only-wide{display:none!important}.charts .wide:nth-last-child(4) .only-narrow{display:block!important}
  .charts .wide:nth-last-child(4) .only-narrow :is(.yl,.xl,.al){font-size:15px}.charts .wide:nth-last-child(4) .only-narrow .pl{font-size:17px}
}
@media (max-width:1000px){
  .dos{grid-template-columns:repeat(2,minmax(0,1fr))}.dt{grid-template-columns:1fr}
  .devg{grid-template-columns:1fr}
  .links a span{display:none}
  .hw,.cost{grid-template-columns:1fr}
  .cost.solo .now{display:block}.cost.solo .rate{border-top:1px solid var(--line)}.cost.solo .rate li:first-child{border-left:0}.meters{grid-template-columns:repeat(3,minmax(0,1fr))}
  .plan{padding:10px 12px}.pt-n{white-space:normal}
  /* model versions: one block per version instead of a wide table */
  /* the models table as cards, like the versions table (7 columns do not fit below about 800 px) */
  .tw table.models{min-width:0}
  table.models,table.models tbody,table.models tr,table.models td{display:block}
  table.models thead{display:none}
  table.models tr{border-top:1px solid var(--line);padding:10px 14px}
  table.models tbody tr:first-child{border-top:0}
  table.models td{border:0;padding:3px 0;display:flex;justify-content:space-between;align-items:baseline;gap:12px;text-align:right}
  table.models td[data-l]::before{content:attr(data-l);color:var(--muted);font-size:12px;text-align:left;white-space:nowrap}
  table.models td.mname{display:block;text-align:left;padding-bottom:6px}
  table.models td .sub{display:inline;margin-left:8px}
  table.models tr.cur{background:var(--hi);box-shadow:inset 3px 0 0 var(--accent)}table.models tr.cur td{background:none;box-shadow:none}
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
  .summary{grid-template-columns:1fr}.cell+.cell{border-left:0;border-top:1px solid var(--line)}.cell,.cell:nth-child(n+4){grid-column:auto}
  .meters,.meters.k4{grid-template-columns:repeat(2,minmax(0,1fr))}.spec{margin-left:0;width:100%}.meter{padding:8px 14px 12px}
  .cbars{padding:0 14px 4px}.burn{padding:12px 14px 4px}.rate li{padding:8px 14px}
  .cost.solo .now{display:block}.cost.solo .rate{display:block;border-top:0}.cost.solo .rate li{border-left:0;border-top:1px solid var(--line);padding:8px 14px}
  .nobill{margin-left:0;width:100%}
  .cbars .only-narrow :is(.yl,.xl){font-size:15px}.cbars .only-narrow .ml{font-size:14px}
  .cbars svg.only-narrow{max-width:460px;margin:0 auto}  /* drawn 420 units wide: not blown up on a wide phone */
  .hw-head,.hw-foot,.mcap{padding-left:14px;padding-right:14px}.pools li{padding:8px 14px}
  .plan-row{grid-template-columns:1fr;gap:0;border:1px solid var(--line);border-radius:4px;background:var(--surface)}
  .plan{display:grid;grid-template-columns:20px minmax(0,1fr) auto;column-gap:10px;align-items:center;border:0;border-radius:0;padding:9px 14px}
  .plan+.plan{border-top:1px solid var(--line)}.plan.todo{border-style:solid;background:none}
  .pt-top{display:contents}.plan .pt-top .lg{grid-row:1/3}.pt-st{grid-column:3;grid-row:1/3}
  .plan b{grid-column:2}.pt-n{grid-column:2;white-space:nowrap}.plan form{grid-column:2;margin:6px 0 2px}
  .dt{grid-template-columns:1fr}.dos{grid-template-columns:1fr}.do form{flex-wrap:nowrap}.do form .btn{flex:none}.do select{flex:1}.do .pw .btn,.do form[action$=data] .btn{flex:1}.do form[action$=train]{flex-wrap:wrap}.do form[action$=train] select{flex:1 1 100%}.do form[action$=train] .btn{flex:1}.seed input{height:44px;font-size:16px}.do select,.push form input,.up input:not([type=file]){height:44px;font-size:16px}.btn.sm{height:36px}.push form .btn{height:44px}
  .copy{width:40px;height:40px}.push>li{grid-template-columns:22px minmax(0,1fr)}.push>li>:nth-child(n+2){grid-column:2}.zone-l{margin-left:0}.tabs a{height:44px}
  .flow{padding:16px 4px 12px}.nm{width:40px;height:40px}.nm .lg,.nm .ic{width:20px;height:20px}
  .node::after{top:20px;left:calc(50% + 26px);right:calc(-50% + 26px)}.nl{font-size:10px}
  .job{padding:12px 14px}.checklist{flex-direction:column;gap:6px}
  .charts{grid-template-columns:1fr}
  .conds{grid-template-columns:1fr}.conds li:nth-child(2){border-top:1px solid var(--line)}.conds li:nth-child(even){border-left:0}
  .only-wide{display:none!important}.only-narrow{display:block!important}
  .tw table:not(.versions):not(.models):not(.trains){min-width:480px}.trains th:last-child,.trains td:last-child{display:none}.trains small.mono{overflow-wrap:anywhere}
  .history .whocell,.history th:nth-child(3){display:none}
  .history td:nth-child(2){white-space:normal}.history .rmodel{display:block;margin:2px 0 0 25px}
  .chart figcaption{flex-direction:column;gap:0}
  /* line charts are drawn 420 units wide, the trade-off chart 600: larger text in SVG units stays readable */
  .yl,.xl,.al{font-size:14px}.chart .only-narrow .yl,.chart .only-narrow .xl,.chart .only-narrow .al{font-size:19px}
  .chart .only-narrow .pl{font-size:21px}.ln{stroke-width:2.25}
  .btn,.keep{height:44px}.keep{width:44px}
  .vnum{display:inline-flex;align-items:center;min-height:44px;min-width:44px}
  .msw summary{min-height:44px}.lbtn{height:36px}.msw li a{min-height:44px}
}
@media (max-width:380px){.nl{letter-spacing:-.35px}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
""".replace("MONO", MONO).replace("SANS", SANS)
)

HW_SPLIT = "<!--rate-->"  # /hw answers the hardware panel, this, then the hourly estimate (PAGE_JS splits on it)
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
    var sel=f.querySelector("select"),q=f.dataset.confirm;
    if(sel)q=q.replace("{v}",sel.options[sel.selectedIndex].text.replace(" ✓",""));
    var keep=f.id&&document.querySelector('input[form="'+f.id+'"]');
    if(keep)q+="\\n"+(keep.checked?f.dataset.keepOn:f.dataset.keepOff);
    if(!window.confirm(q)){e.preventDefault();return}
    var b=f.querySelector("button");
    if(b){b.classList.add("sending");var s=b.querySelector("span");if(s)s.textContent="Đang gửi…"}
  });
});
document.querySelectorAll(".copy").forEach(function(b){
  b.addEventListener("click",function(){
    navigator.clipboard.writeText(b.dataset.copy).then(function(){b.classList.add("ok");setTimeout(function(){b.classList.remove("ok")},1200)});
  });
});
var up=document.getElementById("upload");
if(up)up.addEventListener("submit",async function(e){
  e.preventDefault();
  var msg=up.querySelector(".up-msg"),bar=up.querySelector("progress"),b=up.querySelector("button"),file=up.onnx.files[0],size=4*1024*1024;
  function say(t,bad){msg.textContent=t;msg.classList.toggle("bad",!!bad)}
  async function send(url,body){
    var r=await fetch(url,{method:"POST",body:body,credentials:"same-origin"}),d=await r.json().catch(function(){return{}});
    if(!r.ok)throw new Error(d.error||d.detail||"HTTP "+r.status);
    return d;
  }
  if(file.size>+up.dataset.max){say("File quá lớn (tối đa 300 MB)",true);return}
  b.disabled=true;b.classList.add("sending");bar.hidden=false;say("Đang tải lên…");
  try{
    var id=Array.from(crypto.getRandomValues(new Uint8Array(16)),function(x){return x.toString(16).padStart(2,"0")}).join("");
    for(var at=0;at<file.size;at+=size){
      await send("actions/upload?id="+id+"&offset="+at,file.slice(at,at+size));
      bar.value=Math.min(100,100*(at+size)/file.size);
    }
    say("Đang đăng ký vào MLflow…");
    var form=new FormData();form.append("id",id);form.append("model",up.model.value);form.append("meta",await up.meta.files[0].text());
    var d=await send("actions/register",form);
    location.href=d.go;
  }catch(err){say(err.message||"Lỗi mạng, thử lại",true);b.disabled=false;b.classList.remove("sending");bar.hidden=true;bar.value=0}
});
var lb=document.querySelector(".logbox");
if(lb)lb.scrollTop=lb.scrollHeight;
document.querySelectorAll("details.msw").forEach(function(msw){
  document.addEventListener("click",function(e){if(msw.open&&!msw.contains(e.target))msw.open=false});
  document.addEventListener("keydown",function(e){if(e.key==="Escape"&&msw.open){msw.open=false;msw.querySelector("summary").focus()}});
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
    if(document.querySelector(".keep input:checked,.btn.sending,.up[open]")||/^(SELECT|INPUT)$/.test((document.activeElement||{}).tagName)){left=every;label.textContent="chờ";return}
    left-=1;label.textContent=left+" s";
    if(left<=0)location.reload();
  },1000);
}
var hw=document.getElementById("hw-body");
if(hw&&hw.dataset.live&&!(every>0)){
  setInterval(function(){
    if(document.visibilityState!=="visible")return;
    fetch("hw",{credentials:"same-origin"}).then(function(r){return r.ok?r.text():null})
      .then(function(t){
        if(!t)return;
        var parts=t.split("<!--rate-->"),rate=document.getElementById("rate");
        hw.innerHTML=parts[0];
        if(rate&&parts[1]){var box=document.createElement("div");box.innerHTML=parts[1];if(box.firstElementChild)rate.replaceWith(box.firstElementChild)}
      }).catch(function(){});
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
    if request.url.path not in ("/healthz", "/apollo.py"):  # everything else needs a login
        response.headers["Cache-Control"] = "no-store"
    return response


MARK = ('<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="2.5"/>'
        '<circle cx="12" cy="12" r="2.5" fill="currentColor"/></svg>')
FAVICON = "data:image/svg+xml," + quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#161616"/>'
    '<circle cx="16" cy="16" r="8" fill="none" stroke="#fff" stroke-width="3"/><circle cx="16" cy="16" r="3" fill="#4589ff"/></svg>')


def stack(card: dict | None) -> str:
    """What the selected model and the platform are made of, as logos; details on hover."""
    card, items = card or {}, []
    if card.get("arch"):
        items.append((logo("pytorch", False), card["arch"], f'Kiến trúc {card["arch"]} (tag source.arch)'))
    if card.get("dataset"):
        tip = " · ".join(x for x in (f'Dataset {card["dataset"]}', f'{card["classes"]} lớp' if card.get("classes") else "",
                                     f'input {card["shape"]}' if card.get("shape") else "") if x)
        items.append((icon("images"), card["dataset"], tip))
    items += [(logo("onnx", False), "ONNX", "Model xuất ra ONNX, rồi build thành engine TensorRT"),
              (logo("nvidia", False), "TensorRT · Triton", "Engine TensorRT, phục vụ bằng NVIDIA Triton Inference Server"),
              (icon("chip"), "L4", "GPU NVIDIA L4 (g6.xlarge), chỉ bật khi cần"),
              (logo("kubernetes", False), "EKS", "Kubernetes: cluster EKS apollo-mlops"),
              (icon("cloud"), "Seoul", "AWS ap-northeast-2")]
    return '<div class="stack">' + "".join(f'<span title="{esc(tip)}">{m}{esc(label)}</span>' for m, label, tip in items) + "</div>"


OK_TEXT = {"data": "Đã gửi yêu cầu kiểm tra dữ liệu", "train": "Đã gửi yêu cầu train", "compress": "Đã gửi yêu cầu tạo biến thể", "token": "Đã đổi GitHub token", "registered": "Đã đăng ký", "release": "Đã gửi Release", "benchmark": "Đã gửi Benchmark", "on": "Đã gửi yêu cầu bật Triton",
           "off": "Đã gửi yêu cầu tắt Triton"}
ERR_TEXT = {"token": "Chỉ xem: Portal chưa có GitHub token", "denied": "Tài khoản này chỉ được xem",
            "mlflow": "Không đọc được MLflow, thử lại sau", "dup": "Tác vụ này đang chạy hoặc đang chờ rồi",
            "building": "Đang tạo model khác trên GPU, chờ xong rồi thử lại",
            "admin": "Chỉ quản trị viên được đổi token", "token_format": "Cần fine-grained token (bắt đầu bằng github_pat_)",
            "token_401": "GitHub không nhận token này", "token_403": "Token thiếu quyền Actions: Read and write",
            "token_404": "Token không thấy repo này",
            "token_store": "Token dùng được nhưng Portal chưa có quyền lưu (cần merge PR GitOps)",
            "github": "GitHub từ chối yêu cầu", "github_read": "Không đọc được GitHub, thử lại sau", "network": "Không gọi được GitHub, thử lại sau",
            "dataset": "Benchmark hiện chỉ đo được model CIFAR-10 (3×32×32, 10 lớp)",
            "clash": "model_version_id của version này trùng với model khác: đăng ký lại với ID khác"}


def flash_html(flash: dict, can_trigger: bool, why_not: str, model: str = "") -> str:
    out, ver = "", (f" {esc(model)}" if model else "") + (f' v{flash["v"]}' if flash["v"] else "")
    if flash["ok"]:
        out += (f'<div class="flash ok" role="status">{icon("check")}<b>{OK_TEXT[flash["ok"]]}{ver}</b>'
                + ("" if flash["ok"] in ("token", "registered") else '<a href="#flow">Xem tiến độ</a>') + "</div>")
    if flash["err"]:
        detail = f' title="HTTP {flash["s"]}"' if flash["s"] else ""
        out += f'<div class="flash bad" role="alert"{detail}>{icon("x")}<b>{ERR_TEXT[flash["err"]]}</b></div>'
    if not can_trigger and flash["err"] not in ("token", "denied"):
        out += f'<div class="flash info">{icon("lock")}<b>Chế độ chỉ xem</b><span class="muted">{esc(why_not)}</span></div>'
    return out


def page_top(title: str, user: str, body_attr: str = "", home: str = "") -> str:
    """<head> and the top bar, shared by every page; `home` leads back to / from a page below it."""
    nav = "".join(f'<a href="{esc(url)}" title="{label}" aria-label="{label}">{logo(slug, False)}<span>{short}</span></a>'
                  for url, slug, label, short in ((MLFLOW_PUBLIC_URL, "mlflow", "MLflow", "MLflow"),
                                                  (GRAFANA_URL, "grafana", "Grafana", "Grafana"),
                                                  (ARGOCD_URL, "argo", "Argo CD", "Argo CD"),
                                                  (f"https://github.com/{GITHUB_REPO}/actions", "github", "GitHub Actions", "Actions")))
    brand = f'{MARK}Apollo<em>Model Portal</em>'
    brand = f'<a class="brand" href="{esc(home)}">{brand}</a>' if home else f'<div class="brand">{brand}</div>'
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} · Apollo Model Portal</title><link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<script>{THEME_JS}</script><style>{CSS}</style></head><body{body_attr}>
<header class="top"><div class="wrap top-in">
{brand}
<nav class="links" aria-label="Công cụ">{nav}</nav>
<div class="me"><span class="uname" title="Đăng nhập bằng tài khoản MLflow">{icon("user")}<span>{esc(user)}</span></span><button id="theme" class="tbtn" type="button" title="Sáng / tối" aria-label="Đổi giao diện sáng / tối">{icon("moon")}{icon("sun")}</button></div>
</div></header>
"""


PORTAL_URL = os.environ.get("PORTAL_URL", "https://portal.3-39-32-158.sslip.io")


def countdown_button(refresh: int) -> str:
    return (f'<button id="countdown" class="cd" type="button" aria-pressed="false" title="Tạm dừng tự cập nhật">'
            f'{icon("refresh")}{icon("pause")}<span>{refresh} s</span>{vh("tự cập nhật")}</button>') if refresh else ""


ERR_LINE = re.compile(r"^(\[[\w-]*\] )?\s*(##\[error\]|error\b|fatal\b|traceback\b|\w+(Error|Exception):)", re.I)


def render_run(user: str, d: dict, lines: list[str], source: str, error: str | None) -> str:
    """One run: its steps and its log, so nobody has to open GitHub."""
    active = d["status"] in ACTIVE_STATUSES
    refresh = REFRESH_S if active else 0
    dur = duration(d["started"]) if active else duration(d["started"], d["updated"])
    est = run_estimate(d)
    steps = "".join(f'<li class="{st}" title="{esc(tip)}"><span class="ck">{CHECK_MARK[st]}</span>{esc(label)}{vh(f" ({STEP_WORD[st]})")}</li>'
                    for label, st, _, tip in checklist(d.get("steps", [])))
    meta = "".join(f"<span>{x}</span>" for x in (
        f"{run_badge(d)} {esc(run_state(d)[1])}", esc(d["model"]) if d.get("model") else "", who(d),
        f'{icon("calendar")} {esc(when(d["created"]))}', f'{icon("clock")} {esc(dur)}' if dur else "",
        f'{icon("coin")} ≈ {usd(est)}' if est else "") if x)
    shown = lines[-1500:]
    if shown:
        body = ('<pre class="logbox" tabindex="0" aria-label="Log">' + "\n".join(
            f'<span class="err">{esc(x)}</span>' if ERR_LINE.search(x) else esc(x) for x in shown) + "</pre>")
    else:
        body = f'<p class="empty">{esc(error or ("Chưa có log: tác vụ đang chờ hoặc đang chuẩn bị." if active else "Log trống."))}</p>'
    aside = " · ".join(x for x in ("trực tiếp từ Job trên EKS" if source == "loki" and shown else "",
                                   f"{len(shown)} dòng cuối / {len(lines)}" if len(lines) > len(shown) else f"{len(shown)} dòng" if shown else "",
                                   f'<a href="{d["id"]}/log">Tải log</a>' if shown else "") if x)
    return page_top(run_title(d), user, f' data-refresh="{refresh}"' if refresh else "", home="../") + f"""<main class="wrap">
<div class="page-head"><div><h1>{esc(run_title(d))}</h1><div class="stack"><a href="../#history-h">← Về Portal</a></div></div>
<div class="head-r">{countdown_button(refresh)}<a class="lbtn" href="{esc(d["url"])}">{logo("github", False)}GitHub{icon("ext")}</a></div></div>
<section><div class="panel"><div class="runmeta">{meta}</div>{f'<div class="run-steps"><ol class="checklist">{steps}</ol></div>' if steps else ""}</div></section>
<section>{heading("Log", aside, "log")}<div class="panel">{body}</div></section>
</main><script>{PAGE_JS}</script></body></html>"""


def render(user: str, data: dict, flash: dict) -> str:
    models, serving, runs, model = data["models"], data["serving"], data["runs"], data["model"]
    entry = next((m for m in models if m["name"] == model), None)
    versions = entry["versions"] if entry else []
    every = [mv for m in models for mv in m["versions"]]  # Triton serves one image: it may belong to any model
    multi = len(models) > 1
    active = sorted((d for d in runs if d["status"] in ACTIVE_STATUSES),
                    key=lambda d: (d["status"] != "in_progress", d["created"] or ""))
    busy: dict[tuple[str, int], dict] = {}
    for d in active:
        if d["version"] is not None and d.get("model"):
            busy.setdefault((d["model"], d["version"]), d)
    token = github_token() is not None
    can_trigger = token and may_trigger(user)
    why_not = "thiếu GitHub token" if not token else "tài khoản này chỉ được xem"
    starting = "error" not in serving and serving.get("replicas", 0) > serving.get("ready", 0)
    pending = flash["pending"] and not active
    refresh = REFRESH_S if (active or starting or pending) else 0
    card = model_card(entry) if entry else None
    ctx = {"busy": busy, "can_trigger": can_trigger, "why_not": why_not, "queue": bool(active),
           "triton": triton_state(serving, data["pods"]), "serving_mv": serving_version(every, serving, runs),
           "base": baseline_ref(versions), "last": last_finished(runs), "model": model, "multi": multi,
           "owners": owners_of(every), "dataset": card["dataset"] if card else "",
           "compressing": any(d["workflow"] in BUILDS for d in active), "checking": any(d["workflow"] == "data" for d in active)}

    countdown = countdown_button(refresh)
    refresh_attr = f' data-refresh="{refresh}"' if refresh else ""
    registry_error = data["registry_error"]
    today = datetime.now(UTC).date()  # AWS bills by UTC day and month
    rate = billing.hourly(data["nodes"], data["volumes"])
    body = (summary(serving, data["pods"], every, active, runs, data["gh_error"], pending,
                    cost_cell(data["bill"], rate, today), multi, model)
            + f'<section>{heading("Thao tác", "", "do")}{workspace.action_cards(versions, ctx, power_button(serving, can_trigger, why_not, active), data["training"])}</section>'
            + flow_panel(active, current_stage(active), model, multi)
            + (training.section(data["training"]) if model == REGISTERED_MODEL else "")
            + ("" if registry_error else plan_progress(versions, model, ctx) + (models_section(models, model, ctx) if multi else ""))
            + versions_table(versions, ctx, registry_error)
            + ("" if registry_error else charts(versions, data["metrics"]) + conditions_section(versions))
            + f'<section>{heading("Lịch sử chạy", "giờ Việt Nam (UTC+7)", "history-h")}<div class="panel tw"><table class="history" aria-labelledby="history-h">'
              f'<thead><tr><th>{vh("Kết quả")}</th><th>Tác vụ</th><th>Người chạy</th><th>Lúc</th><th class="n">Thời lượng</th>'
              f'<th class="n" title="{esc(RUN_COST_TIP)}">Chi phí</th></tr></thead>'
              f'<tbody>{timeline(runs, data["gh_error"], multi, model, {m["name"] for m in models})}</tbody></table></div></section>'
            + hardware_section(data["gpu"], data["nodes"], poll=not refresh)
            + cost_section(data["bill"], data["nodes"], data["volumes"], data["gpu"], today)
            + workspace.dev_zone(user, data["dev"]))
    return page_top(model, user, refresh_attr) + workspace.tabs() + f"""<main class="wrap">
<div class="page-head"><div>{model_switcher(models, model)}{stack(card)}</div>
<div class="head-r">{countdown}<a class="lbtn" href="{esc(mlflow_model_url(model))}">{logo("mlflow", False)}MLflow{icon("ext")}</a></div></div>
{flash_html(flash, can_trigger, why_not, model if multi or registry_error or model != REGISTERED_MODEL else "")}{workspace.token_flash(can_trigger)}{body}
<footer><span>Apollo · AIO MLOps 2026</span><span class="src-list" title="Dữ liệu đọc trực tiếp mỗi lần tải trang">Dữ liệu từ {logo("mlflow")}{logo("github")}{logo("kubernetes")}{logo("grafana")}{icon("cloud", "AWS Billing")}</span></footer>
</main><script>{PAGE_JS}</script></body></html>"""


# ------------------------------------------------------------------ routes

@app.get("/healthz", response_class=PlainTextResponse)
def healthz() -> str:
    return "ok"


def _int(v: str) -> int | None:
    return int(v) if v.isdigit() and len(v) < 11 else None


def pick_model(names: list[str], wanted: str, serving_model: str | None) -> str:
    """The model the page shows: the one asked for (?m=), else the one Triton serves, else REGISTERED_MODEL, else
    the first. With the registry unreadable (no names), a well-formed ?m= is kept so notices name the right model."""
    if wanted in names or (not names and MODEL_RE.match(wanted)):
        return wanted
    if serving_model in names:
        return serving_model
    return REGISTERED_MODEL if REGISTERED_MODEL in names or not names else names[0]


def load(creds: HTTPBasicCredentials, wanted: str = "") -> dict:
    """Everything the page shows, fetched in parallel (each source fails on its own)."""
    jobs = {"models": _pool.submit(registry, creds), "serving": _pool.submit(serving_now),
            "pods": _pool.submit(triton_pods), "runs": _pool.submit(collect_runs),
            "gpu": _pool.submit(gpu_status), "nodes": _pool.submit(cluster_nodes),
            "volumes": _pool.submit(cluster_volumes), "bill": _pool.submit(billing.bill),
            "training": _pool.submit(training.load, creds),
            "dev": _pool.submit(dev.activity, GITHUB_REPO, github_headers())}
    registry_error = None
    try:
        models = jobs["models"].result()
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("MLflow registry: %s", e)
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status == 401:
            _auth_cache.pop(_key(creds), None)
        models, registry_error = [], f"HTTP {status}" if status else "MLflow không phản hồi"

    def get(name: str, fallback):  # one broken source must not take the page down
        try:
            return jobs[name].result()
        except Exception:
            log.exception("portal source %s", name)
            return fallback
    serving = get("serving", {"error": "Không đọc được Kubernetes"})
    runs, gh_error = get("runs", ([], "GitHub lỗi"))
    served = serving_version([mv for m in models for mv in m["versions"]], serving, runs)
    model = pick_model([m["name"] for m in models], wanted, served["model"] if served else None)
    versions = next((m["versions"] for m in models if m["name"] == model), [])
    metrics_jobs = {mv["version"]: _pool.submit(benchmark_metrics, mv["tags"]["benchmark.run_id"], creds)
                    for mv in versions if mv["tags"].get("benchmark.run_id")}
    return {"models": models, "model": model, "registry_error": registry_error,
            "serving": serving, "pods": get("pods", None),
            "runs": runs, "gh_error": gh_error, "gpu": get("gpu", {"gpus": [], "history": None, "error": "Không đọc được Mimir"}),
            "nodes": get("nodes", None), "volumes": get("volumes", None),
            "bill": get("bill", {"connected": True, "budget": None, "days": None, "error": "Lỗi đọc chi phí"}),
            "training": get("training", {"data": None, "runs": [], "error": "Không đọc được MLflow"}),
            "dev": get("dev", {"pulls": [], "commits": [], "error": "Không đọc được GitHub"}),
            "metrics": {v: f.result() for v, f in metrics_jobs.items()}}


@app.get("/", response_class=HTMLResponse)
def index(ok: str = "", e: str = "", v: str = "", s: str = "", t: str = "", m: str = "",
          creds: HTTPBasicCredentials = Depends(current_user)) -> str:
    sent = _int(t)
    fresh = ok in OK_TEXT and sent is not None and 0 <= time.time() - sent <= PENDING_S
    pending = fresh and ok not in ("token", "registered")  # those are done already: nothing to wait for
    flash = {"ok": ok if fresh else "",  # an old or hand-made link shows no "sent" notice
             "err": e if e in ERR_TEXT else "", "v": _int(v), "s": _int(s), "pending": pending}
    return render(creds.username, load(creds, m[:200]), flash)


@app.get("/hw", response_class=HTMLResponse)
def hardware_fragment(creds: HTTPBasicCredentials = Depends(current_user)) -> str:
    """The hardware panel and the hourly estimate, for the page's live refresh while a GPU runs."""
    gpu, nodes = gpu_status(), cluster_nodes()
    rate = billing.hourly(nodes, cluster_volumes())
    return (hardware(gpu, nodes) + HW_SPLIT
            + cost_now(rate, nodes, (gpu.get("history") or {}).get("hours"), billed=billing.bill().get("connected", False)))


def request_run(workflow: str, creds: HTTPBasicCredentials, model: str = "", version: int = 0, extra: dict | None = None) -> None:
    """Send one request to GitHub Actions after every check the page and the API share; raises Refused otherwise."""
    if not may_trigger(creds.username):
        raise Refused("denied")
    if not github_token():
        raise Refused("token")
    by, extra = f"portal:{creds.username}", extra or {}
    if workflow == "serve":
        runs, _ = collect_runs()
        if any(d["workflow"] == "serve" and d["action"] == extra["action"] and d["status"] in ACTIVE_STATUSES for d in runs):
            raise Refused("dup")
        dispatch("serve", {"action": extra["action"], "requested_by": by})
        log.info("dispatch serve %s by %s", extra["action"], creds.username)
        return
    if workflow in ("compress", "train", "data"):
        runs, _ = collect_runs()
        group = BUILDS if workflow in BUILDS else (workflow,)  # GitHub keeps only one waiting
        if going := next((d for d in runs if d["workflow"] in group and d["status"] in ACTIVE_STATUSES), None):
            raise Refused("dup" if going["workflow"] == workflow else "building")
        dispatch(workflow, {**extra, "requested_by": by})
        log.info("dispatch %s %s by %s", workflow, extra, creds.username)
        return
    if not MODEL_RE.match(model):  # it goes into an MLflow filter and the workflow refuses anything else
        raise HTTPException(404, "Tên model không hợp lệ")
    try:
        target = next((mv for mv in model_versions(creds, model) if mv["version"] == version), None)
        if target is None:
            raise HTTPException(404, f"{model} v{version} không có trong registry")
        if workflow == "benchmark" and bench_mismatch(target["tags"]):
            raise Refused("dataset")
        if mvid_of(target) and clashes(target, owners_of([mv for m in registry(creds) for mv in m["versions"]])):
            raise Refused("clash")
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("MLflow registry during %s: %s", workflow, e)
        raise Refused("mlflow") from e
    runs, _ = collect_runs()
    if any(d["model"] == model and d["version"] == version and d["workflow"] == workflow and d["status"] in ACTIVE_STATUSES
           for d in runs):
        raise Refused("dup")
    dispatch(workflow, {"model_name": model, "model_version": str(version), "requested_by": by, **extra})
    log.info("dispatch %s %s v%s by %s", workflow, model, version, creds.username)


def _trigger(workflow: str, model: str, version: int, creds: HTTPBasicCredentials,
             extra: dict | None = None) -> RedirectResponse:
    def back(**q) -> RedirectResponse:  # the routes live under /actions/: "../" is the page, also behind a path prefix
        return RedirectResponse("../?" + urlencode(q), status_code=303)

    if not MODEL_RE.match(model):
        raise HTTPException(404, "Tên model không hợp lệ")
    try:
        request_run(workflow, creds, model, version, extra)
    except Refused as r:
        return back(m=model, e=r.code, **({"v": version} if r.code in ("dataset", "clash", "dup") else {}),
                    **({"s": r.status} if r.status else {}))
    return back(m=model, ok=workflow, v=version, t=int(time.time()))


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def run_page(run_id: int, creds: HTTPBasicCredentials = Depends(current_user)) -> str:
    d = find_run(run_id)
    return render_run(creds.username, d, *run_log(d))


@app.get("/runs/{run_id}/log", response_class=PlainTextResponse)
def run_log_text(run_id: int, creds: HTTPBasicCredentials = Depends(current_user)) -> PlainTextResponse:
    lines, _, error = run_log(find_run(run_id))
    if error:
        raise HTTPException(502, error)
    return PlainTextResponse("\n".join(lines) + "\n", headers={"Content-Disposition": f'attachment; filename="run-{run_id}.log"'})


def find_run(run_id: int) -> dict:
    try:
        d = run_info(run_id)
    except Refused as r:
        raise HTTPException(502, ERR_TEXT[r.code]) from r
    if d is None:
        raise HTTPException(404, "Không có lần chạy này")
    return d


@app.post("/actions/release", dependencies=[Depends(same_origin)])
def release(version: int = Form(...), model: str = Form(REGISTERED_MODEL),
            creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _trigger("release", model, version, creds)


@app.post("/actions/benchmark", dependencies=[Depends(same_origin)])
def benchmark(version: int = Form(...), model: str = Form(REGISTERED_MODEL), keep_serving: str = Form("false"),
              creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _trigger("benchmark", model, version, creds, {"keep_serving": "true" if keep_serving == "true" else "false"})


@app.post("/actions/serve", dependencies=[Depends(same_origin)])
def serve(action: str = Form(...), creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    if action not in SERVE_TITLE:
        raise HTTPException(400, "Chỉ có on hoặc off")
    try:
        request_run("serve", creds, extra={"action": action})
    except Refused as r:
        return RedirectResponse("../?" + urlencode({"e": r.code, **({"s": r.status} if r.status else {})}), status_code=303)
    return RedirectResponse("../?" + urlencode({"ok": action, "t": int(time.time())}), status_code=303)


def _start(workflow: str, creds: HTTPBasicCredentials, extra: dict) -> RedirectResponse:
    try:
        request_run(workflow, creds, extra=extra)
    except Refused as r:
        return RedirectResponse("../?" + urlencode({"e": r.code, **({"s": r.status} if r.status else {})}), status_code=303)
    return RedirectResponse("../?" + urlencode({"ok": workflow, "t": int(time.time())}), status_code=303)


@app.post("/actions/compress", dependencies=[Depends(same_origin)])
def compress(variant: str = Form(...), creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    if variant not in COMPRESS:
        raise HTTPException(400, "Biến thể không hợp lệ")
    return _start("compress", creds, {"variant": variant})


@app.post("/actions/data", dependencies=[Depends(same_origin)])
def check_data(creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    return _start("data", creds, {})


SEED_RE = re.compile(r"[0-9]{1,6}")


@app.post("/actions/train", dependencies=[Depends(same_origin)])
def train(mode: str = Form(...), seed: str = Form("42"), creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    if mode not in TRAIN or not SEED_RE.fullmatch(seed):
        raise HTTPException(400, "Chế độ hoặc seed không hợp lệ")
    return _start("train", creds, {"mode": mode, "seed": seed})


@app.post("/actions/token", dependencies=[Depends(same_origin)])
def replace_token(token: str = Form(..., max_length=400), creds: HTTPBasicCredentials = Depends(current_user)) -> RedirectResponse:
    """Replace the GitHub token after trying it. It is never logged, shown or sent anywhere but GitHub and the Secret."""
    def back(**q) -> RedirectResponse:
        return RedirectResponse("../?" + urlencode(q) + "#token", status_code=303)
    if creds.username not in PORTAL_ADMINS:
        return back(e="admin")
    token = token.strip()
    if problem := dev.try_token(token, GITHUB_REPO, WORKFLOWS["serve"]):
        return back(e=problem)
    if not dev.store_token(token, SA_DIR):
        return back(e="token_store")
    _new_token.update(value=token, until=time.time() + 180)  # the mounted file follows within about a minute
    _runs_cache.clear()
    log.info("GitHub token replaced by %s", creds.username)
    return back(ok="token", t=int(time.time()))


@app.post("/actions/upload", dependencies=[Depends(same_origin)])
async def upload(request: Request, id: str, offset: int, creds: HTTPBasicCredentials = Depends(current_user)) -> JSONResponse:
    """One piece of model.onnx (see publish.py)."""
    if not may_trigger(creds.username):
        return JSONResponse({"error": ERR_TEXT["denied"]}, status_code=403)
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > publish.CHUNK_MAX:
            return JSONResponse({"error": "Mảnh quá lớn"}, status_code=413)
    try:
        return JSONResponse({"size": publish.add_chunk(creds.username, id, offset, bytes(data))})
    except publish.Invalid as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/actions/register", dependencies=[Depends(same_origin)])
def register(id: str = Form(...), model: str = Form(...), meta: str = Form(...),
             creds: HTTPBasicCredentials = Depends(current_user)) -> JSONResponse:
    if not may_trigger(creds.username):
        return JSONResponse({"error": ERR_TEXT["denied"]}, status_code=403)
    path = None
    try:
        if not MODEL_RE.match(model):
            raise publish.Invalid("Tên model chỉ được có chữ, số, . _ -")
        path = publish.upload_path(creds.username, id)
        parsed = publish.check_meta(meta)
        publish.check_model(path, parsed)
        mvid = str(parsed["model_version_id"])
        if owner := next((mv for m in registry(creds) for mv in m["versions"] if mvid_of(mv) == mvid), None):
            raise publish.Invalid(f"model_version_id {mvid} đã có ở {owner['model']} v{owner['version']}: đặt ID khác")
        version = publish.register(MLFLOW_URL, creds, model, path, meta, parsed)
    except publish.Invalid as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except (httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("register %s: %s", model, e)
        return JSONResponse({"error": "MLflow không nhận, thử lại sau"}, status_code=502)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
    log.info("registered %s v%s by %s", model, version, creds.username)
    return JSONResponse({"model": model, "version": version,
                         "go": "?" + urlencode({"m": model, "ok": "registered", "v": version, "t": int(time.time())}) + f"#mv-{version}"})


import api  # noqa: E402 - these read this module's functions, so they come last
import training  # noqa: E402
import workspace  # noqa: E402

app.include_router(api.router)
