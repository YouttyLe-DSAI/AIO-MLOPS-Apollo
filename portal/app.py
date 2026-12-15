"""Model Portal: pick a Model version from the MLflow registry and trigger a release or a benchmark.

Architecture box "Model Portal (FastAPI): pick version, trigger a release". The portal holds no
state of its own:

- Login = an MLflow account (HTTP Basic, checked against MLflow); registry reads use the caller's
  own credentials, so MLflow permissions apply as they do in the MLflow UI.
- "Serving now" = the Triton Deployment in namespace `serving` (in-cluster ServiceAccount, read-only).
- Release / Benchmark = GitHub Actions workflow_dispatch (release.yml / benchmark.yml) with a
  fine-grained token (Actions: read and write on this repo only), mounted from Secret portal-github.
  Without that Secret the portal is read-only.

The page is laid out like an operations console: little text, icons and tool logos (logos.py), details
in tooltips. From the top: the stack, a summary strip (what Triton serves, its numbers, what is running),
the deployment flow (each step opens its tool; live checklist while a workflow runs, and the page reloads
itself), progress against the five variant groups of the Charter, one row per Model version with its
benchmark numbers and actions (placeholders last), a comparison against the newest benchmarked baseline
FP32, charts drawn from the benchmark runs in MLflow (experiment "benchmark": Top-1 vs throughput,
throughput and p95 latency vs concurrency) and the run history.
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

from logos import LOGOS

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

# UI icons: 24×24 strokes in the text colour. Brand logos live in logos.py.
ICONS = {
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
    "x": '<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>',
    "ban": '<circle cx="12" cy="12" r="8.5"/><path d="m6 6 12 12"/>',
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
    "flask": '<path d="M9.5 3.5h5M10.5 3.5V9L5.2 18.6A1.6 1.6 0 0 0 6.6 21h10.8a1.6 1.6 0 0 0 1.4-2.4L13.5 9V3.5"/><path d="M7.5 15h9"/>',
    "portal": '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><path d="M3.5 9h17"/>',
}
WF_ICON = {"release": "rocket", "benchmark": "gauge"}


def icon(name: str, label: str = "") -> str:
    aria = f' role="img" aria-label="{esc(label)}"' if label else ' aria-hidden="true"'
    return f'<svg class="ic i-{name}" viewBox="0 0 24 24"{aria}>{ICONS[name]}</svg>'


def logo(slug: str) -> str:
    title, color, d = LOGOS[slug]
    return (f'<svg class="lg lg-{slug}" viewBox="0 0 24 24" style="--b:{color}" role="img" aria-label="{title}">'
            f'<title>{title}</title><path d="{d}"/></svg>')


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
    inner = '<span class="spin sm"></span>' if st == "run" else icon({"ok": "check", "bad": "x", "off": "ban"}[st])
    return f'<span class="rb {st}" title="{esc(label)}" aria-label="{esc(label)}">{inner}</span>'


def heading(title: str, aside: str = "", anchor: str = "") -> str:
    ident = f' id="{anchor}"' if anchor else ""
    return f'<div class="sec-head"><h2{ident}>{title}</h2>{f"<div class=aside>{aside}</div>" if aside else ""}</div>'


# Steps of release.yml / benchmark.yml as the audience sees them: GitHub step-name prefix, label,
# pipeline stage (flow_nodes). Other steps before the first of these fold into "Chuẩn bị"; the rest are hidden.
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


def flow_nodes() -> tuple[tuple[str, str, str, str], ...]:
    """The platform flow: label, tooltip, logo, where it lives (each step opens its tool)."""
    wf = f"https://github.com/{GITHUB_REPO}/actions/workflows"
    return (("Đăng ký", "MLflow Model Registry", logo("mlflow"), f"{MLFLOW_PUBLIC_URL}/#/models/{REGISTERED_MODEL}"),
            ("Release", "Build TensorRT engine trên L4, đẩy image lên ECR", logo("nvidia"), f"{wf}/release.yml"),
            ("Deploy", "GitOps: Argo CD đồng bộ Triton", logo("argo"), ARGOCD_URL),
            ("Benchmark", "Smoke test + Perf Analyzer trên Triton", icon("gauge"), f"{wf}/benchmark.yml"),
            ("Theo dõi", "Dashboard Grafana", logo("grafana"), GRAFANA_URL))


def pipeline(stage: int) -> str:
    out = []
    for i, (name, tip, mark, url) in enumerate(flow_nodes(), 1):
        st = "now" if i == stage else ("done" if stage and i < stage else "")
        badge = '<span class="spin sm"></span>' if st == "now" else (icon("check") if st == "done" else "")
        out.append(f'<li class="node{" " + st if st else ""}"><a href="{esc(url)}" title="{esc(tip)}">'
                   f'<span class="nm">{mark}<span class="nb">{badge}</span></span><span class="nl">{name}</span></a></li>')
    return f'<ol class="flow">{"".join(out)}</ol>'


# The five groups of variants the Charter (§3) asks for: name, logo, what it is, match(variant, precision).
PLAN = (
    ("Baseline FP32", "onnx", "ResNet-18 train từ đầu, ONNX FP32", lambda v, p: v == "baseline" and p == "FP32"),
    ("TensorRT FP16", "nvidia", "Baseline, engine build ở FP16", lambda v, p: v == "baseline" and p == "FP16"),
    ("PTQ INT8", "nvidia", "Baseline, calibration từ ảnh train", lambda v, p: v == "baseline" and p == "INT8"),
    ("Distillation", "pytorch", "Knowledge distillation: student học từ teacher", lambda v, p: v.startswith(("distil", "kd"))),
    ("Pruning", "pytorch", "Structured pruning: kiến trúc nhỏ hơn, đã fine-tune", lambda v, p: v.startswith("prun")),
)


def plan_progress(versions: list[dict]) -> str:
    tiles, n_bench, n_reg = [], 0, 0
    for name, mark, desc, match in PLAN:
        hits = [mv for mv in versions if match(variant_of(mv["tags"]), precision_of(mv["tags"]))]
        done = [mv for mv in hits if benchmarked(mv)]
        if done:
            state, label, ref, badge = "ok", "Đã benchmark", done[0], f'<span class="rb ok">{icon("check")}</span>'
        elif hits:
            state, label, ref, badge = "reg", "Đã đăng ký, chưa benchmark", hits[0], sdot("reg")
        else:
            state, label, ref, badge = "todo", "Chưa có", None, sdot("todo")
        n_bench += state == "ok"
        n_reg += state != "todo"
        if ref:
            t = ref["tags"]
            tp = f'{thousands(t.get("benchmark.max_images_per_s"))}/s' if state == "ok" else "chưa đo"
            nums = f'<a href="#mv-{ref["version"]}">v{ref["version"]}</a> · {pct(t.get("offline_top1_accuracy"))} % · {tp}'
        else:
            nums = "–"
        tiles.append(f'<li class="plan {state}" title="{esc(desc)} · {label}"><div class="pt-top">{logo(mark)}'
                     f'<span class="pt-st" aria-label="{label}">{badge}</span></div><b>{name}</b><div class="pt-n">{nums}</div></li>')
    total = len(PLAN)
    aside = f'<b>{n_bench}/{total}</b> đã benchmark · <b>{n_reg}/{total}</b> đã đăng ký'
    return f'<section>{heading("Tiến độ theo kế hoạch", aside)}<ol class="plan-row">{"".join(tiles)}</ol></section>'


def summary(serving: dict, versions: list[dict], active: list[dict], runs: list[dict], pending: bool) -> str:
    """One row of facts at the top: what Triton serves, its numbers, and what is running."""
    if "error" in serving:
        state, label, sub, mv, tag = "off", "Không rõ", esc(serving["error"]), None, ""
    else:
        tag, replicas, ready = serving.get("tag", ""), serving.get("replicas", 0), serving.get("ready", 0)
        mv = next((m for m in versions if m["tags"].get("model_version_id") == tag), None)
        if ready:
            state, label, sub = "ok", "Đang phục vụ", f"{ready}/{replicas} pod · GPU L4"
        elif replicas:
            state, label, sub = "warn", "Đang khởi động", f"{ready}/{replicas} pod · đang bật GPU (5–10 phút)"
        else:
            state, label, sub = "off", "Đang tắt", "GPU đã tắt, không tốn tiền"
    t = mv["tags"] if mv else {}
    model = (f'<a class="mono" href="#mv-{mv["version"]}">{esc(tag)}</a>' if mv else f'<span class="mono">{esc(tag) or "–"}</span>')
    model_sub = f'<span class="tags">v{mv["version"]}{kind(mv)}</span>' if mv else "không có trong registry"
    perf = f'{pct(t.get("offline_top1_accuracy"))} %' if t.get("offline_top1_accuracy") else "–"
    perf_sub = (f'{thousands(t.get("benchmark.max_images_per_s"))} ảnh/s · p95 {fixed(t.get("benchmark.p95_ms_c1_b1"))} ms'
                if mv and benchmarked(mv) else "chưa benchmark")
    if active:
        act, act_sub = f'{sdot("run")}{len(active)} đang chạy', " · ".join(run_name(d) for d in active)
    elif pending:
        act, act_sub = f'{sdot("run")}Đang gửi', "chờ GitHub Actions"
    else:
        act = "Không có"
        act_sub = (f'{run_badge(runs[0])}<a href="{esc(runs[0]["url"])}">{esc(run_title(runs[0]))}</a>'
                   f'<span>{esc(ago(runs[0]["created"]))}</span>') if runs else "chưa chạy lần nào"
    cells = ((logo("nvidia"), "Triton", f"{sdot(state)}{label}", sub),
             (logo("mlflow"), "Model version", model, model_sub),
             (icon("target"), "Top-1 offline", perf, perf_sub),
             (logo("githubactions"), "Tác vụ", act, act_sub))
    return '<div class="summary">' + "".join(
        f'<div class="cell"><div class="k">{m}{k}</div><div class="v">{v}</div><div class="s">{s}</div></div>'
        for m, k, v, s in cells) + "</div>"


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
        body = (f'<div class="queued" title="Release và Benchmark chạy lần lượt: chờ tác vụ trước chạy xong">'
                f'{icon("clock")}Đang xếp hàng</div>')
    return (f'<div class="job"><div class="job-top"><span class="spin"></span><b>{run_name(d)}</b>{who(d)}'
            f'<span class="job-sub" title="bắt đầu {esc(when(d["started"]))}">{icon("clock")}{esc(duration(d["started"]))}</span>'
            f'<a class="job-link" href="{esc(d["url"])}">{logo("github")}Log</a></div>{body}</div>')


def flow_panel(active: list[dict], stage: int) -> str:
    return (f'<section>{heading("Luồng triển khai")}<div class="panel">{pipeline(stage)}'
            f'{"".join(job_block(d) for d in active)}</div></section>')


def version_row(mv: dict, serving: dict, busy: dict | None, can_trigger: bool, queue: bool) -> str:
    t, v = mv["tags"], mv["version"]
    mvid = t.get("model_version_id") or f"{REGISTERED_MODEL} v{v}"
    pinned = bool(t.get("model_version_id")) and serving.get("tag") == t.get("model_version_id")
    if busy:
        status = f'<span class="pill run"><span class="spin sm"></span>Đang {esc(WF_LABEL.get(busy["workflow"], busy["workflow"]).lower())}</span>'
    elif pinned and serving.get("ready"):
        status = f'<span class="pill ok">{sdot("ok")}Đang phục vụ</span>'
    elif pinned:
        status = f'<span class="pill" title="Triton đang tắt (replicas 0)">{sdot("off")}Gắn với Triton</span>'
    else:
        status = ""
    tp = num(t.get("benchmark.max_images_per_s"))
    bench = (f'<span title="đo {esc(when(t.get("benchmark.at")))}">{thousands(tp)}</span>' if tp is not None
             else '<span class="muted" title="chưa benchmark">–</span>')
    p95 = num(t.get("benchmark.p95_ms_c1_b1"))
    smoke, top1 = num(t.get("benchmark.smoke_top1")), num(t.get("offline_top1_accuracy"))
    if smoke is not None and top1 is not None:
        delta = abs(smoke - top1) * 100
        ok = delta <= 0.5
        tip = f'Triton {"khớp" if ok else "lệch"} offline · Δ {delta:.2f} pp'
        check = f'<span class="smoke {"ok" if ok else "bad"}" title="{tip}">{icon("check" if ok else "x")}{delta:.2f} pp</span>'
    else:
        check = '<span class="muted" title="chưa có smoke test">–</span>'

    disabled = "" if can_trigger else ' disabled title="Chưa cấu hình GitHub token"'
    queued = "\n\nĐang có tác vụ khác chạy: yêu cầu này sẽ xếp hàng và chạy sau." if queue else ""
    release_q = (f"Release v{v} ({mvid})?\n\nBuild TensorRT engine trên GPU L4, đẩy image lên ECR rồi Argo CD deploy "
                 f"lên Triton (khoảng 10–30 phút).{queued}")
    bench_q = (f"Benchmark v{v} ({mvid})?\n\nBật Triton trên GPU L4, chạy smoke test và Perf Analyzer (12 cấu hình × 3 lần đo): "
               f"khoảng 30–45 phút, tốn khoảng $1 tiền GPU. Xong tự tắt GPU, trừ khi chọn “Giữ GPU”.{queued}")
    actions = (f'<div class="btns">'
               f'<form method="post" action="actions/release" data-confirm="{esc(release_q)}"><input type="hidden" name="version" value="{v}">'
               f'<button class="btn primary"{disabled} title="Build engine và deploy lên Triton">{icon("rocket")}<span>Release</span></button></form>'
               f'<form method="post" action="actions/benchmark" id="bench-{v}" data-confirm="{esc(bench_q)}"><input type="hidden" name="version" value="{v}">'
               f'<button class="btn"{disabled} title="Đo throughput và latency trên GPU L4">{icon("gauge")}<span>Benchmark</span></button></form>'
               f'<label class="keep" title="Giữ Triton chạy sau benchmark để gọi thử (GPU vẫn tính tiền)">'
               f'<input type="checkbox" name="keep_serving" value="true" form="bench-{v}">{icon("power")}Giữ GPU</label></div>')
    attrs = f' id="mv-{v}" data-version="{v}"' + (' data-kind="placeholder"' if is_placeholder(mv) else "")
    return (f'<tr class="mv{" serving" if pinned else ""}"{attrs}>'
            f'<td class="vcell"><a class="vnum" href="{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}/versions/{v}" '
            f'title="Mở trong MLflow">v{v}</a></td>'
            f'<td class="idcell"><div class="mono" title="đăng ký {esc(when(mv["created"]))}">{esc(mvid)}</div>'
            f'<div class="tags">{kind(mv)}{status}</div></td>'
            f'<td class="n" data-l="Top-1"><div>{pct(t.get("offline_top1_accuracy"))} %</div></td>'
            f'<td class="n" data-l="ảnh/s tối đa"><div>{bench}</div></td>'
            f'<td class="n" data-l="p95"><div>{f"{p95:.2f} ms" if p95 is not None else "–"}</div></td>'
            f'<td data-l="Smoke test"><div>{check}</div></td><td class="act">{actions}</td></tr>')


def versions_table(versions: list[dict], serving: dict, busy: dict[int, dict], can_trigger: bool, queue: bool) -> str:
    ordered = [mv for mv in versions if not is_placeholder(mv)] + [mv for mv in versions if is_placeholder(mv)]
    if not ordered:
        body = '<p class="empty">Chưa có Model version nào. Đăng ký bằng <code>scripts/register_model_version.py</code>.</p>'
    else:
        rows = "".join(version_row(mv, serving, busy.get(mv["version"]), can_trigger, queue) for mv in ordered)
        body = ('<div class="panel tw"><table class="versions"><thead><tr><th>Version</th><th>Model version</th>'
                '<th class="n">Top-1</th><th class="n">ảnh/s tối đa</th><th class="n" title="p95 latency, concurrency 1, batch 1">p95</th>'
                f'<th title="Top-1 qua Triton so với offline">Smoke test</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>')
    aside = f'{logo("mlflow")}<code>{esc(REGISTERED_MODEL)}</code> · {len(versions)} version'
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
            delta = speed = '<span class="ref" title="Mốc so sánh">mốc</span>'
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
               else '<span class="muted">–</span>')
        rows.append(f'<tr{" class=ph" if ph else ""}><td><span class="tags"><b>v{mv["version"]}</b>{kind(mv)}</span></td>'
                    f'<td class="n">{f"{top1 * 100:.2f} %" if top1 is not None else "–"}</td><td class="n">{delta}</td>'
                    f'<td class="n thr">{thr}</td><td class="n">{speed}</td>'
                    f'<td class="n">{f"{p95:.2f}" if p95 is not None else "–"}</td>'
                    f'<td class="n">{f"{vram:,.0f}" if vram is not None else "–"}</td></tr>')
    aside = f"mốc: baseline FP32 v{base['version']}" if base else "Chưa có baseline FP32 đã benchmark"
    return (f'<section>{heading("So sánh các version", aside)}<div class="panel tw"><table>'
            '<thead><tr><th>Version</th><th class="n">Top-1</th><th class="n">Δ Top-1</th>'
            '<th class="n">ảnh/s tối đa</th><th class="n">× baseline</th><th class="n">p95 (ms)</th>'
            f'<th class="n">VRAM (MiB)</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div></section>')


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
    parts.append(f'<text class="al" x="{(left + w - right) / 2:.0f}" y="{h - 4}">ảnh/s tối đa</text>')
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
    return (f'<figure class="chart"><figcaption><b>Top-1 so với throughput</b><span title="Mỗi điểm là một version; '
            f'càng lên trên và sang phải càng tốt">↗ càng tốt</span></figcaption>'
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
    aside = (f'<span title="Perf Analyzer trên NVIDIA L4, trung bình 3 lần đo mỗi điểm; nét đứt là placeholder">'
             f'{logo("nvidia")}Perf Analyzer · L4</span>')
    return f'<section>{heading("Kết quả benchmark", aside)}<div class="charts">{cells}</div></section>'


def timeline(runs: list[dict]) -> str:
    if not runs:
        return '<tr><td colspan="5" class="muted">Chưa có lần chạy nào.</td></tr>'
    items = []
    for d in runs[:8]:
        active = d["status"] in ACTIVE_STATUSES
        dur = duration(d["started"]) if active else duration(d["started"], d["updated"])
        items.append(f'<tr><td class="bcell">{run_badge(d)}</td><td><a class="rn" href="{esc(d["url"])}">{run_name(d)}</a></td>'
                     f'<td>{who(d)}</td><td title="{esc(when(d["created"]))} (giờ Việt Nam)">{esc(ago(d["created"]))}</td>'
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
.muted{color:var(--muted)}span.ok{color:var(--ok)}span.bad{color:var(--bad)}
[title]{text-decoration:none}
.ic{width:16px;height:16px;flex:none;fill:none;stroke:currentColor;stroke-width:1.75;stroke-linecap:round;stroke-linejoin:round;vertical-align:-3px}
.lg{width:16px;height:16px;flex:none;fill:var(--b,currentColor);vertical-align:-3px}
.wrap{max-width:1240px;margin:0 auto;padding:0 24px}

/* top bar: always dark, like most internal consoles */
.top{background:#161616;color:#f4f4f4;border-bottom:1px solid var(--line)}
.top-in{display:flex;align-items:center;gap:28px;height:48px}
.brand{display:flex;align-items:center;gap:8px;font-weight:600;white-space:nowrap;color:#f4f4f4}
.brand svg{width:20px;height:20px}.brand em{font-style:normal;font-weight:400;color:#a8a8a8}
.links{display:flex;gap:2px;flex:1;min-width:0;overflow-x:auto;scrollbar-width:none}
.links a{color:#c6c6c6;padding:0 10px;height:48px;display:flex;align-items:center;gap:7px;white-space:nowrap}
.links a:hover{color:#fff;background:#262626;text-decoration:none}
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
.countdown{display:inline-flex;align-items:center;gap:5px;font-variant-numeric:tabular-nums;cursor:help}
.countdown .ic{width:14px;height:14px}
.lbtn{display:inline-flex;align-items:center;gap:6px;height:30px;padding:0 10px;border:1px solid var(--line-2);border-radius:4px;
  background:var(--surface);color:var(--fg);font-size:13px}
.lbtn:hover{background:var(--surface-2);text-decoration:none}.lbtn .i-ext{width:13px;height:13px;color:var(--faint)}

main{padding-bottom:32px}
section{margin-top:26px}
.sec-head{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:8px}
h2{font-size:15px;font-weight:600;margin:0}
.aside{font-size:12px;color:var(--muted);text-align:right;display:flex;align-items:center;gap:6px}
.aside b{color:var(--fg);font-weight:600}.aside span{display:inline-flex;align-items:center;gap:6px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:4px}
.panel.pad{padding:16px}
.tw{overflow-x:auto}
.empty{background:var(--surface);border:1px dashed var(--line-2);border-radius:4px;padding:24px;color:var(--muted);margin:0}

/* notices */
.flash{display:flex;align-items:center;gap:8px;background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--accent);
  border-radius:4px;padding:8px 12px;margin-bottom:8px;font-size:13px}
.flash b{font-weight:600}.flash.ok{border-left-color:var(--ok)}.flash.ok .ic{color:var(--ok)}
.flash.bad{border-left-color:var(--bad)}.flash.bad .ic{color:var(--bad)}.flash.info{border-left-color:var(--faint);cursor:help}

/* summary strip */
.summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));background:var(--surface);border:1px solid var(--line);border-radius:4px}
.cell{padding:14px 16px;min-width:0}.cell+.cell{border-left:1px solid var(--line)}
.cell .k{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:7px}
.cell .v{font-size:17px;font-weight:600;margin-top:6px;display:flex;align-items:center;gap:8px;min-width:0}
.cell .v .mono{font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cell .s{font-size:12px;color:var(--muted);margin-top:3px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;min-width:0}
.cell .s .ic{width:14px;height:14px}

/* status dot, run badge, chips */
.sd{display:inline-block;width:8px;height:8px;border-radius:50%;flex:none;margin-right:7px;vertical-align:1px;background:var(--faint)}
.cell .sd,.pt-st .sd{margin-right:0}
.sd.ok{background:var(--ok)}.sd.warn,.sd.reg{background:var(--warn)}.sd.run{background:var(--accent)}.sd.bad{background:var(--bad)}
.sd.todo{background:none;box-shadow:inset 0 0 0 1.5px var(--line-2)}
.rb{width:18px;height:18px;border-radius:50%;display:inline-grid;place-items:center;flex:none;vertical-align:middle;cursor:help}
.rb .ic{width:12px;height:12px;stroke-width:3}
.rb.ok{background:var(--ok);color:#fff}.rb.bad{background:var(--bad);color:#fff}
.rb.off{color:var(--faint)}.rb.off .ic{width:18px;height:18px;stroke-width:1.75}.rb .spin.sm{margin:0}
.tags{display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.tags b{color:var(--fg);font-weight:600;font-size:13px}
.pc{font:600 11px/17px MONO;padding:0 5px;border-radius:3px;border:1px solid var(--line-2);color:var(--muted)}
.pc-fp16{color:var(--c1);border-color:currentColor}.pc-int8{color:var(--c3);border-color:currentColor}
.tag{display:inline-flex;align-items:center;gap:4px;font-size:11px;line-height:17px;color:var(--muted);border:1px dashed var(--line-2);
  border-radius:3px;padding:0 5px;cursor:help}
.tag .ic{width:12px;height:12px}
.pill{display:inline-flex;align-items:center;font-size:12px;line-height:18px;padding:0 8px;border-radius:10px;border:1px solid var(--line-2);color:var(--muted)}
.pill.ok{color:var(--ok);border-color:currentColor}.pill.run{color:var(--accent);border-color:currentColor}
.pill .sd{margin-right:5px}.pill .spin.sm{margin-right:5px}
.who{display:inline-flex;align-items:center;gap:5px;cursor:help;white-space:nowrap}
.who>.ic{width:14px;height:14px;color:var(--faint)}
.src{display:inline-flex;opacity:.75}.src .lg,.src .ic{width:13px;height:13px}

/* deployment flow */
.flow{list-style:none;margin:0;padding:18px 20px 14px;display:flex;align-items:flex-start}
.node{display:flex;align-items:center;flex:1}.node:last-child{flex:0}
.node::after{content:"";flex:1;height:2px;background:var(--line);margin:0 10px;transform:translateY(-12px)}
.node:last-child::after{display:none}.node.done::after{background:var(--ok)}
.node a{display:flex;flex-direction:column;align-items:center;gap:6px;color:var(--muted);text-decoration:none;min-width:72px}
.nm{position:relative;width:44px;height:44px;border:1px solid var(--line);border-radius:8px;display:grid;place-items:center;background:var(--surface)}
.nm .lg,.nm .ic{width:22px;height:22px}
.node a:hover .nm{border-color:var(--line-2);background:var(--surface-2)}
.nb{position:absolute;top:-7px;right:-7px;width:18px;height:18px;border-radius:50%;display:grid;place-items:center}
.nb:empty{display:none}
.node.done .nb{background:var(--ok);color:#fff}.nb .ic{width:11px;height:11px;stroke-width:3}
.node.now .nm{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.node.now .nb{background:var(--surface)}.nb .spin.sm{margin:0}
.nl{font-size:12px;white-space:nowrap}.node.now .nl{color:var(--fg);font-weight:600}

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
.idcell .tags{margin-top:4px}
tr.mv.serving td{background:var(--hi)}tr.mv.serving td:first-child{box-shadow:inset 3px 0 0 var(--accent)}
.smoke{display:inline-flex;align-items:center;gap:5px;cursor:help;white-space:nowrap}
.smoke .ic{width:15px;height:15px;stroke-width:2.5}
td.act{width:1%;white-space:nowrap}
.btns{display:flex;align-items:center;gap:6px}.btns form{margin:0}
.keep{display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--muted);height:30px;padding:0 4px;cursor:pointer}
.keep input{margin:0;accent-color:var(--accent)}.keep .ic{width:14px;height:14px}
.ref{display:inline-block;font-size:11px;line-height:16px;padding:0 5px;border:1px solid var(--line-2);border-radius:3px;color:var(--muted)}
.delta.up{color:var(--ok)}.delta.flat{color:var(--muted)}.delta.down{color:var(--bad)}
.speed{font-weight:600}
td.thr{white-space:nowrap}
.hbar{display:inline-block;width:72px;height:6px;background:var(--surface-2);border:1px solid var(--line);margin-right:10px;vertical-align:1px}
.hbar span{display:block;height:100%;background:var(--accent)}
tr.ph .hbar span{background:var(--c0)}
.history td{white-space:nowrap}.history td.bcell{width:1%;padding-right:0}
.rn{display:inline-flex;align-items:center;gap:7px}.rn .ic{color:var(--muted)}

/* buttons */
.btn{display:inline-flex;align-items:center;gap:6px;font:inherit;font-size:13px;font-weight:500;height:30px;padding:0 11px;
  border-radius:4px;border:1px solid var(--line-2);background:var(--surface);color:var(--fg);cursor:pointer;white-space:nowrap}
.btn .ic{width:15px;height:15px}
.btn:hover{background:var(--surface-2)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:var(--accent-fg)}
.btn.primary:hover{background:var(--accent-hover);border-color:var(--accent-hover)}
.btn:disabled{opacity:.45;cursor:not-allowed}.btn.sending{opacity:.6;cursor:progress}
.btn:focus-visible,.tbtn:focus-visible,a:focus-visible{outline:2px solid var(--accent);outline-offset:1px}

/* running job */
.job{padding:14px 20px;border-top:1px solid var(--line)}
.job-top{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.job-top b{display:inline-flex;align-items:center;gap:7px}
.job-sub{display:inline-flex;align-items:center;gap:5px;color:var(--muted);font-size:12px;cursor:help}.job-sub .ic{width:14px;height:14px}
.job-link{margin-left:auto;display:inline-flex;align-items:center;gap:6px;font-size:13px}
.bar{height:3px;background:var(--surface-2);margin:12px 0 10px}.bar span{display:block;height:100%;background:var(--accent)}
.checklist{list-style:none;margin:0;padding:0;display:grid;gap:5px;font-size:13px}
.checklist li{display:flex;align-items:center;gap:9px;color:var(--faint)}
.checklist li.done{color:var(--muted)}.checklist li.now{color:var(--fg);font-weight:500}
.ck{width:16px;height:16px;display:grid;place-items:center;flex:none;border-radius:50%;box-shadow:inset 0 0 0 1.5px var(--line-2)}
.checklist li.done .ck{box-shadow:none;color:var(--ok)}.checklist li.now .ck{box-shadow:none}
.ck .ic{width:14px;height:14px;stroke-width:2.25}
.queued{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;margin-top:10px;cursor:help}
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
.chart figcaption span[title]{cursor:help}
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

footer{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;margin-top:32px;padding-top:12px;
  border-top:1px solid var(--line);color:var(--faint);font-size:12px}
footer .src-list{display:inline-flex;align-items:center;gap:8px}

@media (max-width:1000px){
  .summary{grid-template-columns:repeat(2,minmax(0,1fr))}
  .cell:nth-child(3){border-left:0}.cell:nth-child(n+3){border-top:1px solid var(--line)}
  .plan-row{grid-template-columns:repeat(3,minmax(0,1fr))}
  .links a span{display:none}
}
@media (max-width:760px){
  .wrap{padding:0 14px}
  .top-in{gap:10px}.brand em{display:none}
  .links a{padding:0 9px}.links .lg{width:18px;height:18px}
  .me .uname span{display:none}
  .page-head{flex-direction:column;align-items:flex-start;padding-top:18px}
  h1{font-size:19px}
  .stack{gap:6px 14px;font-size:12px}
  .sec-head{flex-direction:column;gap:2px}.aside{text-align:left}
  .summary{grid-template-columns:1fr}.cell+.cell{border-left:0;border-top:1px solid var(--line)}
  .plan-row{grid-template-columns:repeat(2,minmax(0,1fr))}
  .flow{padding:16px 10px 12px}.node a{min-width:0}.nm{width:38px;height:38px}.nm .lg,.nm .ic{width:20px;height:20px}
  .node::after{margin:0 3px;transform:translateY(-11px)}.nl{font-size:11px}
  .job{padding:12px 14px}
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
  .btns{flex-wrap:wrap}.btns form{flex:1}.btns .btn{width:100%;justify-content:center}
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
    if(document.querySelector(".keep input:checked,.btn.sending")){left=every;if(el)el.textContent="tạm dừng";return}
    left-=1;if(el)el.textContent=left+" s";
    if(left<=0)location.replace(location.pathname);
  },1000);
}
})();"""
MARK = ('<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="7" fill="none" stroke="currentColor" stroke-width="2.5"/>'
        '<circle cx="12" cy="12" r="2.5" fill="currentColor"/></svg>')
FAVICON = "data:image/svg+xml," + quote(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#161616"/>'
    '<circle cx="16" cy="16" r="8" fill="none" stroke="#fff" stroke-width="3"/><circle cx="16" cy="16" r="3" fill="#4589ff"/></svg>')


def stack() -> str:
    """What the model and the platform are made of, as logos; details on hover."""
    items = ((logo("pytorch"), "ResNet-18", "Model ResNet-18, train bằng PyTorch"),
             (icon("images"), "CIFAR-10", "Dataset CIFAR-10: 10 lớp, ảnh 32×32"),
             (logo("onnx"), "ONNX", "Model xuất ra ONNX, rồi build thành engine TensorRT"),
             (logo("nvidia"), "TensorRT · Triton", "Engine TensorRT, phục vụ bằng NVIDIA Triton Inference Server"),
             (icon("chip"), "L4", "GPU NVIDIA L4 (g6.xlarge), chỉ bật khi cần"),
             (logo("kubernetes"), "EKS", "Kubernetes: cluster EKS apollo-mlops"),
             (icon("cloud"), "Seoul", "AWS ap-northeast-2"))
    return '<div class="stack">' + "".join(f'<span title="{esc(tip)}">{m}{esc(label)}</span>' for m, label, tip in items) + "</div>"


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
        flash += f'<div class="flash ok">{icon("check")}<b>Đã gửi</b><span>{esc(msg)}</span></div>'
    if err:
        flash += f'<div class="flash bad">{icon("x")}<b>Lỗi</b><span>{esc(err)}</span></div>'
    if not can_trigger:
        flash += ('<div class="flash info" title="Portal chưa có GitHub token (Secret portal/portal-github) nên các nút '
                  f'Release và Benchmark đang tắt">{icon("lock")}<b>Chế độ chỉ xem</b><span class="muted">thiếu GitHub token</span></div>')
    countdown = (f'<span class="countdown" title="Trang tự cập nhật khi có tác vụ hoặc Triton đang khởi động">{icon("refresh")}'
                 f'<span id="countdown">{refresh} s</span></span>') if refresh else ""
    refresh_attr = f' data-refresh="{refresh}"' if refresh else ""
    gh = f"https://github.com/{esc(GITHUB_REPO)}"
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(REGISTERED_MODEL)} · Apollo Model Portal</title><link rel="icon" href="{FAVICON}">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<script>{THEME_JS}</script><style>{CSS}</style></head><body{refresh_attr}>
<header class="top"><div class="wrap top-in">
<div class="brand">{MARK}Apollo<em>Model Portal</em></div>
<nav class="links"><a href="{esc(MLFLOW_PUBLIC_URL)}" title="MLflow">{logo("mlflow")}<span>MLflow</span></a><a href="{esc(GRAFANA_URL)}" title="Grafana">{logo("grafana")}<span>Grafana</span></a><a href="{esc(ARGOCD_URL)}" title="Argo CD">{logo("argo")}<span>Argo CD</span></a><a href="{gh}/actions" title="GitHub Actions">{logo("github")}<span>Actions</span></a></nav>
<div class="me"><span class="uname" title="Đăng nhập bằng tài khoản MLflow">{icon("user")}<span>{esc(user)}</span></span><button id="theme" class="tbtn" type="button" title="Sáng / tối" aria-label="Đổi giao diện sáng / tối">{icon("moon")}{icon("sun")}</button></div>
</div></header>
<main class="wrap">
<div class="page-head"><div><h1>{esc(REGISTERED_MODEL)}</h1>{stack()}</div>
<div class="head-r">{countdown}<a class="lbtn" href="{esc(MLFLOW_PUBLIC_URL)}/#/models/{esc(REGISTERED_MODEL)}">{logo("mlflow")}MLflow{icon("ext")}</a></div></div>
{flash}{summary(serving, versions, active, runs, bool(msg))}
{flow_panel(active, current_stage(active))}
{plan_progress(versions)}
{versions_table(versions, serving, busy, can_trigger, bool(active))}
{compare(versions)}{charts(versions, metrics)}
<section>{heading("Lịch sử chạy", "giờ Việt Nam (UTC+7)")}<div class="panel tw"><table class="history">
<thead><tr><th></th><th>Tác vụ</th><th>Người chạy</th><th>Lúc</th><th class="n">Thời lượng</th></tr></thead>
<tbody>{timeline(runs)}</tbody></table></div></section>
<footer><span>Apollo · AIO MLOps 2026</span><span class="src-list" title="Dữ liệu đọc trực tiếp mỗi lần tải trang">Dữ liệu từ {logo("mlflow")}{logo("github")}{logo("kubernetes")}</span></footer>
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
