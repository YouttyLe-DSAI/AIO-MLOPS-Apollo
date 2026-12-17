"""The portal as JSON, for scripts and the CLI (apollo.py): the same data, checks and actions as the page.

Login is the same MLflow account (HTTP Basic). Every POST needs the header `X-Apollo-Client`: a browser sends a
saved Basic login by itself, but it cannot add this header from another site without CORS, which the portal
does not allow (the page's own forms are covered by same_origin).
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import httpx
from fastapi import APIRouter, Body, Depends, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPBasicCredentials

import app as portal
import billing
import training

router = APIRouter()
CLI = Path(__file__).with_name("apollo.py")
STATUS = {"denied": 403, "token": 503, "mlflow": 503, "dataset": 422, "clash": 409, "dup": 409, "building": 409}  # else 502: GitHub


def api_client(x_apollo_client: str = Header("")) -> None:
    if not x_apollo_client:
        raise HTTPException(403, "Thiếu header X-Apollo-Client")


def version_json(mv: dict) -> dict:
    t, num = mv["tags"], portal.num
    good = portal.benchmarked(mv)
    return {"model": mv["model"], "version": mv["version"], "id": portal.mvid_of(mv), "variant": portal.variant_of(t),
            "precision": portal.precision_of(t), "placeholder": portal.is_placeholder(mv), "created": mv["created"],
            "top1": num(t.get("offline_top1_accuracy")), "smoke_top1": num(t.get("benchmark.smoke_top1")),
            "benchmark": portal.bench_status(mv) or None,
            "images_per_s": num(t.get("benchmark.max_images_per_s")) if good else None,
            "p95_ms": num(t.get("benchmark.p95_ms_c1_b1")) if good else None,
            "vram_mib": num(t.get("benchmark.gpu_vram_peak_mib")) if good else None,
            "run_id": t.get("benchmark.run_id")}


def run_json(d: dict) -> dict:
    out = {k: d.get(k) for k in ("id", "workflow", "action", "model", "version", "by", "status", "conclusion", "created", "started",
                                 "updated", "url")}
    state, label = portal.run_state(d)
    est = portal.run_estimate(d)
    return {**out, "title": portal.run_title(d), "active": d["status"] in portal.ACTIVE_STATUSES, "state": state, "label": label,
            "cost_usd": round(est, 2) if est else None,
            "steps": [{"name": name, "state": st} for name, st, _, _ in portal.checklist(d.get("steps", []))]}


def read_registry(creds: HTTPBasicCredentials) -> list[dict]:
    try:
        return portal.registry(creds)
    except (httpx.HTTPError, ValueError, KeyError) as e:
        portal.log.warning("MLflow registry: %s", e)
        raise HTTPException(503, portal.MLFLOW_DOWN) from e


def chosen(models: list[dict], wanted: str) -> dict:
    """The model asked for, or the portal's default; 404 when it is not registered."""
    names = [m["name"] for m in models]
    if wanted and wanted not in names:
        raise HTTPException(404, f"Không có model {wanted}. Đang có: {', '.join(names) or 'chưa có model nào'}")
    name = portal.pick_model(names, wanted, None)
    return next((m for m in models if m["name"] == name), {"name": name, "versions": []})


@router.get("/apollo.py")
def cli() -> FileResponse:
    """The CLI itself (public: it is in the public repo and holds no secret)."""
    return FileResponse(CLI, media_type="text/x-python", filename="apollo.py")


@router.get("/api/status")
def status(creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    models, registry_error = [], None
    try:
        models = portal.registry(creds)
    except (httpx.HTTPError, ValueError, KeyError):
        registry_error = portal.MLFLOW_DOWN
    serving, pods = portal.serving_now(), portal.triton_pods()
    runs, gh_error = portal.collect_runs()
    nodes, gpu = portal.cluster_nodes(), portal.gpu_status()
    rate = billing.hourly(nodes, portal.cluster_volumes())
    state, label, detail = portal.triton_state(serving, pods)
    mv = portal.serving_version([v for m in models for v in m["versions"]], serving, runs)
    return {"user": creds.username, "can_trigger": portal.github_token() is not None and portal.may_trigger(creds.username),
            "triton": {"state": state, "label": label, "detail": detail, "tag": serving.get("tag"),
                       "replicas": serving.get("replicas"), "version": version_json(mv) if mv else None},
            "active": [run_json(d) for d in runs if d["status"] in portal.ACTIVE_STATUSES],
            "gpu": gpu["gpus"], "nodes": nodes, "usd_per_hour": round(rate["total"], 3) if rate else None,
            "errors": [e for e in (registry_error, gh_error, gpu["error"]) if e],
            "links": {"mlflow": portal.MLFLOW_PUBLIC_URL, "grafana": portal.GRAFANA_URL, "argocd": portal.ARGOCD_URL}}


@router.get("/api/models")
def models(creds: HTTPBasicCredentials = Depends(portal.current_user)) -> list[dict]:
    return [{"name": m["name"], "description": m["description"], **{k: v for k, v in portal.model_card(m).items()}}
            for m in read_registry(creds)]


@router.get("/api/versions")
def versions(m: str = "", creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    model = chosen(read_registry(creds), m)
    base = portal.baseline_ref(model["versions"])
    return {"model": model["name"], "baseline": base["version"] if base else None,
            "versions": [version_json(mv) for mv in model["versions"]]}


@router.get("/api/check")
def check(m: str = "", creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    model = chosen(read_registry(creds), m)
    return {"model": model["name"], "conditions": portal.conditions(model["versions"])}


@router.get("/api/cost")
def cost(creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    bill, today = billing.bill(), datetime.now(UTC).date()
    b, days = bill["budget"], bill["days"] or {}
    rate = billing.hourly(portal.cluster_nodes(), portal.cluster_volumes())
    if b and b.get("month") != f"{today:%Y-%m}":
        b = None  # an earlier read from last month says nothing about this one

    def total(d: date) -> float:
        return round(sum(days[d].values()), 2)
    return {"connected": bill["connected"], "error": bill["error"], "month": f"{today:%Y-%m}",
            "actual": b["actual"] if b else None, "limit": b["limit"] if b else None, "forecast": b["forecast"] if b else None,
            "days": [{"date": d.isoformat(), "usd": total(d)} for d in sorted(days)[-14:]],
            "usd_per_hour": round(rate["total"], 3) if rate else None}


@router.get("/api/runs")
def runs(creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    found, error = portal.collect_runs()
    return {"error": error, "runs": [run_json(d) for d in found[:portal.HISTORY_N]]}


@router.get("/api/runs/{run_id}")
def run(run_id: int, creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    return run_json(portal.find_run(run_id))


@router.get("/api/runs/{run_id}/log")
def run_log(run_id: int, creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    d = portal.find_run(run_id)
    lines, source, error = portal.run_log(d)
    return {"id": run_id, "active": d["status"] in portal.ACTIVE_STATUSES, "source": source, "error": error, "lines": lines}


def send(workflow: str, creds: HTTPBasicCredentials, **kw) -> JSONResponse:
    try:
        portal.request_run(workflow, creds, **kw)
    except portal.Refused as r:
        return JSONResponse({"error": r.code, "detail": portal.ERR_TEXT[r.code] + (f" (HTTP {r.status})" if r.status else "")},
                            status_code=STATUS.get(r.code, 502))
    return JSONResponse({"sent": workflow}, status_code=202)


@router.post("/api/release", dependencies=[Depends(api_client)])
def release(model: str = Body(portal.REGISTERED_MODEL), version: int = Body(...),
            creds: HTTPBasicCredentials = Depends(portal.current_user)) -> JSONResponse:
    return send("release", creds, model=model, version=version)


@router.post("/api/benchmark", dependencies=[Depends(api_client)])
def benchmark(model: str = Body(portal.REGISTERED_MODEL), version: int = Body(...), keep_serving: bool = Body(False),
              creds: HTTPBasicCredentials = Depends(portal.current_user)) -> JSONResponse:
    return send("benchmark", creds, model=model, version=version, extra={"keep_serving": "true" if keep_serving else "false"})


@router.get("/api/training")
def trained(creds: HTTPBasicCredentials = Depends(portal.current_user)) -> dict:
    return training.load(creds)


@router.post("/api/data", dependencies=[Depends(api_client)])
def check_data(creds: HTTPBasicCredentials = Depends(portal.current_user)) -> JSONResponse:
    return send("data", creds)


@router.post("/api/train", dependencies=[Depends(api_client)])
def train(mode: str = Body(...), seed: int = Body(42, ge=0, le=999999),
          creds: HTTPBasicCredentials = Depends(portal.current_user)) -> JSONResponse:
    if mode not in portal.TRAIN:
        raise HTTPException(400, f"Chỉ có {', '.join(portal.TRAIN)}")
    return send("train", creds, extra={"mode": mode, "seed": str(seed)})


@router.post("/api/compress", dependencies=[Depends(api_client)])
def compress(variant: str = Body(..., embed=True), creds: HTTPBasicCredentials = Depends(portal.current_user)) -> JSONResponse:
    if variant not in portal.COMPRESS:
        raise HTTPException(400, f"Chỉ có {', '.join(portal.COMPRESS)}")
    return send("compress", creds, extra={"variant": variant})


@router.post("/api/serve", dependencies=[Depends(api_client)])
def serve(action: str = Body(..., embed=True), creds: HTTPBasicCredentials = Depends(portal.current_user)) -> JSONResponse:
    if action not in portal.SERVE_TITLE:
        raise HTTPException(400, "Chỉ có on hoặc off")
    return send("serve", creds, extra={"action": action})
