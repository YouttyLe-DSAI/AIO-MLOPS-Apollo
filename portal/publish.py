"""Register a Model version from the browser: model.onnx in chunks, then meta.yaml.

The browser sends the ONNX in pieces of a few MB (one slow 45 MB request would hit the ingress's 60 s read
limit), the portal keeps them in /tmp and, once meta.yaml passes the checks, writes the MLflow run and the Model
version with the caller's own MLflow login, exactly like scripts/register_model_version.py.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import re
import time
from pathlib import Path

import httpx
import yaml
from fastapi.security import HTTPBasicCredentials

UPLOAD_DIR = Path("/tmp/portal-uploads")
CHUNK_MAX = 8 * 1024 * 1024
FILE_MAX = 300 * 1024 * 1024
META_MAX = 64 * 1024
DISK_MAX = 3 * FILE_MAX  # all uploads in progress together
KEEP_S = 3600
ID_RE = re.compile(r"[0-9a-f]{32}")
TAG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
REQUIRED = ("model_version_id", "variant", "target_precision", "input", "output", "offline_top1_accuracy")  # fetch_model.py
PRECISIONS = ("FP32", "FP16", "INT8")
TIMEOUT = httpx.Timeout(120.0, connect=3.0)


class Invalid(Exception):
    """The upload cannot be registered; the text goes to the user."""


def upload_path(user: str, upload_id: str) -> Path:
    """One file per user and upload, so nobody can add to or register somebody else's."""
    if not ID_RE.fullmatch(upload_id):
        raise Invalid("Mã tải lên không hợp lệ")
    return UPLOAD_DIR / (hashlib.sha256(user.encode()).hexdigest()[:16] + "-" + upload_id)


def clean_up() -> int:
    """Forget uploads nobody finished; returns the bytes still in use."""
    used = 0
    for f in UPLOAD_DIR.glob("*"):
        try:
            st = f.stat()
            if time.time() - st.st_mtime > KEEP_S:
                f.unlink()
            else:
                used += st.st_size
        except FileNotFoundError:
            pass
    return used


def add_chunk(user: str, upload_id: str, offset: int, data: bytes) -> int:
    path = upload_path(user, upload_id)
    UPLOAD_DIR.mkdir(mode=0o700, exist_ok=True)
    used, have = clean_up(), path.stat().st_size if path.exists() else 0
    if offset != have:
        raise Invalid("Tải lên bị gián đoạn, hãy thử lại")
    if not data or len(data) > CHUNK_MAX or have + len(data) > FILE_MAX:
        raise Invalid(f"File quá lớn (tối đa {FILE_MAX // 2**20} MB)")
    if used + len(data) > DISK_MAX:
        raise Invalid("Portal đang nhận nhiều file khác, thử lại sau")
    with path.open("ab") as f:
        f.write(data)
    return have + len(data)


def flatten(d: dict, prefix: str = "") -> dict[str, str]:
    """meta.yaml as MLflow tags, the same way scripts/register_model_version.py writes them."""
    out: dict[str, str] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = json.dumps(v) if isinstance(v, list) else str(v)
    return out


def check_meta(text: str) -> dict:
    if len(text.encode()) > META_MAX:
        raise Invalid("meta.yaml quá lớn")
    try:
        meta = yaml.safe_load(text)
    except (yaml.YAMLError, RecursionError) as e:
        raise Invalid("meta.yaml không đúng định dạng YAML") from e
    if not isinstance(meta, dict):
        raise Invalid("meta.yaml phải là danh sách trường: giá trị")
    missing = [k for k in REQUIRED if meta.get(k) is None]
    if missing:
        raise Invalid(f"meta.yaml thiếu {', '.join(missing)}")
    if not TAG_RE.fullmatch(str(meta["model_version_id"])):
        raise Invalid("model_version_id chỉ được có chữ, số, . _ - (nó là tag của image)")
    if not TAG_RE.fullmatch(str(meta["variant"])):
        raise Invalid("variant chỉ được có chữ, số, . _ -")
    if meta["target_precision"] not in PRECISIONS:
        raise Invalid(f"target_precision phải là {', '.join(PRECISIONS)}")
    top1 = meta["offline_top1_accuracy"]
    if isinstance(top1, bool) or not isinstance(top1, (int, float)) or not 0 <= top1 <= 1:
        raise Invalid("offline_top1_accuracy phải là số từ 0 đến 1, ví dụ 0.9485")
    for side in ("input", "output"):
        if not isinstance(meta[side], dict) or not all(meta[side].get(k) for k in ("name", "shape", "dtype")):
            raise Invalid(f"{side} cần đủ name, shape, dtype")
    return meta


def check_model(path: Path, meta: dict) -> str:
    """Cheap checks on the ONNX (the release reads it in full); returns its SHA-256."""
    if not path.is_file() or path.stat().st_size < 64:
        raise Invalid("Chưa nhận được model.onnx")
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        if m[:1] != b"\x08":  # field 1 of ModelProto, ir_version
            raise Invalid("File này không phải ONNX")
        digest = hashlib.sha256(m).hexdigest()
        quantized = m.find(b"QuantizeLinear") >= 0
    if quantized != (meta["target_precision"] == "INT8"):
        raise Invalid("target_precision là INT8 nhưng ONNX không có node Q/DQ" if not quantized
                      else f"ONNX có node Q/DQ (INT8) nhưng target_precision là {meta['target_precision']}")
    expected = (meta.get("source") or {}).get("onnx_sha256") if isinstance(meta.get("source"), dict) else None
    if expected and expected != digest:
        raise Invalid("SHA-256 của model.onnx khác với meta.yaml: sai file")
    return digest


def register(base: str, creds: HTTPBasicCredentials, model: str, path: Path, text: str, meta: dict) -> int:
    """Write the run (params, metric, artifacts) and the Model version; returns the version number."""
    api, auth = f"{base}/api/2.0/mlflow", (creds.username, creds.password)

    def post(what: str, body: dict, ok: tuple[str, ...] = ()) -> dict:
        r = httpx.post(f"{api}/{what}", json=body, auth=auth, timeout=TIMEOUT)
        if r.status_code >= 400 and not any(code in r.text for code in ok):
            r.raise_for_status()
        return r.json()

    name, tags, now = str(meta["variant"]), flatten(meta), int(time.time() * 1000)
    found = httpx.get(f"{api}/experiments/get-by-name", params={"experiment_name": name}, auth=auth, timeout=TIMEOUT)
    if found.status_code == 404:
        experiment = post("experiments/create", {"name": name})["experiment_id"]
    else:
        found.raise_for_status()
        experiment = found.json()["experiment"]["experiment_id"]
    mvid = str(meta["model_version_id"])
    info = post("runs/create", {"experiment_id": experiment, "start_time": now, "run_name": mvid, "tags": [
        {"key": "model_version_id", "value": mvid}, {"key": "contract", "value": "aio-mlops-serving/meta.yaml"},
        {"key": "mlflow.source.name", "value": "Model Portal"}]})["run"]["info"]
    run, root = info["run_id"], info["artifact_uri"]
    status = "FAILED"
    try:
        if not root.startswith("mlflow-artifacts:/"):
            raise Invalid("MLflow không nhận artifact qua proxy")
        store = f"{base}/api/2.0/mlflow-artifacts/artifacts/{root.removeprefix('mlflow-artifacts:/').strip('/')}/model"
        with path.open("rb") as f:
            httpx.put(f"{store}/model.onnx", content=iter(lambda: f.read(1024 * 1024), b""), auth=auth, timeout=TIMEOUT).raise_for_status()
        httpx.put(f"{store}/meta.yaml", content=text.encode(), auth=auth, timeout=TIMEOUT).raise_for_status()
        params = [{"key": k, "value": v[:6000]} for k, v in tags.items() if not k.startswith("source.")]
        post("runs/log-batch", {"run_id": run, "params": params[:100], "metrics": [
            {"key": "offline_top1_accuracy", "value": float(meta["offline_top1_accuracy"]), "timestamp": now, "step": 0}]})
        post("registered-models/create", {"name": model}, ok=("RESOURCE_ALREADY_EXISTS",))
        version = post("model-versions/create", {"name": model, "source": f"{root}/model", "run_id": run,
                                                 "tags": [{"key": k, "value": v[:5000]} for k, v in tags.items()]})
        status = "FINISHED"
        return int(version["model_version"]["version"])
    finally:
        try:
            post("runs/update", {"run_id": run, "status": status, "end_time": int(time.time() * 1000)})
        except httpx.HTTPError:
            pass
