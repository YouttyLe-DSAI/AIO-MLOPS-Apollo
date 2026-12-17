"""Data flow and training flow on the page: the dataset version in use and the latest training runs, read from MLflow.

data.yml writes runs tagged role=dataset to the experiment `data`; train.yml writes runs tagged role=training to
`cifar10-baseline` (src/dataset/pipeline.py, src/baseline/pipeline.py).
"""

from __future__ import annotations

import json

import httpx
from fastapi.security import HTTPBasicCredentials

import app as portal
from app import esc, icon

DATA_EXPERIMENT, TRAIN_EXPERIMENT = "data", "cifar10-baseline"
SHOWN = 5  # training runs in the table
SPLITS = (("train", "Train"), ("validation", "Validation"), ("test", "Test"))
CHECK_NAME = {"images": "Đủ ảnh, đúng kích thước", "class balance": "Các lớp đều nhau", "no blank images": "Không có ảnh trống",
              "split covers everything once": "Chia đủ, không trùng", "validation is stratified": "Validation đều các lớp",
              "calibration only from training": "Calibration chỉ lấy từ train",
              "no identical image in two splits": "Không lộ ảnh giữa các tập", "preprocessing constants": "Mean / std khớp"}
RESULT = {"registered": ("ok", "check", "Đã đăng ký"), "rejected": ("bad", "x", "Không qua cổng chất lượng"),
          "trial": ("off", "flask", "Chạy thử")}


def _runs(experiment: str, role: str, limit: int, creds: HTTPBasicCredentials) -> list[dict]:
    """Newest runs of one experiment as {"id", "status", "start", "end", "tags", "params", "metrics", "step"}."""
    auth = (creds.username, creds.password)
    r = httpx.get(f"{portal.MLFLOW_URL}/api/2.0/mlflow/experiments/get-by-name", params={"experiment_name": experiment},
                  auth=auth, timeout=portal.TIMEOUT)
    if r.status_code == 404:
        return []  # the flow has not run yet
    r.raise_for_status()
    r = httpx.post(f"{portal.MLFLOW_URL}/api/2.0/mlflow/runs/search", auth=auth, timeout=portal.TIMEOUT,
                   json={"experiment_ids": [r.json()["experiment"]["experiment_id"]], "filter": f"tags.role = '{role}'",
                         "max_results": limit, "order_by": ["attributes.start_time DESC"]})
    r.raise_for_status()
    out = []
    for raw in r.json().get("runs", []):
        info, data = raw["info"], raw.get("data", {})
        metrics = data.get("metrics", [])
        out.append({"id": info["run_id"], "status": info.get("status", ""), "start": int(info.get("start_time") or 0) // 1000,
                    "end": int(info.get("end_time") or 0) // 1000,
                    "tags": {t["key"]: t["value"] for t in data.get("tags", [])},
                    "params": {p["key"]: p["value"] for p in data.get("params", [])},
                    "metrics": {m["key"]: portal.num(m.get("value")) for m in metrics},
                    "step": max((int(m.get("step") or 0) for m in metrics if m["key"] == "val_accuracy"), default=0)})
    return out


def load(creds: HTTPBasicCredentials) -> dict:
    """{"data": the newest dataset version or None, "runs": the latest training runs, "error"}"""
    try:
        done = [r for r in _runs(DATA_EXPERIMENT, "dataset", 10, creds) if r["status"] == "FINISHED"]
        return {"data": dataset(done[0]) if done else None, "error": None,
                "runs": [training(r) for r in _runs(TRAIN_EXPERIMENT, "training", SHOWN, creds)]}
    except (httpx.HTTPError, ValueError, KeyError) as e:
        portal.log.warning("MLflow data/training runs: %s", e)
        return {"data": None, "runs": [], "error": "Không đọc được MLflow"}


def dataset(r: dict) -> dict:
    t, m = r["tags"], r["metrics"]
    checks = [{"name": n, "ok": bool(ok), "detail": d} for n, ok, d in json.loads(t.get("checks") or "[]")]
    return {"version": t.get("dataset.version", ""), "name": t.get("dataset.name", ""), "run_id": r["id"], "created": r["start"],
            "counts": {k.removeprefix("images."): int(v) for k, v in m.items() if k.startswith("images.") and v is not None},
            "checks": checks}


def training(r: dict) -> dict:
    t, m = r["tags"], r["metrics"]
    state = "running" if r["status"] == "RUNNING" else t.get("result") or "failed"
    top1 = m.get("onnx_test_accuracy")
    total = t.get("epochs_total", "")
    return {"run_id": r["id"], "state": state, "mode": t.get("mode", ""), "seed": r["params"].get("seed", ""), "epoch": r["step"],
            "epochs": int(total) if total.isdigit() else None, "data": t.get("dataset.version", ""), "by": t.get("requested_by", ""),
            "val": m.get("val_accuracy") if state == "running" else m.get("best_val_accuracy"),
            "top1": top1 if top1 is not None else m.get("test_accuracy"), "started": r["start"], "ended": r["end"] or None,
            "model_version_id": t.get("model_version_id", "")}


# ------------------------------------------------------------------ page

def cards(ctx: dict, tr: dict) -> list[str]:
    """The first two steps of the flow: check the data, train the baseline."""
    from workspace import card
    off = "" if ctx["can_trigger"] else f' disabled title="{esc(ctx["why_not"])}"'
    data = tr["data"]
    q = ("Kiểm tra dữ liệu?\n\nTải CIFAR-10, chia tập, chạy 8 phép kiểm tra rồi lưu thành một version trong MLflow. Vài phút, không dùng GPU."
         "\nDữ liệu không đổi thì giữ nguyên version cũ.")
    stop = off or (' disabled title="Đang kiểm tra"' if ctx["checking"] else "")
    first = card("images", "Dữ liệu", f"Đang dùng {data['version']}" if data else "Tải, chia tập, kiểm tra và lưu version",
                 f'<form method="post" action="actions/data" data-confirm="{esc(q)}"><button class="btn"{stop}>{icon("check")}<span>Kiểm tra</span></button></form>')
    q = ("{v}?\n\nBật GPU L4, train ResNet-18 từ đầu (khoảng $1/giờ)."
         "\nChạy thử: 3 epoch, không đăng ký.\nĐầy đủ: 100 epoch, chỉ đăng ký khi qua cổng chất lượng.")
    none = not data and not tr["error"]
    stop = off or (' disabled title="Cần kiểm tra dữ liệu trước"' if none else ' disabled title="Đang tạo model khác"' if ctx["compressing"] else "")
    options = "".join(f'<option value="{k}">{name} · {took}</option>' for k, (name, took) in portal.TRAIN.items())
    second = card("flask", "Train baseline", "ResNet-18 từ đầu trên GPU L4",
                  f'<form method="post" action="actions/train" data-confirm="{esc(q)}"><select name="mode" aria-label="Chế độ">{options}</select>'
                  f'<label class="seed" title="Đổi seed để xem kết quả dao động bao nhiêu. Cách chia dữ liệu không đổi">Seed<input name="seed" inputmode="numeric" '
                  f'pattern="[0-9]{{1,6}}" value="42" required></label><button class="btn"{stop}>{icon("flask")}<span>Train</span></button></form>')
    return [first, second]


def data_panel(d: dict | None) -> str:
    if not d:
        return (f'<div class="panel devp"><h3>{icon("images")}Dữ liệu</h3><p class="muted pad">Chưa có version nào. '
                'Bấm <b>Kiểm tra</b> ở thẻ Dữ liệu để tạo.</p></div>')
    total = sum(d["counts"].get(k, 0) for k, _ in SPLITS) or 1
    bar = "".join(f'<i class="sp-{k}" style="flex:{d["counts"].get(k, 0)}"></i>' for k, _ in SPLITS)
    legend = "".join(f'<li><i class="sp-{k}"></i>{name} <b>{portal.thousands(d["counts"].get(k, 0))}</b></li>' for k, name in SPLITS)
    passed = sum(c["ok"] for c in d["checks"])
    checks = "".join(f'<li title="{esc(c["detail"])}"><span class="rb {"ok" if c["ok"] else "bad"}">{icon("check" if c["ok"] else "x")}</span>'
                     f'{esc(CHECK_NAME.get(c["name"], c["name"]))}</li>' for c in d["checks"])
    return (f'<div class="panel devp"><h3>{icon("images")}<a href="{esc(run_link(DATA_EXPERIMENT, d["run_id"]))}">{esc(d["version"])}</a>'
            f'<span class="pill {"ok" if passed == len(d["checks"]) else "bad"}">{passed}/{len(d["checks"])} kiểm tra đạt</span></h3>'
            f'<div class="split" role="img" aria-label="{total} ảnh">{bar}</div><ul class="split-l">{legend}</ul><ul class="dchecks">{checks}</ul></div>')


def run_link(experiment: str, run_id: str) -> str:
    return f"{portal.MLFLOW_PUBLIC_URL}/#/runs/{run_id}"


def train_row(r: dict) -> str:
    if r["state"] == "running":
        badge = '<span class="rb run" title="Đang train"><span class="spin sm"></span></span>'
        progress = f'{r["epoch"]}/{r["epochs"] or "?"}'
        score = f'<span class="muted" title="Validation lúc này">{portal.pct(r["val"])}</span>'
    else:
        cls, ic, label = RESULT.get(r["state"], ("bad", "x", "Lỗi"))
        badge = f'<span class="rb {cls}" role="img" title="{label}" aria-label="{label}">{icon(ic)}</span>'
        progress = str(r["epochs"] or "–")
        score = f'<b>{portal.pct(r["top1"])}</b>'
    name = portal.TRAIN.get(r["mode"], (r["mode"] or "Train", ""))[0]
    out = f'<small class="mono">{esc(r["model_version_id"])}</small>' if r["model_version_id"] else ""
    return (f'<tr><td class="bcell">{badge}</td><td><a href="{esc(run_link(TRAIN_EXPERIMENT, r["run_id"]))}">{esc(name)}</a>{out}</td>'
            f'<td class="n">{esc(r["seed"])}</td><td class="n">{progress}</td><td class="n">{score}</td>'
            f'<td>{esc(portal.ago(r["started"]))}</td></tr>')


def section(tr: dict) -> str:
    error = f'<p class="muted pad">{icon("alert")} {esc(tr["error"])}</p>' if tr["error"] else ""
    rows = "".join(train_row(r) for r in tr["runs"]) or '<tr><td colspan="6" class="muted">Chưa có lần train nào trên nền tảng.</td></tr>'
    table = (f'<div class="panel devp tw"><h3>{icon("flask")}Các lần train<small>baseline ResNet-18</small></h3>{error}<table class="trains"><thead><tr>'
             f'<th>{portal.vh("Kết quả")}</th><th>Chế độ</th><th class="n">Seed</th><th class="n">Epoch</th><th class="n">Top-1</th><th>Lúc</th></tr></thead>'
             f'<tbody>{rows}</tbody></table></div>')
    return (f'<section>{portal.heading("Dữ liệu và training", "", "training")}<div class="dt">'
            f'{data_panel(tr["data"]) if not tr["error"] else ""}{table}</div></section>')
