#!/usr/bin/env python3
"""apollo: the Apollo Model Portal from a terminal.

One file, Python 3.9+, nothing to install. It only talks to the portal, with your MLflow account:

    curl -fsSLO https://portal.3-39-32-158.sslip.io/apollo.py
    python3 apollo.py login
    python3 apollo.py status

Commands that start a GPU ask first (--yes skips the question). --json prints the portal's answer as it is.
APOLLO_URL, APOLLO_USER and APOLLO_PASSWORD override the saved login, e.g. in CI.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import os
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_URL = "https://portal.3-39-32-158.sslip.io"
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "apollo" / "login.json"
POLL_S = 10
MARK = {"ok": "✓", "done": "✓", "part": "!", "no": "✗", "bad": "✗", "manual": "?", "now": "…", "run": "…", "warn": "…", "todo": "·",
        "off": "–", "skip": "–"}
COLOR = {"ok": 32, "done": 32, "part": 33, "warn": 33, "manual": 33, "no": 31, "bad": 31, "now": 36, "run": 36, "off": 90, "todo": 90,
         "skip": 90}


class Fail(Exception):
    """A message for the user; the exit code is 1."""


# ------------------------------------------------------------------ login and HTTP

def saved() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def login_of() -> tuple[str, str, str]:
    s = saved()
    url = (os.environ.get("APOLLO_URL") or s.get("url") or DEFAULT_URL).rstrip("/")
    user, password = os.environ.get("APOLLO_USER") or s.get("user"), os.environ.get("APOLLO_PASSWORD") or s.get("password")
    if not user or not password:
        raise Fail("Chưa đăng nhập. Chạy: apollo login")
    return url, user, password


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # the API never redirects: do not carry the password anywhere else
        return None


def call(path: str, body: dict | None = None, login: tuple[str, str, str] | None = None):
    url, user, password = login or login_of()
    if not url.startswith("https://") and urllib.parse.urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
        raise Fail("Chỉ gửi mật khẩu qua https")
    headers = {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode(),
               "Accept": "application/json", "X-Apollo-Client": "cli"}
    data = None
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    try:
        with urllib.request.build_opener(NoRedirect).open(urllib.request.Request(url + path, data, headers), timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            detail = json.load(e).get("detail")
        except (ValueError, AttributeError):
            detail = None
        if e.code == 401:
            raise Fail("Sai tài khoản hoặc mật khẩu. Chạy lại: apollo login") from None
        raise Fail(detail if isinstance(detail, str) else f"Portal trả về HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise Fail(f"Không gọi được Portal: {getattr(e, 'reason', e)}") from None


# ------------------------------------------------------------------ output

def paint(text: str, state: str) -> str:
    on = sys.stdout.isatty() and "NO_COLOR" not in os.environ and state in COLOR
    return f"\x1b[{COLOR[state]}m{text}\x1b[0m" if on else text


def mark(state: str) -> str:
    return paint(MARK.get(state, " "), state)


def clean(v) -> str:
    """Text from the registry or a log, without control characters that could drive the terminal."""
    return "".join(c for c in str(v) if c == "\t" or unicodedata.category(c) != "Cc")


def table(head: list[str], rows: list[list]) -> None:
    cells = [["–" if c is None else clean(c) for c in r] for r in rows]
    width = [max(len(x) for x in col) for col in zip(head, *cells)]
    print("  ".join(h.ljust(w) for h, w in zip(head, width)).rstrip())
    for r in cells:
        print("  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip())


def fmt(v, spec: str, unit: str = "") -> str | None:
    return None if v is None else format(v, spec) + unit


def when(v) -> str:
    if not v:
        return "–"
    t = datetime.fromtimestamp(v, timezone.utc) if isinstance(v, (int, float)) else datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    return t.astimezone().strftime("%d/%m %H:%M")


def label(v: dict) -> str:
    return clean(" · ".join(x for x in (f"{v['model']} v{v['version']}", v["precision"], v["variant"]) if x))


def steps_line(r: dict) -> str:
    return "  ".join(f"{mark(s['state'])} {s['name']}" for s in r["steps"]) or "đang xếp hàng"


# ------------------------------------------------------------------ commands

def cmd_login(a) -> None:
    url = (a.url or os.environ.get("APOLLO_URL") or saved().get("url") or DEFAULT_URL).rstrip("/")
    user = a.user or input("Tài khoản MLflow: ").strip()
    password = getpass.getpass("Mật khẩu: ")
    call("/api/models", login=(url, user, password))
    CONFIG.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = CONFIG.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        json.dump({"url": url, "user": user, "password": password}, f)
    tmp.replace(CONFIG)
    print(f"{mark('ok')} Đã đăng nhập {user}. Lưu ở {CONFIG} (chỉ bạn đọc được)")


def cmd_logout(a) -> None:
    CONFIG.unlink(missing_ok=True)
    print("Đã xoá đăng nhập trên máy này")


def show_status(s: dict) -> None:
    t = s["triton"]
    print(f"Triton    {mark(t['state'])} {t['label']} · {t['detail']}")
    print(f"Model     {label(t['version']) if t['version'] else clean(t['tag'] or 'chưa release')}")
    for g in s["gpu"]:
        used, total = g.get("fb_used"), g.get("fb_total")
        print(f"GPU       {clean(g.get('model') or 'GPU')} · {fmt((g.get('util') or 0) * 100, '.0f')} %"
              + (f" · VRAM {used / 1e9:.1f}/{total / 1e9:.1f} GB" if used is not None and total else "")
              + (f" · {g['temp']:.0f} °C" if g.get("temp") is not None else ""))
    if not s["gpu"]:
        print("GPU       đang tắt")
    if s["nodes"] is not None:
        count: dict[str, int] = {}
        for n in s["nodes"]:
            count[n["role"]] = count.get(n["role"], 0) + 1
        print("Node      " + (" · ".join(f"{k} {v}" for k, v in sorted(count.items())) or "không có"))
    if s["usd_per_hour"] is not None:
        print(f"Chi phí   ≈ ${s['usd_per_hour']:.2f}/giờ")
    for r in s["active"]:
        print(f"Tác vụ    {mark('run')} {clean(r['title'])} (#{r['id']}): {steps_line(r)}")
    if not s["active"]:
        print("Tác vụ    không có")
    for e in s["errors"]:
        print(f"{mark('part')} {e}")


def cmd_status(a) -> None:
    emit(a, call("/api/status"), show_status)


def cmd_models(a) -> None:
    emit(a, call("/api/models"), lambda ms: table(
        ["MODEL", "KIẾN TRÚC", "DATASET", "VERSION", "TOP-1", "ẢNH/S", "VARIANT"],
        [[m["name"], m["arch"] or None, m["dataset"] or None, m["real"] + m["ph"], fmt(m["top1"], ".2%"), fmt(m["tp"], ",.0f"),
          f"{m['bench']}/5"] for m in ms]))


def cmd_versions(a) -> None:
    def show(d: dict) -> None:
        print(f"{clean(d['model'])}" + (f" · mốc so sánh v{d['baseline']}" if d["baseline"] else ""))
        table(["V", "ID", "LOẠI", "TOP-1", "ẢNH/S", "P95 MS", "VRAM MIB", "BENCHMARK"],
              [[f"v{v['version']}", v["id"] or None, f"{v['precision']} {v['variant']}".strip(), fmt(v["top1"], ".2%"),
                fmt(v["images_per_s"], ",.0f"), fmt(v["p95_ms"], ".2f"), fmt(v["vram_mib"], ".0f"), v["benchmark"]] for v in d["versions"]])
    emit(a, call("/api/versions" + query(a)), show)


def cmd_check(a) -> None:
    def show(d: dict) -> None:
        n = sum(c["state"] == "ok" for c in d["conditions"])
        print(f"Điều kiện nghiệm thu · {clean(d['model'])}: {n}/{len(d['conditions'])} đạt")
        for c in d["conditions"]:
            print(f" {mark(c['state'])} {c['name'].ljust(34)} {clean(c['detail'])}")
        print("\n✓ đạt   ! một phần   ✗ chưa đạt   ? cần người xác nhận")
    emit(a, call("/api/check" + query(a)), show)


def cmd_cost(a) -> None:
    def show(d: dict) -> None:
        if d["actual"] is not None:
            line = f"Tháng {d['month']}: ${d['actual']:.2f}"
            line += f" / ${d['limit']:.0f} ({d['actual'] / d['limit']:.0%})" if d["limit"] else ""
            print(line + (f", dự báo ${d['forecast']:.2f}" if d["forecast"] is not None else ""))
        if d["usd_per_hour"] is not None:
            print(f"Lúc này: ≈ ${d['usd_per_hour']:.2f}/giờ")
        top = max((x["usd"] for x in d["days"]), default=0) or 1
        for x in d["days"]:
            print(f"  {x['date'][8:]}/{x['date'][5:7]}  ${x['usd']:6.2f}  {'█' * max(0, round(x['usd'] / top * 30))}")
        if d["error"] or not d["connected"]:
            print(f"{mark('part')} {d['error'] or 'Portal chưa nối hoá đơn AWS'}")
    emit(a, call("/api/cost"), show)


def cmd_runs(a) -> None:
    def show(d: dict) -> None:
        for r in d["runs"]:
            print(f"{mark(r['state'])} {str(r['id']).ljust(12)} {clean(r['title']).ljust(15)} {when(r['created'])}  {r['label'].ljust(12)}"
                  f" {fmt(r['cost_usd'], '.2f') and '≈ $' + fmt(r['cost_usd'], '.2f') or '':8} {clean(r['by'] or '')}")
        if not d["runs"]:
            print("Chưa có lần chạy nào")
        if d["error"]:
            print(f"{mark('part')} {d['error']}")
    emit(a, call("/api/runs"), show)


def pick_run(run_id: int | None) -> int:
    if run_id:
        return run_id
    found = call("/api/runs")["runs"]
    if not found:
        raise Fail("Chưa có lần chạy nào")
    return next((r for r in found if r["active"]), found[0])["id"]


def cmd_log(a) -> None:
    def show(d: dict) -> None:
        for line in d["lines"][-a.lines:] if a.lines else d["lines"]:
            print(clean(line))
        if not d["lines"]:
            print(d["error"] or ("Chưa có log: tác vụ đang chờ hoặc đang chuẩn bị" if d["active"] else "Log trống"))
    emit(a, call(f"/api/runs/{pick_run(a.run)}/log"), show)


def follow(run_id: int) -> None:
    last, misses = "", 0
    while True:
        try:
            r, misses = call(f"/api/runs/{run_id}"), 0
        except Fail:  # a short outage must not end a 40-minute watch
            misses += 1
            if misses > 5:
                raise
            time.sleep(POLL_S)
            continue
        line = steps_line(r)
        if line != last:
            print(f"{datetime.now():%H:%M:%S}  {clean(r['title'])}  {line}", flush=True)
            last = line
        if not r["active"]:
            print(f"{mark(r['state'])} {r['label']}" + (f" · ≈ ${r['cost_usd']:.2f}" if r["cost_usd"] else ""))
            if r["state"] != "ok":
                raise Fail(f"Xem log: apollo log {run_id}")
            return
        time.sleep(POLL_S)


def cmd_watch(a) -> None:
    follow(pick_run(a.run))


def send(a, path: str, body: dict, question: str, match) -> None:
    """Ask, send the request, and with --watch follow the run it started."""
    if not a.yes:
        if not sys.stdin.isatty():
            raise Fail("Cần xác nhận: thêm --yes khi chạy trong script")
        if input(f"{question} [y/N] ").strip().lower() not in ("y", "yes", "c", "co", "có"):
            raise Fail("Đã huỷ, chưa gửi gì")
    before = {r["id"] for r in call("/api/runs")["runs"]}
    answer = call(path, body)
    if a.json:
        print(json.dumps(answer, ensure_ascii=False))
    else:
        print(f"{mark('ok')} Đã gửi. Theo dõi: apollo watch")
    if a.watch:
        for _ in range(12):
            time.sleep(5)
            new = next((r for r in call("/api/runs")["runs"] if r["id"] not in before and match(r)), None)
            if new:
                return follow(new["id"])
        raise Fail("GitHub chưa nhận lần chạy này. Thử lại: apollo watch")


def target(a) -> dict:
    d = call("/api/versions" + query(a))
    v = next((v for v in d["versions"] if v["version"] == a.version), None)
    if not v:
        raise Fail(f"{clean(d['model'])} không có v{a.version}. Xem: apollo versions")
    return v


def cmd_release(a) -> None:
    v = target(a)
    send(a, "/api/release", {"model": v["model"], "version": v["version"]},
         f"Release {label(v)}? Build engine trên GPU L4 rồi gắn vào Triton (10–30 phút).",
         lambda r: r["workflow"] == "release" and r["model"] == v["model"] and r["version"] == v["version"])


def cmd_benchmark(a) -> None:
    v = target(a)
    after = "Xong thì GIỮ GPU chạy (khoảng $1/giờ)." if a.keep else "Xong thì tắt GPU."
    send(a, "/api/benchmark", {"model": v["model"], "version": v["version"], "keep_serving": a.keep},
         f"Benchmark {label(v)}? Chạy 30–45 phút trên GPU L4, khoảng $1. {after}",
         lambda r: r["workflow"] == "benchmark" and r["model"] == v["model"] and r["version"] == v["version"])


def cmd_power(a) -> None:
    q = ("Bật Triton? GPU L4 chạy tới khi bạn tắt: khoảng $1/giờ." if a.cmd == "on"
         else "Tắt Triton? Model ngừng phục vụ, node GPU tự tắt sau khoảng 10 phút.")
    send(a, "/api/serve", {"action": a.cmd}, q, lambda r: r["workflow"] == "serve" and r["action"] == a.cmd)


def cmd_training(a) -> None:
    def show(d: dict) -> None:
        if d["error"]:
            raise Fail(d["error"])
        data = d["data"]
        if data:
            c, ok = data["counts"], sum(x["ok"] for x in data["checks"])
            print(f"Dữ liệu {clean(data['version'])}: {c.get('train', 0):,} train, {c.get('validation', 0):,} validation, {c.get('test', 0):,} test"
                  f" · {ok}/{len(data['checks'])} kiểm tra đạt")
        else:
            print("Chưa có version dữ liệu nào. Tạo: apollo data")
        words = {"registered": "đã đăng ký", "rejected": "không qua cổng", "trial": "chạy thử", "running": "đang train", "failed": "lỗi"}
        table(["KẾT QUẢ", "SEED", "EPOCH", "TOP-1", "DỮ LIỆU", "MODEL", "RUN MLFLOW"],
              [[words.get(r["state"], r["state"]), r["seed"] or None, f"{r['epoch']}/{r['epochs'] or '?'}", fmt(r["top1"], ".2%"),
                r["data"] or None, r["model_version_id"] or None, r["run_id"]] for r in d["runs"]])
    emit(a, call("/api/training"), show)


def cmd_data(a) -> None:
    send(a, "/api/data", {}, "Tải CIFAR-10, kiểm tra và lưu version dữ liệu? Vài phút, không dùng GPU.", lambda r: r["workflow"] == "data")


def cmd_train(a) -> None:
    what = "3 epoch, không đăng ký" if a.mode == "trial" else "100 epoch, đăng ký nếu qua cổng chất lượng"
    send(a, "/api/train", {"mode": a.mode, "seed": a.seed}, f"Train baseline với seed {a.seed}? {what}. Chạy trên GPU L4, khoảng $1/giờ.",
         lambda r: r["workflow"] == "train" and r["action"] == a.mode)


def cmd_compress(a) -> None:
    send(a, "/api/compress", {"variant": a.variant},
         f"Tạo {a.variant} từ baseline và đăng ký vào MLflow? Chạy trên GPU L4, khoảng $1/giờ (distilled và all mất khoảng 2 giờ).",
         lambda r: r["workflow"] == "compress" and r["action"] == a.variant)


def cmd_register(a) -> None:
    """Runs scripts/register_model_version.py of the Apollo repo with this login (it needs mlflow, so uv provides it)."""
    if not (a.folder / "meta.yaml").is_file():
        raise Fail(f"{a.folder} không có meta.yaml")
    here = Path(__file__).resolve().parent
    script = next((p for p in (here.parent / "scripts" / "register_model_version.py", Path("scripts/register_model_version.py"))
                   if p.is_file()), None)
    if not script:
        raise Fail("Lệnh register cần repo Apollo: git clone rồi chạy python3 portal/apollo.py register <thư mục>")
    _, user, password = login_of()
    env = {**os.environ, "MLFLOW_TRACKING_URI": call("/api/status")["links"]["mlflow"], "MLFLOW_TRACKING_USERNAME": user,
           "MLFLOW_TRACKING_PASSWORD": password}
    cmd = ["uv", "run", "--no-project", "--with", "mlflow-skinny==3.16.0", "--with", "pyyaml", "python", str(script), str(a.folder)]
    try:
        code = subprocess.run(cmd + (["--name", a.model] if a.model else []), env=env).returncode
    except FileNotFoundError:
        raise Fail("Cần cài uv: https://docs.astral.sh/uv/") from None
    if code:
        raise Fail("Đăng ký không thành công")


def query(a) -> str:
    return "?" + urllib.parse.urlencode({"m": a.model}) if a.model else ""


def emit(a, data, show) -> None:
    if a.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        show(data)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="apollo", description="Điều khiển Apollo Model Portal từ terminal.")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="lệnh")

    def add(name: str, text: str, *, model=False, action=False):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(model="")
        p.add_argument("--json", action="store_true", help="in JSON")
        if model:
            p.add_argument("-m", "--model", default="", help="tên model (mặc định: model chính)")
        if action:
            p.add_argument("-y", "--yes", action="store_true", help="không hỏi lại")
            p.add_argument("-w", "--watch", action="store_true", help="theo dõi tới khi xong")
        return p
    p = add("login", "Đăng nhập bằng tài khoản MLflow")
    p.add_argument("--url", help="địa chỉ Portal")
    p.add_argument("--user", help="tài khoản MLflow")
    add("logout", "Xoá đăng nhập trên máy này")
    add("status", "Triton, GPU, tác vụ và chi phí lúc này")
    add("models", "Các model đã đăng ký")
    add("versions", "Các version của một model và số đo", model=True)
    add("check", "Điều kiện nghiệm thu: đạt gì, thiếu gì", model=True)
    add("cost", "Chi phí AWS tháng này và từng ngày")
    add("runs", "Lịch sử chạy")
    p = add("log", "Log của một lần chạy")
    p.add_argument("run", nargs="?", type=int, help="số của lần chạy (mặc định: đang chạy hoặc gần nhất)")
    p.add_argument("-n", "--lines", type=int, default=200, help="số dòng cuối (0 = tất cả)")
    add("watch", "Theo dõi một lần chạy tới khi xong").add_argument("run", nargs="?", type=int)
    add("register", "Đăng ký một thư mục Model version", model=True).add_argument("folder", type=Path)
    add("release", "Build engine và gắn vào Triton", model=True, action=True).add_argument("version", type=int)
    p = add("benchmark", "Đo trên GPU L4", model=True, action=True)
    p.add_argument("version", type=int)
    p.add_argument("--keep", action="store_true", help="giữ GPU chạy sau khi đo")
    add("training", "Version dữ liệu đang dùng và các lần train")
    add("data", "Tải, kiểm tra và lưu version dữ liệu", action=True)
    p = add("train", "Train baseline trên GPU L4", action=True)
    p.add_argument("mode", choices=["trial", "full"], help="trial: 3 epoch, không đăng ký; full: 100 epoch")
    p.add_argument("--seed", type=int, default=42)
    add("compress", "Tạo biến thể từ baseline trên GPU L4", action=True).add_argument(
        "variant", choices=["fp16", "int8", "pruned", "distilled", "all"])
    add("on", "Bật Triton với version đang gắn", action=True)
    add("off", "Tắt Triton, trả GPU", action=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        COMMANDS[a.cmd](a)
    except Fail as e:
        print(f"{MARK['bad']} {e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print(file=sys.stderr)
        return 130
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


COMMANDS = {"login": cmd_login, "logout": cmd_logout, "status": cmd_status, "models": cmd_models, "versions": cmd_versions,
            "check": cmd_check, "cost": cmd_cost, "runs": cmd_runs, "log": cmd_log, "watch": cmd_watch, "register": cmd_register,
            "training": cmd_training, "data": cmd_data, "train": cmd_train, "compress": cmd_compress, "release": cmd_release, "benchmark": cmd_benchmark, "on": cmd_power, "off": cmd_power}

if __name__ == "__main__":
    sys.exit(main())
