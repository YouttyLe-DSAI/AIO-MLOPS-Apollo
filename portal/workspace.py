"""The two halves of the page: what a user can do (top) and what a developer needs (bottom).

Top = one card per step of the platform, each with its own button, so nobody needs another tool. Bottom =
pull requests and their checks, how code gets from a laptop to the cluster, the CLI and the GitHub token.
"""

from __future__ import annotations

import app as portal
import dev
import training
from app import esc, icon, logo

REPO_URL = f"https://github.com/{portal.GITHUB_REPO}"
TOKEN_WARN_DAYS = 21

TABS = (("#do", "bolt", "Thao tác"), ("#versions-h", "layers", "Model"), ("#charts", "trend", "Kết quả"), ("#history-h", "clock", "Lịch sử"),
        ("#hw", "chip", "Hạ tầng"), ("#cost", "coin", "Chi phí"), ("#dev", "code", "Dev"))


def tabs() -> str:
    return ('<nav class="tabs" aria-label="Các phần của trang"><div class="wrap">'
            + "".join(f'<a href="{url}">{icon(ic)}<span>{name}</span></a>' for url, ic, name in TABS) + "</div></nav>")


def compress_state(versions: list[dict]) -> dict[str, dict]:
    """Which of the variants compress.yml builds are registered already: {"fp16": version, ...}."""
    ids = {"fp16": ("baseline", "FP16"), "int8": ("baseline", "INT8"), "pruned": ("pruned", ""), "distilled": ("distilled", "")}
    out = {}
    for key, (variant, precision) in ids.items():
        hit = next((mv for mv in versions if portal.variant_of(mv["tags"]) == variant
                    and (not precision or portal.precision_of(mv["tags"]) == precision)), None)
        if hit:
            out[key] = hit
    return out


def compress_form(key: str, ctx: dict, label: str) -> str:
    """One button that builds one variant (used by the plan tiles)."""
    name, took = portal.COMPRESS[key]
    why = ctx["why_not"] if not ctx["can_trigger"] else "Đang tạo model khác" if ctx["compressing"] else ""
    q = f"Tạo {name}?\n\nBật GPU L4, tạo model từ baseline, đo Top-1 rồi đăng ký vào MLflow: {took}, khoảng $1/giờ."
    return (f'<form method="post" action="actions/compress" data-confirm="{esc(q)}"><input type="hidden" name="variant" value="{key}">'
            f'<button class="btn sm"{" disabled" if why else ""} title="{esc(why or f"Tạo {name}: {took}")}">{icon("layers")}<span>{label}</span></button></form>')


def version_select(versions: list[dict], field: str, usable) -> tuple[str, bool]:
    """A menu of versions with the most useful one chosen: the newest that is not measured yet, else the newest."""
    good = [mv for mv in versions if not portal.is_placeholder(mv) and not usable(mv)]
    if not good:
        return f'<select name="version" id="{field}" disabled><option>Chưa có version</option></select>', False
    first = next((mv for mv in good if not portal.benchmarked(mv)), good[0])
    options = "".join(f'<option value="{mv["version"]}"{" selected" if mv is first else ""}>{esc(portal.short_label(mv))}'
                      f'{" ✓" if portal.benchmarked(mv) else ""}</option>' for mv in good)
    return f'<select name="version" id="{field}">{options}</select>', True


def card(ic: str, title: str, hint: str, body: str, ident: str = "") -> str:
    return (f'<li class="do"{f" id={ident}" if ident else ""}><div class="do-h">{icon(ic)}<b>{title}</b></div>'
            f'<p title="{esc(hint)}">{esc(hint)}</p>{body}</li>')


def action_cards(versions: list[dict], ctx: dict, power: str, trained: dict) -> str:
    model, can = ctx["model"], ctx["can_trigger"]
    off = "" if can else f' disabled title="{esc(ctx["why_not"])}"'
    hidden = f'<input type="hidden" name="model" value="{esc(model)}">'
    wait = "\nĐang có tác vụ chạy: yêu cầu này chờ tới lượt." if ctx["queue"] else ""

    def unusable(mv: dict) -> bool:
        return bool(portal.clashes(mv, ctx["owners"])) or not portal.MODEL_RE.match(model)
    register = (f'<details class="up"><summary class="btn{"" if can else " dis"}">{icon("upload")}<span>Chọn file</span></summary>'
                f'<form id="upload" data-max="{300 * 1024 * 1024}"><label>model.onnx<input type="file" name="onnx" accept=".onnx" required></label>'
                f'<label>meta.yaml<input type="file" name="meta" accept=".yaml,.yml" required></label>'
                f'<label>Tên model<input name="model" value="{esc(model)}" pattern="[A-Za-z0-9._\\-]{{1,100}}" required></label>'
                f'<button class="btn"{off}>{icon("upload")}<span>Đăng ký</span></button>'
                f'<progress max="100" value="0" hidden></progress><p class="up-msg" role="status"></p></form></details>')
    cards = training.cards(ctx, trained) if model == portal.REGISTERED_MODEL else []
    cards += [card("upload", "Thêm model", "Tải model.onnx và meta.yaml lên", register)]
    if model == portal.REGISTERED_MODEL:
        done = compress_state(versions)
        options = "".join(f'<option value="{k}"{" disabled" if k in done else ""}>{name}{" ✓ đã có" if k in done else ""}</option>'
                          for k, (name, _) in portal.COMPRESS.items() if k != "all")
        full = len(done) == 4
        busy = ctx["compressing"]
        q = "Tạo {v}?\n\nBật GPU L4, tạo model từ baseline, đo Top-1 rồi đăng ký vào MLflow. Khoảng $1/giờ; Distillation mất khoảng 2 giờ."
        stop = off or (' disabled title="Đã có đủ các biến thể"' if full else ' disabled title="Đang tạo model khác"' if busy else "")
        cards.append(card("layers", "Tạo biến thể", "Nén baseline: FP16, INT8, cắt tỉa, distillation",
                          f'<form method="post" action="actions/compress" data-confirm="{esc(q)}"><select name="variant" aria-label="Biến thể"{" disabled" if full else ""}>'
                          f'{"<option>Đã có đủ 4 biến thể</option>" if full else options}{"" if done else "<option value=all>Tất cả</option>"}</select>'
                          f'<button class="btn"{stop}>{icon("layers")}<span>Tạo</span></button></form>'))
    select, any_ = version_select(versions, "rel-v", unusable)
    q = f"Release {{v}}?\n\nBuild TensorRT engine trên GPU L4 → ECR → gắn vào Triton (10–30 phút).{wait}"
    cards.append(card("rocket", "Đưa lên Triton", "Build engine và thay model Triton đang gắn",
                      f'<form method="post" action="actions/release" data-confirm="{esc(q)}">{hidden}'
                      f'{select.replace("<select", "<select aria-label=Version", 1)}<button class="btn"{off or ("" if any_ else " disabled")}>{icon("rocket")}<span>Đưa lên</span></button></form>'))
    select, any_ = version_select(versions, "ben-v", lambda mv: unusable(mv) or bool(portal.bench_mismatch(mv["tags"])))
    q = f"Benchmark {{v}}?\n\nBật GPU L4 → smoke test → Perf Analyzer 12 cấu hình (30–45 phút, ~$1 GPU). Xong thì tắt GPU.{wait}"
    cards.append(card("gauge", "Đo hiệu năng", "Throughput, latency, VRAM trên GPU L4",
                      f'<form method="post" action="actions/benchmark" data-confirm="{esc(q)}">{hidden}'
                      f'{select.replace("<select", "<select aria-label=Version", 1)}<button class="btn"{off or ("" if any_ else " disabled")}>{icon("gauge")}<span>Đo</span></button></form>'))
    if power:
        cards.append(card("power", "Triton", "Bật để gọi thử model, tắt để trả GPU", power))
    return f'<ol class="dos">{"".join(cards)}</ol>'


# ------------------------------------------------------------------ developers

CHECKS = {"ok": ("ok", "check", "CI đạt"), "bad": ("bad", "x", "CI lỗi"), "run": ("run", "", "CI đang chạy"), "none": ("off", "ban", "Không có CI")}
AFTER_MERGE = (("portal/", "Portal tự build và deploy (khoảng 5 phút)"),
               ("src/dataset/ · src/baseline/ · infra/training/", "Dùng ngay ở lần Kiểm tra dữ liệu / Train tiếp theo"),
               ("src/compression/ · infra/compression/", "Dùng ngay ở lần Tạo biến thể tiếp theo"),
               ("infra/release/ · infra/benchmark/", "Dùng ngay ở lần Release / Benchmark tiếp theo"),
               ("infra/terraform/", "Không tự chạy: cần plan và apply"))


def check_badge(state: str) -> str:
    cls, ic, label = CHECKS[state]
    return (f'<span class="rb {cls}" role="img" title="{label}" aria-label="{label}">'
            f'{icon(ic) if ic else "<span class=\"spin sm\"></span>"}</span>')


def copyable(command: str) -> str:
    return (f'<span class="cmd"><code>{esc(command)}</code><button type="button" class="copy" data-copy="{esc(command)}" '
            f'title="Sao chép" aria-label="Sao chép lệnh">{icon("copy")}</button></span>')


def push_steps() -> str:
    steps = (("Tạo nhánh", copyable("git fetch origin && git switch -c feat/ten-viec origin/main")),
             ("Đẩy code", copyable("git push -u origin HEAD")),
             ("Mở PR", f'<a href="{REPO_URL}/compare" class="btn sm">{logo("github", False)}<span>Mở PR</span>{icon("ext")}</a>'),
             ("Chờ CI xanh", '<span class="muted">Kết quả hiện ở bảng bên cạnh</span>'),
             ("Merge vào main", '<span class="muted">Cần người review duyệt</span>'))
    after = "".join(f'<li><code>{esc(path)}</code><span>{esc(effect)}</span></li>' for path, effect in AFTER_MERGE)
    return ('<div class="panel devp"><h3>' + icon("branch") + 'Đẩy code lên</h3><ol class="push">'
            + "".join(f"<li><b>{name}</b>{what}</li>" for name, what in steps)
            + f'</ol><h4>Sau khi merge</h4><ul class="after">{after}</ul></div>')


def activity_panel(act: dict) -> str:
    def row(x: dict, ref: str, sub: str) -> str:
        return (f'<li>{check_badge(x["checks"])}<a href="{esc(x["url"])}">{esc(x["title"])}</a>'
                f'<small>{ref} · {esc(x["by"])} · {esc(portal.ago(x["at"]))}{sub}</small></li>')
    pulls = "".join(row(p, f'#{p["number"]} · <span class="mono">{esc(p["branch"])}</span>', " · nháp" if p["draft"] else "") for p in act["pulls"])
    commits = ""
    for c in act["commits"]:
        live = ' <span class="pill ok">Portal đang chạy</span>' if portal.GIT_SHA and c["sha"] == portal.GIT_SHA else ""
        commits += row(c, f'<span class="mono">{esc(c["sha"][:7])}</span>', live)
    error = f'<p class="muted pad">{icon("alert")} {esc(act["error"])}</p>' if act["error"] else ""
    return (f'<div class="panel devp"><h3>{logo("github", False)}Pull request đang mở<small>{len(act["pulls"])}</small></h3>{error}'
            f'<ul class="acts">{pulls or "<li class=muted>Không có PR nào đang mở.</li>"}</ul>'
            f'<h4>Mới nhất trên main</h4><ul class="acts">{commits or "<li class=muted>–</li>"}</ul></div>')


def cli_panel() -> str:
    url = portal.PORTAL_URL
    cmds = (f"curl -fsSLO {url}/apollo.py", "python3 apollo.py login", "python3 apollo.py status", "python3 apollo.py benchmark 2 --watch")
    api = "".join(f"<code>{x}</code>" for x in ("/api/status", "/api/versions", "/api/runs", "/api/cost", "/api/check"))
    return (f'<div class="panel devp" id="cli"><h3>{icon("terminal")}Từ terminal</h3><div class="cmds">{"".join(copyable(c) for c in cmds)}</div>'
            f'<h4>API (JSON, đăng nhập như Portal)</h4><p class="apis">{api}</p></div>')


def token_note() -> tuple[str, str]:
    """(ok | warn | bad, text) about the GitHub token's remaining life."""
    if not portal.github_token():
        return "bad", "Chưa có token: Portal chỉ xem được"
    left, at = dev.days_left(), dev.expiry["at"]
    if left is None:
        return "ok", "Đang dùng được"
    day = at.astimezone(portal.LOCAL_TZ).strftime("%d/%m/%Y")
    if left < 0:
        return "bad", f"Hết hạn ngày {day}"
    return ("warn" if left <= TOKEN_WARN_DAYS else "ok"), f"Còn {left} ngày (hết hạn {day})"


def token_panel(user: str) -> str:
    state, text = token_note()
    owner, name = portal.GITHUB_REPO.split("/", 1)
    if user in portal.PORTAL_ADMINS:
        form = (f'<ol class="push"><li><b>Tạo token</b><a class="btn sm" href="https://github.com/settings/personal-access-tokens/new?name=apollo-model-portal'
                f'&target_name={esc(owner)}&expires_in=90&actions=write">{logo("github", False)}<span>Mở GitHub</span>{icon("ext")}</a>'
                f'<small class="muted">Chọn repo <code>{esc(name)}</code>, quyền Actions: Read and write</small></li>'
                '<li><b>Dán vào đây</b><form method="post" action="actions/token" autocomplete="off" '
                'data-confirm="Đổi GitHub token của Portal?&#10;&#10;Portal thử token mới với GitHub trước, dùng được mới thay.">'
                '<input type="password" name="token" placeholder="github_pat_…" autocomplete="off" spellcheck="false" required aria-label="GitHub token mới">'
                f'<button class="btn sm">{icon("key")}<span>Đổi token</span></button></form></li></ol>')
    else:
        form = '<p class="muted pad">Chỉ quản trị viên đổi được token.</p>'
    return (f'<div class="panel devp" id="token"><h3>{icon("key")}GitHub token<span class="pill {state}">{esc(text)}</span></h3>'
            f'<p class="muted pad">Token này chạy các nút Tạo, Release, Benchmark và Bật/Tắt.</p>{form}</div>')


def token_flash(can_trigger: bool) -> str:
    state, text = token_note()
    if state == "ok" or not can_trigger:
        return ""
    return (f'<div class="flash {"bad" if state == "bad" else "warn"}">{icon("key")}<b>GitHub token: {esc(text)}</b>'
            '<a href="#token">Gia hạn</a></div>')


def dev_zone(user: str, act: dict) -> str:
    links = "".join(f'<a class="lbtn" href="{esc(url)}">{logo(slug, False)}{name}{icon("ext")}</a>' for url, slug, name in (
        (REPO_URL, "github", "Code"), (f"{REPO_URL}/actions", "githubactions", "Actions"), (portal.MLFLOW_PUBLIC_URL, "mlflow", "MLflow"),
        (portal.GRAFANA_URL, "grafana", "Grafana"), (portal.ARGOCD_URL, "argo", "Argo CD")))
    return (f'<section class="zone" id="dev"><div class="zone-h">{icon("code")}<h2>Dành cho dev</h2><div class="zone-l">{links}</div></div>'
            f'<div class="devg">{push_steps()}{activity_panel(act)}{cli_panel()}{token_panel(user)}</div></section>')
