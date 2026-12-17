"""The developers' half of the portal: what is being pushed (pull requests, checks, main) and the GitHub token.

Reading uses GitHub's public data of this public repo. The token can only be replaced, never read back: a new one is
tried against GitHub first (it must reach this repo's workflows with write access), then stored in Secret
portal-github with the pod's ServiceAccount, which may patch that one Secret and nothing else.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import httpx

log = logging.getLogger("uvicorn.error")
TOKEN_RE = re.compile(r"github_pat_[A-Za-z0-9_]{40,200}")
TTL_S = 45
TIMEOUT = httpx.Timeout(8.0, connect=3.0)
_cache: dict[str, tuple[float, dict]] = {}
_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dev")
expiry: dict[str, datetime | None] = {"at": None}  # of the token in use, from GitHub's response headers


def remember_expiry(headers) -> None:
    """GitHub says when the token expires on every answer: 2026-12-29 17:00:00 UTC."""
    raw = (headers or {}).get("github-authentication-token-expiration") or ""
    try:
        expiry["at"] = datetime.strptime(raw[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        pass


def days_left(now: datetime | None = None) -> int | None:
    return None if expiry["at"] is None else (expiry["at"] - (now or datetime.now(UTC))).days


def checks_state(runs: list[dict]) -> str:
    """ok | bad | run | none over a commit's check runs."""
    if not runs:
        return "none"
    if any(r.get("conclusion") in ("failure", "timed_out", "cancelled", "action_required", "startup_failure") for r in runs):
        return "bad"
    return "run" if any(r.get("status") != "completed" for r in runs) else "ok"


def activity(repo: str, headers: dict) -> dict:
    """{"pulls": [...], "commits": [...], "error"}: open pull requests and the last commits on main, with their checks."""
    cached = _cache.get(repo)
    if cached and cached[0] > time.time():
        return cached[1]
    base = f"https://api.github.com/repos/{repo}"

    def get(path: str, **params):
        r = httpx.get(f"{base}/{path}", params=params, headers=headers, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def state(sha: str) -> str:
        try:
            return checks_state(get(f"commits/{sha}/check-runs", per_page=50).get("check_runs", []))
        except (httpx.HTTPError, ValueError):
            return "none"
    try:
        pulls, commits = get("pulls", state="open", per_page=8), get("commits", sha="main", per_page=5)
        shas = [p["head"]["sha"] for p in pulls] + [c["sha"] for c in commits]
        states = dict(zip(shas, _pool.map(state, shas)))
        out = {"error": None,
               "pulls": [{"number": p["number"], "title": p["title"], "url": p["html_url"], "branch": p["head"]["ref"],
                          "by": (p.get("user") or {}).get("login", ""), "draft": bool(p.get("draft")), "at": p["updated_at"],
                          "checks": states[p["head"]["sha"]]} for p in pulls],
               "commits": [{"sha": c["sha"], "title": c["commit"]["message"].split("\n")[0], "url": c["html_url"],
                            "by": (c.get("author") or {}).get("login") or c["commit"]["author"]["name"],
                            "at": c["commit"]["committer"]["date"], "checks": states[c["sha"]]} for c in commits]}
        _cache[repo] = (time.time() + TTL_S, out)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        log.warning("GitHub activity: %s", e)
        out = {**(cached[1] if cached else {"pulls": [], "commits": []}), "error": "Không đọc được GitHub"}
        _cache[repo] = (time.time() + TTL_S, out)
    return out


def try_token(token: str, repo: str, workflow: str) -> str | None:
    """Why this token cannot be used (a key of app.ERR_TEXT), or None. Asks to run a workflow on a branch that cannot exist: GitHub answers
    422 to a token that may start workflows and 403 / 404 to one that may not, and nothing starts either way."""
    if not TOKEN_RE.fullmatch(token):
        return "token_format"
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "Authorization": f"Bearer {token}"}
    try:
        r = httpx.post(f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/dispatches",
                       json={"ref": "refs/heads/portal-token-check..invalid", "inputs": {}}, headers=headers, timeout=TIMEOUT)
    except httpx.HTTPError:
        return "network"
    if r.status_code == 422:
        remember_expiry(r.headers)
        return None
    return f"token_{r.status_code}" if r.status_code in (401, 403, 404) else "github"


def store_token(token: str, sa_dir: Path, namespace: str = "portal", secret: str = "portal-github") -> bool:
    """Replace key `token` of the Secret; the kubelet updates the mounted file within about a minute."""
    try:
        r = httpx.patch(f"https://kubernetes.default.svc/api/v1/namespaces/{namespace}/secrets/{secret}",
                        content=json.dumps({"data": {"token": base64.b64encode(token.encode()).decode()}}),
                        headers={"Authorization": f"Bearer {(sa_dir / 'token').read_text().strip()}",
                                 "Content-Type": "application/merge-patch+json"},
                        verify=str(sa_dir / "ca.crt"), timeout=httpx.Timeout(8.0, connect=3.0))
    except (OSError, httpx.HTTPError) as e:
        log.warning("Secret %s: %s", secret, type(e).__name__)
        return False
    if r.status_code != 200:
        log.warning("Secret %s: HTTP %s", secret, r.status_code)
    return r.status_code == 200
