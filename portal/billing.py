"""What the platform costs: the month's AWS bill and an hourly estimate from what runs right now.

- Bill: AWS Budgets (this month's spend and AWS's forecast against the budget; the API is free) and
  Cost Explorer (cost per day and service since the first day of last month; $0.01 per request, so it
  is cached for hours). Both are filtered to the platform's region, like the budget itself: the account
  is shared, and Apollo is the only workload in Seoul.
- Estimate: the running nodes (instance type, spot or on-demand) and volumes priced with AWS's public
  prices for Seoul, plus the fixed parts (EKS control plane, the ingress load balancer and its IP).

AWS is called over HTTPS with the pod's EKS Pod Identity credentials and a small SigV4 signer, so the
image needs no AWS SDK. Without credentials (no Pod Identity association yet) only the estimate exists.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import re
import threading
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import httpx

log = logging.getLogger("uvicorn.error")

COST_REGION = os.environ.get("COST_REGION", "ap-northeast-2")
BUDGET_NAME = os.environ.get("BUDGET_NAME", f"apollo-mlops-{COST_REGION}-monthly")  # Terraform module.budget
TIMEOUT = httpx.Timeout(8.0, connect=3.0)
BUDGET_TTL_S = 3600        # AWS refreshes the budget's numbers a few times a day
DAILY_TTL_S = 6 * 3600     # Cost Explorer: $0.01 per request
RETRY_S = 600              # after a failure

# ------------------------------------------------------------------ public prices (USD, Asia Pacific (Seoul))

# Read from the AWS Price List on 2026-12-16: on-demand Linux per hour (AmazonEC2), spot from the spot
# pricing page (it moves with demand: a typical value, not the price paid), EKS standard support, one
# Network Load Balancer (LCUs left out: the traffic is tiny), public IPv4 per address and gp3 per GB-month.
ON_DEMAND_HOUR = {
    "g6.xlarge": 0.9896,
    "c6i.2xlarge": 0.384, "c7i.2xlarge": 0.4032, "c5.2xlarge": 0.384,
    "m5.large": 0.118, "m5a.large": 0.106, "m6i.large": 0.118, "m7i.large": 0.1239,
}
SPOT_HOUR = {"m5.large": 0.034, "m5a.large": 0.0424, "m6i.large": 0.0363, "m7i.large": 0.04,
             "c6i.2xlarge": 0.121, "g6.xlarge": 0.4685}
EKS_HOUR = 0.10
NLB_HOUR = 0.0225
IPV4_HOUR = 0.005          # every node has one, and so does the ingress load balancer (its Elastic IP)
GP3_GB_MONTH = 0.0912
HOURS_PER_MONTH = 730
ROOT_DISK_GB = {"system": 40, "gpu": 200, "loadgen": 50}  # node groups' root volumes (Terraform foundation)
SCALE_DOWN_S = 600         # Cluster Autoscaler removes an idle node after 10 minutes (platform/autoscaler.tf)
GPU_TYPE, LOADGEN_TYPE = "g6.xlarge", "c6i.2xlarge"


def node_hour(node: dict) -> float | None:
    """What one node costs per hour: the instance, its root volume and its public IP; None if the type is unknown."""
    prices = SPOT_HOUR if node.get("capacity") == "SPOT" else ON_DEMAND_HOUR
    price = prices.get(node.get("type", ""))
    if price is None:
        return None
    return price + ROOT_DISK_GB.get(node.get("role", ""), 0) * GP3_GB_MONTH / HOURS_PER_MONTH + IPV4_HOUR


def hourly(nodes: list[dict] | None, volumes_gb: float | None) -> dict | None:
    """The platform's cost per hour right now, by node pool plus the fixed part; None without the node list."""
    if nodes is None:
        return None
    pools: dict[str, float] = {}
    unknown = sorted({n.get("type") or "?" for n in nodes if node_hour(n) is None})
    unpriced = sorted({n.get("role", "") for n in nodes if node_hour(n) is None})  # pools whose total is too low
    for n in nodes:
        pools[n.get("role", "")] = pools.get(n.get("role", ""), 0.0) + (node_hour(n) or 0.0)
    storage = (volumes_gb or 0.0) * GP3_GB_MONTH / HOURS_PER_MONTH
    base = {"eks": EKS_HOUR, "nlb": NLB_HOUR + IPV4_HOUR, "storage": storage}
    return {"pools": pools, "base": base, "total": sum(pools.values()) + sum(base.values()),
            "unknown": unknown, "unpriced": unpriced, "volumes_gb": volumes_gb}


def run_cost(gpu_s: float, loadgen_s: float = 0.0, gpu_tail: bool = False, loadgen_tail: bool = False) -> float:
    """Rough cost of one Release / Benchmark: the L4 node and the load generator for the seconds each one was
    needed, plus the 10 minutes an idle node waits before Cluster Autoscaler removes it (the tails)."""
    gpu = node_hour({"type": GPU_TYPE, "role": "gpu"}) or 0.0
    loadgen = node_hour({"type": LOADGEN_TYPE, "role": "loadgen"}) or 0.0
    return (gpu * (max(0.0, gpu_s) + (SCALE_DOWN_S if gpu_tail else 0))
            + loadgen * (max(0.0, loadgen_s) + (SCALE_DOWN_S if loadgen_tail else 0))) / 3600


# ------------------------------------------------------------------ AWS credentials and SigV4

class AwsError(Exception):
    """An AWS call that failed: a short reason for the page."""


_creds: dict = {}
_account: dict = {}


def credentials() -> dict | None:
    """EKS Pod Identity credentials (or static ones from the environment, for local runs); None without any.

    Pod Identity injects AWS_CONTAINER_CREDENTIALS_FULL_URI and AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE when
    the pod starts; the credentials are temporary and fetched again 5 minutes before they expire.
    """
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        return {"key": os.environ["AWS_ACCESS_KEY_ID"], "secret": os.environ["AWS_SECRET_ACCESS_KEY"],
                "token": os.environ.get("AWS_SESSION_TOKEN") or None}
    uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI")
    if not uri:
        return None
    if _creds.get("expires", 0) - 300 > time.time():
        return _creds
    headers = {"Accept": "application/json"}
    try:
        if token_file := os.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"):  # kubelet rotates it: read every time
            headers["Authorization"] = Path(token_file).read_text().strip()
        r = httpx.get(uri, headers=headers, timeout=httpx.Timeout(3.0))
        r.raise_for_status()
        d = r.json()
        expires = datetime.fromisoformat(d["Expiration"].replace("Z", "+00:00")).timestamp()
        _creds.update(key=d["AccessKeyId"], secret=d["SecretAccessKey"], token=d.get("Token") or None, expires=expires)
    except (OSError, httpx.HTTPError, ValueError, KeyError) as e:
        log.warning("Pod Identity credentials: %s", e)
        raise AwsError("Không lấy được quyền AWS của Portal (Pod Identity)") from e
    return _creds


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def sign(method: str, url: str, headers: dict, body: bytes, creds: dict, region: str, service: str,
         now: datetime) -> dict:
    """Headers for a request signed with AWS Signature Version 4 (no query string: every call here is a POST)."""
    u = urlsplit(url)
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    h = {k.lower(): " ".join(str(v).split()) for k, v in headers.items()}
    h.update({"host": u.netloc, "x-amz-date": stamp})
    if creds.get("token"):
        h["x-amz-security-token"] = creds["token"]
    names = sorted(h)
    canonical = "\n".join((method, u.path or "/", "", "".join(f"{k}:{h[k]}\n" for k in names), ";".join(names),
                           hashlib.sha256(body).hexdigest()))
    scope = f"{stamp[:8]}/{region}/{service}/aws4_request"
    to_sign = "\n".join(("AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()))
    key = _hmac(_hmac(_hmac(_hmac(("AWS4" + creds["secret"]).encode(), stamp[:8]), region), service), "aws4_request")
    signature = hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()
    h["authorization"] = (f"AWS4-HMAC-SHA256 Credential={creds['key']}/{scope}, SignedHeaders={';'.join(names)}, "
                          f"Signature={signature}")
    return h


def _call(host: str, region: str, service: str, content_type: str, body: bytes, extra: dict | None = None) -> httpx.Response:
    creds = credentials()
    if creds is None:
        raise AwsError("no-credentials")
    url = f"https://{host}/"
    headers = sign("POST", url, {"content-type": content_type, **(extra or {})}, body, creds, region, service,
                   datetime.now(UTC))
    try:
        r = httpx.post(url, content=body, headers=headers, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        log.warning("AWS %s: %s", service, e)
        raise AwsError("Không gọi được AWS") from e
    if r.status_code != 200:
        log.warning("AWS %s: HTTP %s %s", service, r.status_code, r.text[:300])
        if r.status_code in (400, 403) and ("AccessDenied" in r.text or "UnauthorizedOperation" in r.text):
            raise AwsError("Portal chưa có quyền đọc chi phí AWS")
        raise AwsError(f"AWS {service} lỗi (HTTP {r.status_code})")
    return r


def aws_json(host: str, region: str, service: str, target: str, payload: dict) -> dict:
    """A call to an AWS JSON 1.1 API (Budgets, Cost Explorer)."""
    r = _call(host, region, service, "application/x-amz-json-1.1", json.dumps(payload).encode(), {"x-amz-target": target})
    try:
        return r.json()
    except ValueError as e:
        raise AwsError(f"AWS {service} trả về dữ liệu lạ") from e


def account_id() -> str:
    """The AWS account the credentials belong to (STS GetCallerIdentity needs no permission)."""
    if "id" not in _account:
        r = _call(f"sts.{COST_REGION}.amazonaws.com", COST_REGION, "sts", "application/x-www-form-urlencoded; charset=utf-8",
                  b"Action=GetCallerIdentity&Version=2011-06-15")
        m = re.search(r"<Account>(\d{12})</Account>", r.text)
        if not m:
            raise AwsError("AWS STS trả về dữ liệu lạ")
        _account["id"] = m.group(1)
    return _account["id"]


# ------------------------------------------------------------------ the bill

def _amount(v) -> float | None:
    try:
        x = float((v or {}).get("Amount"))
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def month_budget() -> dict:
    """This month's spend and AWS's forecast for the month, against the budget's limit (USD)."""
    b = aws_json("budgets.amazonaws.com", "us-east-1", "budgets", "AWSBudgetServiceGateway.DescribeBudget",
                 {"AccountId": account_id(), "BudgetName": BUDGET_NAME}).get("Budget") or {}
    spend = b.get("CalculatedSpend") or {}
    # (LastUpdatedTime is when the budget's settings changed, not when AWS refreshed the numbers.)
    return {"limit": _amount(b.get("BudgetLimit")), "actual": _amount(spend.get("ActualSpend")),
            "forecast": _amount(spend.get("ForecastedSpend")), "read": time.time(),
            "month": datetime.now(UTC).strftime("%Y-%m")}  # Budgets resets every month: older figures are not this month's


# Cost Explorer's SERVICE names, folded into the few groups the chart shows.
SERVICE_GROUP = {
    "Amazon Elastic Compute Cloud - Compute": "ec2",
    "Amazon Elastic Container Service for Kubernetes": "eks",
    "EC2 - Other": "disk",                       # EBS volumes and snapshots, data transfer
    "Amazon Elastic Load Balancing": "net",
    "Amazon Virtual Private Cloud": "net",       # public IPv4 addresses
}
GROUPS = ("ec2", "eks", "disk", "net", "other")


def daily_cost(today: date) -> dict[date, dict[str, float]]:
    """Cost per day and service group from the first day of last month up to yesterday (Cost Explorer)."""
    start = min((today.replace(day=1) - timedelta(days=1)).replace(day=1), today - timedelta(days=31))  # last month and 30 days
    payload: dict = {"TimePeriod": {"Start": start.isoformat(), "End": today.isoformat()}, "Granularity": "DAILY",
                     "Metrics": ["UnblendedCost"], "Filter": {"Dimensions": {"Key": "REGION", "Values": [COST_REGION]}},
                     "GroupBy": [{"Type": "DIMENSION", "Key": "SERVICE"}]}
    days: dict[date, dict[str, float]] = {}
    for _ in range(10):  # pages; one is the usual case
        d = aws_json("ce.us-east-1.amazonaws.com", "us-east-1", "ce", "AWSInsightsIndexService.GetCostAndUsage", payload)
        for r in d.get("ResultsByTime", []):
            try:
                day = date.fromisoformat(r["TimePeriod"]["Start"][:10])
            except (KeyError, TypeError, ValueError):
                continue
            slot = days.setdefault(day, {})
            for g in r.get("Groups", []):
                x = _amount((g.get("Metrics") or {}).get("UnblendedCost"))  # credits and refunds are negative
                if x is not None:
                    k = SERVICE_GROUP.get((g.get("Keys") or [""])[0], "other")
                    slot[k] = slot.get(k, 0.0) + x
            for k in [k for k, v in slot.items() if abs(v) < 1e-9]:
                del slot[k]
        if not d.get("NextPageToken"):
            break
        payload["NextPageToken"] = d["NextPageToken"]
    return days


_cache: dict[str, tuple[float, object, str | None, str]] = {}  # name: (expires, value, error, period it was read for)
_locks = {"budget": threading.Lock(), "daily": threading.Lock()}


def _cached(name: str, ttl: float, fetch, period: str):
    """(value, error, stale): fetch() at most once per ttl (RETRY_S after a failure) and again when `period`
    (the UTC month or day) changes, whatever the number of concurrent page loads. `stale` means the value is an
    earlier read kept because the last fetch failed."""
    hit = _cache.get(name)
    if hit and hit[0] > time.time() and hit[3] == period:
        return hit[1], hit[2], hit[2] is not None and hit[1] is not None
    with _locks[name]:
        hit = _cache.get(name)  # another request may have just fetched it
        if hit and hit[0] > time.time() and hit[3] == period:
            return hit[1], hit[2], hit[2] is not None and hit[1] is not None
        return _refresh(name, ttl, fetch, hit, period)


def _refresh(name: str, ttl: float, fetch, hit, period: str):
    try:
        value, error = fetch(), None
    except AwsError as e:
        value, error = (hit[1] if hit else None), str(e)  # keep the last good numbers
    except Exception as e:  # noqa: BLE001 - the bill must never take the page down
        log.exception("AWS billing %s", name)
        value, error = (hit[1] if hit else None), f"Lỗi đọc chi phí ({type(e).__name__})"
    _cache[name] = (time.time() + (ttl if error is None else RETRY_S), value, error, period)
    return value, error, error is not None and value is not None


def bill(today: date | None = None) -> dict:
    """{"connected": bool, "budget": {...} | None, "days": {date: {group: $}} | None, "error": str | None,
    "stale": bool}: `stale` when some numbers shown are an earlier read (the last fetch failed)."""
    if os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI") is None and not os.environ.get("AWS_ACCESS_KEY_ID"):
        return {"connected": False, "budget": None, "days": None, "error": None, "stale": False}
    today = today or datetime.now(UTC).date()
    budget, e1, s1 = _cached("budget", BUDGET_TTL_S, month_budget, f"{today:%Y-%m}")
    days, e2, s2 = _cached("daily", DAILY_TTL_S, lambda: daily_cost(today), today.isoformat())
    error = e1 or e2
    if error == "no-credentials":
        return {"connected": False, "budget": None, "days": None, "error": None, "stale": False}
    return {"connected": True, "budget": budget, "days": days, "error": error, "stale": s1 or s2}
