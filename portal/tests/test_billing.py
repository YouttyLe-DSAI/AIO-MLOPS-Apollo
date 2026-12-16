"""billing.py: SigV4 signing, Pod Identity credentials, Budgets / Cost Explorer parsing and the hourly estimate (no network)."""

import json
import time
from datetime import UTC, date, datetime

import httpx
import pytest

import billing

EXAMPLE = {"key": "AKIDEXAMPLE", "secret": "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY", "token": None}
SUITE_TIME = datetime(2015, 8, 30, 12, 36, 0, tzinfo=UTC)


class FakeResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code, self._payload = status_code, payload
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=None, response=self)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    billing._cache.clear()
    billing._creds.clear()
    billing._account.clear()
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_CONTAINER_CREDENTIALS_FULL_URI",
              "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE"):
        monkeypatch.delenv(k, raising=False)


def test_sigv4_matches_the_aws_test_suite():
    # get-vanilla and post-vanilla from the AWS Signature Version 4 test suite (also checked against botocore)
    get = billing.sign("GET", "https://example.amazonaws.com/", {}, b"", EXAMPLE, "us-east-1", "service", SUITE_TIME)
    assert get["authorization"] == ("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, "
                                    "SignedHeaders=host;x-amz-date, "
                                    "Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31")
    post = billing.sign("POST", "https://example.amazonaws.com/", {}, b"", EXAMPLE, "us-east-1", "service", SUITE_TIME)
    assert post["authorization"].endswith("Signature=5da7c1a2acd57cee7505fc6676e4e544621c30862966e37dddb68e92efbe5d6b")
    assert get["x-amz-date"] == "20150830T123600Z" and get["host"] == "example.amazonaws.com"


def test_sigv4_json_call_with_a_session_token():
    creds = {**EXAMPLE, "token": "SESSIONTOKEN/abc+="}
    h = billing.sign("POST", "https://ce.us-east-1.amazonaws.com/",
                     {"Content-Type": "application/x-amz-json-1.1", "X-Amz-Target": "AWSInsightsIndexService.GetCostAndUsage"},
                     b'{"a": 1}', creds, "us-east-1", "ce", SUITE_TIME)
    assert h["x-amz-security-token"] == "SESSIONTOKEN/abc+="
    assert h["authorization"] == (  # same as botocore's SigV4Auth for this request
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/ce/aws4_request, "
        "SignedHeaders=content-type;host;x-amz-date;x-amz-security-token;x-amz-target, "
        "Signature=15bf6f9f7180f8821abc64ca904f9ba37dcde16a46d1ca8933f995061ed9e8bb")


def test_pod_identity_credentials_are_fetched_with_the_token_and_cached(monkeypatch, tmp_path):
    token = tmp_path / "eks-pod-identity-token"
    token.write_text("pod-token\n")
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_FULL_URI", "http://169.254.170.23/v1/credentials")
    monkeypatch.setenv("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE", str(token))
    seen = []
    expires = datetime.fromtimestamp(time.time() + 3600, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def fake_get(url, headers=None, **kw):
        seen.append((url, headers))
        return FakeResponse(200, {"AccessKeyId": "ASIA1", "SecretAccessKey": "s", "Token": "t", "Expiration": expires})
    monkeypatch.setattr(billing.httpx, "get", fake_get)
    c = billing.credentials()
    assert (c["key"], c["secret"], c["token"]) == ("ASIA1", "s", "t")
    assert seen == [("http://169.254.170.23/v1/credentials", {"Accept": "application/json", "Authorization": "pod-token"})]
    billing.credentials()
    assert len(seen) == 1  # cached until 5 minutes before they expire


def test_no_credentials_means_estimate_only():
    assert billing.bill() == {"connected": False, "budget": None, "days": None, "error": None, "stale": False}


STS_XML = ("<GetCallerIdentityResponse><GetCallerIdentityResult><Arn>arn:aws:sts::123456789012:assumed-role/x/y</Arn>"
           "<UserId>AROA:y</UserId><Account>123456789012</Account></GetCallerIdentityResult></GetCallerIdentityResponse>")
BUDGET = {"Budget": {"BudgetName": "apollo-mlops-ap-northeast-2-monthly", "BudgetLimit": {"Amount": "300.0", "Unit": "USD"},
                     "CalculatedSpend": {"ActualSpend": {"Amount": "42.1", "Unit": "USD"},
                                         "ForecastedSpend": {"Amount": "96.5", "Unit": "USD"}},
                     "LastUpdatedTime": 1700000000.0}}
CE_PAGE_1 = {"ResultsByTime": [
    {"TimePeriod": {"Start": "2026-11-30", "End": "2026-12-01"}, "Total": {}, "Groups": [
        {"Keys": ["Amazon Elastic Compute Cloud - Compute"], "Metrics": {"UnblendedCost": {"Amount": "2.5", "Unit": "USD"}}},
        {"Keys": ["Amazon Elastic Container Service for Kubernetes"], "Metrics": {"UnblendedCost": {"Amount": "2.4", "Unit": "USD"}}}],
     "Estimated": False}], "NextPageToken": "p2"}
CE_PAGE_2 = {"ResultsByTime": [
    {"TimePeriod": {"Start": "2026-12-15", "End": "2026-12-16"}, "Total": {}, "Groups": [
        {"Keys": ["Amazon Elastic Compute Cloud - Compute"], "Metrics": {"UnblendedCost": {"Amount": "3.0", "Unit": "USD"}}},
        {"Keys": ["EC2 - Other"], "Metrics": {"UnblendedCost": {"Amount": "0.6", "Unit": "USD"}}},
        {"Keys": ["Amazon Virtual Private Cloud"], "Metrics": {"UnblendedCost": {"Amount": "0.3", "Unit": "USD"}}},
        {"Keys": ["Amazon Simple Storage Service"], "Metrics": {"UnblendedCost": {"Amount": "NaN", "Unit": "USD"}}},
        {"Keys": ["Amazon EC2 Container Registry (ECR)"], "Metrics": {"UnblendedCost": {"Amount": "0.05", "Unit": "USD"}}}],
     "Estimated": True}]}


def aws_stub(monkeypatch, deny=False):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKID")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    calls = []

    def fake_post(url, content=None, headers=None, **kw):
        calls.append((url, headers.get("x-amz-target"), content))
        assert headers["authorization"].startswith("AWS4-HMAC-SHA256 Credential=AKID/")
        if "sts." in url:
            return FakeResponse(200, None, STS_XML)
        if deny:
            return FakeResponse(400, {"__type": "AccessDeniedException", "Message": "not authorized"})
        if "budgets." in url:
            return FakeResponse(200, BUDGET)
        page = json.loads(content)
        return FakeResponse(200, CE_PAGE_2 if page.get("NextPageToken") == "p2" else CE_PAGE_1)
    monkeypatch.setattr(billing.httpx, "post", fake_post)
    return calls


def test_bill_from_budgets_and_cost_explorer(monkeypatch):
    calls = aws_stub(monkeypatch)
    b = billing.bill(date(2026, 12, 16))
    assert b["connected"] and b["error"] is None
    assert {k: b["budget"][k] for k in ("limit", "actual", "forecast")} == {"limit": 300.0, "actual": 42.1, "forecast": 96.5}
    assert b["days"][date(2026, 11, 30)] == {"ec2": 2.5, "eks": 2.4}
    assert b["days"][date(2026, 12, 15)] == {"ec2": 3.0, "disk": 0.6, "net": 0.3, "other": 0.05}  # NaN skipped
    targets = [t for _, t, _ in calls]
    assert targets == [None, "AWSBudgetServiceGateway.DescribeBudget", "AWSInsightsIndexService.GetCostAndUsage",
                       "AWSInsightsIndexService.GetCostAndUsage"]
    budget_req, ce_req = json.loads(calls[1][2]), json.loads(calls[2][2])
    assert budget_req == {"AccountId": "123456789012", "BudgetName": "apollo-mlops-ap-northeast-2-monthly"}
    assert ce_req["TimePeriod"] == {"Start": "2026-11-01", "End": "2026-12-16"} and ce_req["Granularity"] == "DAILY"
    assert ce_req["Filter"] == {"Dimensions": {"Key": "REGION", "Values": ["ap-northeast-2"]}}
    billing.bill(date(2026, 12, 16))
    assert len(calls) == 4  # cached: Cost Explorer costs $0.01 per request
    billing.bill(date(2026, 12, 17))
    assert len(calls) == 6  # a new UTC day: Cost Explorer again (Budgets is cached for the month)


def test_access_denied_is_reported_and_retried_later(monkeypatch):
    aws_stub(monkeypatch, deny=True)
    b = billing.bill(date(2026, 12, 16))
    assert b["connected"] and b["budget"] is None and b["days"] is None
    assert b["error"] == "Portal chưa có quyền đọc chi phí AWS"
    assert billing._cache["budget"][0] - time.time() <= billing.RETRY_S
    assert b["stale"] is False  # nothing earlier to show: an error, not old numbers


NODES = [{"role": "system", "type": "m5.large", "capacity": "SPOT"},
         {"role": "system", "type": "m6i.large", "capacity": "SPOT"},
         {"role": "gpu", "type": "g6.xlarge", "capacity": "ON_DEMAND"},
         {"role": "system", "type": "x9.huge", "capacity": "ON_DEMAND"}]


def test_hourly_estimate_from_nodes_and_volumes():
    r = billing.hourly(NODES, 30.0)
    disk = 0.0912 / 730
    system = (0.034 + 40 * disk + 0.005) + (0.0363 + 40 * disk + 0.005)
    gpu = 0.9896 + 200 * disk + 0.005
    assert r["pools"]["system"] == pytest.approx(system) and r["pools"]["gpu"] == pytest.approx(gpu)
    assert r["base"] == pytest.approx({"eks": 0.10, "nlb": 0.0275, "storage": 30 * disk})
    assert r["total"] == pytest.approx(system + gpu + 0.1275 + 30 * disk)
    assert r["unknown"] == ["x9.huge"]
    assert billing.hourly(None, 30.0) is None


def test_run_cost_counts_the_idle_node_before_scale_down():
    gpu = 0.9896 + 200 * 0.0912 / 730 + 0.005
    loadgen = 0.384 + 50 * 0.0912 / 730 + 0.005
    assert billing.run_cost(1800, gpu_tail=True) == pytest.approx(gpu * 2400 / 3600)
    assert billing.run_cost(1800, 1800) == pytest.approx((gpu + loadgen) * 0.5)
    assert billing.run_cost(1800, 600, True, True) == pytest.approx((gpu * 2400 + loadgen * 1200) / 3600)


def test_small_services_and_credits_add_up_per_group(monkeypatch):
    rows = [{"TimePeriod": {"Start": "2026-12-15"}, "Groups": [
        {"Keys": ["Amazon Simple Storage Service"], "Metrics": {"UnblendedCost": {"Amount": "0.004"}}},
        {"Keys": ["AmazonCloudWatch"], "Metrics": {"UnblendedCost": {"Amount": "0.0045"}}},
        {"Keys": ["Amazon Elastic Compute Cloud - Compute"], "Metrics": {"UnblendedCost": {"Amount": "2.0"}}},
        {"Keys": ["Amazon Elastic Container Service for Kubernetes"], "Metrics": {"UnblendedCost": {"Amount": "-2.4"}}}]}]
    monkeypatch.setattr(billing, "aws_json", lambda *a, **k: {"ResultsByTime": rows})
    day = billing.daily_cost(date(2026, 12, 16))[date(2026, 12, 15)]
    assert day == pytest.approx({"other": 0.0085, "ec2": 2.0, "eks": -2.4})  # sub-cent services are not dropped
