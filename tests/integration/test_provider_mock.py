from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from mjepa import cli
from mjepa.config import load_config
from mjepa.exceptions import ConfigError
from mjepa.provenance import canonical_json_sha256
from mjepa.providers import (
    DEFAULT_BASE_URL,
    ROUTE_SPECS,
    HttpResponse,
    LoopbackHttpTransport,
    ProviderEntitlementError,
    ProviderLimits,
    ProviderQuotaError,
    ProviderQuotaTracker,
    ProviderResponseError,
    ProviderRetryExhaustedError,
    ProviderRightsError,
    RequestPlan,
    RetryPolicy,
    RightsPolicy,
    SyntheticProvider,
    ThetaV3Provider,
    build_pilot_plan,
    build_theta_v3_plan,
    create_provider,
    execute_with_retries,
    parse_theta_v3_csv,
    summarize_raw_batch,
)
from mjepa.types import LoadedConfig
from tests.conftest import REPO_ROOT

FIXTURES = REPO_ROOT / "tests" / "fixtures"


class MockTransport:
    def __init__(self, responses: list[HttpResponse | BaseException]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def request(
        self,
        method: str,
        url: str,
        *,
        timeout_seconds: float,
        max_bytes: int,
    ) -> HttpResponse:
        self.calls.append(
            {
                "method": method,
                "url": url,
                "timeout_seconds": timeout_seconds,
                "max_bytes": max_bytes,
            }
        )
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _approved_config(tmp_path: Path) -> LoadedConfig:
    raw = json.loads((REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8"))
    raw["limits"]["allow_real_data"] = True
    data_dir = tmp_path / "data"
    artifact_dir = tmp_path / "artifacts"
    return LoadedConfig(
        path=REPO_ROOT / "configs" / "v1.json",
        root=tmp_path,
        raw=copy.deepcopy(raw),
        sha256=canonical_json_sha256(raw),
        data_dir=data_dir,
        artifact_dir=artifact_dir,
    )


def _approved_policy(now: datetime | None = None) -> RightsPolicy:
    manifest = json.loads(
        (FIXTURES / "rights_approved_example.json").read_text(encoding="utf-8")
    )
    return RightsPolicy.from_dict(manifest, now=lambda: now or datetime(2026, 12, 28, tzinfo=UTC))


def _plan_for(capability: str) -> RequestPlan:
    spec = ROUTE_SPECS[capability]
    kwargs: dict[str, object] = {"capability": capability, "symbol": "TESTA"}
    if spec.allows_date:
        kwargs["date"] = "2024-01-02"
    if spec.allows_expiration:
        kwargs["expiration"] = "2024-01-05"
    if "interval" in spec.allowed_params:
        kwargs["interval"] = "5m"
    return build_theta_v3_plan(**kwargs)  # type: ignore[arg-type]


def test_provider_factory_defaults_to_synthetic_and_fetches_deterministically() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    provider = create_provider(config=config)
    assert isinstance(provider, SyntheticProvider)
    assert provider.synthetic is True
    report = provider.capabilities()
    assert report.synthetic is True
    assert report.rights_status == "SYNTHETIC_LOCAL"
    assert report.blocked_reason is None
    assert set(report.capabilities) == set(ROUTE_SPECS)
    assert all(entry.status == "available" for entry in report.capabilities.values())

    plan = provider.plan(
        "option_quote_history",
        asset="SYN_A",
        date="2024-01-02",
        expiration="2024-01-05",
        interval="5m",
    )
    assert plan.synthetic is True
    assert plan.provider == "synthetic"
    assert plan.url.startswith("synthetic://fixture/option_quote_history")
    batch = provider.fetch(plan)
    assert batch.synthetic is True
    assert batch.rights_scope_id == "synthetic-local"
    assert batch.row_count == 1
    assert batch.rows[0]["symbol"] == "SYN_A"
    assert batch.fields == ROUTE_SPECS["option_quote_history"].csv_fields
    assert batch.byte_count > 0
    assert provider.fetch(plan).rows == batch.rows
    with pytest.raises(ConfigError, match="real symbols"):
        provider.plan("option_quote_history", asset="SPY", date="2024-01-02")
    with pytest.raises(ConfigError, match="unsupported synthetic capability"):
        provider.plan("nope")
    with pytest.raises(ConfigError):
        provider.plan("option_quote_history", asset="SYN_A", date="bad-date")


def test_theta_v3_plan_urls_hash_bounds_and_secret_rejection() -> None:
    for capability in ROUTE_SPECS:
        plan = _plan_for(capability)
        assert plan.provider == "theta_v3"
        assert plan.method == "GET"
        assert plan.url.startswith(DEFAULT_BASE_URL + ROUTE_SPECS[capability].endpoint)
        assert plan.url.count("?") <= 1
        assert len(plan.request_hash) == 64
        assert plan.dry_run is True
        assert plan.requires_approval is True
        assert plan.params["symbol"] == "TESTA"
        assert "secret" not in plan.to_dict()

    plan_a = build_theta_v3_plan(
        capability="option_greeks_first_order",
        symbol="TESTA",
        date="2024-01-02",
        expiration="2024-01-05",
        interval="5m",
    )
    plan_b = build_theta_v3_plan(
        capability="option_greeks_first_order",
        symbol="testa",
        date="20240102",
        expiration="20240105",
        interval="5m",
    )
    assert plan_a.url == plan_b.url
    assert plan_a.request_hash == plan_b.request_hash
    assert "date=20240102" in plan_a.url
    assert "expiration=20240105" in plan_a.url
    assert "interval=5m" in plan_a.url

    with pytest.raises(ConfigError, match="loopback"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2024-01-02",
            expiration="2024-01-05",
            base_url="http://example.com:25503",
        )
    with pytest.raises(ConfigError, match="loopback"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2024-01-02",
            expiration="2024-01-05",
            base_url="http://user:pass@127.0.0.1:25503",
        )
    with pytest.raises(ConfigError, match="secret-like"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2024-01-02",
            expiration="2024-01-05",
            extra_params={"api_key": "do-not-log"},
        )
    with pytest.raises(ConfigError, match="interval"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2024-01-02",
            expiration="2024-01-05",
            interval="7m",
        )
    with pytest.raises(ConfigError, match="outside bounds"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2023-12-31",
            expiration="2024-01-05",
        )
    with pytest.raises(ConfigError, match="expiration must not precede"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2024-01-05",
            expiration="2024-01-04",
        )
    with pytest.raises(ConfigError, match="wildcard"):
        build_theta_v3_plan(
            capability="option_quote_history",
            symbol="TESTA",
            date="2024-01-02",
            expiration="*",
            interval="1s",
        )
    with pytest.raises(ConfigError, match="unsupported parameter"):
        build_theta_v3_plan(
            capability="stock_ohlc",
            symbol="TESTA",
            date="2024-01-02",
            expiration="2024-01-05",
        )


def test_csv_parser_strictness_with_fabricated_fixtures() -> None:
    quote_bytes = (FIXTURES / "theta_v3_mock_option_quote.csv").read_bytes()
    rows = parse_theta_v3_csv(
        "option_quote_history",
        quote_bytes,
        headers={"Content-Type": "text/csv", "X-Theta-Terminal-Version": "v3.0.0"},
    )
    assert len(rows) == 2
    assert rows[0]["symbol"] == "TESTA"
    assert rows[0]["bid"] == pytest.approx(1.0)
    assert rows[0]["bid_size"] == 10
    assert rows[1]["right"] == "PUT"

    greeks_rows = parse_theta_v3_csv(
        "option_greeks_first_order",
        (FIXTURES / "theta_v3_mock_greeks.csv").read_text(encoding="utf-8"),
        headers={"content-type": "text/csv; charset=utf-8"},
    )
    assert greeks_rows[0]["delta"] == pytest.approx(0.52)
    assert greeks_rows[1]["right"] == "PUT"

    with pytest.raises(ProviderResponseError, match="content-type"):
        parse_theta_v3_csv(
            "option_quote_history",
            quote_bytes,
            headers={"Content-Type": "application/json"},
        )
    with pytest.raises(ProviderResponseError, match="unsupported Theta Terminal version"):
        parse_theta_v3_csv(
            "option_quote_history",
            quote_bytes,
            headers={"Content-Type": "text/csv", "X-Theta-Terminal-Version": "v2"},
        )
    with pytest.raises(ProviderResponseError, match="missing header"):
        parse_theta_v3_csv("option_quote_history", b"")
    header = ROUTE_SPECS["option_quote_history"].csv_fields
    with pytest.raises(ProviderResponseError, match="header mismatch"):
        parse_theta_v3_csv("option_quote_history", ",".join(reversed(header)) + "\n")
    with pytest.raises(ProviderResponseError, match="column count"):
        parse_theta_v3_csv("option_quote_history", ",".join(header) + "\nr1,r2\n")
    bad_row = (
        ",".join(header)
        + "\nTESTA,2024-01-05,100.000,CALL,2024-01-02T09:35:00,10,1,NaN,0,12,2,1.1,0\n"
    )
    with pytest.raises(ProviderResponseError, match="invalid number"):
        parse_theta_v3_csv("option_quote_history", bad_row)
    bad_ts = (
        ",".join(header)
        + "\nTESTA,2024-01-05,100.000,CALL,not-a-time,10,1,1.0,0,12,2,1.1,0\n"
    )
    with pytest.raises(ProviderResponseError, match="invalid timestamp"):
        parse_theta_v3_csv("option_quote_history", bad_ts)
    bad_right = (
        ",".join(header)
        + "\nTESTA,2024-01-05,100.000,STRADDLE,2024-01-02T09:35:00,10,1,1.0,0,12,2,1.1,0\n"
    )
    with pytest.raises(ProviderResponseError, match="invalid right"):
        parse_theta_v3_csv("option_quote_history", bad_right)
    with pytest.raises(ProviderQuotaError, match="max_response_bytes"):
        parse_theta_v3_csv(
            "option_quote_history",
            quote_bytes,
            headers={"Content-Type": "text/csv"},
            max_bytes=10,
        )

    ohlc_header = ROUTE_SPECS["stock_ohlc"].csv_fields
    bad_ohlc = ",".join(ohlc_header) + "\n2024-01-02T09:30:00,10,9,11,10,100,1,10\n"
    with pytest.raises(ProviderResponseError, match="high < low"):
        parse_theta_v3_csv("stock_ohlc", bad_ohlc)


def test_retry_policy_429_and_quota_caps() -> None:
    plan = _plan_for("option_quote_history")
    policy = RetryPolicy(max_retries=2, backoff_seconds=(1.0, 2.0, 4.0))
    body = (FIXTURES / "theta_v3_mock_option_quote.csv").read_bytes()
    ok = HttpResponse(status_code=200, body=body, headers={"Content-Type": "text/csv"})

    sleeps: list[float] = []
    transport = MockTransport(
        [
            HttpResponse(status_code=503, body=b"", headers={}),
            HttpResponse(status_code=500, body=b"", headers={}),
            ok,
        ]
    )
    quota = ProviderQuotaTracker(ProviderLimits(max_requests=10))
    response = execute_with_retries(
        plan,
        transport,
        policy=policy,
        quota=quota,
        sleep=sleeps.append,
        jitter_seconds=0.0,
    )
    assert response.status_code == 200
    assert len(transport.calls) == 3
    assert quota.requests_made == 3
    assert sleeps == [1.0, 2.0]

    exhaust_sleeps: list[float] = []
    transport2 = MockTransport(
        [HttpResponse(status_code=503, body=b"", headers={}) for _ in range(3)]
    )
    with pytest.raises(ProviderRetryExhaustedError):
        execute_with_retries(
            plan,
            transport2,
            policy=RetryPolicy(max_retries=1, backoff_seconds=(1.0, 2.0, 4.0)),
            quota=ProviderQuotaTracker(ProviderLimits(max_requests=10)),
            sleep=exhaust_sleeps.append,
            jitter_seconds=0.0,
        )
    assert len(transport2.calls) == 2
    assert exhaust_sleeps == [1.0]

    entitlement_transport = MockTransport(
        [HttpResponse(status_code=403, body=b"denied", headers={})]
    )
    with pytest.raises(ProviderEntitlementError):
        execute_with_retries(
            plan,
            entitlement_transport,
            policy=policy,
            quota=ProviderQuotaTracker(ProviderLimits(max_requests=10)),
            sleep=sleeps.append,
            jitter_seconds=0.0,
        )
    assert len(entitlement_transport.calls) == 1

    retry_after_sleeps: list[float] = []
    retry_after_transport = MockTransport(
        [
            HttpResponse(status_code=429, body=b"", headers={"Retry-After": "5"}),
            ok,
        ]
    )
    execute_with_retries(
        plan,
        retry_after_transport,
        policy=RetryPolicy(max_retries=1, backoff_seconds=(1.0, 2.0, 4.0)),
        quota=ProviderQuotaTracker(ProviderLimits(max_requests=10)),
        sleep=retry_after_sleeps.append,
        jitter_seconds=0.0,
    )
    assert retry_after_sleeps == [5.0]

    with pytest.raises(ProviderQuotaError, match="request cap"):
        execute_with_retries(
            plan,
            MockTransport([ok]),
            policy=policy,
            quota=ProviderQuotaTracker(ProviderLimits(max_requests=0)),
            sleep=sleeps.append,
            jitter_seconds=0.0,
        )

    with pytest.raises(ProviderQuotaError, match="max_response_bytes"):
        execute_with_retries(
            plan,
            MockTransport([ok]),
            policy=policy,
            quota=ProviderQuotaTracker(ProviderLimits(max_response_bytes=5)),
            sleep=sleeps.append,
            jitter_seconds=0.0,
        )

    times = [0.0]

    def monotonic() -> float:
        return times[0]

    timed_quota = ProviderQuotaTracker(
        ProviderLimits(max_total_seconds=1.0), monotonic=monotonic
    )
    times[0] = 2.0
    with pytest.raises(ProviderQuotaError, match="time quota"):
        timed_quota.before_request()


def test_approved_mock_execution_returns_raw_batch_without_network(tmp_path: Path) -> None:
    config = _approved_config(tmp_path)
    policy = _approved_policy()
    body = (FIXTURES / "theta_v3_mock_option_quote.csv").read_bytes()
    transport = MockTransport(
        [
            HttpResponse(
                status_code=200,
                body=body,
                headers={"Content-Type": "text/csv", "X-Theta-Terminal-Version": "v3.1"},
                latency_ms=12.5,
            )
        ]
    )
    provider = ThetaV3Provider(config, policy, transport=transport)
    report = provider.capabilities()
    assert report.rights_status == "APPROVED"
    assert all(entry.status == "documented_unverified" for entry in report.capabilities.values())

    plan = provider.plan(
        "option_quote_history",
        asset="TESTA",
        date="2024-01-02",
        expiration="2024-01-05",
        interval="5m",
        dry_run=False,
    )
    batch = provider.fetch(plan, approval_reference="mock-approval-001")
    assert batch.provider == "theta_v3"
    assert batch.synthetic is False
    assert batch.row_count == 2
    assert batch.rights_scope_id == "mock-theta-v3-approved"
    assert batch.latency_ms == 12.5
    assert len(transport.calls) == 1
    assert transport.calls[0]["method"] == "GET"
    summary = summarize_raw_batch(batch)
    assert summary["row_count"] == 2
    assert summary["quote_metrics"]["valid_quotes"] == 2
    assert "bid" not in summary
    assert summary["bytes" if "bytes" in summary else "byte_count"] == batch.byte_count

    with pytest.raises(ProviderRightsError, match="approval reference"):
        provider.fetch(plan, approval_reference="wrong-reference")
    with pytest.raises(ProviderRightsError, match="approval reference"):
        provider.fetch(plan, approval_reference=None)

    # Wrong rights scope in a tampered plan is rejected before transport.
    tampered = RequestPlan(
        provider=plan.provider,
        provider_version=plan.provider_version,
        capability=plan.capability,
        method=plan.method,
        endpoint=plan.endpoint,
        url=plan.url,
        params=plan.params,
        request_hash=plan.request_hash,
        rights_scope_id="other-scope",
        synthetic=False,
        dry_run=False,
        requires_approval=True,
    )
    with pytest.raises(ProviderRightsError, match="rights_scope_id"):
        provider.fetch(tampered, approval_reference="mock-approval-001")


def test_forbidden_real_path_blocks_before_transport_with_default_config(
    capsys, monkeypatch
) -> None:
    def should_not_be_called(self, *args, **kwargs):
        raise AssertionError("network transport must not be called on blocked path")

    monkeypatch.setattr(LoopbackHttpTransport, "request", should_not_be_called)
    config = str(REPO_ROOT / "configs" / "v1.json")
    assert (
        cli.main(
            [
                "providers",
                "probe",
                "--config",
                config,
                "--provider",
                "theta_v3",
                "--execute",
                "--approval-ref",
                "unapproved-reference",
            ]
        )
        == 3
    )
    assert "error" in capsys.readouterr().err

    assert (
        cli.main(
            [
                "providers",
                "probe",
                "--config",
                config,
                "--provider",
                "theta_v3",
                "--execute",
            ]
        )
        == 3
    )
    capsys.readouterr()

    exit_code = cli.main(
        [
            "providers",
            "probe",
            "--config",
            config,
            "--provider",
            "theta_v3",
            "--dry-run",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["rights_status"] == "BLOCKED_REAL_DATA"
    assert payload["blocked_reason"] == "BLOCKED_REAL_DATA"
    assert payload["plans"][0]["url"].startswith(DEFAULT_BASE_URL + "/v3/")
    assert payload["plans"][0]["dry_run"] is True

    assert (
        cli.main(
            [
                "providers",
                "capabilities",
                "--config",
                config,
                "--provider",
                "theta_v3",
            ]
        )
        == 0
    )
    capabilities_payload = json.loads(capsys.readouterr().out)
    assert capabilities_payload["status"] == "ok"
    assert capabilities_payload["synthetic"] is False
    assert capabilities_payload["rights_status"] == "BLOCKED_REAL_DATA"
    assert all(
        entry["status"] == "blocked"
        for entry in capabilities_payload["capabilities"].values()
    )


def test_cli_synthetic_capabilities_and_probe_dry_run_and_execute(tmp_config: Path, capsys) -> None:
    assert (
        cli.main(
            [
                "providers",
                "capabilities",
                "--config",
                str(tmp_config),
                "--provider",
                "synthetic",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok"
    assert report["provider"] == "synthetic"
    assert report["synthetic"] is True
    assert report["rights_status"] == "SYNTHETIC_LOCAL"

    assert (
        cli.main(
            [
                "providers",
                "probe",
                "--config",
                str(tmp_config),
                "--provider",
                "synthetic",
                "--dry-run",
            ]
        )
        == 0
    )
    planned = json.loads(capsys.readouterr().out)
    assert planned["dry_run"] is True
    assert planned["synthetic"] is True
    assert planned["plans"][0]["provider"] == "synthetic"

    assert (
        cli.main(
            [
                "providers",
                "probe",
                "--config",
                str(tmp_config),
                "--provider",
                "synthetic",
                "--execute",
                "--approval-ref",
                "synthetic-local",
            ]
        )
        == 0
    )
    executed = json.loads(capsys.readouterr().out)
    assert executed["status"] == "executed"
    assert executed["sanitized"] is True
    assert executed["summary"]["row_count"] == 1
    assert executed["persisted"] is True
    assert Path(executed["manifest_path"]).is_file()
    assert "SYN_A" not in json.dumps(executed["summary"])


def test_pilot_plan_two_stages_and_caps() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    provider = ThetaV3Provider(config, RightsPolicy())
    dates = [f"2024-01-{day:02d}" for day in range(2, 9)]
    plan = build_pilot_plan(
        provider,
        "option_quote_history",
        asset="TESTA",
        dates=dates,
        expiration="2024-02-16",
        interval="5m",
    )
    assert plan.estimated_requests == 7
    assert set(plan.stages) == {"week1", "pilot20"}
    assert len(plan.stages["week1"]) == 5
    assert len(plan.stages["pilot20"]) == 2
    assert plan.requires_approval is True
    assert plan.automatic_download is False
    assert plan.to_dict()["automatic_download"] is False
    with pytest.raises(ConfigError, match="cannot exceed"):
        build_pilot_plan(
            provider,
            "option_quote_history",
            asset="TESTA",
            dates=[
                f"2024-0{1 + index // 28}-{(index % 28) + 1:02d}"
                for index in range(21)
            ],
        )
    with pytest.raises(ConfigError, match="unique"):
        build_pilot_plan(
            provider,
            "option_quote_history",
            asset="TESTA",
            dates=["2024-01-02", "2024-01-02"],
        )
