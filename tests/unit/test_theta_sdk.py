from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime

import pytest

from mjepa.config import load_config
from mjepa.providers.base import ProviderQuotaError, ProviderResponseError, ProviderRightsError
from mjepa.providers.rights import RightsPolicy
from mjepa.providers.theta_sdk import ThetaSdkPilotAdapter, plan_sdk_pilot


class FakeFrame:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def to_dict(self, *, orient: str) -> list[dict]:
        assert orient == "records"
        return self.rows


class FakeClient:
    def __init__(self, rows: list[dict] | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.rows = (
            rows
            if rows is not None
            else [{"timestamp": datetime(2024, 1, 2, 15, 0, tzinfo=UTC), "bid": 1.25}]
        )

    def option_history_quote(self, **kwargs):
        self.calls.append(("quote", kwargs))
        return FakeFrame(self.rows)

    def option_history_greeks_first_order(self, **kwargs):
        self.calls.append(("greeks", kwargs))
        return FakeFrame(self.rows)

    def option_history_open_interest(self, **kwargs):
        self.calls.append(("oi", kwargs))
        return FakeFrame(self.rows)


def _rights(*, approved: bool = True) -> RightsPolicy:
    return RightsPolicy.from_dict(
        {
            "schema_version": "1.0",
            "scope_id": "mock-theta",
            "provider": "theta_v3",
            "status": "APPROVED" if approved else "BLOCKED_REAL_DATA",
            "permissions": {"real_data": approved},
            "approval_reference": "mock-written-rights",
            "terms_version": None,
            "retention_action": "mock local retention",
            "expires_at": "2099-01-01T00:00:00Z",
        }
    )


def _mock_config(tmp_config):
    config = load_config(tmp_config)
    raw = dict(config.raw)
    limits = dict(raw["limits"])
    limits["allow_real_data"] = True
    raw["limits"] = limits
    return replace(config, raw=raw)


def test_plan_is_bounded_deterministic_and_offline() -> None:
    days = [date(2024, 1, 2), date(2024, 1, 3)]
    first = plan_sdk_pilot(assets=["QQQ", "SPY"], dates=days, scope_id="mock-theta")
    second = plan_sdk_pilot(
        assets=["SPY", "QQQ"], dates=list(reversed(days)), scope_id="mock-theta"
    )
    assert first == second
    assert len(first) == 12
    with pytest.raises(ProviderQuotaError):
        plan_sdk_pilot(
            assets=["SPY", "QQQ", "NVDA"],
            dates=[date(2024, 1, day) for day in range(1, 21)],
            scope_id="mock-theta",
        )
    with pytest.raises(ProviderQuotaError):
        plan_sdk_pilot(
            assets=["SPY", "QQQ", "NVDA"],
            dates=[date(2024, 1, day) for day in range(1, 21)],
            scope_id="mock-theta",
            max_requests=100,
        )


def test_fetch_blocks_before_client_without_config_rights_and_execution_approval(
    tmp_config,
) -> None:
    request = plan_sdk_pilot(
        assets=["SPY"], dates=[date(2024, 1, 2)], scope_id="mock-theta", capabilities=["quote"]
    )[0]
    client = FakeClient()
    adapter = ThetaSdkPilotAdapter(load_config(tmp_config), _rights(), client)
    with pytest.raises(ProviderRightsError, match="config is disabled"):
        adapter.fetch(request, execution_approval_reference="mock-execution")
    adapter = ThetaSdkPilotAdapter(_mock_config(tmp_config), _rights(), client)
    with pytest.raises(ProviderRightsError, match="execution approval"):
        adapter.fetch(request)
    adapter = ThetaSdkPilotAdapter(_mock_config(tmp_config), _rights(approved=False), client)
    with pytest.raises(ProviderRightsError, match="does not permit"):
        adapter.fetch(request, execution_approval_reference="mock-execution")
    assert client.calls == []


def test_mock_sdk_dispatch_and_response_guard(tmp_config) -> None:
    config = _mock_config(tmp_config)
    client = FakeClient()
    adapter = ThetaSdkPilotAdapter(config, _rights(), client)
    request = plan_sdk_pilot(
        assets=["SPY"], dates=[date(2024, 1, 2)], scope_id="mock-theta", capabilities=["quote"]
    )[0]
    result = adapter.fetch(request, execution_approval_reference="mock-execution")
    assert result["row_count"] == 1 and result["stored"] is False
    assert result["canonical"] is False
    assert client.calls[0][1]["interval"] == "5m"
    assert result["rows"][0]["timestamp"].endswith("+00:00")

    invalid = FakeClient([{"bid": float("nan")}])
    with pytest.raises(ProviderResponseError, match="non-finite"):
        ThetaSdkPilotAdapter(config, _rights(), invalid).fetch(
            request, execution_approval_reference="mock-execution"
        )


def test_mock_sdk_error_redaction_and_byte_cap(tmp_config) -> None:
    config = _mock_config(tmp_config)
    request = plan_sdk_pilot(
        assets=["SPY"],
        dates=[date(2024, 1, 2)],
        scope_id="mock-theta",
        capabilities=["quote"],
    )[0]

    class ErrorClient(FakeClient):
        def option_history_quote(self, **kwargs):
            raise RuntimeError("secret-token-and-raw-payload")

    with pytest.raises(ProviderResponseError) as error:
        ThetaSdkPilotAdapter(config, _rights(), ErrorClient()).fetch(
            request, execution_approval_reference="mock-execution"
        )
    assert "secret-token" not in str(error.value)

    with pytest.raises(ProviderQuotaError, match="response bytes"):
        ThetaSdkPilotAdapter(config, _rights(), FakeClient(), max_response_bytes=10).fetch(
            request, execution_approval_reference="mock-execution"
        )
