from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from mjepa.api import ResearchAPI, api_check, create_server
from mjepa.config import load_config
from mjepa.exceptions import ConfigError
from mjepa.studio import build_studio_report
from tests.conftest import REPO_ROOT


def _forecast_payload(**mutations: object) -> dict:
    payload = json.loads(
        (REPO_ROOT / "contracts" / "forecast.example.json").read_text(
            encoding="utf-8"
        )
    )
    payload.update(mutations)
    return payload


def _make_config(tmp_config: Path):
    config = load_config(tmp_config)
    shutil.copytree(REPO_ROOT / "contracts", config.root / "contracts")
    return config


def _write_forecast(config, payload: dict) -> Path:
    directory = config.artifact_dir / "forecasts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{payload['forecast_id']}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_api_check_contract_routes_and_local_only(tmp_config: Path) -> None:
    config = _make_config(tmp_config)
    report = api_check(config, synthetic=True)
    assert report["status"] == "ok"
    assert report["synthetic"] is True
    assert report["local_only"] is True
    assert report["default_bind"] == "127.0.0.1"
    assert report["forecast_contract_valid"] is True
    assert report["rights_denied_default"] is True
    assert report["credentials_exposed"] is False
    assert report["no_future_actuals"] is True
    assert "GET /v1/health" in report["routes"]
    assert "POST /v1/forecast-batch" in report["routes"]
    with pytest.raises(ConfigError, match="localhost"):
        create_server(config, host="0.0.0.0", port=0, synthetic=True)


def test_research_api_serving_errors_rights_and_batch(tmp_config: Path) -> None:
    config = _make_config(tmp_config)
    _write_forecast(config, _forecast_payload())
    _write_forecast(
        config,
        _forecast_payload(
            forecast_id="real-unapproved-001",
            model_id="real-model",
            synthetic=False,
            rights_scope_id="theta_v3-unapproved",
        ),
    )
    api = ResearchAPI(config, synthetic=True)
    status, health = api.health()
    assert int(status) == 200
    assert health["model_ready"] is True
    assert health["credentials_exposed"] is False
    assert health["rights_default"] == "denied_real_without_approved_manifest"
    assert "synthetic-example-001" not in json.dumps(health)

    status, models = api.models()
    assert int(status) == 200
    model_ids = [item["model_id"] for item in models["models"]]
    assert model_ids == ["toy-model-not-trained"]

    status, response = api.forecast(
        asset_id="SYN_A",
        as_of="2025-01-06T16:00:00Z",
        horizon_steps="6",
        model_id="toy-model-not-trained",
    )
    assert int(status) == 200
    assert response["forecast"]["forecast_id"] == "synthetic-example-001"
    assert response["latest"] is False
    assert "future_actual" not in response["forecast"]
    assert len(response["artifact_sha256"]) == 64

    status, missing = api.forecast(
        asset_id="SYN_A",
        as_of="2025-01-06T16:05:00Z",
        horizon_steps="6",
        model_id="toy-model-not-trained",
    )
    assert int(status) == 404
    assert missing["code"] == "not_found"
    assert missing["schema_version"] == "1.0"
    assert missing["request_id"]

    status, bad = api.forecast(asset_id="", as_of="", horizon_steps=None, model_id=None)
    assert int(status) == 400
    assert bad["code"] == "invalid_request"

    status, latest = api.forecast(
        asset_id="SYN_A",
        as_of="2025-01-06T16:05:00Z",
        horizon_steps="6",
        model_id="toy-model-not-trained",
        latest=True,
    )
    assert int(status) == 200
    assert latest["latest"] is True
    assert latest["cutoff"] == "2025-01-06T16:00:00Z"

    # Unapproved real-scope record is skipped even if query matches.
    status, skipped = api.forecast(
        asset_id="SYN_A",
        as_of="2025-01-06T16:00:00Z",
        horizon_steps="6",
        model_id="real-model",
    )
    assert int(status) == 404

    status, batch = api.forecast_batch(
        {
            "idempotency_key": "batch-1",
            "queries": [
                {
                    "asset_id": "SYN_A",
                    "as_of": "2025-01-06T16:00:00Z",
                    "horizon_steps": 6,
                    "model_id": "toy-model-not-trained",
                },
                {
                    "asset_id": "SYN_A",
                    "as_of": "2025-01-06T16:05:00Z",
                    "horizon_steps": 6,
                    "model_id": "toy-model-not-trained",
                },
            ],
        }
    )
    assert int(status) == 200
    assert [item["status"] for item in batch["results"]] == [200, 404]
    assert batch["idempotency_key"] == "batch-1"
    status, too_many = api.forecast_batch(
        {"queries": [{"asset_id": "SYN_A", "as_of": "x"}] * 101}
    )
    assert int(status) == 429
    assert too_many["code"] == "batch_limit"


def test_local_http_server_routes_and_decisions_disabled(tmp_config: Path) -> None:
    config = _make_config(tmp_config)
    _write_forecast(config, _forecast_payload())
    server = create_server(config, host="127.0.0.1", port=0, synthetic=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/v1/health") as response:
            assert response.status == 200
            health = json.loads(response.read().decode("utf-8"))
            assert health["schema_version"] == "1.0"
            assert health["model_ready"] is True
        query = urllib.parse.urlencode(
            {
                "asset_id": "SYN_A",
                "as_of": "2025-01-06T16:00:00Z",
                "horizon_steps": 6,
                "model_id": "toy-model-not-trained",
            }
        )
        with urllib.request.urlopen(f"{base}/v1/forecasts?{query}") as response:
            assert response.status == 200
            payload = json.loads(response.read().decode("utf-8"))
            assert payload["forecast"]["forecast_id"] == "synthetic-example-001"
        request = urllib.request.Request(
            f"{base}/v1/forecast-batch",
            data=json.dumps(
                {"queries": [{"asset_id": "SYN_A", "as_of": "bad"}]}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 200
            batch = json.loads(response.read().decode("utf-8"))
            assert batch["results"][0]["status"] == 400
        decision_request = urllib.request.Request(
            f"{base}/v1/decisions",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(decision_request)
        assert exc_info.value.code == 403
        assert json.loads(exc_info.value.read().decode("utf-8"))["code"] == "disabled"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_studio_report_truthful_offline_artifacts(tmp_config: Path) -> None:
    config = _make_config(tmp_config)
    # Create small synthetic artifacts absent real data so report status is explicit.
    eval_dir = config.artifact_dir / "D1_baseline_synthetic"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "status": "INCONCLUSIVE",
                "scientific_pass": False,
                "metrics": [
                    {
                        "key": "B0:all",
                        "loss": 0.5,
                        "day_count": 19,
                        "coverage_q10_q90": 0.8,
                        "calibration_status": "calibrated",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    report = build_studio_report(config, synthetic=True)
    assert report["status"] == "ok"
    assert report["synthetic"] is True
    assert report["baseline_status"] == "INCONCLUSIVE"
    assert report["scientific_pass"] is False
    assert report["no_future_actuals"] is True
    assert report["metrics_rendered"] == 1
    markdown = Path(report["markdown_path"]).read_text(encoding="utf-8")
    html = Path(report["html_path"]).read_text(encoding="utf-8")
    assert "INCONCLUSIVE" in markdown
    assert "synthetic" in markdown.lower()
    assert "broker" in markdown.lower()
    assert "0.500000" in markdown
    assert "<pre>" in html
    assert Path(report["manifest_path"]).is_file()
    assert len(report["markdown_sha256"]) == 64
    assert len(report["html_sha256"]) == 64
