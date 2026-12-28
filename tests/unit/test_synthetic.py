from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from mjepa.config import load_config
from mjepa.exceptions import BudgetError, ValidationError
from mjepa.provenance import sha256_file
from mjepa.synthetic import (
    _events_rows,
    _generate_bars_for_asset,
    _session_schedule,
    black_scholes,
    bs_price,
    generate_synthetic_fixture,
)
from mjepa.types import SYNTHETIC_ASSETS
from tests.conftest import write_config_with_mutation


def test_black_scholes_matches_documented_golden_values() -> None:
    golden_path = Path(__file__).resolve().parents[1] / "fixtures" / "golden_black_scholes.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    inputs = golden["inputs"]
    tolerance = float(golden["tolerance"])
    call = black_scholes(
        inputs["spot"],
        inputs["strike"],
        inputs["tte_years"],
        inputs["rate"],
        inputs["dividend_yield"],
        inputs["vol"],
        "C",
    )
    put = black_scholes(
        inputs["spot"],
        inputs["strike"],
        inputs["tte_years"],
        inputs["rate"],
        inputs["dividend_yield"],
        inputs["vol"],
        "P",
    )
    for key, expected in golden["call"].items():
        assert call[key] == pytest.approx(expected, abs=tolerance), key
    for key, expected in golden["put"].items():
        assert put[key] == pytest.approx(expected, abs=tolerance), key
    # Put-call parity with zero rates and dividends
    assert bs_price(100.0, 100.0, 1.0, 0.0, 0.0, 0.2, "C") - bs_price(
        100.0, 100.0, 1.0, 0.0, 0.0, 0.2, "P"
    ) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        black_scholes(100.0, 100.0, 0.0, 0.0, 0.0, 0.2, "C")
    with pytest.raises(ValueError):
        black_scholes(100.0, 100.0, 1.0, 0.0, 0.0, 0.0, "C")
    with pytest.raises(ValueError):
        black_scholes(100.0, 100.0, 1.0, 0.0, 0.0, 0.2, "X")


def test_synthetic_smoke_golden_fixture(tmp_path: Path) -> None:
    golden_path = Path(__file__).resolve().parents[1] / "fixtures" / "golden_synthetic_smoke.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    result = _generate(
        tmp_path / "golden",
        sessions=int(golden["sessions"]),
        seed=int(golden["seed"]),
        mode=golden["mode"],
    )
    assert result.content_sha256 == golden["content_sha256"]
    assert result.manifest_sha256 == golden["manifest_sha256"]
    assert result.file_hashes == golden["file_hashes"]
    assert result.row_counts == golden["row_counts"]


def _generate(tmp_path: Path, **kwargs):
    config_path = write_config_with_mutation(tmp_path / "case", lambda c: None)
    config = load_config(config_path)
    return generate_synthetic_fixture(config, **kwargs)


def test_generate_synthetic_manifest_and_reproducibility(tmp_path: Path) -> None:
    first = _generate(tmp_path / "a", sessions=1, seed=42, mode="signal")
    second = _generate(tmp_path / "b", sessions=1, seed=42, mode="signal")
    assert first.content_sha256 == second.content_sha256
    assert first.manifest_sha256 == second.manifest_sha256
    assert first.file_hashes == second.file_hashes
    assert first.manifest_path.is_file()
    manifest = json.loads(first.manifest_path.read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True
    assert manifest["real_data_used"] is False
    assert manifest["rights_scope_id"] == "synthetic-local"
    assert manifest["assets"] == list(SYNTHETIC_ASSETS)
    assert manifest["seed"] == 42
    assert manifest["mode"] == "signal"
    assert manifest["sessions"] == 1
    assert manifest["content_sha256"] == first.content_sha256
    assert manifest["row_counts"] == first.row_counts
    assert set(manifest["files"]) == {
        "underlying_bars.jsonl",
        "option_quotes.jsonl",
        "leakage_sentinel.jsonl",
        "events.jsonl",
    }
    assert first.row_counts["underlying_bars.jsonl"] == 3 * 78
    assert first.row_counts["option_quotes.jsonl"] > 0
    assert first.row_counts["leakage_sentinel.jsonl"] > 0
    for name, entry in manifest["files"].items():
        path = first.output_dir / name
        assert path.is_file()
        assert entry["sha256"] == first.file_hashes[name] == sha256_file(path)
        assert entry["rows"] == first.row_counts[name]
        assert entry["bytes"] == path.stat().st_size

    other = _generate(tmp_path / "c", sessions=1, seed=43, mode="signal")
    assert other.content_sha256 != first.content_sha256
    null_result = _generate(tmp_path / "d", sessions=1, seed=42, mode="null")
    assert null_result.content_sha256 != first.content_sha256


def test_fixture_rows_masks_staleness_and_point_in_time(tmp_path: Path) -> None:
    result = _generate(tmp_path / "fixture", sessions=2, seed=42, mode="signal")
    output = result.output_dir
    real_symbols = ("SPY", "QQQ", "NVDA", "MSFT", "TSLA")
    for name in (
        "underlying_bars.jsonl",
        "option_quotes.jsonl",
        "leakage_sentinel.jsonl",
        "events.jsonl",
        "manifest.json",
    ):
        text = (output / name).read_text(encoding="utf-8")
        for symbol in real_symbols:
            assert symbol not in text

    bars = [
        json.loads(line)
        for line in (output / "underlying_bars.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(bars) == 2 * 3 * 78
    for bar in bars:
        assert bar["asset_id"] in SYNTHETIC_ASSETS
        assert bar["synthetic"] is True
        assert bar["available_ts"] <= bar["event_ts"]
        assert bar["low"] <= bar["open"] <= bar["high"]
        assert bar["low"] <= bar["close"] <= bar["high"]
        assert "leakage_sentinel" not in bar
        assert "future_return" not in bar

    quotes = [
        json.loads(line)
        for line in (output / "option_quotes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    flags_seen: set[str] = set()
    for quote in quotes:
        assert quote["asset_id"] in SYNTHETIC_ASSETS
        assert quote["synthetic"] is True
        assert quote["available_ts"] <= quote["event_ts"]
        assert quote["event_ts"] == quote["available_ts"]
        if quote["quote_ts"] is not None:
            assert quote["quote_ts"] <= quote["event_ts"]
        if quote["oi_available_ts"] is not None:
            assert quote["oi_available_ts"] <= quote["event_ts"]
        flags_seen.update(quote["quality_flags"])
        if "missing_quote" in quote["quality_flags"]:
            assert quote["bid"] is None and quote["ask"] is None
            assert quote["mask"]["quote"] is False
        if "crossed_quote" in quote["quality_flags"]:
            assert quote["bid"] is not None and quote["ask"] is not None
            assert quote["ask"] < quote["bid"]
            assert quote["mask"]["quote"] is False
        if "stale_quote" in quote["quality_flags"]:
            assert quote["quote_age_seconds"] is not None and quote["quote_age_seconds"] > 300
            assert quote["mask"]["quote"] is False
        if "age_unknown" in quote["quality_flags"]:
            assert quote["quote_age_seconds"] is None and quote["quote_ts"] is None
        if quote["mask"]["quote"]:
            assert quote["quote_age_seconds"] is not None
            assert quote["quote_age_seconds"] <= 300
            assert quote["ask"] >= quote["bid"] >= 0
    assert {"missing_quote", "crossed_quote", "stale_quote", "age_unknown"} <= flags_seen

    sentinels = [
        json.loads(line)
        for line in (output / "leakage_sentinel.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sentinels
    for sentinel in sentinels:
        assert sentinel["leakage_sentinel"] is True
        assert sentinel["available_ts"] > sentinel["decision_ts"]
        assert sentinel["future_ts"] == sentinel["available_ts"]
        assert math.isfinite(sentinel["value"])


def test_option_contracts_repeat_with_fixed_strikes_and_expiries(tmp_path: Path) -> None:
    result = _generate(tmp_path / "contracts", sessions=3, seed=42, mode="signal")
    quotes = [
        json.loads(line)
        for line in (result.output_dir / "option_quotes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    counts: dict[str, int] = {}
    sessions_by_contract: dict[str, set[str]] = {}
    strikes_by_contract: dict[str, set[int]] = {}
    expiries_by_contract: dict[str, set[str]] = {}
    for quote in quotes:
        contract_id = quote["instrument_id"]
        counts[contract_id] = counts.get(contract_id, 0) + 1
        sessions_by_contract.setdefault(contract_id, set()).add(quote["session_date"])
        strikes_by_contract.setdefault(contract_id, set()).add(quote["strike_mills"])
        expiries_by_contract.setdefault(contract_id, set()).add(quote["expiry"])
    assert counts
    assert all(len(strikes) == 1 for strikes in strikes_by_contract.values())
    assert all(len(expiries) == 1 for expiries in expiries_by_contract.values())
    assert max(counts.values()) > 100
    assert any(len(session_set) > 1 for session_set in sessions_by_contract.values())
    # Each active listing keeps the same fixed strike set across observations.
    strikes_by_listing: dict[tuple[str, str, str], set[int]] = {}
    for quote in quotes:
        key = (quote["asset_id"], quote["expiry"], quote["right"])
        strikes_by_listing.setdefault(key, set()).add(quote["strike_mills"])
    assert strikes_by_listing
    assert all(len(strikes) == 5 for strikes in strikes_by_listing.values())


def test_synthetic_generation_enforces_disk_cap_before_publish(tmp_path: Path, monkeypatch) -> None:
    config_path = write_config_with_mutation(
        tmp_path / "tiny-cap",
        lambda c: c["limits"].__setitem__("max_disk_gb_decimal", 1e-9),
    )
    config = load_config(config_path)
    with pytest.raises(BudgetError, match="disk quota"):
        generate_synthetic_fixture(config, sessions=1, seed=42, mode="signal")
    output_dir = config.data_dir / "synthetic"
    assert not (output_dir / "manifest.json").exists()
    assert not (output_dir / "option_quotes.jsonl").exists()
    if output_dir.exists():
        assert list(output_dir.iterdir()) == []

    # Existing managed data counts against the same quota, even before writing.
    existing_case = tmp_path / "existing-usage"
    existing_config_path = write_config_with_mutation(
        existing_case,
        lambda c: c["limits"].__setitem__("max_disk_gb_decimal", 10_000 / 1_000_000_000),
    )
    existing_config = load_config(existing_config_path)
    existing_config.data_dir.mkdir(parents=True, exist_ok=True)
    (existing_config.data_dir / "existing.bin").write_bytes(b"x" * 20_000)
    with pytest.raises(BudgetError, match="disk quota"):
        generate_synthetic_fixture(existing_config, sessions=1, seed=42, mode="signal")
    assert not (existing_config.data_dir / "synthetic" / "manifest.json").exists()

    # Free-space failure also fails closed before creating output files.
    free_case = tmp_path / "free-space"
    free_config_path = write_config_with_mutation(
        free_case,
        lambda c: c["limits"].__setitem__("max_disk_gb_decimal", 1.0),
    )
    free_config = load_config(free_config_path)

    class TinyUsage:
        total = 1_000_000_000
        used = 1_000_000_000
        free = 0

    monkeypatch.setattr("mjepa.synthetic.shutil.disk_usage", lambda path: TinyUsage())
    with pytest.raises(BudgetError, match="free disk space"):
        generate_synthetic_fixture(free_config, sessions=1, seed=42, mode="signal")
    assert not (free_config.data_dir / "synthetic" / "manifest.json").exists()


def test_events_and_corporate_action_for_longer_generation() -> None:
    # 22 sessions includes the deterministic SYN_B split at session index 20.
    schedule = _session_schedule(22)
    events = list(_events_rows(schedule, "null", 42))
    assert len(events) == 1
    assert events[0]["asset_id"] == "SYN_B"
    assert events[0]["action"] == "split"
    assert events[0]["split_factor"] == 2.0
    assert schedule[0]["session_date"] == "2024-01-02"
    assert schedule[20]["session_date"] == events[0]["effective_date"]


def test_calendar_schedule_handles_dst_and_early_close() -> None:
    sixty = _session_schedule(60)
    assert sixty[0]["session_date"] == "2024-01-02"
    assert sixty[0]["open_ts"] == "2024-01-02T14:30:00Z"
    # The 60-session window crosses the 2024 US DST transition.
    assert any(session["open_ts"].endswith("13:30:00Z") for session in sixty)
    early = _session_schedule(2, start_date="2024-11-27")
    assert early[0]["session_date"] == "2024-11-27"
    assert early[1]["session_date"] == "2024-11-29"
    assert early[1]["is_early_close"] is True
    assert early[1]["num_bars"] == 42


def test_signal_mode_links_pressure_to_next_return_but_null_mode_does_not() -> None:
    schedule = [
        {
            "session_index": 0,
            "session_date": "2024-01-02",
            "session_date_obj": date(2024, 1, 2),
            "open_dt": datetime(2024, 1, 2, 14, 30, tzinfo=UTC),
            "close_dt": None,
            "num_bars": 78,
            "is_early_close": False,
        }
    ]
    for index in range(1, 12):
        schedule.append(
            {
                "session_index": index,
                "session_date": f"2024-01-{index + 2:02d}",
                "session_date_obj": date(2024, 1, index + 2),
                "open_dt": datetime(2024, 1, index + 2, 14, 30, tzinfo=UTC),
                "close_dt": None,
                "num_bars": 78,
                "is_early_close": False,
            }
        )
    signal_bars = _generate_bars_for_asset(
        asset_id="SYN_A",
        asset_index=0,
        schedule=schedule,
        mode="signal",
        seed=42,
        rng=np.random.default_rng(42),
    )
    null_bars = _generate_bars_for_asset(
        asset_id="SYN_A",
        asset_index=0,
        schedule=schedule,
        mode="null",
        seed=42,
        rng=np.random.default_rng(42),
    )

    def correlation(bars):
        pressures = np.array([bar["vol_pressure"] for bar in bars[:-1]])
        next_returns = np.array(
            [
                math.log(bars[index + 1]["close"] / bars[index]["close"])
                for index in range(len(bars) - 1)
            ]
        )
        return float(np.corrcoef(pressures, next_returns**2)[0, 1])

    assert correlation(signal_bars) > 0.15
    assert abs(correlation(null_bars)) < 0.12


@pytest.mark.parametrize("sessions", [0, 161, -1, True])
def test_invalid_sessions_rejected(tmp_path: Path, sessions) -> None:
    config_path = write_config_with_mutation(tmp_path, lambda c: None)
    config = load_config(config_path)
    with pytest.raises(ValidationError):
        generate_synthetic_fixture(config, sessions=sessions, seed=42, mode="signal")


def test_invalid_seed_and_mode_rejected(tmp_path: Path) -> None:
    config_path = write_config_with_mutation(tmp_path, lambda c: None)
    config = load_config(config_path)
    with pytest.raises(ValidationError):
        generate_synthetic_fixture(config, sessions=1, seed=-1, mode="signal")
    with pytest.raises(ValidationError):
        generate_synthetic_fixture(config, sessions=1, seed=42, mode="bad")  # type: ignore[arg-type]
