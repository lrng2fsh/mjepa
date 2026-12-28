from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from mjepa.config import (
    canonical_json_sha256,
    ensure_budget,
    ensure_permission,
    load_config,
    parse_json_strict,
    validate_config,
)
from mjepa.exceptions import BudgetError, ConfigError, RightsError
from tests.conftest import REPO_ROOT, write_config_with_mutation


def test_v1_config_validates_and_hash_is_stable() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    assert config.raw["mode"] == "synthetic"
    assert config.sha256 == canonical_json_sha256(config.raw)
    assert len(config.sha256) == 64
    assert config.data_dir == (REPO_ROOT / "data").resolve()
    assert config.artifact_dir == (REPO_ROOT / "artifacts").resolve()

    second = load_config(REPO_ROOT / "configs" / "v1.json")
    assert second.sha256 == config.sha256
    reordered = dict(reversed(list(config.raw.items())))
    assert canonical_json_sha256(reordered) == config.sha256


def test_strict_json_rejects_duplicates_and_nonfinite() -> None:
    base = json.loads((REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8"))
    text = json.dumps(base)
    dup_text = text.replace(
        '"spec_version": "1.0.0"',
        '"spec_version": "1.0.0", "spec_version": "1.0.0"',
    )
    with pytest.raises(ConfigError, match="duplicate JSON key"):
        parse_json_strict(dup_text)
    with pytest.raises(ConfigError, match="non-finite"):
        parse_json_strict('{"x": NaN}')
    with pytest.raises(ConfigError, match="non-finite"):
        parse_json_strict('{"x": Infinity}')


def test_unknown_fields_rejected_everywhere(config_dict_factory) -> None:
    config = config_dict_factory()
    config["unexpected"] = 1
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(config)

    config = config_dict_factory()
    config["data"]["unexpected"] = 1
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(config)

    config = config_dict_factory()
    config["model"]["unexpected"] = 1
    with pytest.raises(ConfigError, match="unknown field"):
        validate_config(config)

    config = config_dict_factory()
    del config["surface"]["patch_m"]
    with pytest.raises(ConfigError, match="missing field"):
        validate_config(config)


def test_invalid_edges_and_surface_dimensions_rejected(config_dict_factory) -> None:
    config = config_dict_factory()
    config["surface"]["moneyness_edges"][3] = config["surface"]["moneyness_edges"][2]
    with pytest.raises(ConfigError, match="strictly increasing"):
        validate_config(config)

    config = config_dict_factory()
    config["surface"]["moneyness_edges"] = config["surface"]["moneyness_edges"][:-1]
    with pytest.raises(ConfigError, match="16 bins"):
        validate_config(config)

    config = config_dict_factory()
    config["surface"]["tte_days_edges"] = [0, 1, 2]
    with pytest.raises(ConfigError, match="8 bins"):
        validate_config(config)

    config = config_dict_factory()
    config["surface"]["channels"] = config["surface"]["channels"][:-1]
    with pytest.raises(ConfigError, match="channels"):
        validate_config(config)

    config = config_dict_factory()
    config["surface"]["patch_m"] = 5
    with pytest.raises(ConfigError, match="divide|patch"):
        validate_config(config)


def test_model_dimensions_rejected(config_dict_factory) -> None:
    config = config_dict_factory()
    config["model"]["d_model"] = 64
    with pytest.raises(ConfigError):
        validate_config(config)

    config = config_dict_factory()
    config["model"]["heads"] = 3
    with pytest.raises(ConfigError, match="divisible"):
        validate_config(config)

    config = config_dict_factory()
    config["model"]["ema_start"] = 0.999
    config["model"]["ema_end"] = 0.99
    with pytest.raises(ConfigError, match="ema_start"):
        validate_config(config)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda c: c["train"].__setitem__("final_seed", 999), "final_seed"),
        (lambda c: c["train"].__setitem__("seeds", [42, 42]), "duplicates"),
        (lambda c: c["train"].__setitem__("batch_size", 0), "batch_size"),
        (lambda c: c["train"].__setitem__("learning_rate_end", 1.0), "learning_rate_end"),
        (lambda c: c["data"].__setitem__("primary_horizon_steps", 2), "primary_horizon_steps"),
        (lambda c: c["data"].__setitem__("horizon_steps", [1, 2, 3]), "horizon_steps"),
        (lambda c: c["data"].__setitem__("feature_warmup_steps", 24), "feature_warmup_steps"),
        (lambda c: c["limits"].__setitem__("approved_spend_usd", -1), "approved_spend_usd"),
        (lambda c: c["limits"].__setitem__("provider_concurrency", 0), "provider_concurrency"),
        (
            lambda c: c["evaluation"]["folds"][0].__setitem__(
                "validation", ["2023-01-01", "2024-09-01"]
            ),
            "chronological",
        ),
        (lambda c: c["evaluation"].__setitem__("sealed_holdout", "NOPE"), "sealed_holdout"),
        (lambda c: c["model"].__setitem__("heads", True), "heads"),
    ],
)
def test_seed_dimension_and_limit_consistency(
    config_dict_factory, mutator, match: str
) -> None:
    config = config_dict_factory()
    mutator(config)
    with pytest.raises(ConfigError, match=match):
        validate_config(config)


def test_false_external_permissions_and_expiry_defaults_enforced(config_dict_factory) -> None:
    for key in ("allow_cloud", "allow_external_decisions"):
        config = config_dict_factory()
        config["limits"][key] = True
        validate_config(config)

    config = config_dict_factory()
    config["limits"]["allow_real_data"] = True
    config["mode"] = "real_research"
    config["data"]["provider"] = "theta_sdk"
    validate_config(config)

    for key in ("peer_features", "probabilistic_paths", "jev", "live_shadow"):
        config = config_dict_factory()
        config["optional"][key] = True
        with pytest.raises(ConfigError, match=key):
            validate_config(config)

    config = config_dict_factory()
    config["evaluation"]["holdout_unlocked"] = True
    with pytest.raises(ConfigError, match="holdout_unlocked"):
        validate_config(config)

    config = config_dict_factory()
    config["data"]["exclude_session_expiration"] = False
    with pytest.raises(ConfigError, match="exclude_session_expiration"):
        validate_config(config)

    config = config_dict_factory()
    config["data"]["provider"] = "theta"
    with pytest.raises(ConfigError, match="provider"):
        validate_config(config)

    config = config_dict_factory()
    config["mode"] = "real"
    with pytest.raises(ConfigError, match="mode"):
        validate_config(config)

    config = config_dict_factory()
    config["spec_version"] = "2.0.0"
    with pytest.raises(ConfigError, match="spec_version"):
        validate_config(config)


def test_safe_path_checks(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="relative"):
        load_config(
            write_config_with_mutation(
                tmp_path / "case1", lambda c: c["data"].__setitem__("data_root", "../outside")
            )
        )
    with pytest.raises(ConfigError, match="relative"):
        load_config(
            write_config_with_mutation(
                tmp_path / "case2",
                lambda c: c["data"].__setitem__("data_root", str(tmp_path / "absolute")),
            )
        )
    with pytest.raises(ConfigError, match="child of the repository root"):
        load_config(
            write_config_with_mutation(
                tmp_path / "case3", lambda c: c["data"].__setitem__("data_root", ".")
            )
        )
    with pytest.raises(ConfigError, match="must differ"):
        load_config(
            write_config_with_mutation(
                tmp_path / "case4",
                lambda c: c["data"].__setitem__("artifact_root", "./data"),
            )
        )
    with pytest.raises(ConfigError, match="must not nest"):
        load_config(
            write_config_with_mutation(
                tmp_path / "case5",
                lambda c: c["data"].__setitem__("artifact_root", "./data/artifacts"),
            )
        )


def test_budget_and_permission_guards() -> None:
    config = load_config(REPO_ROOT / "configs" / "v1.json")
    ensure_budget(config, cost_usd=0.0, requests=0)
    ensure_budget(config, cost_usd=0.0, requests=100)
    with pytest.raises(BudgetError):
        ensure_budget(config, cost_usd=0.01)
    with pytest.raises(BudgetError):
        ensure_budget(config, requests=101)
    with pytest.raises(BudgetError):
        ensure_budget(config, cost_usd=-1.0)
    with pytest.raises(BudgetError):
        ensure_budget(config, requests=-1)

    ensure_permission(config, "local")
    ensure_permission(config, "real_data")
    with pytest.raises(RightsError):
        ensure_permission(config, "cloud")
    with pytest.raises(RightsError):
        ensure_permission(config, "external_decision")
    with pytest.raises(RightsError):
        ensure_permission(config, "jev")
    with pytest.raises(RightsError):
        ensure_permission(config, "local", provider="theta")
    with pytest.raises(RightsError):
        ensure_permission(config, "unknown-operation")


def test_invalid_config_file_exit_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not valid", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid JSON"):
        load_config(path)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.json")
    config = json.loads((REPO_ROOT / "configs" / "v1.json").read_text(encoding="utf-8"))
    config["surface"]["rights"] = ["C"]
    with pytest.raises(ConfigError):
        validate_config(copy.deepcopy(config))
