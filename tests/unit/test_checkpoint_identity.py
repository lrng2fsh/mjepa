from __future__ import annotations

import pytest

from mjepa.exceptions import ConfigError
from mjepa.models.trainer import _require_matching_dataset_metadata


def test_resume_rejects_changed_split_with_same_sample_count() -> None:
    saved = {"dataset_metadata": {"split_sha256": "a" * 64, "sample_count": 10}}
    current = {"split_sha256": "b" * 64, "sample_count": 10}
    with pytest.raises(ConfigError, match="dataset metadata mismatch"):
        _require_matching_dataset_metadata(saved, current)
    _require_matching_dataset_metadata(saved, saved["dataset_metadata"])
