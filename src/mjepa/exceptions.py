"""Typed exceptions and CLI exit-code mapping for MJEPA."""

from __future__ import annotations


class MjepaError(Exception):
    """Base class for expected MJEPA failures."""

    exit_code: int = 4
    error_name: str = "runtime_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code

    def __str__(self) -> str:
        if self.code:
            return f"{self.code}: {self.message}"
        return self.message


class ConfigError(MjepaError):
    """Invalid configuration, schema, path or CLI input (exit code 2)."""

    exit_code = 2
    error_name = "config_error"


class ValidationError(ConfigError):
    """Validation failure for user-provided values (exit code 2)."""

    error_name = "validation_error"


class BlockedError(MjepaError):
    """Operation blocked by a rights, budget or gate policy (exit code 3)."""

    exit_code = 3
    error_name = "blocked"


class RightsError(BlockedError):
    """Operation not covered by an approved rights manifest."""

    error_name = "rights_blocked"


class BudgetError(BlockedError):
    """Operation would exceed approved budget or request limits."""

    error_name = "budget_blocked"


class GateError(BlockedError):
    """Operation requires an approved milestone/research gate."""

    error_name = "gate_blocked"


class ArtifactError(MjepaError):
    """Artifact or provenance failure (exit code 4)."""

    exit_code = 4
    error_name = "artifact_error"


class MjepaRuntimeError(MjepaError):
    """Unexpected runtime failure (exit code 4)."""

    exit_code = 4
    error_name = "runtime_error"


def exit_code_for_exception(exc: BaseException) -> int:
    """Map an exception to the documented CLI exit-code contract."""

    if isinstance(exc, MjepaError):
        return exc.exit_code
    return 4
