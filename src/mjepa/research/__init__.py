"""Pre-registration, trial ledger and synthetic walk-forward rehearsal (M07)."""

from .cohort import paired_cohort_comparison, sequential_gate_h1_h3
from .holdout import require_holdout_guard
from .preregistration import build_preregistration
from .report import build_development_report
from .trials import load_trial_ledger, record_trial
from .walkforward import run_synthetic_walkforward

__all__ = [
    "build_development_report",
    "build_preregistration",
    "load_trial_ledger",
    "paired_cohort_comparison",
    "record_trial",
    "require_holdout_guard",
    "run_synthetic_walkforward",
    "sequential_gate_h1_h3",
]
