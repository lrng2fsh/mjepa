"""Synthetic-only residual scenario library and pricing checks (M09)."""

from .pricing import (
    bs_price,
    put_call_parity_error,
    scenario_spread_bounds,
    validate_call_surface,
)
from .scenario import (
    energy_score,
    evaluate_synthetic_world,
    fit_world_residual_library,
    generate_synthetic_paths,
    simulate_world,
)

__all__ = [
    "bs_price",
    "energy_score",
    "evaluate_synthetic_world",
    "fit_world_residual_library",
    "generate_synthetic_paths",
    "put_call_parity_error",
    "scenario_spread_bounds",
    "simulate_world",
    "validate_call_surface",
]
