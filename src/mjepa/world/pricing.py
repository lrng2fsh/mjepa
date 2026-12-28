"""Simple European reference pricing and no-arbitrage surface checks (M09)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..exceptions import ValidationError


def _norm_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _validate_inputs(
    spot: float,
    strike: float,
    rate: float,
    div_yield: float,
    tte_years: float,
    vol: float,
    right: str,
) -> None:
    if right not in {"C", "P"}:
        raise ValidationError("right must be 'C' or 'P'")
    for name, value in (
        ("spot", spot),
        ("strike", strike),
        ("rate", rate),
        ("div_yield", div_yield),
        ("tte_years", tte_years),
        ("vol", vol),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(f"{name} must be numeric")
        if not math.isfinite(float(value)):
            raise ValidationError(f"{name} must be finite")
    if spot <= 0.0 or strike <= 0.0:
        raise ValidationError("spot and strike must be positive")
    if tte_years <= 0.0:
        raise ValidationError("TTE must be positive for pricing")
    if vol <= 0.0:
        raise ValidationError("vol must be positive")


def bs_price(
    spot: float,
    strike: float,
    rate: float,
    div_yield: float,
    tte_years: float,
    vol: float,
    right: str,
) -> float:
    """European Black-Scholes price (synthetic/reference only)."""

    _validate_inputs(spot, strike, rate, div_yield, tte_years, vol, right)
    sqrt_t = math.sqrt(tte_years)
    d1 = (
        math.log(spot / strike)
        + (rate - div_yield + 0.5 * vol * vol) * tte_years
    ) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    discounted_spot = spot * math.exp(-div_yield * tte_years)
    discounted_strike = strike * math.exp(-rate * tte_years)
    if right == "C":
        return discounted_spot * _norm_cdf(d1) - discounted_strike * _norm_cdf(d2)
    return discounted_strike * _norm_cdf(-d2) - discounted_spot * _norm_cdf(-d1)


def put_call_parity_error(
    *,
    call: float,
    put: float,
    spot: float,
    strike: float,
    rate: float,
    div_yield: float,
    tte_years: float,
) -> float:
    if tte_years <= 0.0 or spot <= 0.0 or strike <= 0.0:
        raise ValidationError("positive spot/strike/TTE required")
    parity_call_put = call - put
    forward_identity = spot * math.exp(-div_yield * tte_years) - strike * math.exp(
        -rate * tte_years
    )
    return float(abs(parity_call_put - forward_identity))


def scenario_spread_bounds(
    mid_spread: float,
    *,
    min_spread: float = 0.0001,
    max_spread: float = 1.0,
) -> tuple[float, float]:
    if not math.isfinite(mid_spread) or mid_spread <= 0.0:
        raise ValidationError("mid_spread must be positive finite")
    if min_spread <= 0.0 or max_spread < min_spread:
        raise ValidationError("invalid spread limits")
    low = max(float(min_spread), float(mid_spread) * 0.25)
    high = max(low, min(float(max_spread), float(mid_spread) * 4.0))
    return low, high


def validate_call_surface(
    strikes: Sequence[float],
    calls: Sequence[float],
    *,
    spot: float,
    rate: float,
    div_yield: float,
    tte_years: float,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """European call bounds, strike monotonicity and convexity checks."""

    if len(strikes) < 3 or len(strikes) != len(calls):
        raise ValidationError("need at least 3 matched strikes/calls")
    pairs = sorted(zip(strikes, calls, strict=True), key=lambda item: item[0])
    s = [float(item[0]) for item in pairs]
    c = [float(item[1]) for item in pairs]
    if any(not math.isfinite(value) for value in s + c):
        raise ValidationError("non-finite surface value")
    if any(s[i] >= s[i + 1] for i in range(len(s) - 1)):
        raise ValidationError("strikes must be distinct/increasing")
    if tte_years <= 0.0 or spot <= 0.0:
        raise ValidationError("positive spot/TTE required")
    violations: list[str] = []
    disc_s = spot * math.exp(-div_yield * tte_years)
    for index in range(len(s) - 1):
        if c[index] < c[index + 1] - tolerance:
            violations.append(f"call_not_monotone_at_{index}")
    for index in range(1, len(s) - 1):
        convexity = c[index - 1] - 2.0 * c[index] + c[index + 1]
        if convexity < -tolerance:
            violations.append(f"call_not_convex_at_{index}")
    for strike, call in zip(s, c, strict=True):
        lower = max(
            0.0,
            disc_s - strike * math.exp(-rate * tte_years),
        )
        if call < lower - tolerance or call > disc_s + tolerance:
            violations.append(f"call_bounds_violation_at_{strike}")
    if violations:
        raise ValidationError(";".join(violations))
    return {
        "valid": True,
        "strike_count": len(s),
        "monotone_nonincreasing": True,
        "convex": True,
        "bounds_ok": True,
    }


__all__ = [
    "bs_price",
    "put_call_parity_error",
    "scenario_spread_bounds",
    "validate_call_surface",
]
