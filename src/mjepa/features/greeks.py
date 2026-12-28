"""Analytic European option reference, Greeks, IV solver and vendor adapters (doc 03).

Units: price per share, delta dV/dS, gamma d²V/dS², vega per 1.0 absolute
volatility, theta annual -dV/dT, rho per 1.0 absolute rate. T annual ACT/365F.
The synthetic canonical fixture uses model_id 'synthetic-european-bs-v1' and
units_id 'per_share_v1'; unknown model/unit conventions are masked, never
silently converted (e.g. no guessing theta/day or vega/point).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _validate_common(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    right: str,
) -> None:
    values = (spot, strike, tte_years, rate, dividend_yield)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("option inputs must be numeric")
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("option inputs must be finite")
    if spot <= 0.0 or strike <= 0.0:
        raise ValueError("spot and strike must be positive")
    if tte_years < 0.0:
        raise ValueError("tte_years must be non-negative")
    if right not in {"C", "P"}:
        raise ValueError("right must be 'C' or 'P'")


def intrinsic_value(spot: float, strike: float, right: str) -> float:
    _validate_common(spot, strike, 0.0, 0.0, 0.0, right)
    if right == "C":
        return max(spot - strike, 0.0)
    return max(strike - spot, 0.0)


def price_european(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> float:
    """European Black-Scholes price; at T=0 returns intrinsic payoff."""

    _validate_common(spot, strike, tte_years, rate, dividend_yield, right)
    if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not math.isfinite(float(vol)):
        raise ValueError("volatility must be finite numeric")
    if tte_years == 0.0:
        return intrinsic_value(spot, strike, right)
    if vol <= 0.0:
        raise ValueError("volatility must be positive for T>0")
    sqrt_t = math.sqrt(tte_years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * vol * vol) * tte_years
    ) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_q = math.exp(-dividend_yield * tte_years)
    disc_r = math.exp(-rate * tte_years)
    if right == "C":
        return spot * disc_q * norm_cdf(d1) - strike * disc_r * norm_cdf(d2)
    return strike * disc_r * norm_cdf(-d2) - spot * disc_q * norm_cdf(-d1)


def greeks_european(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> dict[str, Any]:
    """Analytic price and first-order Greeks with explicit T=0 invalidity."""

    _validate_common(spot, strike, tte_years, rate, dividend_yield, right)
    if isinstance(vol, bool) or not isinstance(vol, (int, float)) or not math.isfinite(float(vol)):
        raise ValueError("volatility must be finite numeric")
    price = price_european(spot, strike, tte_years, rate, dividend_yield, vol, right)
    if tte_years == 0.0:
        return {
            "price": price,
            "delta": None,
            "gamma": None,
            "vega": None,
            "theta": None,
            "rho": None,
            "valid": False,
            "reason": "zero_tte_greeks_invalid",
        }
    if vol <= 0.0:
        raise ValueError("volatility must be positive for T>0")
    sqrt_t = math.sqrt(tte_years)
    d1 = (
        math.log(spot / strike)
        + (rate - dividend_yield + 0.5 * vol * vol) * tte_years
    ) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    disc_q = math.exp(-dividend_yield * tte_years)
    disc_r = math.exp(-rate * tte_years)
    phi = norm_pdf(d1)
    gamma = disc_q * phi / (spot * vol * sqrt_t)
    vega = spot * disc_q * phi * sqrt_t
    if right == "C":
        delta = disc_q * norm_cdf(d1)
        theta = (
            -spot * disc_q * phi * vol / (2.0 * sqrt_t)
            - rate * strike * disc_r * norm_cdf(d2)
            + dividend_yield * spot * disc_q * norm_cdf(d1)
        )
        rho = strike * tte_years * disc_r * norm_cdf(d2)
    else:
        delta = disc_q * (norm_cdf(d1) - 1.0)
        theta = (
            -spot * disc_q * phi * vol / (2.0 * sqrt_t)
            + rate * strike * disc_r * norm_cdf(-d2)
            - dividend_yield * spot * disc_q * norm_cdf(-d1)
        )
        rho = -strike * tte_years * disc_r * norm_cdf(-d2)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
        "valid": True,
        "reason": None,
    }


def black_scholes(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> dict[str, Any]:
    return greeks_european(spot, strike, tte_years, rate, dividend_yield, vol, right)


def bs_price(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> float:
    return price_european(spot, strike, tte_years, rate, dividend_yield, vol, right)


def bs_greeks(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
    right: str,
) -> dict[str, Any]:
    return greeks_european(spot, strike, tte_years, rate, dividend_yield, vol, right)


def put_call_parity_error(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    vol: float,
) -> float:
    """C - P - (S e^-qT - K e^-rT); should be ~0 away from rounding."""

    call = price_european(spot, strike, tte_years, rate, dividend_yield, vol, "C")
    put = price_european(spot, strike, tte_years, rate, dividend_yield, vol, "P")
    expected = spot * math.exp(-dividend_yield * tte_years) - strike * math.exp(
        -rate * tte_years
    )
    return call - put - expected


def _no_arbitrage_bounds(
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    right: str,
) -> tuple[float, float]:
    disc_q = math.exp(-dividend_yield * tte_years)
    disc_r = math.exp(-rate * tte_years)
    if right == "C":
        lower = max(spot * disc_q - strike * disc_r, 0.0)
        upper = spot * disc_q
    else:
        lower = max(strike * disc_r - spot * disc_q, 0.0)
        upper = strike * disc_r
    return lower, upper


def implied_volatility(
    target_price: float,
    spot: float,
    strike: float,
    tte_years: float,
    rate: float,
    dividend_yield: float,
    right: str,
    *,
    lower: float = 1e-4,
    upper: float = 5.0,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> float | None:
    """Bracket-and-bisect European IV solver; rejects invalid/no-root cases."""

    _validate_common(spot, strike, tte_years, rate, dividend_yield, right)
    if tte_years <= 0.0:
        return None
    if (
        isinstance(target_price, bool)
        or not isinstance(target_price, (int, float))
        or not math.isfinite(float(target_price))
        or target_price <= 0.0
    ):
        return None
    if lower <= 0.0 or upper <= lower or tolerance <= 0.0 or max_iterations < 2:
        return None
    low_bound, high_bound = _no_arbitrage_bounds(
        spot, strike, tte_years, rate, dividend_yield, right
    )
    if not (low_bound < float(target_price) < high_bound):
        return None

    def diff(vol: float) -> float:
        return (
            price_european(spot, strike, tte_years, rate, dividend_yield, vol, right)
            - float(target_price)
        )

    f_low = diff(lower)
    f_high = diff(upper)
    if f_low > 0.0 or f_high < 0.0:
        return None
    if f_low == 0.0:
        return lower
    if f_high == 0.0:
        return upper
    lo, hi = lower, upper
    for _ in range(max_iterations):
        mid = 0.5 * (lo + hi)
        f_mid = diff(mid)
        if abs(f_mid) <= tolerance or (hi - lo) * 0.5 <= tolerance:
            return mid
        if f_mid < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


iv_brent = implied_volatility
solve_iv = implied_volatility


KNOWN_MODEL_IDS = frozenset({"synthetic-european-bs-v1"})
KNOWN_UNITS_IDS = frozenset({"per_share_v1"})


def normalize_vendor_greeks(
    raw: Mapping[str, Any],
    *,
    model_id: str | None,
    units_id: str | None,
) -> dict[str, Any]:
    """Map known Greek unit/model conventions to canonical units or mask unknown."""

    fields = ("iv", "delta", "gamma", "theta", "vega", "rho", "underlying_spot")
    if model_id not in KNOWN_MODEL_IDS or units_id not in KNOWN_UNITS_IDS:
        return {
            "valid": False,
            "reason": "unknown_model_or_units_convention",
            "model_id": model_id,
            "units_id": units_id,
            **{field: None for field in fields},
        }
    result: dict[str, Any] = {"valid": True, "reason": None}
    for field in fields:
        value = raw.get(field, raw.get("IV") if field == "iv" else None)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return {
                "valid": False,
                "reason": f"invalid_{field}",
                "model_id": model_id,
                "units_id": units_id,
                **{name: None for name in fields},
            }
        number = float(value)
        if not math.isfinite(number):
            return {
                "valid": False,
                "reason": f"nonfinite_{field}",
                "model_id": model_id,
                "units_id": units_id,
                **{name: None for name in fields},
            }
        result[field] = number
    if result["iv"] <= 0.0 or result["underlying_spot"] <= 0.0 or result["vega"] < 0.0:
        return {
            "valid": False,
            "reason": "implausible_greek_values",
            "model_id": model_id,
            "units_id": units_id,
            **{name: None for name in fields},
        }
    return result


map_vendor_greeks = normalize_vendor_greeks
adapt_vendor_greeks = normalize_vendor_greeks


__all__ = [
    "KNOWN_MODEL_IDS",
    "KNOWN_UNITS_IDS",
    "adapt_vendor_greeks",
    "black_scholes",
    "bs_greeks",
    "bs_price",
    "greeks_european",
    "implied_volatility",
    "intrinsic_value",
    "iv_brent",
    "map_vendor_greeks",
    "norm_cdf",
    "norm_pdf",
    "normalize_vendor_greeks",
    "price_european",
    "put_call_parity_error",
    "solve_iv",
]
