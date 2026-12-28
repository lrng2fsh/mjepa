from __future__ import annotations

import json
import math

import pytest

from mjepa.features.greeks import (
    adapt_vendor_greeks,
    black_scholes,
    bs_greeks,
    bs_price,
    greeks_european,
    implied_volatility,
    intrinsic_value,
    normalize_vendor_greeks,
    price_european,
    put_call_parity_error,
)
from tests.conftest import REPO_ROOT


def test_golden_doc03_european_values() -> None:
    golden = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "golden_black_scholes.json").read_text(
            encoding="utf-8"
        )
    )
    inputs = golden["inputs"]
    tolerance = float(golden["tolerance"])
    call = greeks_european(
        inputs["spot"],
        inputs["strike"],
        inputs["tte_years"],
        inputs["rate"],
        inputs["dividend_yield"],
        inputs["vol"],
        "C",
    )
    put = greeks_european(
        inputs["spot"],
        inputs["strike"],
        inputs["tte_years"],
        inputs["rate"],
        inputs["dividend_yield"],
        inputs["vol"],
        "P",
    )
    assert call["valid"] is True and call["reason"] is None
    assert put["valid"] is True and put["reason"] is None
    for key, expected in golden["call"].items():
        assert call[key] == pytest.approx(expected, abs=tolerance), key
    for key, expected in golden["put"].items():
        assert put[key] == pytest.approx(expected, abs=tolerance), key
    assert black_scholes(
        100.0, 100.0, 1.0, 0.0, 0.0, 0.2, "C"
    )["price"] == pytest.approx(7.9655674554, abs=1e-8)
    assert bs_price(100.0, 100.0, 1.0, 0.0, 0.0, 0.2, "C") == pytest.approx(
        7.9655674554, abs=1e-8
    )
    assert bs_greeks(100.0, 100.0, 1.0, 0.0, 0.0, 0.2, "C")["delta"] == pytest.approx(
        0.5398278373, abs=1e-6
    )
    assert put_call_parity_error(100.0, 110.0, 0.5, 0.03, 0.01, 0.25) == pytest.approx(
        0.0, abs=1e-10
    )


def test_parity_monotonicity_and_boundary_features() -> None:
    spot, strike, tte, rate, div, vol = 100.0, 105.0, 0.75, 0.04, 0.02, 0.3
    call = price_european(spot, strike, tte, rate, div, vol, "C")
    put = price_european(spot, strike, tte, rate, div, vol, "P")
    parity = spot * math.exp(-div * tte) - strike * math.exp(-rate * tte)
    assert call - put == pytest.approx(parity, abs=1e-10)
    assert price_european(spot + 1.0, strike, tte, rate, div, vol, "C") > call
    assert price_european(spot + 1.0, strike, tte, rate, div, vol, "P") < put
    assert greeks_european(spot, strike, tte, rate, div, vol, "C")["vega"] >= 0.0
    # Convexity in strike for European options.
    c1 = price_european(spot, 90.0, tte, rate, div, vol, "C")
    c2 = price_european(spot, 100.0, tte, rate, div, vol, "C")
    c3 = price_european(spot, 110.0, tte, rate, div, vol, "C")
    assert (c1 - 2 * c2 + c3) >= -1e-10

    boundary = greeks_european(110.0, 100.0, 0.0, 0.04, 0.01, 0.2, "C")
    assert boundary["price"] == pytest.approx(10.0)
    assert boundary["delta"] is None
    assert boundary["gamma"] is None
    assert boundary["vega"] is None
    assert boundary["theta"] is None
    assert boundary["rho"] is None
    assert boundary["valid"] is False
    assert intrinsic_value(90.0, 100.0, "P") == pytest.approx(10.0)
    with pytest.raises(ValueError):
        price_european(100.0, 100.0, 1.0, 0.01, 0.0, 0.0, "C")
    with pytest.raises(ValueError):
        price_european(100.0, 100.0, -1.0, 0.01, 0.0, 0.2, "C")
    with pytest.raises(ValueError):
        price_european(0.0, 100.0, 1.0, 0.01, 0.0, 0.2, "C")
    with pytest.raises(ValueError):
        price_european(100.0, 100.0, 1.0, 0.01, 0.0, 0.2, "X")


def test_greeks_match_finite_differences() -> None:
    spot, strike, tte, rate, div, vol = 100.0, 97.0, 0.6, 0.035, 0.015, 0.27
    call = greeks_european(spot, strike, tte, rate, div, vol, "C")
    h_s = 0.02
    delta_fd = (
        price_european(spot + h_s, strike, tte, rate, div, vol, "C")
        - price_european(spot - h_s, strike, tte, rate, div, vol, "C")
    ) / (2 * h_s)
    gamma_fd = (
        price_european(spot + h_s, strike, tte, rate, div, vol, "C")
        - 2 * price_european(spot, strike, tte, rate, div, vol, "C")
        + price_european(spot - h_s, strike, tte, rate, div, vol, "C")
    ) / (h_s * h_s)
    vega_fd = (
        price_european(spot, strike, tte, rate, div, vol + 1e-4, "C")
        - price_european(spot, strike, tte, rate, div, vol - 1e-4, "C")
    ) / (2e-4)
    theta_fd = -(
        price_european(spot, strike, tte + 1e-4, rate, div, vol, "C")
        - price_european(spot, strike, tte - 1e-4, rate, div, vol, "C")
    ) / (2e-4)
    rho_fd = (
        price_european(spot, strike, tte, rate + 1e-4, div, vol, "C")
        - price_european(spot, strike, tte, rate - 1e-4, div, vol, "C")
    ) / (2e-4)
    assert call["delta"] == pytest.approx(delta_fd, rel=1e-4, abs=1e-6)
    assert call["gamma"] == pytest.approx(gamma_fd, rel=1e-3, abs=1e-5)
    assert call["vega"] == pytest.approx(vega_fd, rel=1e-4, abs=1e-4)
    assert call["theta"] == pytest.approx(theta_fd, rel=1e-3, abs=1e-4)
    assert call["rho"] == pytest.approx(rho_fd, rel=1e-4, abs=1e-4)


def test_iv_solver_recovers_vol_and_rejects_invalid_boundaries() -> None:
    for right in ("C", "P"):
        for sigma in (0.08, 0.2, 0.55):
            for rate, div in ((0.0, 0.0), (0.04, 0.015)):
                spot, strike, tte = 100.0, 103.0, 0.5
                price = price_european(spot, strike, tte, rate, div, sigma, right)
                recovered = implied_volatility(
                    price, spot, strike, tte, rate, div, right
                )
                assert recovered is not None
                assert recovered == pytest.approx(sigma, abs=1e-5)

    lower = max(100.0 * math.exp(-0.01 * 0.5) - 100.0 * math.exp(-0.03 * 0.5), 0.0)
    upper = 100.0 * math.exp(-0.01 * 0.5)
    assert implied_volatility(lower, 100.0, 100.0, 0.5, 0.03, 0.01, "C") is None
    assert implied_volatility(upper + 1.0, 100.0, 100.0, 0.5, 0.03, 0.01, "C") is None
    assert implied_volatility(5.0, 100.0, 100.0, 0.0, 0.03, 0.01, "C") is None
    assert implied_volatility(-1.0, 100.0, 100.0, 0.5, 0.03, 0.01, "C") is None


def test_vendor_greek_adapter_masks_unknown_units_and_models() -> None:
    raw = {
        "IV": 0.2,
        "delta": 0.5,
        "gamma": 0.01,
        "theta": -0.02,
        "vega": 0.1,
        "rho": 0.05,
        "underlying_spot": 100.0,
    }
    known = normalize_vendor_greeks(
        raw, model_id="synthetic-european-bs-v1", units_id="per_share_v1"
    )
    assert known["valid"] is True
    assert known["iv"] == pytest.approx(0.2)
    assert known["theta"] == pytest.approx(-0.02)
    unknown_units = adapt_vendor_greeks(
        raw, model_id="synthetic-european-bs-v1", units_id="theta_per_day_unknown"
    )
    assert unknown_units["valid"] is False
    assert unknown_units["reason"] == "unknown_model_or_units_convention"
    assert unknown_units["delta"] is None
    unknown_model = normalize_vendor_greeks(
        raw, model_id="proprietary-model", units_id="per_share_v1"
    )
    assert unknown_model["valid"] is False
    bad = normalize_vendor_greeks(
        {**raw, "vega": -1.0},
        model_id="synthetic-european-bs-v1",
        units_id="per_share_v1",
    )
    assert bad["valid"] is False
    assert bad["reason"] == "implausible_greek_values"
    nonfinite = normalize_vendor_greeks(
        {**raw, "delta": float("nan")},
        model_id="synthetic-european-bs-v1",
        units_id="per_share_v1",
    )
    assert nonfinite["valid"] is False
    assert nonfinite["reason"] == "nonfinite_delta"
