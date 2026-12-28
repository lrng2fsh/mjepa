from __future__ import annotations

import math

import pytest

from mjepa.exceptions import ValidationError
from mjepa.world.pricing import (
    bs_price,
    put_call_parity_error,
    scenario_spread_bounds,
    validate_call_surface,
)


def test_european_parity_bounds_and_invalid_inputs() -> None:
    call = bs_price(100.0, 100.0, 0.04, 0.01, 0.5, 0.2, "C")
    put = bs_price(100.0, 100.0, 0.04, 0.01, 0.5, 0.2, "P")
    assert call > 0.0 and put > 0.0
    assert put_call_parity_error(
        call=call,
        put=put,
        spot=100.0,
        strike=100.0,
        rate=0.04,
        div_yield=0.01,
        tte_years=0.5,
    ) == pytest.approx(0.0, abs=1e-10)
    with pytest.raises(ValidationError, match="right"):
        bs_price(100.0, 100.0, 0.04, 0.01, 0.5, 0.2, "X")
    with pytest.raises(ValidationError, match="positive"):
        bs_price(100.0, 100.0, 0.04, 0.01, 0.0, 0.2, "C")
    with pytest.raises(ValidationError, match="positive"):
        bs_price(100.0, 100.0, 0.04, 0.01, 0.5, 0.0, "C")
    with pytest.raises(ValidationError, match="finite"):
        bs_price(float("nan"), 100.0, 0.04, 0.01, 0.5, 0.2, "C")
    with pytest.raises(ValidationError, match="positive"):
        put_call_parity_error(
            call=1.0,
            put=1.0,
            spot=100.0,
            strike=100.0,
            rate=0.04,
            div_yield=0.01,
            tte_years=0.0,
        )
    low, high = scenario_spread_bounds(0.1)
    assert low == pytest.approx(0.025)
    assert high == pytest.approx(0.4)
    assert scenario_spread_bounds(1e-9)[0] == pytest.approx(0.0001)
    with pytest.raises(ValidationError, match="positive"):
        scenario_spread_bounds(0.0)


def test_call_surface_arbitrage_checks_and_rejections() -> None:
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    calls = [
        bs_price(100.0, strike, 0.04, 0.01, 0.5, 0.2, "C")
        for strike in strikes
    ]
    surface = validate_call_surface(
        strikes, calls, spot=100.0, rate=0.04, div_yield=0.01, tte_years=0.5
    )
    assert surface["valid"] is True
    assert surface["monotone_nonincreasing"] is True
    assert surface["convex"] is True
    bad = list(calls)
    bad[1] = calls[0] + 0.5  # violates monotonicity
    with pytest.raises(ValidationError, match="call_not_monotone"):
        validate_call_surface(
            strikes, bad, spot=100.0, rate=0.04, div_yield=0.01, tte_years=0.5
        )
    with pytest.raises(ValidationError, match="bounds"):
        validate_call_surface(
            [90.0, 100.0, 110.0],
            [100.0, 100.0, 100.0],
            spot=100.0,
            rate=0.04,
            div_yield=0.01,
            tte_years=0.5,
        )
    with pytest.raises(ValidationError, match="distinct"):
        validate_call_surface(
            [90.0, 90.0, 110.0],
            [1.0, 1.0, 1.0],
            spot=100.0,
            rate=0.04,
            div_yield=0.01,
            tte_years=0.5,
        )
    with pytest.raises(ValidationError, match="matched"):
        validate_call_surface(
            [90.0, 100.0],
            [1.0, 1.0],
            spot=100.0,
            rate=0.04,
            div_yield=0.01,
            tte_years=0.5,
        )
    assert math.isfinite(calls[0])
