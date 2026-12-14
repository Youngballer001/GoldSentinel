"""Position-sizing tests using hand-computed cases."""

from decimal import Decimal

import pytest

from goldsentinel.risk.sizing import size_position
from goldsentinel.utils.config import load_risk, load_settings


@pytest.fixture
def inputs():
    settings = load_settings()
    risk = load_risk()
    return settings.instrument, risk


def sizing(specs, risk, equity, *, daily=Decimal("100000"), budget=Decimal("100000"), free=Decimal("100000")):
    return size_position(
        equity=Decimal(str(equity)),
        entry=Decimal("3732.30"),
        risk_distance=Decimal("8.30"),
        cap_pct=Decimal("1"),
        remaining_daily=daily,
        remaining_budget=budget,
        specs=specs,
        risk=risk,
        leverage=100,
        free_margin=free,
    )


def test_hand_calculated_lot_sizes_and_small_account_veto(inputs):
    specs, risk = inputs
    small = sizing(specs, risk, 500)
    assert small.lots == 0
    assert small.loss_per_lot == Decimal("860.0")
    assert small.min_lot_risk == Decimal("8.600")
    assert small.vetoes[0].code == "LOT_TOO_SMALL"
    assert "8.60" in small.vetoes[0].message
    assert "1.72%" in small.vetoes[0].message
    assert "5.00 (per_trade)" in small.vetoes[0].message

    mid = sizing(specs, risk, 5000)
    assert mid.lots == Decimal("0.05")
    assert mid.worst_case_loss == Decimal("43.000")
    assert mid.risk_pct_equity == Decimal("0.86000")

    large = sizing(specs, risk, 10000)
    assert large.lots == Decimal("0.11")
    assert large.worst_case_loss == Decimal("94.600")


def test_daily_and_budget_caps_are_binding_and_fail_closed(inputs):
    specs, risk = inputs
    daily = sizing(specs, risk, 5000, daily=Decimal("20"))
    assert daily.lots == Decimal("0.02")
    assert daily.worst_case_loss == Decimal("17.200")
    assert daily.binding == "daily"

    budget = sizing(specs, risk, 5000, budget=Decimal("8"))
    assert budget.lots == 0
    assert budget.binding == "budget"
    assert budget.vetoes[0].code == "LOT_TOO_SMALL"

    no_daily = sizing(specs, risk, 5000, daily=Decimal(0))
    assert any(veto.code == "DAILY_LOSS" for veto in no_daily.vetoes)
    no_budget = sizing(specs, risk, 5000, budget=Decimal(0))
    assert any(veto.code == "BUDGET_LOCK" for veto in no_budget.vetoes)


def test_lots_are_floored_and_capped(inputs):
    specs, risk = inputs
    raw_0099_cap = Decimal("0.0099") * Decimal("860")
    floored = size_position(
        Decimal("1000"),
        Decimal("3732.30"),
        Decimal("8.30"),
        raw_0099_cap / Decimal("1000") * Decimal("100"),
        Decimal("100"),
        Decimal("100"),
        specs,
        risk,
        100,
        Decimal("10000"),
    )
    assert floored.lots == 0
    assert floored.vetoes[0].code == "LOT_TOO_SMALL"

    huge = sizing(
        specs, risk, 10**12, daily=Decimal("1e30"), budget=Decimal("1e30")
    )
    assert huge.lots == Decimal("200")
    assert huge.worst_case_loss == Decimal("172000.0")


@pytest.mark.parametrize(("free_margin", "expected"), [("500", "MARGIN"), ("700", None)])
def test_margin_uses_free_margin_percentage(inputs, free_margin, expected):
    specs, risk = inputs
    result = sizing(specs, risk, 5000, free=Decimal(free_margin))
    codes = {veto.code for veto in result.vetoes}
    assert ("MARGIN" in codes) is (expected == "MARGIN")
    assert result.required_margin == Decimal("186.615")
