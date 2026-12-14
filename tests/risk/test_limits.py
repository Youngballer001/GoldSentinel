"""Tests for daily loss, trade-count, and budget limits."""

from decimal import Decimal

from goldsentinel.risk.limits import (
    LedgerState,
    limit_vetoes,
    remaining_budget,
    remaining_daily,
)
from goldsentinel.utils.config import load_risk


def ledger(**overrides):
    values = {
        "day_start_balance": Decimal("500"),
        "realized_today": Decimal("-3"),
        "floating_pnl": Decimal("-2"),
        "trades_opened_today": 0,
        "consecutive_losses_today": 0,
        "open_positions": 0,
        "loss_since_epoch": Decimal("25"),
        "budget_locked": False,
        "lock_reason": None,
    }
    values.update(overrides)
    return LedgerState(**values)


def test_daily_allowance_accounts_for_losses_but_not_profits():
    risk = load_risk()
    assert remaining_daily(ledger(), risk) == Decimal("5.00")
    assert remaining_daily(ledger(realized_today=Decimal("4")), risk) == Decimal("10.00")


def test_budget_remaining_and_lock_reason():
    risk = load_risk()
    assert remaining_budget(ledger(), risk) == Decimal("75")
    vetoes = limit_vetoes(
        ledger(budget_locked=True, lock_reason="operator review required"), risk
    )
    budget = next(veto for veto in vetoes if veto.code == "BUDGET_LOCK")
    assert "operator review required" in budget.message


def test_limit_boundaries_use_greater_or_equal():
    risk = load_risk()
    cases = (
        (ledger(trades_opened_today=risk.max_trades_per_day), "MAX_TRADES"),
        (ledger(consecutive_losses_today=risk.max_consecutive_losses), "CONSEC_LOSSES"),
        (ledger(realized_today=Decimal("-10")), "DAILY_LOSS"),
        (ledger(loss_since_epoch=Decimal(str(risk.total_loss_budget))), "BUDGET_LOCK"),
        (ledger(open_positions=risk.max_open_positions), "OPEN_POSITION_LIMIT"),
    )
    for state, expected in cases:
        assert expected in {veto.code for veto in limit_vetoes(state, risk)}
