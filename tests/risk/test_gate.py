"""Risk-gate integration and invariant tests."""

from dataclasses import replace
from datetime import datetime
from decimal import Decimal
import random
from zoneinfo import ZoneInfo

import pytest

from goldsentinel.engine.signal import Signal, Veto
from goldsentinel.risk.filters import MarketState
from goldsentinel.risk.gate import (
    AccountState,
    RiskDecision,
    evaluate,
)
from goldsentinel.risk.limits import LedgerState
from goldsentinel.utils.config import load_risk, load_settings


def epoch(local: str) -> int:
    value = datetime.fromisoformat(local).replace(tzinfo=ZoneInfo("America/New_York"))
    return int(value.timestamp())


NOW = epoch("2026-12-09T10:00:00")


def candidate(decision="BUY", *, entry=Decimal("3732.30"), distance=Decimal("8.30")):
    entry_value = float(entry)
    distance_value = float(distance)
    trade_fields = {
        "entry": entry_value,
        "stop_loss": entry_value - distance_value if decision == "BUY" else entry_value + distance_value,
        "take_profit": entry_value + distance_value * 2 if decision == "BUY" else entry_value - distance_value * 2,
        "risk_distance": distance_value,
        "reward_distance": distance_value * 2,
        "rr": 2.0,
    }
    if decision == "NO_TRADE":
        trade_fields = {
            "entry": None,
            "stop_loss": None,
            "take_profit": None,
            "risk_distance": None,
            "reward_distance": None,
            "rr": None,
        }
    return Signal(
        decision=decision,
        score=80.0,
        confluence=0.8 if decision == "BUY" else 0.0,
        bias=0.5,
        as_of_utc=NOW,
        last_bar_time=NOW - 300,
        quote_bid=3732.1,
        quote_ask=3732.3,
        tf_scores={"D1": 0.8, "H4": 0.8, "H1": 0.8, "M15": 0.8, "M5": 0.8},
        module_results=(),
        vetoes=(Veto("NO_DIRECTION", "test no candidate"),) if decision == "NO_TRADE" else (),
        reasons=(),
        stop_kind=None if decision == "NO_TRADE" else "atr",
        config_fingerprint="0123456789ab",
        **trade_fields,
    )


def account(*, equity=Decimal("5000"), free_margin=Decimal("5000"), demo=True):
    return AccountState(
        equity=equity,
        balance=equity,
        free_margin=free_margin,
        leverage=100,
        currency="USD",
        is_demo=demo,
    )


def ledger(**overrides):
    values = {
        "day_start_balance": Decimal("5000"),
        "realized_today": Decimal(0),
        "floating_pnl": Decimal(0),
        "trades_opened_today": 0,
        "consecutive_losses_today": 0,
        "open_positions": 0,
        "loss_since_epoch": Decimal(0),
        "budget_locked": False,
        "lock_reason": None,
    }
    values.update(overrides)
    return LedgerState(**values)


def market(*, bid=Decimal("3732.10"), ask=Decimal("3732.30"), tick=NOW, bar=NOW - 300):
    return MarketState(NOW, float(bid), float(ask), tick, bar)


@pytest.fixture
def dependencies():
    settings = load_settings()
    risk = load_risk()
    return settings.instrument, risk


def run_gate(
    dependencies, *, signal=None, acct=None, book=None, state=None, risk=None, now=NOW
):
    instrument, default_risk = dependencies
    active_risk = risk or default_risk
    return evaluate(
        signal or candidate(),
        acct or account(),
        book or ledger(),
        state or market(),
        instrument,
        active_risk,
        now,
    )


def test_approved_happy_path_and_no_trade_shortcut(dependencies):
    decision = run_gate(dependencies)
    assert decision.approved
    assert decision.lots == Decimal("0.05")
    assert decision.worst_case_loss == Decimal("43.000")
    assert decision.binding_cap == "per_trade"
    assert not decision.vetoes
    assert decision.config_fingerprint == run_gate(dependencies).config_fingerprint

    no_candidate = run_gate(dependencies, signal=candidate("NO_TRADE"))
    assert not no_candidate.approved
    assert no_candidate.lots is None
    assert not no_candidate.vetoes
    assert no_candidate.notes == ("engine produced NO_TRADE (no candidate)",)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"acct": account(demo=False)}, "REAL_ACCOUNT"),
        ({"now": epoch("2026-12-12T12:00:00")}, "MARKET_CLOSED"),
        ({"now": epoch("2026-12-09T16:30:00")}, "ROLLOVER_BLACKOUT"),
        ({"now": epoch("2026-12-11T15:00:00")}, "WEEKEND_BLACKOUT"),
        ({"state": market(tick=NOW - 31)}, "STALE_TICK"),
        ({"state": market(bar=NOW - 361)}, "STALE_BAR"),
        ({"state": market(bid=3732.0, ask=3732.601)}, "SPREAD_WIDE"),
        (
            {"signal": candidate(distance=Decimal("4")), "state": market(bid=3732.0, ask=3732.45)},
            "SPREAD_VS_STOP",
        ),
        ({"state": market(bid=3734, ask=3734.2)}, "ENTRY_DRIFT"),
        ({"book": ledger(open_positions=1)}, "OPEN_POSITION_LIMIT"),
        ({"book": ledger(trades_opened_today=3)}, "MAX_TRADES"),
        ({"book": ledger(consecutive_losses_today=2)}, "CONSEC_LOSSES"),
        ({"book": ledger(realized_today=Decimal("-100"))}, "DAILY_LOSS"),
        ({"book": ledger(budget_locked=True, lock_reason="operator lock")}, "BUDGET_LOCK"),
        ({"acct": account(equity=Decimal("500"), free_margin=Decimal("500"))}, "LOT_TOO_SMALL"),
        ({"acct": account(free_margin=Decimal("1"))}, "MARGIN"),
    ],
)
def test_each_veto_is_reported(dependencies, kwargs, expected):
    decision = run_gate(dependencies, **kwargs)
    assert not decision.approved
    assert expected in {veto.code for veto in decision.vetoes}


def test_real_account_can_be_explicitly_allowed(dependencies):
    _, risk = dependencies
    decision = run_gate(
        dependencies,
        acct=account(demo=False),
        risk=replace(risk, allow_real_account=True),
    )
    assert decision.approved


def test_multiple_vetoes_use_canonical_order(dependencies):
    decision = run_gate(
        dependencies,
        acct=account(demo=False, equity=Decimal("500"), free_margin=Decimal("1")),
        state=market(bid=3734, ask=3734.8, tick=NOW - 31, bar=NOW - 361),
        book=ledger(
            trades_opened_today=3,
            consecutive_losses_today=2,
            open_positions=1,
            budget_locked=True,
            lock_reason="operator lock",
        ),
        now=epoch("2026-12-11T15:00:00"),
    )
    codes = [veto.code for veto in decision.vetoes]
    assert codes == [
        "REAL_ACCOUNT",
        "WEEKEND_BLACKOUT",
        "STALE_TICK",
        "STALE_BAR",
        "SPREAD_WIDE",
        "ENTRY_DRIFT",
        "OPEN_POSITION_LIMIT",
        "MAX_TRADES",
        "CONSEC_LOSSES",
        "BUDGET_LOCK",
        "LOT_TOO_SMALL",
    ]


def test_internal_exception_fails_safe(monkeypatch, dependencies):
    def broken(*args, **kwargs):
        raise RuntimeError("internal detail")

    monkeypatch.setattr("goldsentinel.risk.gate.entry_blockers", broken)
    decision = run_gate(dependencies)
    assert not decision.approved
    assert decision.lots is None
    assert [veto.code for veto in decision.vetoes] == ["GATE_ERROR"]


def test_risk_decision_invariants():
    with pytest.raises(ValueError, match="lots=None"):
        RiskDecision(
            False, Decimal("0.01"), Decimal(0), Decimal(0), Decimal(0), None,
            (), NOW, (), "0123456789ab",
        )
    with pytest.raises(ValueError, match="cannot contain vetoes"):
        RiskDecision(
            True, Decimal("0.01"), Decimal(1), Decimal(1), Decimal(1), "per_trade",
            (Veto("MARGIN", "blocked"),), NOW, (), "0123456789ab",
        )


def test_500_random_approved_scenarios_obey_caps_and_lot_grid(dependencies):
    instrument, risk = dependencies
    rng = random.Random(20261214)
    for _ in range(500):
        equity = Decimal(str(rng.randint(1000, 100000)))
        distance = Decimal(str(rng.randint(1, 30) / 10))
        signal = candidate(distance=distance)
        book = ledger(day_start_balance=equity)
        decision = run_gate(
            dependencies,
            signal=signal,
            acct=account(equity=equity, free_margin=Decimal("1e12")),
            book=book,
        )
        if decision.approved:
            cap = min(
                equity * Decimal(str(risk.risk_per_trade_pct)) / Decimal(100),
                equity * Decimal(str(risk.daily_loss_limit_pct)) / Decimal(100),
                Decimal(str(risk.total_loss_budget)),
            )
            step = Decimal(str(instrument.volume_step))
            assert decision.worst_case_loss <= cap
            assert decision.lots % step == 0
            assert Decimal(str(instrument.volume_min)) <= decision.lots <= Decimal(str(instrument.volume_max))
