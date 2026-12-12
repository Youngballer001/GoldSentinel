"""Tests for strategies/session.py. Added in Phase 3."""

from datetime import datetime, timezone

from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.session import SessionStrategy
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


def _epoch(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())


def _evaluate(as_of):
    settings = load_settings()
    empty_bars = make_bars([])
    return SessionStrategy().evaluate(
        empty_bars,
        parse("H1"),
        as_of,
        StrategyContext(settings.strategies, settings.sessions, None),
    )


def test_london_only_session_has_partial_confidence():
    result = _evaluate(_epoch("2024-01-17T09:00:00"))
    assert result.valid
    assert result.confidence == 0.7
    assert not result.veto
    assert "london" in result.metrics["active_sessions"]


def test_london_and_new_york_overlap_has_full_confidence():
    result = _evaluate(_epoch("2024-03-20T13:00:00"))
    assert result.confidence == 1.0
    assert result.metrics["london_new_york_overlap"] is True


def test_dst_change_changes_the_utc_overlap_start():
    before_us_dst = _evaluate(_epoch("2024-03-08T12:30:00"))
    after_us_dst = _evaluate(_epoch("2024-03-11T12:30:00"))
    assert before_us_dst.confidence == 0.7
    assert "new_york" not in before_us_dst.metrics["active_sessions"]
    assert after_us_dst.confidence == 1.0
    assert "new_york" in after_us_dst.metrics["active_sessions"]


def test_saturday_and_outside_allowed_hours_are_vetoed():
    saturday = _evaluate(_epoch("2024-03-23T13:00:00"))
    outside_allowed = _evaluate(_epoch("2024-03-20T03:00:00"))
    assert saturday.veto
    assert saturday.veto_reason == "outside allowed sessions"
    assert outside_allowed.veto
    assert "asia" in outside_allowed.metrics["active_sessions"]
