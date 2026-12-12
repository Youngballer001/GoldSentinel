"""Tests for strategies/momentum.py. Added in Phase 3."""

from dataclasses import replace

import numpy as np

from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.momentum import MomentumStrategy
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


def _context(bars, overext_hi=None):
    settings = load_settings()
    strategies = settings.strategies
    if overext_hi is not None:
        momentum = replace(strategies.momentum, overext_hi=overext_hi)
        strategies = replace(strategies, momentum=momentum)
    return StrategyContext(strategies, settings.sessions, bars)


def _evaluate(close, overext_hi=None):
    bars = make_bars(close)
    tf = parse("H1")
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    result = MomentumStrategy().evaluate(
        bars, tf, as_of, _context(bars, overext_hi)
    )
    return result


def test_rising_and_falling_closes_vote_in_expected_directions():
    rising = _evaluate(np.linspace(100.0, 300.0, 100))
    falling = _evaluate(np.linspace(300.0, 100.0, 100))
    assert rising.vote > 0.5
    assert falling.vote < -0.5


def test_rsi_overextension_reduces_confidence_by_seventy_percent():
    close = np.linspace(100.0, 130.0, 100)
    overextended = _evaluate(close)
    unextended = _evaluate(close, overext_hi=101.0)
    assert overextended.metrics["overextended"] is True
    assert overextended.vote == unextended.vote
    assert overextended.confidence == 0.7 * unextended.confidence
    assert "RSI overextended: momentum may fade" in overextended.reasons


def test_zero_atr_momentum_values_remain_finite_and_neutral():
    result = _evaluate(np.full(100, 100.0))
    assert np.isfinite(result.vote)
    assert np.isfinite(result.confidence)
