"""Tests for strategies/trend.py. Added in Phase 3."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.trend import TrendStrategy
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


def _trend_bars(close):
    values = np.asarray(close, dtype="float64")
    open_values = values - 0.05
    return make_bars(
        values,
        open_values=open_values,
        high_values=values + 0.5,
        low_values=values - 0.5,
    )


def _context(bars):
    settings = load_settings()
    return StrategyContext(settings.strategies, settings.sessions, bars)


def _evaluate(close):
    bars = _trend_bars(close)
    tf = parse("H1")
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    result = TrendStrategy().evaluate(bars, tf, as_of, _context(bars))
    return result


def test_strong_uptrend_and_downtrend_votes_in_expected_directions():
    up = np.linspace(100.0, 180.0, 260)
    down = np.linspace(180.0, 100.0, 260)
    assert _evaluate(up).vote > 0.7
    assert _evaluate(down).vote < -0.7


def test_sideways_noise_has_small_vote():
    rng = np.random.default_rng(815)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.03, 260))
    assert abs(_evaluate(close).vote) < 0.3


def test_di_disagreement_halves_vote_and_confidence(monkeypatch):
    bars = _trend_bars(np.linspace(100.0, 180.0, 260))
    tf = parse("H1")
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    module = __import__("goldsentinel.strategies.trend", fromlist=["adx"])

    def opposing_adx(frame, n):
        return pd.DataFrame(
            {
                "plus_di": np.zeros(len(frame)),
                "minus_di": np.full(len(frame), 30.0),
                "adx": np.full(len(frame), 25.0),
            },
            index=frame.index,
        )

    monkeypatch.setattr(module, "adx", opposing_adx)
    result = TrendStrategy().evaluate(bars, tf, as_of, _context(bars))
    settings = load_settings().strategies.trend
    strength = (25.0 - settings.adx_lo) / (settings.adx_hi - settings.adx_lo)
    assert result.vote == pytest.approx(0.5 * (0.25 + 0.75 * strength))
    assert result.confidence == pytest.approx(0.5 * (0.3 + 0.7 * strength))
    assert any("disagree" in reason for reason in result.reasons)
