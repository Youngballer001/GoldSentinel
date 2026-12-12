"""Tests for strategies/levels.py. Added in Phase 3."""

import numpy as np
import pandas as pd

from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.levels import LevelsStrategy
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


_MONDAY = 1704067200


def _context(h1_bars):
    settings = load_settings()
    return StrategyContext(settings.strategies, {}, h1_bars)


def _bars_with_previous_day_range(last_bar):
    tf = parse("M15")
    close = np.full(145, 100.0)
    high = np.full(145, 101.0)
    low = np.full(145, 99.0)
    open_values = np.full(145, 100.0)
    open_values[-1], high[-1], low[-1], close[-1] = last_bar
    current = make_bars(
        close,
        tf_name="M15",
        start_utc=_MONDAY,
        open_values=open_values,
        high_values=high,
        low_values=low,
    )

    h1_close = np.full(36, 100.0)
    h1_high = np.full(36, 101.0)
    h1_low = np.full(36, 99.0)
    h1_high[10], h1_low[10] = 105.0, 95.0
    h1_high[30], h1_low[30] = 102.0, 98.0
    h1 = make_bars(
        h1_close,
        tf_name="H1",
        start_utc=_MONDAY,
        high_values=h1_high,
        low_values=h1_low,
    )
    return current, h1, int(current["time"].iloc[-1]) + tf.seconds


def test_previous_day_low_rejection_votes_bullish_with_level_reason():
    bars, h1, as_of = _bars_with_previous_day_range((96.5, 98.5, 94.5, 98.0))
    result = LevelsStrategy().evaluate(
        bars, parse("M15"), as_of, _context(h1)
    )
    assert result.valid
    assert result.vote > 0
    assert any("bullish rejection at previous-day low 95.00" in item for item in result.reasons)


def test_previous_day_high_rejection_votes_bearish():
    bars, h1, as_of = _bars_with_previous_day_range((104.0, 105.5, 102.5, 103.0))
    result = LevelsStrategy().evaluate(
        bars, parse("M15"), as_of, _context(h1)
    )
    assert result.vote < 0
    assert any("bearish rejection at previous-day high 105.00" in item for item in result.reasons)


def test_offsetting_level_rejections_cancel():
    bars, h1, as_of = _bars_with_previous_day_range((100.0, 106.0, 94.0, 100.0))
    result = LevelsStrategy().evaluate(
        bars, parse("M15"), as_of, _context(h1)
    )
    assert result.vote == 0.0
    assert result.confidence == 0.0
    assert any("bullish rejection at previous-day low" in item for item in result.reasons)
    assert any("bearish rejection at previous-day high" in item for item in result.reasons)


def test_missing_h1_context_is_reported():
    bars, _, as_of = _bars_with_previous_day_range((100.0, 101.0, 99.0, 100.0))
    result = LevelsStrategy().evaluate(
        bars, parse("M15"), as_of, _context(None)
    )
    assert result.metrics["levels_missing"] is True
    assert any("H1 context bars are unavailable" in item for item in result.reasons)
