"""Tests for strategies/volatility.py. Added in Phase 3."""

import numpy as np

from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.volatility import VolatilityStrategy
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


def _bars_from_ranges(ranges):
    close = np.full(len(ranges), 100.0)
    half_range = np.asarray(ranges, dtype="float64") / 2.0
    return make_bars(
        close,
        high_values=close + half_range,
        low_values=close - half_range,
    )


def _evaluate(bars):
    settings = load_settings()
    ctx = StrategyContext(settings.strategies, settings.sessions, bars)
    tf = parse("H1")
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    return VolatilityStrategy().evaluate(bars, tf, as_of, ctx)


def test_constant_atr_uses_neutral_midrank():
    result = _evaluate(_bars_from_ranges(np.full(114, 2.0)))
    assert result.valid
    assert result.metrics["atr_pct"] == 50.0
    assert result.metrics["regime"] == "NORMAL"
    assert result.confidence == 1.0
    assert not result.veto


def test_floating_point_ties_use_configured_isclose_tolerance():
    ranges = np.linspace(2.0, 2.0 + 1e-10, 114)
    result = _evaluate(_bars_from_ranges(ranges))
    assert result.metrics["atr_pct"] == 50.0
    assert result.metrics["regime"] == "NORMAL"


def test_atr_spike_is_high_and_vetoes():
    ranges = np.concatenate([np.full(113, 2.0), [30.0]])
    result = _evaluate(_bars_from_ranges(ranges))
    assert result.metrics["atr_pct"] >= 95.0
    assert result.metrics["regime"] == "HIGH"
    assert result.veto
    assert result.veto_reason == "volatility too high/chaotic"


def test_atr_compression_is_low_and_vetoes():
    ranges = np.concatenate([np.full(100, 6.0), np.full(14, 0.1)])
    result = _evaluate(_bars_from_ranges(ranges))
    assert result.metrics["regime"] == "LOW"
    assert result.veto
    assert result.veto_reason == "market too quiet"
