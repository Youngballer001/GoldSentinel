"""Tests for strategies/base.py. Added in Phase 3."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from goldsentinel.data.store import DataValidationError
from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext, StrategyResult
from goldsentinel.strategies.levels import LevelsStrategy
from goldsentinel.strategies.momentum import MomentumStrategy
from goldsentinel.strategies.session import SessionStrategy
from goldsentinel.strategies.structure_break import StructureBreakStrategy
from goldsentinel.strategies.trend import TrendStrategy
from goldsentinel.strategies.volatility import VolatilityStrategy
from goldsentinel.utils.config import load_settings

_SETTINGS = load_settings()


def make_bars(
    close,
    tf_name="H1",
    start_utc=1704067200,
    open_values=None,
    high_values=None,
    low_values=None,
):
    tf = parse(tf_name)
    closes = np.asarray(close, dtype="float64")
    opens = closes.copy() if open_values is None else np.asarray(open_values, dtype="float64")
    highs = closes + 1.0 if high_values is None else np.asarray(high_values, dtype="float64")
    lows = closes - 1.0 if low_values is None else np.asarray(low_values, dtype="float64")
    return pd.DataFrame(
        {
            "time": np.arange(len(closes), dtype="int64") * tf.seconds + start_utc,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "tick_volume": np.ones(len(closes), dtype="int64"),
            "spread": np.zeros(len(closes), dtype="int64"),
            "real_volume": np.zeros(len(closes), dtype="int64"),
        }
    )


def make_random_bars(seed, count=420, tf_name="H1"):
    rng = np.random.default_rng(seed)
    close = 200.0 + np.cumsum(rng.normal(0.0, 0.3, count))
    spread = rng.uniform(0.2, 1.0, count)
    open_values = close + rng.normal(0.0, 0.05, count)
    high = np.maximum(open_values, close) + spread
    low = np.minimum(open_values, close) - spread
    return make_bars(close, tf_name, open_values=open_values, high_values=high, low_values=low)


def make_context(h1_bars=None):
    return StrategyContext(
        strategies=_SETTINGS.strategies,
        sessions=_SETTINGS.sessions,
        h1_bars=h1_bars,
    )


def all_strategies():
    return (
        TrendStrategy(),
        StructureBreakStrategy(),
        LevelsStrategy(),
        MomentumStrategy(),
        VolatilityStrategy(),
        SessionStrategy(),
    )


def test_result_bounds_and_invalid_result_invariant():
    StrategyResult(
        name="test",
        timeframe="H1",
        as_of_utc=1,
        bar_time=0,
        vote=-1.0,
        confidence=1.0,
        reasons=(),
        metrics={"count": 1.5, "ok": True},
        valid=True,
    )
    with pytest.raises(ValueError, match="vote"):
        StrategyResult("test", "H1", 1, None, 1.01, 0.0, (), {}, True)
    with pytest.raises(ValueError, match="confidence"):
        StrategyResult("test", "H1", 1, None, 0.0, float("nan"), (), {}, True)
    with pytest.raises(ValueError, match="invalid results"):
        StrategyResult("test", "H1", 1, None, 0.1, 0.0, (), {}, False)
    result = StrategyResult("test", "H1", 1, None, 0.0, 0.0, (), {}, False)
    with pytest.raises(FrozenInstanceError):
        result.vote = 1.0


def test_every_strategy_is_bounded_deterministic_for_50_random_walks():
    tf = parse("H1")
    settings = _SETTINGS.strategies
    strategies = all_strategies()
    for seed in range(50):
        bars = make_random_bars(seed)
        as_of = int(bars["time"].iloc[-1]) + tf.seconds
        ctx = make_context(bars)
        for strategy in strategies:
            first = strategy.evaluate(bars, tf, as_of, ctx)
            if seed == 0:
                assert first == strategy.evaluate(bars, tf, as_of, ctx)
            assert -1.0 <= first.vote <= 1.0
            assert 0.0 <= first.confidence <= 1.0
            assert np.isfinite(first.vote)
            assert np.isfinite(first.confidence)
            assert all(
                not isinstance(value, float) or np.isfinite(value)
                for value in first.metrics.values()
            )
            if not first.valid:
                assert first.vote == 0.0
                assert first.confidence == 0.0
    bars = make_random_bars(0)
    for strategy in strategies:
        needed = strategy.min_bars(settings)
        if needed > 0:
            short = bars.iloc[: needed - 1]
            short_as_of = int(short["time"].iloc[-1]) + tf.seconds
            result = strategy.evaluate(
                short,
                tf,
                short_as_of,
                make_context(short),
            )
            assert not result.valid
            assert (result.vote, result.confidence) == (0.0, 0.0)
            assert result.reasons == (
                f"insufficient data: need {needed} closed bars, have {len(short)}",
            )


def test_every_strategy_ignores_future_and_forming_bars():
    tf = parse("H1")
    bars = make_random_bars(113)
    ctx = make_context(bars)
    for strategy in all_strategies():
        for closed_count in (260, 320, 400):
            as_of = int(bars["time"].iloc[closed_count - 1]) + tf.seconds
            prefix = bars.iloc[:closed_count]
            expected = strategy.evaluate(bars, tf, as_of, ctx)
            actual = strategy.evaluate(prefix, tf, as_of, ctx)
            assert actual == expected

            forming = make_bars(
                [float(bars["close"].iloc[closed_count - 1]) + 0.25],
                start_utc=as_of,
            )
            with_forming = pd.concat([prefix, forming], ignore_index=True)
            assert strategy.evaluate(with_forming, tf, as_of, ctx) == expected


def test_bad_closed_bars_raise_data_validation_error():
    tf = parse("H1")
    bars = make_random_bars(4, count=240)
    bars.loc[1, "time"] = bars.loc[0, "time"]
    as_of = int(bars["time"].max()) + tf.seconds
    with pytest.raises(DataValidationError, match="DUPLICATE_TIMES"):
        TrendStrategy().evaluate(bars, tf, as_of, make_context())


def test_invalid_forming_bar_is_ignored():
    tf = parse("H1")
    bars = make_random_bars(7, count=260)
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    forming = make_bars([float(bars["close"].iloc[-1])], start_utc=as_of)
    forming.loc[0, ["open", "high", "low", "close"]] = [-1.0, -2.0, -3.0, -1.5]
    with_forming = pd.concat([bars, forming], ignore_index=True)
    ctx = make_context()
    strategy = TrendStrategy()
    assert strategy.evaluate(with_forming, tf, as_of, ctx) == strategy.evaluate(
        bars, tf, as_of, ctx
    )
