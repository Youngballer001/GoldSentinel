"""Tests for strategies/structure_break.py. Added in Phase 3."""

from dataclasses import replace

import pandas as pd

from goldsentinel.data.timeframes import parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.structure_break import StructureBreakStrategy
from goldsentinel.structure.swings import find_swings
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


def _context(bars):
    settings = load_settings()
    strategies = replace(
        settings.strategies,
        structure=replace(
            settings.strategies.structure,
            left=1,
            right=1,
            atr_n=2,
            min_swings=4,
        ),
    )
    return StrategyContext(strategies, settings.sessions, bars)


def test_hand_built_zigzag_has_bullish_labels_and_bos_up():
    highs = [11, 13, 11, 14, 12, 15, 13, 16, 16]
    lows = [9, 10, 8, 11, 9, 12, 10, 13, 11]
    close = [(high + low) / 2 for high, low in zip(highs, lows)]
    close[-1] = 15.8
    opens = [(high + low) / 2 for high, low in zip(highs, lows)]
    bars = make_bars(
        close,
        open_values=opens,
        high_values=highs,
        low_values=lows,
    )
    tf = parse("H1")
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    swings = find_swings(bars, tf.seconds, 1, 1)
    assert list(swings.loc[swings["kind"] == "high", "price"]) == [13.0, 14.0, 15.0, 16.0]
    result = StructureBreakStrategy().evaluate(bars, tf, as_of, _context(bars))
    assert result.valid
    assert result.vote > 0
    assert result.metrics["state"] == 1.0
    assert result.metrics["break"] == "BOS up"


def test_choch_up_and_down_use_most_recent_break(monkeypatch):
    tf = parse("H1")
    base = 1704067200
    bars = make_bars([10.0] * 9, start_utc=base)
    as_of = int(bars["time"].iloc[-1]) + tf.seconds
    module = __import__(
        "goldsentinel.strategies.structure_break",
        fromlist=["find_swings"],
    )

    def install_swings(high_prices, low_prices):
        rows = []
        for index, (high_price, low_price) in enumerate(
            zip(high_prices, low_prices), start=1
        ):
            rows.extend(
                [
                    (base + index * tf.seconds, base + (index + 2) * tf.seconds, "high", high_price),
                    (base + (index + 1) * tf.seconds, base + (index + 3) * tf.seconds, "low", low_price),
                ]
            )
        return pd.DataFrame(
            rows,
            columns=("pivot_time", "confirmed_close_time", "kind", "price"),
        ).sort_values("pivot_time", kind="stable").reset_index(drop=True)

    def run(state, last_close):
        bars.loc[len(bars) - 1, ["open", "high", "low", "close"]] = [
            last_close - 0.1,
            last_close + 0.5,
            last_close - 1.0,
            last_close,
        ]
        if state == "bearish":
            raw = install_swings([12.0, 11.0, 10.0], [8.0, 7.0, 6.0])
        else:
            raw = install_swings([8.0, 9.0, 10.0], [3.0, 4.0, 5.0])
        monkeypatch.setattr(module, "find_swings", lambda *args: raw)
        return StructureBreakStrategy().evaluate(bars, tf, as_of, _context(bars))

    assert run("bearish", 12.0).metrics["break"] == "CHoCH up"
    assert run("bullish", 3.0).metrics["break"] == "CHoCH down"


def test_tied_pivots_follow_phase_two_tie_rules():
    highs = [2, 4, 4, 3, 2]
    lows = [4, 1, 1, 2, 3]
    close = [(high + low) / 2 for high, low in zip(highs, lows)]
    bars = make_bars(close, high_values=highs, low_values=lows)
    swings = find_swings(bars, parse("H1").seconds, 1, 1)
    assert ((swings["kind"] == "high") & (swings["pivot_time"] == bars["time"].iloc[1])).any()
    assert ((swings["kind"] == "low") & (swings["pivot_time"] == bars["time"].iloc[1])).any()
