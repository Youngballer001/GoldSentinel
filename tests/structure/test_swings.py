"""Tests for structure/swings.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.structure.swings import find_swings, label_swings, swings_known_at


def bars(high, low):
    close = (np.asarray(high, dtype="float64") + np.asarray(low, dtype="float64")) / 2
    return pd.DataFrame(
        {
            "time": np.arange(len(close), dtype="int64") * 60,
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": np.ones(len(close), dtype="int64"),
            "spread": np.zeros(len(close), dtype="int64"),
            "real_volume": np.ones(len(close), dtype="int64"),
        }
    )


def test_swings_detect_both_pivots_and_confirmation_time():
    frame = bars([1, 3, 5, 5, 4], [3, 2, 1, 1, 2])
    result = find_swings(frame, 60, left=2, right=2)
    assert set(zip(result["pivot_time"], result["kind"])) == {
        (120, "high"),
        (120, "low"),
    }
    assert result["confirmed_close_time"].tolist() == [300, 300]
    assert set(swings_known_at(result, 299).index) == set()
    assert len(swings_known_at(result, 300)) == 2


def test_swing_ties_choose_earliest_equal_extreme():
    frame = bars([1, 4, 5, 5, 4, 2], [4, 2, 1, 1, 2, 4])
    result = find_swings(frame, 60, left=2, right=2)
    assert result.loc[result["kind"] == "high", "pivot_time"].tolist() == [120]
    assert result.loc[result["kind"] == "low", "pivot_time"].tolist() == [120]


def test_label_swings_compares_each_kind_to_previous_same_kind():
    swings = pd.DataFrame(
        {
            "pivot_time": [1, 2, 3, 4, 5, 6],
            "confirmed_close_time": [2, 3, 4, 5, 6, 7],
            "kind": ["high", "low", "high", "low", "high", "low"],
            "price": [10, 5, 12, 6, 11, 4],
        }
    )
    result = label_swings(swings)
    assert result["label"].tolist() == [None, None, "HH", "HL", "LH", "LL"]


def test_swings_are_non_repainting_on_random_walk_prefixes():
    rng = np.random.default_rng(2026)
    close = 100 + np.cumsum(rng.normal(size=250))
    high = close + rng.uniform(0.1, 2, size=len(close))
    low = close - rng.uniform(0.1, 2, size=len(close))
    frame = bars(high, low)
    full = find_swings(frame, 60, 3, 3)
    for cut in range(8, len(frame), 7):
        prefix = find_swings(frame.iloc[:cut], 60, 3, 3)
        as_of = int(frame.iloc[cut - 1]["time"]) + 60
        expected = swings_known_at(full, as_of).reset_index(drop=True)
        pd.testing.assert_frame_equal(prefix.reset_index(drop=True), expected)


@pytest.mark.parametrize(("tf_seconds", "left", "right"), [(0, 3, 3), (60, 0, 3), (60, 3, 1.5)])
def test_find_swings_rejects_invalid_lengths(tf_seconds, left, right):
    with pytest.raises(ValueError):
        find_swings(bars([1, 2, 1], [0, 1, 0]), tf_seconds, left, right)
