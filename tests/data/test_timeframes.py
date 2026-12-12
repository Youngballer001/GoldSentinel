"""Tests for data/timeframes.py. Added in Phase 1."""

import pandas as pd
import pytest

from goldsentinel.data.timeframes import chunk_ranges, closed_bars_only, is_aligned, parse


@pytest.mark.parametrize(
    "name,seconds",
    [("m1", 60), ("M5", 300), ("M15", 900), ("M30", 1800), ("H1", 3600), ("H4", 14400), ("D1", 86400)],
)
def test_parse(name, seconds):
    tf = parse(name)
    assert tf.seconds == seconds


def test_unknown_timeframe():
    with pytest.raises(ValueError):
        parse("M6")


def test_alignment_uses_server_offset():
    tf = parse("M5")
    assert is_aligned(300, tf, 0)
    assert is_aligned(300 + 3600, tf, 1)


def test_closed_bars_drop_forming_bar():
    tf = parse("M5")
    df = pd.DataFrame({"time": [1000, 1300]})
    result = closed_bars_only(df, tf, 1300)
    assert result["time"].tolist() == [1000]


@pytest.mark.parametrize(
    "tf_name,window",
    [("M1", 7), ("M5", 30), ("M15", 90), ("M30", 90), ("H1", 365), ("H4", 365), ("D1", 365)],
)
def test_chunk_ranges_exact_coverage(tf_name, window):
    tf = parse(tf_name)
    start = 1_700_000_000
    end = start + window * 86400 * 3
    chunks = chunk_ranges(start, end, tf)
    assert chunks[0][0] == start
    assert chunks[-1][1] == end
    assert all(left[1] == right[0] for left, right in zip(chunks, chunks[1:]))
