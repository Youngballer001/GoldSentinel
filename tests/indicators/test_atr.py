"""Tests for indicators/atr.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.atr import atr, true_range


def bars(high, low, close):
    return pd.DataFrame(
        {
            "time": np.arange(len(high), dtype="int64") * 60,
            "open": close,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": np.ones(len(high), dtype="int64"),
            "spread": np.zeros(len(high), dtype="int64"),
            "real_volume": np.ones(len(high), dtype="int64"),
        }
    )


def reference_rma(values, length):
    output = np.full(len(values), np.nan)
    previous = None
    run = []
    for index, value in enumerate(values):
        if np.isnan(value):
            if previous is None:
                run = []
            continue
        if previous is None:
            run.append(value)
            if len(run) == length:
                previous = float(np.mean(run))
                output[index] = previous
        else:
            previous = (previous * (length - 1) + value) / length
            output[index] = previous
    return output


def reference_true_range(frame):
    result = []
    for index in range(len(frame)):
        row = frame.iloc[index]
        if index == 0:
            result.append(row.high - row.low)
        else:
            previous_close = frame.iloc[index - 1].close
            result.append(
                max(
                    row.high - row.low,
                    abs(row.high - previous_close),
                    abs(row.low - previous_close),
                )
            )
    return np.asarray(result, dtype="float64")


def test_true_range_and_atr_match_reference():
    frame = bars([11, 12, 13, 14, 15], [9, 10, 11, 12, 13], [10, 11, 12, 13, 14])
    tr = true_range(frame)
    np.testing.assert_allclose(tr.to_numpy(), reference_true_range(frame))
    result = atr(frame, 3)
    np.testing.assert_allclose(
        result.to_numpy(),
        reference_rma(reference_true_range(frame), 3),
        equal_nan=True,
    )
    assert result.iloc[2] == 2.0


def test_atr_no_lookahead():
    frame = bars(
        [11, 12, 11, 14, 15, 13, 17],
        [9, 10, 8, 12, 13, 11, 14],
        [10, 11, 9, 13, 14, 12, 16],
    )
    pd.testing.assert_series_equal(atr(frame.iloc[:5], 3), atr(frame, 3).iloc[:5])


@pytest.mark.parametrize("length", [0, 2.5, True])
def test_atr_rejects_invalid_length(length):
    with pytest.raises(ValueError, match="length"):
        atr(bars([2], [1], [1.5]), length)


def test_true_range_rejects_unsorted_times():
    frame = bars([2, 3], [1, 2], [1.5, 2.5])
    frame.loc[1, "time"] = -60
    with pytest.raises(ValueError, match="ascending"):
        true_range(frame)
