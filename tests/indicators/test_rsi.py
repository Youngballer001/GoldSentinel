"""Tests for indicators/rsi.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.rsi import rsi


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


def reference(values, length):
    changes = np.diff(values, prepend=np.nan)
    up = np.where(changes > 0, changes, 0.0)
    down = np.where(changes < 0, -changes, 0.0)
    up[0] = np.nan
    down[0] = np.nan
    average_up = reference_rma(up, length)
    average_down = reference_rma(down, length)
    result = np.full(len(values), np.nan)
    for index, (gain, loss) in enumerate(zip(average_up, average_down)):
        if np.isnan(gain) or np.isnan(loss):
            continue
        result[index] = 100 if loss == 0 else 0 if gain == 0 else 100 - 100 / (1 + gain / loss)
    return result


def test_rsi_rising_and_falling_series():
    rising = rsi(pd.Series(np.arange(1, 10, dtype="float64")), 3)
    falling = rsi(pd.Series(np.arange(10, 1, -1, dtype="float64")), 3)
    assert rising.iloc[3:].eq(100).all()
    assert falling.iloc[3:].eq(0).all()


def test_rsi_matches_reference_and_no_lookahead():
    values = np.random.default_rng(19).normal(100, 2, 60)
    series = pd.Series(values)
    result = rsi(series, 7)
    np.testing.assert_allclose(result.to_numpy(), reference(values, 7), equal_nan=True)
    pd.testing.assert_series_equal(rsi(series.iloc[:38], 7), result.iloc[:38])


@pytest.mark.parametrize("length", [0, -1, 1.2, True])
def test_rsi_rejects_invalid_length(length):
    with pytest.raises(ValueError, match="length"):
        rsi(pd.Series([1.0, 2.0]), length)
