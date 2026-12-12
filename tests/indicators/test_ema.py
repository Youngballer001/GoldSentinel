"""Tests for indicators/ema.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.ema import ema, rma


def reference(values, length, alpha):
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
            previous = alpha * value + (1 - alpha) * previous
            output[index] = previous
    return output


@pytest.mark.parametrize(("function", "alpha"), [(ema, 0.5), (rma, 1 / 3)])
def test_seeded_average_and_first_recursive_step(function, alpha):
    values = np.array([np.nan, 1, 2, 3, 4], dtype="float64")
    result = function(pd.Series(values), 3)
    np.testing.assert_allclose(result.to_numpy(), reference(values, 3, alpha), equal_nan=True)
    assert result.iloc[3] == 2.0
    assert result.iloc[4] == pytest.approx(alpha * 4 + (1 - alpha) * 2)


@pytest.mark.parametrize("function", [ema, rma])
def test_recursive_average_no_lookahead(function):
    series = pd.Series(np.random.default_rng(8).normal(size=50))
    result = function(series, 9)
    pd.testing.assert_series_equal(function(series.iloc[:31], 9), result.iloc[:31])


@pytest.mark.parametrize("function", [ema, rma])
@pytest.mark.parametrize("length", [0, -2, 2.5, True])
def test_recursive_averages_reject_invalid_length(function, length):
    with pytest.raises(ValueError, match="length"):
        function(pd.Series([1.0]), length)


def test_ema_seeds_after_consecutive_non_nan_values():
    result = ema(pd.Series([np.nan, 1.0, np.nan, 2.0, 3.0, 4.0]), 3)
    assert result.iloc[:5].isna().all()
    assert result.iloc[5] == 3.0
