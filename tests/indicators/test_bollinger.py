"""Tests for indicators/bollinger.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.bollinger import bollinger


def reference(values, length, mult):
    output = np.full((len(values), 5), np.nan)
    for index in range(length - 1, len(values)):
        window = values[index - length + 1:index + 1]
        if np.isnan(window).any():
            continue
        middle = float(np.mean(window))
        deviation = float(np.std(window, ddof=0))
        upper = middle + mult * deviation
        lower = middle - mult * deviation
        output[index] = (
            middle,
            upper,
            lower,
            (upper - lower) / middle,
            (values[index] - lower) / (upper - lower) if upper != lower else np.nan,
        )
    return output


def test_bollinger_constant_series_has_zero_width_and_nan_percent_b():
    result = bollinger(pd.Series([5.0] * 6), 3, 2)
    assert result["width"].iloc[2:].eq(0).all()
    assert result["percent_b"].iloc[2:].isna().all()


def test_bollinger_matches_reference_and_no_lookahead():
    values = np.random.default_rng(5).normal(100, 4, 50)
    series = pd.Series(values)
    result = bollinger(series, 7, 2.25)
    assert list(result.columns) == ["mid", "upper", "lower", "width", "percent_b"]
    np.testing.assert_allclose(result.to_numpy(), reference(values, 7, 2.25), equal_nan=True)
    pd.testing.assert_frame_equal(bollinger(series.iloc[:33], 7, 2.25), result.iloc[:33])


@pytest.mark.parametrize("length", [0, 1.2, True])
def test_bollinger_rejects_invalid_length(length):
    with pytest.raises(ValueError, match="length"):
        bollinger(pd.Series([1.0, 2.0]), length)
