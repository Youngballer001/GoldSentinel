"""Tests for indicators/sma.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.sma import sma


def reference(values, length):
    output = np.full(len(values), np.nan, dtype="float64")
    for index in range(length - 1, len(values)):
        window = values[index - length + 1:index + 1]
        if not np.isnan(window).any():
            output[index] = np.mean(window)
    return output


def test_sma_matches_slow_reference_and_tiny_case():
    values = np.arange(1, 6, dtype="float64")
    result = sma(pd.Series(values), 3)
    np.testing.assert_allclose(result.to_numpy(), [np.nan, np.nan, 2, 3, 4], equal_nan=True)
    np.testing.assert_allclose(result.to_numpy(), reference(values, 3), equal_nan=True)
    assert result.dtype == "float64"


def test_sma_no_lookahead_and_preserves_index():
    series = pd.Series(np.random.default_rng(42).normal(size=40), index=range(100, 140))
    full = sma(series, 7)
    pd.testing.assert_series_equal(sma(series.iloc[:23], 7), full.iloc[:23])


@pytest.mark.parametrize("length", [0, -1, 1.5, True])
def test_sma_rejects_invalid_length(length):
    with pytest.raises(ValueError, match="length"):
        sma(pd.Series([1.0, 2.0]), length)


def test_sma_rejects_nonascending_or_duplicate_index():
    with pytest.raises(ValueError, match="index"):
        sma(pd.Series([1.0, 2.0], index=[2, 1]), 1)
    with pytest.raises(ValueError, match="index"):
        sma(pd.Series([1.0, 2.0], index=[1, 1]), 1)
