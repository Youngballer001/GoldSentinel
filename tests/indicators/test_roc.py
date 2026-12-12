"""Tests for indicators/roc.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.roc import roc


def reference(values, length):
    output = np.full(len(values), np.nan)
    for index in range(length, len(values)):
        output[index] = 100 * (values[index] / values[index - length] - 1)
    return output


def test_roc_matches_reference_and_tiny_case():
    values = np.arange(1, 6, dtype="float64")
    result = roc(pd.Series(values), 2)
    np.testing.assert_allclose(
        result.to_numpy(),
        [np.nan, np.nan, 200, 100, 66.6666666667],
        equal_nan=True,
    )
    np.testing.assert_allclose(result.to_numpy(), reference(values, 2), equal_nan=True)
    assert result.iloc[2] == 200


def test_roc_no_lookahead():
    series = pd.Series(np.random.default_rng(6).normal(100, 1, 40))
    result = roc(series, 9)
    pd.testing.assert_series_equal(roc(series.iloc[:27], 9), result.iloc[:27])


@pytest.mark.parametrize("length", [0, 1.1, True])
def test_roc_rejects_invalid_length(length):
    with pytest.raises(ValueError, match="length"):
        roc(pd.Series([1.0, 2.0]), length)
