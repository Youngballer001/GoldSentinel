"""Tests for indicators/macd.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.macd import macd


def reference_ema(values, length):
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
            alpha = 2 / (length + 1)
            previous = alpha * value + (1 - alpha) * previous
            output[index] = previous
    return output


def reference_macd(values, fast, slow, signal_length):
    line = reference_ema(values, fast) - reference_ema(values, slow)
    signal = reference_ema(line, signal_length)
    return np.column_stack((line, signal, line - signal))


def test_macd_matches_reference_columns_and_warmup():
    values = np.linspace(20, 35, 100) + np.sin(np.arange(100))
    result = macd(pd.Series(values), 5, 11, 4)
    expected = reference_macd(values, 5, 11, 4)
    assert list(result.columns) == ["macd", "signal", "hist"]
    np.testing.assert_allclose(result.to_numpy(), expected, equal_nan=True)
    assert result.dtypes.tolist() == ["float64", "float64", "float64"]


def test_macd_no_lookahead():
    series = pd.Series(np.random.default_rng(20).normal(size=80))
    result = macd(series)
    pd.testing.assert_frame_equal(macd(series.iloc[:53]), result.iloc[:53])


@pytest.mark.parametrize(
    "kwargs",
    [{"fast": 0}, {"slow": 0}, {"signal": 0}, {"fast": 8, "slow": 8}],
)
def test_macd_rejects_invalid_lengths(kwargs):
    with pytest.raises(ValueError, match="length"):
        macd(pd.Series([1.0, 2.0]), **kwargs)
