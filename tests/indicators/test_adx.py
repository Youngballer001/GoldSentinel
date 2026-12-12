"""Tests for indicators/adx.py. Added in Phase 2."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.indicators.adx import adx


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


def rma(values, length):
    result = np.full(len(values), np.nan)
    previous = None
    seed = []
    for index, value in enumerate(values):
        if np.isnan(value):
            if previous is None:
                seed = []
            continue
        if previous is None:
            seed.append(value)
            if len(seed) == length:
                previous = float(np.mean(seed))
                result[index] = previous
        else:
            previous = (previous * (length - 1) + value) / length
            result[index] = previous
    return result


def reference(frame, length):
    highs = frame.high.to_numpy(dtype="float64")
    lows = frame.low.to_numpy(dtype="float64")
    closes = frame.close.to_numpy(dtype="float64")
    tr = np.full(len(frame), np.nan)
    plus = np.full(len(frame), np.nan)
    minus = np.full(len(frame), np.nan)
    for index in range(1, len(frame)):
        up = highs[index] - highs[index - 1]
        down = lows[index - 1] - lows[index]
        plus[index] = up if up > down and up > 0 else 0
        minus[index] = down if down > up and down > 0 else 0
        tr[index] = max(
            highs[index] - lows[index],
            abs(highs[index] - closes[index - 1]),
            abs(lows[index] - closes[index - 1]),
        )
    smooth_tr = rma(tr, length)
    plus_di = 100 * rma(plus, length) / smooth_tr
    minus_di = 100 * rma(minus, length) / smooth_tr
    total = plus_di + minus_di
    ratio = np.abs(plus_di - minus_di) / np.where(total == 0, 1, total)
    return np.column_stack((plus_di, minus_di, 100 * rma(ratio, length)))


def test_adx_matches_slow_reference_and_warmup():
    high = np.array([10, 12, 13, 15, 14, 16, 18, 17, 19, 20], dtype="float64")
    low = np.array([8, 9, 11, 12, 11, 13, 14, 14, 16, 17], dtype="float64")
    frame = bars(high, low, (high + low) / 2)
    result = adx(frame, 3)
    assert list(result.columns) == ["plus_di", "minus_di", "adx"]
    np.testing.assert_allclose(result.to_numpy(), reference(frame, 3), equal_nan=True)
    assert result["plus_di"].iloc[:3].isna().all()
    assert result["minus_di"].iloc[:3].isna().all()
    assert result["adx"].iloc[:5].isna().all()


def test_adx_no_lookahead():
    rng = np.random.default_rng(41)
    close = 100 + np.cumsum(rng.normal(size=60))
    high = close + rng.random(60)
    low = close - rng.random(60)
    frame = bars(high, low, close)
    result = adx(frame, 5)
    pd.testing.assert_frame_equal(adx(frame.iloc[:37], 5), result.iloc[:37])


@pytest.mark.parametrize("length", [0, 2.1, True])
def test_adx_rejects_invalid_length(length):
    with pytest.raises(ValueError, match="length"):
        adx(bars([2], [1], [1.5]), length)
