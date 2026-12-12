"""average directional index. Implemented in Phase 2. DataFrame inputs must contain closed bars."""

import numpy as np
import pandas as pd

from .atr import _price_column, _validate_bars
from .ema import _validate_length, rma


def adx(bars: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Return Wilder +DI, -DI, and ADX for closed bars."""
    length = _validate_length(n)
    frame = _validate_bars(bars)
    high = _price_column(frame, "high").to_numpy(dtype="float64")
    low = _price_column(frame, "low").to_numpy(dtype="float64")
    close = _price_column(frame, "close").to_numpy(dtype="float64")

    tr_values = np.full(len(frame), np.nan, dtype="float64")
    plus_values = np.full(len(frame), np.nan, dtype="float64")
    minus_values = np.full(len(frame), np.nan, dtype="float64")
    for index in range(1, len(frame)):
        up = high[index] - high[index - 1]
        down = low[index - 1] - low[index]
        plus_values[index] = up if up > down and up > 0 else 0.0
        minus_values[index] = down if down > up and down > 0 else 0.0
        tr_values[index] = max(
            high[index] - low[index],
            abs(high[index] - close[index - 1]),
            abs(low[index] - close[index - 1]),
        )

    index = frame.index
    tr_average = rma(pd.Series(tr_values, index=index), length)
    plus_average = rma(pd.Series(plus_values, index=index), length)
    minus_average = rma(pd.Series(minus_values, index=index), length)
    plus_di = (100 * plus_average.div(tr_average.where(tr_average != 0))).astype("float64")
    minus_di = (100 * minus_average.div(tr_average.where(tr_average != 0))).astype("float64")
    di_sum = plus_di + minus_di
    ratio = (plus_di - minus_di).abs().div(di_sum.where(di_sum != 0, 1.0))
    direction = (100 * rma(ratio, length)).astype("float64")
    return pd.DataFrame(
        {
            "plus_di": plus_di,
            "minus_di": minus_di,
            "adx": direction,
        },
        index=index,
    )
