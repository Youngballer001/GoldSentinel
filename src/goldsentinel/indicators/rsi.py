"""relative strength index. Implemented in Phase 2. Inputs are closed bars only."""

import numpy as np
import pandas as pd

from .ema import _validate_length, _validate_series, rma


def rsi(series: pd.Series, n: int = 14) -> pd.Series:
    """Return Wilder RSI for closed-bar values."""
    values = _validate_series(series)
    length = _validate_length(n)
    change = values.diff()
    average_up = rma(change.clip(lower=0), length).to_numpy(dtype="float64")
    average_down = rma((-change).clip(lower=0), length).to_numpy(dtype="float64")
    result = np.full(len(values), np.nan, dtype="float64")
    valid = ~np.isnan(average_up) & ~np.isnan(average_down)
    no_loss = valid & (average_down == 0)
    no_gain = valid & (average_up == 0) & ~no_loss
    regular = valid & ~no_loss & ~no_gain
    result[no_loss] = 100.0
    result[no_gain] = 0.0
    result[regular] = 100 - 100 / (
        1 + average_up[regular] / average_down[regular]
    )
    return pd.Series(result, index=values.index, name=values.name, dtype="float64")
