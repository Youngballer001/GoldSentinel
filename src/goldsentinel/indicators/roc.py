"""rate of change. Implemented in Phase 2. Inputs are closed bars only."""

import pandas as pd

from .ema import _validate_length, _validate_series


def roc(series: pd.Series, n: int = 12) -> pd.Series:
    """Return n-bar percentage rate of change for closed-bar values."""
    values = _validate_series(series)
    length = _validate_length(n)
    return (100 * (values.div(values.shift(length)) - 1)).astype("float64")
