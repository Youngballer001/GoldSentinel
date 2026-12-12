"""simple moving average. Implemented in Phase 2. Inputs are closed bars only."""

from numbers import Integral

import numpy as np
import pandas as pd


def _validate_series(series: pd.Series) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise ValueError("input must be a pandas Series")
    try:
        valid_index = series.index.is_unique and series.index.is_monotonic_increasing
    except (TypeError, ValueError):
        valid_index = False
    if not valid_index:
        raise ValueError("Series index must be ascending and unique")
    try:
        numeric = pd.to_numeric(series, errors="raise")
        if pd.api.types.is_complex_dtype(numeric.dtype):
            raise TypeError("complex values are not supported")
        return pd.Series(
            numeric.to_numpy(dtype="float64", na_value=np.nan),
            index=series.index,
            name=series.name,
            dtype="float64",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("Series values must be numeric") from exc


def _validate_length(length: int) -> int:
    if isinstance(length, bool) or not isinstance(length, Integral) or length < 1:
        raise ValueError("length must be an integer >= 1")
    return int(length)


def sma(series: pd.Series, n: int) -> pd.Series:
    """Return the n-bar simple moving average; inputs must be closed bars."""
    values = _validate_series(series)
    length = _validate_length(n)
    return values.rolling(window=length, min_periods=length).mean().astype("float64")
