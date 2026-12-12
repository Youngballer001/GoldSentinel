"""exponential moving average. Implemented in Phase 2. Inputs are closed bars only."""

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


def _recursive_average(series: pd.Series, n: int, alpha: float) -> pd.Series:
    values = _validate_series(series)
    length = _validate_length(n)
    data = values.to_numpy(dtype="float64", na_value=np.nan)
    output = np.full(len(data), np.nan, dtype="float64")
    previous = None
    seed: list[float] = []

    for index, value in enumerate(data):
        if np.isnan(value):
            if previous is None:
                seed = []
            continue
        if previous is None:
            seed.append(float(value))
            if len(seed) == length:
                previous = float(np.mean(seed))
                output[index] = previous
        else:
            previous = alpha * float(value) + (1 - alpha) * previous
            output[index] = previous

    return pd.Series(output, index=values.index, name=values.name, dtype="float64")


def ema(series: pd.Series, n: int) -> pd.Series:
    """Return the SMA-seeded EMA of closed-bar values."""
    length = _validate_length(n)
    return _recursive_average(series, length, 2 / (length + 1))


def rma(series: pd.Series, n: int) -> pd.Series:
    """Return the SMA-seeded Wilder moving average of closed-bar values."""
    length = _validate_length(n)
    return _recursive_average(series, length, 1 / length)
