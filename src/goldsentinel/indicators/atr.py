"""average true range. Implemented in Phase 2. DataFrame inputs must contain closed bars."""

import pandas as pd

from .ema import _validate_length, rma

_REQUIRED_COLUMNS = (
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
)


def _validate_bars(bars: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(bars, pd.DataFrame):
        raise ValueError("input must be a bars DataFrame")
    missing = [column for column in _REQUIRED_COLUMNS if column not in bars.columns]
    if missing:
        raise ValueError(f"bars DataFrame is missing required columns: {', '.join(missing)}")
    times = pd.to_numeric(bars["time"], errors="coerce")
    if times.isna().any():
        raise ValueError("bar times must be numeric")
    if pd.api.types.is_bool_dtype(times.dtype) or pd.api.types.is_complex_dtype(times.dtype):
        raise ValueError("bar times must be integer UTC epochs")
    if (times % 1 != 0).any():
        raise ValueError("bar times must be integer UTC epochs")
    if not times.is_monotonic_increasing:
        raise ValueError("bar times must be ascending")
    if times.duplicated().any():
        raise ValueError("bar times must be unique")
    return bars


def _price_column(bars: pd.DataFrame, column: str) -> pd.Series:
    try:
        values = pd.to_numeric(bars[column], errors="raise")
        if pd.api.types.is_complex_dtype(values.dtype):
            raise TypeError("complex values are not supported")
        return values.astype("float64")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bars column '{column}' must be numeric") from exc


def true_range(bars: pd.DataFrame) -> pd.Series:
    """Return true range for closed bars; the first bar uses high minus low."""
    frame = _validate_bars(bars)
    high = _price_column(frame, "high")
    low = _price_column(frame, "low")
    close = _price_column(frame, "close")
    previous_close = close.shift(1)
    ranges = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1, skipna=True).astype("float64").rename("true_range")


def atr(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    """Return Wilder ATR for closed bars."""
    length = _validate_length(n)
    return rma(true_range(bars), length).rename("atr").astype("float64")
