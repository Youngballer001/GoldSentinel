"""Bollinger bands. Implemented in Phase 2. Inputs are closed bars only."""

import math
from numbers import Real

import pandas as pd

from .ema import _validate_length, _validate_series
from .sma import sma


def bollinger(
    series: pd.Series,
    n: int = 20,
    mult: float = 2.0,
) -> pd.DataFrame:
    """Return population-standard-deviation Bollinger bands for closed bars."""
    values = _validate_series(series)
    length = _validate_length(n)
    if isinstance(mult, bool) or not isinstance(mult, Real):
        raise ValueError("mult must be a finite number")
    try:
        multiplier = float(mult)
    except OverflowError as exc:
        raise ValueError("mult must be a finite number") from exc
    if not math.isfinite(multiplier):
        raise ValueError("mult must be a finite number")

    middle = sma(values, length)
    deviation = values.rolling(window=length, min_periods=length).std(ddof=0)
    upper = middle + multiplier * deviation
    lower = middle - multiplier * deviation
    width = (upper - lower).div(middle.where(middle != 0))
    spread = upper - lower
    percent_b = (values - lower).div(spread.where(spread != 0))
    return pd.DataFrame(
        {
            "mid": middle.astype("float64"),
            "upper": upper.astype("float64"),
            "lower": lower.astype("float64"),
            "width": width.astype("float64"),
            "percent_b": percent_b.astype("float64"),
        },
        index=values.index,
    )
