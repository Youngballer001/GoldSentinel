"""moving average convergence divergence. Implemented in Phase 2. Inputs are closed bars only."""

import pandas as pd

from .ema import _validate_length, _validate_series, ema


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Return MACD, its SMA-seeded EMA signal, and histogram for closed bars."""
    values = _validate_series(series)
    fast_length = _validate_length(fast)
    slow_length = _validate_length(slow)
    signal_length = _validate_length(signal)
    if fast_length >= slow_length:
        raise ValueError("fast length must be less than slow length")

    line = ema(values, fast_length) - ema(values, slow_length)
    signal_line = ema(line, signal_length)
    return pd.DataFrame(
        {
            "macd": line.astype("float64"),
            "signal": signal_line.astype("float64"),
            "hist": (line - signal_line).astype("float64"),
        },
        index=values.index,
    )
