"""confirmed swing highs/lows. Implemented in Phase 2. Inputs must be closed bars."""

from numbers import Integral

import numpy as np
import pandas as pd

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
_SWING_COLUMNS = ("pivot_time", "confirmed_close_time", "kind", "price")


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
    try:
        high = pd.to_numeric(bars["high"], errors="raise").to_numpy(
            dtype="float64",
            na_value=np.nan,
        )
        low = pd.to_numeric(bars["low"], errors="raise").to_numpy(
            dtype="float64",
            na_value=np.nan,
        )
        times = times.to_numpy(dtype="int64")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("bar times, highs, and lows must be numeric") from exc
    return pd.DataFrame({"time": times, "high": high, "low": low}, index=bars.index)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return int(value)


def find_swings(
    bars: pd.DataFrame,
    tf_seconds: int,
    left: int = 3,
    right: int = 3,
) -> pd.DataFrame:
    """Find confirmed pivots using closed bars only; confirmation occurs after right bars."""
    frame = _validate_bars(bars)
    seconds = _positive_integer(tf_seconds, "tf_seconds")
    left_count = _positive_integer(left, "left")
    right_count = _positive_integer(right, "right")
    high = frame["high"].to_numpy(dtype="float64")
    low = frame["low"].to_numpy(dtype="float64")
    times = frame["time"].to_numpy(dtype="int64")
    swings = []

    for pivot in range(left_count, len(frame) - right_count):
        left_high = high[pivot - left_count:pivot]
        right_high = high[pivot + 1:pivot + right_count + 1]
        left_low = low[pivot - left_count:pivot]
        right_low = low[pivot + 1:pivot + right_count + 1]
        confirmed_close = int(times[pivot + right_count]) + seconds
        if (
            np.isfinite(high[pivot])
            and np.isfinite(left_high).all()
            and np.isfinite(right_high).all()
            and high[pivot] > np.max(left_high)
            and high[pivot] >= np.max(right_high)
        ):
            swings.append(
                (int(times[pivot]), confirmed_close, "high", float(high[pivot]))
            )
        if (
            np.isfinite(low[pivot])
            and np.isfinite(left_low).all()
            and np.isfinite(right_low).all()
            and low[pivot] < np.min(left_low)
            and low[pivot] <= np.min(right_low)
        ):
            swings.append(
                (int(times[pivot]), confirmed_close, "low", float(low[pivot]))
            )

    result = pd.DataFrame(swings, columns=_SWING_COLUMNS)
    if result.empty:
        return pd.DataFrame(
            {
                "pivot_time": pd.Series(dtype="int64"),
                "confirmed_close_time": pd.Series(dtype="int64"),
                "kind": pd.Series(dtype="object"),
                "price": pd.Series(dtype="float64"),
            }
        )
    result["kind"] = result["kind"].astype("object")
    result["price"] = result["price"].astype("float64")
    return result.sort_values(["pivot_time", "kind"], kind="stable").reset_index(drop=True)


def swings_known_at(swings: pd.DataFrame, as_of_utc: int) -> pd.DataFrame:
    """Return only pivots whose confirmation close is no later than as_of_utc."""
    if not isinstance(swings, pd.DataFrame):
        raise ValueError("swings must be a DataFrame")
    missing = [column for column in _SWING_COLUMNS if column not in swings.columns]
    if missing:
        raise ValueError(f"swings DataFrame is missing required columns: {', '.join(missing)}")
    confirmed = pd.to_numeric(swings["confirmed_close_time"], errors="coerce")
    if confirmed.isna().any():
        raise ValueError("confirmed_close_time values must be numeric")
    return swings.loc[confirmed <= int(as_of_utc)].copy()


def label_swings(swings: pd.DataFrame) -> pd.DataFrame:
    """Label each confirmed swing against the previous swing of the same kind."""
    if not isinstance(swings, pd.DataFrame):
        raise ValueError("swings must be a DataFrame")
    required = ("pivot_time", "kind", "price")
    missing = [column for column in required if column not in swings.columns]
    if missing:
        raise ValueError(f"swings DataFrame is missing required columns: {', '.join(missing)}")
    labels: list[str | None] = []
    previous: dict[str, float] = {}
    for kind, price in zip(swings["kind"], pd.to_numeric(swings["price"], errors="coerce")):
        if kind not in {"high", "low"} or pd.isna(price):
            raise ValueError("swings must contain high/low kinds and numeric prices")
        prior = previous.get(kind)
        if prior is None:
            labels.append(None)
        elif kind == "high":
            labels.append("HH" if price > prior else "LH")
        else:
            labels.append("LL" if price < prior else "HL")
        previous[kind] = float(price)
    result = swings.copy()
    result["label"] = pd.Series(labels, index=swings.index, dtype="object")
    return result
