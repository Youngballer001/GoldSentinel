"""support/resistance, previous day/week and session highs/lows, round numbers. Implemented in Phase 2. Inputs must be closed bars."""

from datetime import date, datetime, time, timedelta, timezone
import math
from numbers import Integral, Real
from typing import Any, Callable, Hashable, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from goldsentinel.utils.config import SessionSettings, Settings

from .sessions import session_window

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


def _through_time(bars: pd.DataFrame, as_of_utc: int) -> pd.DataFrame:
    frame = _validate_bars(bars)
    return frame.loc[pd.to_numeric(frame["time"], errors="coerce") <= int(as_of_utc)]


def trading_day(utc_epoch: int) -> date:
    """Return the UTC trading date, mapping all Sunday timestamps to Monday."""
    current = datetime.fromtimestamp(int(utc_epoch), timezone.utc).date()
    if current.weekday() == 6:
        return current + timedelta(days=1)
    return current


def trading_week(utc_epoch: int) -> tuple[int, int]:
    """Return the ISO year and week of the trading date."""
    iso = trading_day(utc_epoch).isocalendar()
    return iso.year, iso.week


def aggregate_ohlc(
    bars: pd.DataFrame,
    key_fn: Callable[[int], Hashable],
) -> pd.DataFrame:
    """Aggregate ascending closed bars by applying key_fn to each UTC open time."""
    frame = _validate_bars(bars)
    groups: dict[Hashable, list[tuple[int, float, float, float, float]]] = {}
    try:
        time_values = pd.to_numeric(frame["time"], errors="raise").to_numpy(
            dtype="int64"
        )
        ohlc = []
        for column in ("open", "high", "low", "close"):
            values = pd.to_numeric(frame[column], errors="raise")
            if pd.api.types.is_complex_dtype(values.dtype):
                raise TypeError("complex prices are not supported")
            ohlc.append(values.to_numpy(dtype="float64", na_value=np.nan))
        for timestamp, open_price, high, low, close in zip(time_values, *ohlc):
            key = key_fn(int(timestamp))
            groups.setdefault(key, []).append(
                (
                    int(timestamp),
                    float(open_price),
                    float(high),
                    float(low),
                    float(close),
                )
            )
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("bars must contain numeric OHLC values and key_fn must accept UTC times") from exc

    records = []
    for key, rows in groups.items():
        records.append(
            {
                "key": key,
                "start_time": rows[0][0],
                "end_time": rows[-1][0],
                "open": rows[0][1],
                "high": max(row[2] for row in rows),
                "low": min(row[3] for row in rows),
                "close": rows[-1][4],
                "bars": len(rows),
            }
        )
    records.sort(key=lambda item: item["start_time"])
    return pd.DataFrame(
        records,
        columns=["key", "start_time", "end_time", "open", "high", "low", "close", "bars"],
    )


def _period_levels(
    bars: pd.DataFrame,
    as_of_utc: int,
    key_fn: Callable[[int], Hashable],
    current: bool,
) -> dict | None:
    frame = _through_time(bars, as_of_utc)
    if frame.empty:
        return None
    target_key = key_fn(int(as_of_utc))
    aggregated = aggregate_ohlc(frame, key_fn)
    keys: list[Any] = aggregated["key"].tolist()
    mask: list[bool] = [
        bool(key == target_key) if current else bool(key < target_key)
        for key in keys
    ]
    candidates = aggregated.loc[mask]
    if candidates.empty:
        return None
    row = candidates.iloc[-1].to_dict()
    if current:
        return {
            "high": float(row["high"]),
            "low": float(row["low"]),
            "open": float(row["open"]),
        }
    return {
        "key": row["key"],
        "high": float(row["high"]),
        "low": float(row["low"]),
        "close": float(row["close"]),
        "start_time": int(row["start_time"]),
    }


def previous_day_levels(bars: pd.DataFrame, as_of_utc: int) -> dict | None:
    """Return the latest completed trading-day OHLC levels before as_of_utc."""
    return _period_levels(bars, as_of_utc, trading_day, current=False)


def previous_week_levels(bars: pd.DataFrame, as_of_utc: int) -> dict | None:
    """Return the latest completed trading-week OHLC levels before as_of_utc."""
    return _period_levels(bars, as_of_utc, trading_week, current=False)


def current_day_levels(bars: pd.DataFrame, as_of_utc: int) -> dict | None:
    """Return current trading-day high, low, and open through as_of_utc."""
    return _period_levels(bars, as_of_utc, trading_day, current=True)


def current_week_levels(bars: pd.DataFrame, as_of_utc: int) -> dict | None:
    """Return current trading-week high, low, and open through as_of_utc."""
    return _period_levels(bars, as_of_utc, trading_week, current=True)


def session_levels(
    bars: pd.DataFrame,
    as_of_utc: int,
    name: str,
    cfg: Mapping[str, SessionSettings] | Settings,
) -> dict | None:
    """Return OHLC extremes for the most recent session window started by as_of_utc."""
    sessions = getattr(cfg, "sessions", cfg)
    if not isinstance(sessions, Mapping):
        raise ValueError("cfg must be a mapping of session names to settings")
    try:
        session = sessions[name]
    except KeyError as exc:
        raise ValueError(f"unknown session: {name}") from exc
    if not isinstance(session, SessionSettings):
        raise ValueError(f"session '{name}' must be a SessionSettings value")

    frame = _through_time(bars, as_of_utc)
    if frame.empty:
        return None

    zone = ZoneInfo(session.tz)
    local_now = datetime.fromtimestamp(int(as_of_utc), timezone.utc).astimezone(zone)
    session_bounds = None
    for offset in range(8):
        candidate = local_now.date() - timedelta(days=offset)
        if candidate.weekday() > 4:
            continue
        probe = int(datetime.combine(candidate, time(12, tzinfo=zone)).timestamp())
        start, end = session_window(probe, name, cfg)
        if start <= int(as_of_utc):
            session_bounds = start, end
            break
    if session_bounds is None:
        return None
    start, end = session_bounds
    times = pd.to_numeric(frame["time"], errors="coerce")
    selected = frame.loc[(times >= start) & (times < end)]
    if selected.empty:
        return None
    return {
        "high": float(pd.to_numeric(selected["high"], errors="raise").max()),
        "low": float(pd.to_numeric(selected["low"], errors="raise").min()),
        "start": start,
        "end": end,
        "complete": int(as_of_utc) >= end,
    }


def round_levels(price: float, steps: tuple[int, ...] = (10, 50, 100)) -> list[dict]:
    """Return nearest inclusive-below and strict-above price multiples."""
    if isinstance(price, bool) or not isinstance(price, Real):
        raise ValueError("price must be a finite number")
    numeric_price = float(price)
    if not math.isfinite(numeric_price):
        raise ValueError("price must be a finite number")
    result = []
    for step in steps:
        if isinstance(step, bool) or not isinstance(step, Integral) or step < 1:
            raise ValueError("steps must contain positive integers")
        below = math.floor(numeric_price / step) * step
        result.append(
            {"step": int(step), "below": float(below), "above": float(below + step)}
        )
    return result


def sr_zones(
    swings: pd.DataFrame,
    atr_value: float,
    tol_mult: float = 0.5,
    min_touches: int = 2,
) -> list[dict]:
    """Greedily cluster passed, already-confirmed swing prices into zones."""
    if not isinstance(swings, pd.DataFrame) or not {"pivot_time", "price"}.issubset(swings.columns):
        raise ValueError("swings must contain pivot_time and price columns")
    atr = _finite_nonnegative(atr_value, "atr_value")
    tolerance_multiplier = _finite_nonnegative(tol_mult, "tol_mult")
    if (
        isinstance(min_touches, bool)
        or not isinstance(min_touches, Integral)
        or min_touches < 1
    ):
        raise ValueError("min_touches must be an integer >= 1")
    prices = pd.to_numeric(swings["price"], errors="coerce")
    times = pd.to_numeric(swings["pivot_time"], errors="coerce")
    if prices.isna().any() or times.isna().any():
        raise ValueError("swing prices and pivot times must be numeric")
    price_values = prices.to_numpy(dtype="float64", na_value=np.nan)
    time_values = times.to_numpy(dtype="float64", na_value=np.nan)
    if not np.isfinite(price_values).all() or not np.isfinite(time_values).all():
        raise ValueError("swing prices and pivot times must be finite")
    if (time_values % 1 != 0).any():
        raise ValueError("pivot times must be integer UTC epochs")
    points = sorted(
        (
            (float(price), int(timestamp))
            for price, timestamp in zip(price_values, time_values)
        ),
        key=lambda point: point[0],
    )
    tolerance = tolerance_multiplier * atr
    clusters: list[list[tuple[float, int]]] = []
    for point in points:
        if not clusters:
            clusters.append([point])
            continue
        current = clusters[-1]
        mean = sum(price for price, _ in current) / len(current)
        if point[0] - mean <= tolerance:
            current.append(point)
        else:
            clusters.append([point])
    zones = []
    touch_limit = int(min_touches)
    for cluster in clusters:
        if len(cluster) < touch_limit:
            continue
        values = [price for price, _ in cluster]
        zones.append(
            {
                "low": min(values),
                "high": max(values),
                "mid": sum(values) / len(values),
                "touches": len(cluster),
                "last_touch_time": max(timestamp for _, timestamp in cluster),
            }
        )
    return sorted(zones, key=lambda zone: zone["mid"])


def _finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return numeric
