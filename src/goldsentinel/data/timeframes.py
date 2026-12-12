"""timeframe definitions and helpers. Implemented in Phase 1."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Timeframe:
    name: str
    seconds: int
    mt5_attr: str


TIMEFRAMES = (
    Timeframe("M1", 60, "TIMEFRAME_M1"),
    Timeframe("M5", 300, "TIMEFRAME_M5"),
    Timeframe("M15", 900, "TIMEFRAME_M15"),
    Timeframe("M30", 1800, "TIMEFRAME_M30"),
    Timeframe("H1", 3600, "TIMEFRAME_H1"),
    Timeframe("H4", 14400, "TIMEFRAME_H4"),
    Timeframe("D1", 86400, "TIMEFRAME_D1"),
)
_BY_NAME = {item.name: item for item in TIMEFRAMES}


def parse(name: str) -> Timeframe:
    if not isinstance(name, str):
        raise ValueError("unknown timeframe")
    key = name.upper()
    try:
        return _BY_NAME[key]
    except KeyError as exc:
        raise ValueError(f"unknown timeframe: {name}") from exc


def is_aligned(utc_epoch: int, tf: Timeframe, offset_hours: float) -> bool:
    offset_seconds = int(float(offset_hours) * 3600)
    return (int(utc_epoch) + offset_seconds) % int(tf.seconds) == 0


def closed_bars_only(df: pd.DataFrame, tf: Timeframe, now_utc_epoch: int) -> pd.DataFrame:
    if "time" not in df.columns:
        raise ValueError("DataFrame is missing required 'time' column")
    return df.loc[df["time"].astype("int64") + tf.seconds <= int(now_utc_epoch)].copy()


def chunk_ranges(start_utc: int, end_utc: int, tf: Timeframe) -> list[tuple[int, int]]:
    start = int(start_utc)
    end = int(end_utc)
    if start > end:
        raise ValueError("start_utc must be less than or equal to end_utc")
    windows = {"M1": 7, "M5": 30, "M15": 90, "M30": 90, "H1": 365, "H4": 365, "D1": 365}
    size = windows[tf.name] * 86400
    result: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + size, end)
        result.append((cursor, chunk_end))
        cursor = chunk_end
    if start == end:
        result.append((start, end))
    return result
