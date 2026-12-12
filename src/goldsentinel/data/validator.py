"""candle and tick data validation. Implemented in Phase 1."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .timeframes import Timeframe, is_aligned

STANDARD_COLUMNS = [
    "time",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
]


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    severity: str
    message: str
    count: int
    examples: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(issue.severity == "ERROR" for issue in self.issues)


def gap_report(df: pd.DataFrame, tf: Timeframe) -> list[dict[str, Any]]:
    if df is None or "time" not in df.columns or len(df) < 2:
        return []
    times = sorted(int(value) for value in df["time"].tolist())
    gaps: list[dict[str, Any]] = []
    for left, right in zip(times, times[1:]):
        gap_seconds = right - left
        if gap_seconds <= tf.seconds:
            continue
        kind = "GAP_CLOSURE" if gap_seconds >= max(3 * 3600, 2 * tf.seconds) else "GAP_SHORT"
        missing_bars = max(0, gap_seconds // tf.seconds - 1)
        gaps.append(
            {
                "start_utc": left,
                "end_utc": right,
                "missing_bars": missing_bars,
                "kind": kind,
            }
        )
    return gaps


def validate_bars(
    df: pd.DataFrame,
    tf: Timeframe,
    offset_hours: float,
    closure_min_seconds: int | None = None,
) -> ValidationReport:
    issues: list[ValidationIssue] = []
    if df is None:
        issues.append(ValidationIssue("MISSING_COLUMNS", "ERROR", "DataFrame is missing", 1, []))
        return ValidationReport(issues)

    missing = [column for column in STANDARD_COLUMNS if column not in df.columns]
    if missing:
        issues.append(
            ValidationIssue(
                "MISSING_COLUMNS",
                "ERROR",
                f"Missing required columns: {', '.join(missing)}",
                len(missing),
                missing,
            )
        )

    if df.empty:
        issues.append(ValidationIssue("EMPTY", "WARN", "No bars supplied", 0, []))
        if missing:
            return ValidationReport(issues)
        return ValidationReport(issues)

    if missing:
        return ValidationReport(issues)

    times = pd.to_numeric(df["time"], errors="coerce")
    if not times.is_monotonic_increasing:
        examples = df.loc[df["time"].diff().fillna(1) < 0, "time"].tolist()[:5]
        issues.append(ValidationIssue("NOT_SORTED", "ERROR", "Bars are not sorted ascending by time", int((df["time"].diff().fillna(1) < 0).sum()), examples))
    if times.duplicated().any():
        duplicates = times[times.duplicated(keep=False)].drop_duplicates().tolist()
        issues.append(ValidationIssue("DUPLICATE_TIMES", "ERROR", "Duplicate bar open times", len(duplicates), duplicates[:5]))

    numeric = df[["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if numeric.isna().any().any() or np.isinf(numeric.to_numpy(dtype=float)).any():
        bad = int(np.asarray(numeric.isna().to_numpy()).sum()) + int(np.isinf(numeric.to_numpy(dtype=float)).sum())
        issues.append(ValidationIssue("NAN_VALUES", "ERROR", "NaN or infinite values", bad, []))

    price_columns = ["open", "high", "low", "close"]
    try:
        prices = df[price_columns].apply(pd.to_numeric, errors="coerce")
        bad_price = ((prices <= 0) & prices.notna()).any(axis=1)
        if bad_price.any():
            examples = df.loc[bad_price, ["time", "open", "high", "low", "close"]].head(5).to_dict("records")
            issues.append(ValidationIssue("NONPOSITIVE_PRICE", "ERROR", "Price values must be positive", int(bad_price.sum()), examples))
        bad_ohlc = (
            (df["high"].apply(pd.to_numeric, errors="coerce") < df[["open", "close", "low"]].apply(pd.to_numeric, errors="coerce").max(axis=1))
            | (df["low"].apply(pd.to_numeric, errors="coerce") > df[["open", "close", "high"]].apply(pd.to_numeric, errors="coerce").min(axis=1))
        )
        if bad_ohlc.fillna(False).any():
            examples = df.loc[bad_ohlc.fillna(False), ["time", "open", "high", "low", "close"]].head(5).to_dict("records")
            issues.append(ValidationIssue("BAD_OHLC", "ERROR", "High/low violates OHLC ordering", int(bad_ohlc.sum()), examples))
    except (KeyError, TypeError):
        pass

    misaligned = [
        int(value) for value in times.dropna()
        if not is_aligned(int(value), tf, offset_hours)
    ]
    if misaligned:
        issues.append(ValidationIssue("MISALIGNED", "ERROR", "Bar open time is not aligned to the timeframe", len(misaligned), misaligned[:5]))

    try:
        negative = ((df["tick_volume"].apply(pd.to_numeric, errors="coerce") < 0) |
                    (df["spread"].apply(pd.to_numeric, errors="coerce") < 0) |
                    (df["real_volume"].apply(pd.to_numeric, errors="coerce") < 0))
        if negative.fillna(False).any():
            examples = df.loc[negative.fillna(False), ["time", "tick_volume", "spread", "real_volume"]].head(5).to_dict("records")
            issues.append(ValidationIssue("NEGATIVE_VALUES", "ERROR", "Volume or spread must not be negative", int(negative.sum()), examples))
    except KeyError:
        pass

    closure_threshold = max(closure_min_seconds if closure_min_seconds is not None else 3 * 3600, 2 * tf.seconds)
    sorted_times = sorted(int(value) for value in times.dropna().tolist())
    for left, right in zip(sorted_times, sorted_times[1:]):
        gap_seconds = right - left
        if gap_seconds > tf.seconds:
            if gap_seconds >= closure_threshold:
                issues.append(ValidationIssue("GAP_CLOSURE", "INFO", "Long market closure gap", 1, [{"start_utc": left, "end_utc": right}]))
            else:
                issues.append(ValidationIssue("GAP_SHORT", "WARN", "Short gap between bars", 1, [{"start_utc": left, "end_utc": right}]))
    return ValidationReport(issues)


def tick_age_seconds(tick_server_epoch: int, offset_hours: float, now_utc_epoch: int) -> int:
    from goldsentinel.utils.timeutils import server_epoch_to_utc_epoch
    tick_utc = server_epoch_to_utc_epoch(int(tick_server_epoch), float(offset_hours))
    return int(tick_utc - int(now_utc_epoch))


def is_stale(age_s: int, max_age_s: int) -> bool:
    return abs(int(age_s)) > int(max_age_s)
