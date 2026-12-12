"""UTC/server timestamp and timezone conversion helpers."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def server_epoch_to_utc_epoch(server_epoch: int, offset_hours: float) -> int:
    return int(server_epoch - float(offset_hours) * 3600)


def utc_epoch_to_server_epoch(utc_epoch: int, offset_hours: float) -> int:
    return int(utc_epoch + float(offset_hours) * 3600)


def utc_epoch_to_datetime(utc_epoch: int) -> datetime:
    return datetime.fromtimestamp(int(utc_epoch), tz=timezone.utc)


def utc_to_display(dt_or_epoch: datetime | int, tz_name: str = "Africa/Nairobi") -> datetime:
    if isinstance(dt_or_epoch, int):
        dt = utc_epoch_to_datetime(dt_or_epoch)
    elif isinstance(dt_or_epoch, datetime):
        dt = dt_or_epoch
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
    else:
        raise TypeError("dt_or_epoch must be a datetime or integer epoch")
    return dt.astimezone(ZoneInfo(tz_name))


def market_surely_open(now_utc_epoch: int) -> bool:
    now = datetime.fromtimestamp(int(now_utc_epoch), tz=timezone.utc)
    return (
        now.weekday() in (1, 2, 3)
        and (now.hour, now.minute, now.second) >= (1, 0, 0)
        and (now.hour, now.minute, now.second) <= (20, 0, 0)
    )


def verify_server_offset(
    tick_server_epoch: int,
    cfg_offset_hours: float,
    now_utc_epoch: int,
) -> tuple[str, str]:
    tick_utc = int(tick_server_epoch) - float(cfg_offset_hours) * 3600
    age = int(now_utc_epoch) - tick_utc
    if -60 <= age <= 300:
        return "VERIFIED", f"tick age {age:g}s"
    if age < -60:
        implied_offset = round((int(tick_server_epoch) - int(now_utc_epoch)) / 900) * 900 / 3600
        return (
            "MISMATCH",
            f"tick is in the future by {-age:g} s: configured offset is too small; "
            f"implied offset ~{implied_offset:g} h",
        )
    if market_surely_open(now_utc_epoch) and age > 900:
        return (
            "MISMATCH",
            f"tick is {age:g} s old while the market is surely open: offset wrong or feed stale",
        )
    return (
        "INCONCLUSIVE",
        f"tick is {age:g} s old; market may be closed, offset cannot be judged from it",
    )


def detect_server_offset_hours(
    tick_server_epoch: int,
    now_utc_epoch: int,
    max_tick_age_s: int = 120,
) -> float | None:
    """Return a rounded candidate offset for information only, not verification."""
    raw = int(tick_server_epoch) - int(now_utc_epoch)
    offset_seconds = round(raw / 900) * 900
    if abs(raw - offset_seconds) <= int(max_tick_age_s):
        offset_hours = offset_seconds / 3600
        if -12 <= offset_hours <= 14:
            return offset_hours
    return None


def now_utc_epoch() -> int:
    return int(datetime.now(tz=timezone.utc).timestamp())
