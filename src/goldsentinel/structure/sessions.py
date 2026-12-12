"""Asia/London/New York session clock. Implemented in Phase 2."""

from datetime import date, datetime, time, timezone
import re
from typing import Mapping
from zoneinfo import ZoneInfo

from goldsentinel.utils.config import SessionSettings, Settings


def _session_map(
    cfg: Mapping[str, SessionSettings] | Settings,
) -> Mapping[str, SessionSettings]:
    sessions = getattr(cfg, "sessions", cfg)
    if not isinstance(sessions, Mapping):
        raise ValueError("cfg must be a mapping of session names to settings")
    return sessions


def _session_for(
    cfg: Mapping[str, SessionSettings] | Settings,
    name: str,
) -> SessionSettings:
    sessions = _session_map(cfg)
    try:
        session = sessions[name]
    except KeyError as exc:
        raise ValueError(f"unknown session: {name}") from exc
    if not isinstance(session, SessionSettings):
        raise ValueError(f"session '{name}' must be a SessionSettings value")
    return session


def _bounds(local_date: date, session: SessionSettings) -> tuple[datetime, datetime]:
    try:
        if (
            re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", session.start) is None
            or re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", session.end) is None
        ):
            raise ValueError("invalid session time")
        start_hour, start_minute = (int(part) for part in session.start.split(":"))
        end_hour, end_minute = (int(part) for part in session.end.split(":"))
        zone = ZoneInfo(session.tz)
    except (AttributeError, ValueError, TypeError) as exc:
        raise ValueError("session must contain valid timezone and HH:MM boundaries") from exc
    start = datetime.combine(
        local_date,
        time(start_hour, start_minute, tzinfo=zone),
    )
    end = datetime.combine(
        local_date,
        time(end_hour, end_minute, tzinfo=zone),
    )
    if start >= end:
        raise ValueError("session start must be before end")
    return start, end


def session_window(
    utc_epoch: int,
    name: str,
    cfg: Mapping[str, SessionSettings] | Settings,
) -> tuple[int, int]:
    """Return a session's UTC bounds on the local date containing the instant."""
    session = _session_for(cfg, name)
    zone = ZoneInfo(session.tz)
    local_date = datetime.fromtimestamp(int(utc_epoch), timezone.utc).astimezone(zone).date()
    start, end = _bounds(local_date, session)
    return int(start.timestamp()), int(end.timestamp())


def active_sessions(
    utc_epoch: int,
    cfg: Mapping[str, SessionSettings] | Settings,
) -> list[str]:
    """Return active weekday sessions using each session's local timezone."""
    instant = int(utc_epoch)
    active = []
    for name, session in _session_map(cfg).items():
        if not isinstance(session, SessionSettings):
            raise ValueError(f"session '{name}' must be a SessionSettings value")
        zone = ZoneInfo(session.tz)
        local = datetime.fromtimestamp(instant, timezone.utc).astimezone(zone)
        if local.weekday() > 4:
            continue
        start, end = _bounds(local.date(), session)
        if int(start.timestamp()) <= instant < int(end.timestamp()):
            active.append(name)
    return active


def is_overlap(
    utc_epoch: int,
    cfg: Mapping[str, SessionSettings] | Settings,
    a: str = "london",
    b: str = "new_york",
) -> bool:
    """Return whether both named sessions are active at the UTC instant."""
    _session_for(cfg, a)
    _session_for(cfg, b)
    active = active_sessions(utc_epoch, cfg)
    return a in active and b in active
