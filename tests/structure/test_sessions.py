"""Tests for structure/sessions.py. Added in Phase 2."""

from datetime import datetime, timezone

from goldsentinel.utils.config import SessionSettings
from goldsentinel.structure.sessions import active_sessions, is_overlap, session_window


def epoch(year, month, day, hour=0, minute=0):
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp())


def config():
    return {
        "asia": SessionSettings(tz="Asia/Tokyo", start="09:00", end="15:00"),
        "london": SessionSettings(tz="Europe/London", start="08:00", end="16:30"),
        "new_york": SessionSettings(tz="America/New_York", start="08:00", end="17:00"),
    }


def test_active_sessions_and_overlap():
    cfg = config()
    overlap_time = epoch(2024, 4, 1, 13)
    assert active_sessions(overlap_time, cfg) == ["london", "new_york"]
    assert is_overlap(overlap_time, cfg)
    assert not is_overlap(epoch(2024, 4, 1, 8), cfg)


def test_session_windows_follow_dst_for_london_and_new_york():
    cfg = config()
    march = epoch(2024, 3, 25, 12)
    october_before_change = epoch(2024, 10, 21, 12)
    october_after_change = epoch(2024, 10, 28, 12)
    london_march, _ = session_window(march, "london", cfg)
    new_york_march, _ = session_window(march, "new_york", cfg)
    london_october_before, _ = session_window(october_before_change, "london", cfg)
    new_york_october_before, _ = session_window(october_before_change, "new_york", cfg)
    london_october_after, _ = session_window(october_after_change, "london", cfg)
    new_york_october_after, _ = session_window(october_after_change, "new_york", cfg)
    assert new_york_march - london_march == 4 * 3600
    assert new_york_march - london_march != 5 * 3600
    assert new_york_october_before - london_october_before == 5 * 3600
    assert new_york_october_after - london_october_after == 4 * 3600


def test_sessions_exclude_weekends_in_their_local_timezone():
    cfg = config()
    saturday = epoch(2024, 4, 6, 13)
    assert active_sessions(saturday, cfg) == []
    assert is_overlap(saturday, cfg) is False


def test_session_window_is_local_date_specific():
    cfg = config()
    instant = epoch(2024, 4, 1, 13)
    start, end = session_window(instant, "london", cfg)
    assert start == epoch(2024, 4, 1, 7)
    assert end == epoch(2024, 4, 1, 15, 30)
