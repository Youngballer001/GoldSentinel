"""Tests for utils/timeutils.py. Added in Phase 1."""

from datetime import datetime, timezone

import pytest

from goldsentinel.utils.timeutils import (
    detect_server_offset_hours,
    market_surely_open,
    server_epoch_to_utc_epoch,
    utc_epoch_to_datetime,
    utc_epoch_to_server_epoch,
    utc_to_display,
    verify_server_offset,
)


def epoch(year, month, day, hour=0, minute=0, second=0):
    return int(
        datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc).timestamp()
    )


@pytest.mark.parametrize("offset", [0, 2, 3, -5, 5.25, -3.75])
def test_server_epoch_round_trip(offset):
    utc = 1_700_000_000
    server = utc_epoch_to_server_epoch(utc, offset)
    assert server_epoch_to_utc_epoch(server, offset) == utc


def test_nairobi_is_utc_plus_three():
    dt = utc_to_display(1_700_000_000)
    assert dt.utcoffset().total_seconds() == 3 * 3600


@pytest.mark.parametrize("offset", [0, 2, 3, -5])
def test_detect_server_offset(offset):
    now = 1_700_000_000
    tick_server = utc_epoch_to_server_epoch(now, offset)
    assert detect_server_offset_hours(tick_server, now) == offset


def test_detect_server_offset_none_for_stale_tick():
    now = 1_700_000_000
    assert detect_server_offset_hours(now - 600, now) is None


@pytest.mark.parametrize(
    ("offset", "expected"),
    [
        (-13, None),
        (-12, -12),
        (14, 14),
        (15, None),
    ],
)
def test_detect_server_offset_only_returns_plausible_values(offset, expected):
    now = 1_700_000_000
    tick_server = utc_epoch_to_server_epoch(now, offset)
    assert detect_server_offset_hours(tick_server, now) == expected


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ((2024, 1, 8, 10, 0), False),
        ((2024, 1, 12, 10, 0), False),
        ((2024, 1, 9, 0, 59), False),
        ((2024, 1, 9, 1, 0), True),
        ((2024, 1, 11, 20, 0), True),
        ((2024, 1, 11, 20, 1), False),
    ],
)
def test_market_surely_open_edges(timestamp, expected):
    assert market_surely_open(epoch(*timestamp)) is expected


@pytest.mark.parametrize("cfg_offset", [0, 3])
def test_verify_server_offset_accepts_fresh_tick(cfg_offset):
    now = epoch(2024, 1, 9, 10)
    tick_server = utc_epoch_to_server_epoch(now, cfg_offset)
    assert verify_server_offset(tick_server, cfg_offset, now) == (
        "VERIFIED",
        "tick age 0s",
    )


def test_verify_server_offset_treats_stale_saturday_tick_as_inconclusive():
    now = epoch(2024, 1, 13, 14)
    tick_server = now - 17 * 3600
    status, detail = verify_server_offset(tick_server, 0, now)
    assert status == "INCONCLUSIVE"
    assert detail == (
        "tick is 61200 s old; market may be closed, "
        "offset cannot be judged from it"
    )


def test_verify_server_offset_detects_future_tick_from_wrong_cfg():
    now = epoch(2024, 1, 9, 10)
    status, detail = verify_server_offset(now + 3 * 3600, 0, now)
    assert status == "MISMATCH"
    assert "future by 10800 s" in detail
    assert "implied offset ~3 h" in detail


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (epoch(2024, 1, 9, 10), "MISMATCH"),
        (epoch(2024, 1, 13, 10), "INCONCLUSIVE"),
    ],
)
def test_verify_server_offset_judges_stale_tick_only_when_market_open(now, expected):
    status, _ = verify_server_offset(now - 2 * 3600, 0, now)
    assert status == expected


def test_utc_datetime_is_timezone_aware():
    assert utc_epoch_to_datetime(1_700_000_000).tzinfo is timezone.utc
