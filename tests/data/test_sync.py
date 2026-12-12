"""Tests for data/sync.py."""

from goldsentinel.data.sync import (
    freshness_message,
    plan_sync_segments,
    report_history_depth,
    short_gap_hour_breakdown,
    store_validation_message,
    window_message,
)
from goldsentinel.data.timeframes import chunk_ranges, parse

import pytest
import pandas as pd
from types import SimpleNamespace

import goldsentinel.data.sync as sync_module


def test_plan_sync_start_fresh():
    tf = parse("M5")
    now = 1_700_000_000
    requested_start = now - 5 * 365 * 86400
    assert plan_sync_segments(None, None, requested_start, now, tf) == [
        ("FRESH", requested_start, now)
    ]


def test_plan_sync_segments_forward_only():
    tf = parse("M5")
    requested_start = 1_699_000_000
    now = 1_700_001_000
    first = requested_start + 7 * 86400
    last = 1_700_000_000
    assert plan_sync_segments(first, last, requested_start, now, tf) == [
        ("FORWARD", last + tf.seconds, now)
    ]


def test_plan_sync_segments_backfill_and_forward():
    tf = parse("M5")
    requested_start = 1_600_000_000
    first = requested_start + 100 * 86400
    last = first + 500
    now = last + 1000
    assert plan_sync_segments(first, last, requested_start, now, tf) == [
        ("BACKFILL", requested_start, first - tf.seconds),
        ("FORWARD", last + tf.seconds, now),
    ]


def test_plan_sync_segments_skips_previously_searched_backfill():
    tf = parse("M5")
    requested_start = 1_600_000_000
    first = requested_start + 100 * 86400
    last = first + 500
    now = last + 1000
    assert plan_sync_segments(
        first,
        last,
        requested_start,
        now,
        tf,
        backfill_searched_start=requested_start,
    ) == [("FORWARD", last + tf.seconds, now)]


@pytest.mark.parametrize(
    ("first_delta", "backfill_expected"),
    [
        (7 * 86400, False),
        (7 * 86400 + 1, True),
    ],
)
def test_plan_sync_segments_seven_day_tolerance(first_delta, backfill_expected):
    tf = parse("M5")
    requested_start = 1_600_000_000
    segments = plan_sync_segments(
        requested_start + first_delta,
        requested_start + first_delta + 300,
        requested_start,
        requested_start + first_delta + 900,
        tf,
    )
    assert any(segment[0] == "BACKFILL" for segment in segments) is backfill_expected


@pytest.mark.parametrize(
    ("requested_delta", "backfill_expected"),
    [
        (-7 * 86400, False),
        (-7 * 86400 - 1, True),
    ],
)
def test_plan_sync_segments_search_marker_tolerance(requested_delta, backfill_expected):
    tf = parse("M5")
    searched_start = 1_600_000_000
    requested_start = searched_start + requested_delta
    first = requested_start + 100 * 86400
    last = first + 300
    segments = plan_sync_segments(
        first,
        last,
        requested_start,
        last + 300,
        tf,
        backfill_searched_start=searched_start,
    )
    assert any(segment[0] == "BACKFILL" for segment in segments) is backfill_expected


def test_sync_chunk_planning():
    tf = parse("M5")
    start = 1_700_000_000
    end = start + 365 * 86400
    chunks = chunk_ranges(start, end, tf)
    assert chunks[0][0] == start
    assert chunks[-1][1] == end
    assert all(left[1] == right[0] for left, right in zip(chunks, chunks[1:]))


def test_freshness_check_detects_three_hour_stale_store():
    latest = 1_700_000_000
    message = freshness_message(latest - 3 * 3600, latest, False)
    assert message == "FAIL freshness: stored data is 10800 seconds behind latest closed bar"


def test_freshness_check_passes_fresh_store():
    latest = 1_700_000_000
    assert freshness_message(latest, latest, False).startswith("PASS freshness")


def test_inconclusive_offset_warns_on_stale_store():
    latest = 1_700_000_000
    assert freshness_message(latest - 300, latest, True).startswith("WARN freshness")


def test_window_shift_detects_early_first_bar():
    tf = parse("M5")
    start = 1_700_000_000
    assert window_message(start - tf.seconds - 1, start, tf).startswith("FAIL window shift")


def test_window_check_passes_within_tolerance():
    tf = parse("M5")
    start = 1_700_000_000
    assert window_message(start - tf.seconds, start, tf).startswith("PASS window")


def test_history_depth_message_not_printed_when_full_year_available(capsys):
    report_history_depth(1_000, 1_000, 1.0, 1)
    assert capsys.readouterr().out == ""


def test_history_depth_message_uses_seven_day_tolerance(capsys):
    requested_start = 1_700_000_000
    report_history_depth(requested_start + 7 * 86400, requested_start, 1.0, 1)
    assert capsys.readouterr().out == ""

    report_history_depth(requested_start + 7 * 86400 + 1, requested_start, 1.0, 5)
    output = capsys.readouterr().out
    assert "broker holds less history than requested" in output
    assert "first bar=" in output
    assert "5 years requested" in output


def test_short_gap_hour_breakdown_counts_top_five_hours():
    gaps = [
        {"kind": "GAP_SHORT", "start_utc": hour * 3600 + index * 86400}
        for hour, count in [(2, 3), (4, 2), (6, 2), (8, 1), (10, 1), (12, 1)]
        for index in range(count)
    ]
    gaps.append({"kind": "GAP_CLOSURE", "start_utc": 2 * 3600})
    assert short_gap_hour_breakdown(gaps) == "02:3, 04:2, 06:2, 08:1, 10:1"


def test_full_store_validation_catches_unsorted_chunk_seam():
    tf = parse("M5")
    columns = [
        "time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "real_volume",
    ]
    chunk_one = pd.DataFrame(
        [[0, 100, 101, 99, 100, 10, 0, 1], [600, 100, 101, 99, 100, 10, 0, 1]],
        columns=columns,
    )
    chunk_two = pd.DataFrame(
        [[300, 100, 101, 99, 100, 10, 0, 1], [900, 100, 101, 99, 100, 10, 0, 1]],
        columns=columns,
    )
    message, valid = store_validation_message(
        pd.concat([chunk_one, chunk_two], ignore_index=True),
        tf,
        0,
    )
    assert not valid
    assert message == "STORE VALIDATION M5: FAIL (NOT_SORTED=1)"


class _OffsetTestStore:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def coverage(self, symbol, tf):
        return None

    def get_meta(self, key):
        return None

    def load_bars(self, symbol, tf):
        return pd.DataFrame(
            columns=[
                "time",
                "open",
                "high",
                "low",
                "close",
                "tick_volume",
                "spread",
                "real_volume",
            ]
        )

    def last_bar_time(self, symbol, tf):
        return None


class _OffsetTestClient:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def ensure_symbol(self, symbol):
        return None

    def get_tick(self, symbol):
        return {"time_utc": 1_700_000_000}

    def fetch_range(self, symbol, tf, start, end):
        return pd.DataFrame({"time": pd.Series(dtype="int64")})

    def fetch_latest(self, symbol, tf, count):
        return pd.DataFrame({"time": pd.Series(dtype="int64")})


def _configure_offset_sync(monkeypatch, status, detail):
    settings = SimpleNamespace(
        data=SimpleNamespace(db_path=":memory:", history_years=1),
        mt5=SimpleNamespace(server_utc_offset_hours=0),
        timeframes=["M5"],
        symbol="XAUUSD",
        display_timezone="UTC",
    )
    monkeypatch.setattr(sync_module, "load_settings", lambda: settings)
    monkeypatch.setattr(sync_module, "BarStore", lambda _: _OffsetTestStore())
    monkeypatch.setattr(sync_module, "Mt5Client", lambda _: _OffsetTestClient())
    monkeypatch.setattr(sync_module, "now_utc_epoch", lambda: 1_700_000_000)
    monkeypatch.setattr(sync_module, "chunk_ranges", lambda start, end, tf: [(start, end)])
    monkeypatch.setattr(
        sync_module,
        "verify_server_offset",
        lambda tick, configured, now: (status, detail),
    )


def test_sync_continues_when_offset_is_inconclusive(monkeypatch, capsys):
    _configure_offset_sync(
        monkeypatch,
        "INCONCLUSIVE",
        "tick is 61200 s old; market may be closed, offset cannot be judged from it",
    )
    assert sync_module.main(["--years", "1", "--timeframes", "M5"]) == 0
    output = capsys.readouterr().out
    assert "WARN: server UTC offset not verifiable now (" in output
    assert "using the configured value locked in the store" in output
    assert "SYNC M5 FRESH:" in output


def test_sync_aborts_when_offset_mismatches(monkeypatch, capsys):
    _configure_offset_sync(
        monkeypatch,
        "MISMATCH",
        "tick is in the future by 10800 s: configured offset is too small",
    )
    assert sync_module.main(["--years", "1", "--timeframes", "M5"]) == 2
    output = capsys.readouterr().out
    assert "FAIL: tick is in the future by 10800 s" in output
    assert "SYNC M5" not in output
