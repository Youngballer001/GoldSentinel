"""Tests for structure/levels.py. Added in Phase 2."""

from datetime import datetime, timezone

import pandas as pd

from goldsentinel.utils.config import SessionSettings
from goldsentinel.structure.levels import (
    aggregate_ohlc,
    current_day_levels,
    current_week_levels,
    previous_day_levels,
    previous_week_levels,
    round_levels,
    session_levels,
    sr_zones,
    trading_day,
    trading_week,
)


def epoch(year, month, day, hour=0):
    return int(datetime(year, month, day, hour, tzinfo=timezone.utc).timestamp())


def bars(rows):
    return pd.DataFrame(
        [
            {
                "time": timestamp,
                "open": open_price,
                "high": high,
                "low": low,
                "close": close,
                "tick_volume": 1,
                "spread": 0,
                "real_volume": 1,
            }
            for timestamp, open_price, high, low, close in rows
        ]
    )


def test_trading_day_maps_sunday_stub_to_monday():
    sunday_stub = epoch(2024, 1, 7, 23)
    assert trading_day(sunday_stub).isoformat() == "2024-01-08"
    assert trading_week(sunday_stub) == (2024, 2)


def test_aggregate_and_previous_day_merge_sunday_stub_with_monday():
    friday = epoch(2024, 1, 5, 20)
    sunday = epoch(2024, 1, 7, 23)
    monday = epoch(2024, 1, 8, 0)
    frame = bars(
        [
            (friday, 10, 12, 9, 11),
            (sunday, 20, 22, 19, 21),
            (monday, 21, 24, 20, 23),
        ]
    )
    aggregated = aggregate_ohlc(frame, trading_day)
    monday_group = aggregated.loc[aggregated["key"].astype(str) == "2024-01-08"].iloc[0]
    assert (monday_group["open"], monday_group["high"], monday_group["low"]) == (20, 24, 19)
    assert monday_group["bars"] == 2
    assert previous_day_levels(frame, epoch(2024, 1, 8, 12)) == {
        "key": trading_day(friday),
        "high": 12.0,
        "low": 9.0,
        "close": 11.0,
        "start_time": friday,
    }


def test_previous_week_skips_current_week_and_ignores_future_bars():
    friday = epoch(2024, 1, 5, 12)
    monday = epoch(2024, 1, 8, 12)
    future = epoch(2024, 1, 10, 12)
    frame = bars(
        [
            (friday, 10, 12, 9, 11),
            (monday, 11, 14, 10, 13),
            (future, 13, 99, 1, 90),
        ]
    )
    levels = previous_week_levels(frame, epoch(2024, 1, 9, 12))
    assert levels == {
        "key": (2024, 1),
        "high": 12.0,
        "low": 9.0,
        "close": 11.0,
        "start_time": friday,
    }
    assert current_week_levels(frame, epoch(2024, 1, 9, 12)) == {
        "high": 14.0,
        "low": 10.0,
        "open": 11.0,
    }


def test_current_day_levels_ignore_rows_after_as_of():
    frame = bars(
        [
            (epoch(2024, 1, 9, 8), 10, 12, 9, 11),
            (epoch(2024, 1, 9, 10), 11, 15, 10, 14),
            (epoch(2024, 1, 9, 12), 14, 100, 1, 99),
        ]
    )
    assert current_day_levels(frame, epoch(2024, 1, 9, 11)) == {
        "high": 15.0,
        "low": 9.0,
        "open": 10.0,
    }


def test_session_levels_incomplete_then_complete():
    settings = {
        "london": SessionSettings(tz="Europe/London", start="08:00", end="16:30")
    }
    monday = epoch(2024, 1, 8)
    frame = bars(
        [
            (monday + 8 * 3600, 10, 12, 9, 11),
            (monday + 12 * 3600, 11, 15, 10, 14),
            (monday + 17 * 3600, 14, 99, 1, 90),
        ]
    )
    running = session_levels(frame, monday + 14 * 3600, "london", settings)
    complete = session_levels(frame, monday + 17 * 3600, "london", settings)
    assert running == {
        "high": 15.0,
        "low": 9.0,
        "start": monday + 8 * 3600,
        "end": monday + 16 * 3600 + 30 * 60,
        "complete": False,
    }
    assert complete["complete"] is True
    assert complete["high"] == 15.0


def test_round_levels_below_inclusive_and_above_strict():
    assert round_levels(120, steps=(10,)) == [{"step": 10, "below": 120.0, "above": 130.0}]
    assert round_levels(123.4, steps=(10, 50)) == [
        {"step": 10, "below": 120.0, "above": 130.0},
        {"step": 50, "below": 100.0, "above": 150.0},
    ]


def test_sr_zones_greedily_clusters_nearby_swings():
    swings = pd.DataFrame(
        {
            "pivot_time": [1, 2, 3, 4, 5],
            "price": [10.0, 10.4, 10.6, 20.0, 20.2],
        }
    )
    assert sr_zones(swings, atr_value=1.0, tol_mult=0.5, min_touches=2) == [
        {
            "low": 10.0,
            "high": 10.6,
            "mid": 10.333333333333334,
            "touches": 3,
            "last_touch_time": 3,
        },
        {
            "low": 20.0,
            "high": 20.2,
            "mid": 20.1,
            "touches": 2,
            "last_touch_time": 5,
        },
    ]
