"""Calendar, freshness, and spread-filter tests."""

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

from goldsentinel.risk.filters import (
    MarketState,
    entry_blockers,
    freshness_vetoes,
    main,
    market_phase,
    next_flat_by,
    spread_vetoes,
)
from goldsentinel.utils.config import load_risk


def epoch(local: str, tz: str = "America/New_York") -> int:
    value = datetime.fromisoformat(local).replace(tzinfo=ZoneInfo(tz))
    return int(value.astimezone(timezone.utc).timestamp())


def codes(now: int) -> set[str]:
    return {code for code, _ in entry_blockers(now, load_risk().calendar)}


def test_winter_and_summer_daily_break_and_rollover_edges():
    cal = load_risk().calendar
    assert market_phase(epoch("2026-12-09T16:29:00"), cal) == "OPEN"
    assert codes(epoch("2026-12-09T16:29:00")) == set()
    assert codes(epoch("2026-12-09T16:30:00")) == {"ROLLOVER_BLACKOUT"}
    assert market_phase(epoch("2026-12-09T17:00:00"), cal) == "DAILY_BREAK"
    assert market_phase(epoch("2026-12-09T17:59:00"), cal) == "DAILY_BREAK"
    assert market_phase(epoch("2026-12-09T18:00:00"), cal) == "OPEN"
    assert codes(epoch("2026-12-09T18:00:00")) == {"ROLLOVER_BLACKOUT"}
    assert codes(epoch("2026-12-09T18:29:00")) == {"ROLLOVER_BLACKOUT"}
    assert codes(epoch("2026-12-09T18:30:00")) == set()

    assert codes(epoch("2026-06-17T16:30:00")) == {"ROLLOVER_BLACKOUT"}
    assert market_phase(epoch("2026-06-17T17:00:00"), cal) == "DAILY_BREAK"
    assert codes(epoch("2026-06-17T18:00:00")) == {"ROLLOVER_BLACKOUT"}
    assert codes(epoch("2026-06-17T18:30:00")) == set()


def test_weekend_blackout_and_market_closed_boundaries():
    cal = load_risk().calendar
    assert codes(epoch("2026-12-11T14:59:00")) == set()
    assert codes(epoch("2026-12-11T15:00:00")) == {"WEEKEND_BLACKOUT"}
    assert market_phase(epoch("2026-12-11T17:00:00"), cal) == "WEEKEND_CLOSED"
    assert codes(epoch("2026-12-12T12:00:00")) == {"MARKET_CLOSED"}
    assert market_phase(epoch("2026-12-13T17:59:00"), cal) == "WEEKEND_CLOSED"
    assert codes(epoch("2026-12-13T18:00:00")) == {"WEEKEND_BLACKOUT"}
    assert codes(epoch("2026-12-13T18:59:00")) == {"WEEKEND_BLACKOUT"}
    assert codes(epoch("2026-12-13T19:00:00")) == set()


def test_dst_sunday_weekly_open_uses_local_wall_time():
    cal = load_risk().calendar
    assert market_phase(epoch("2026-03-08T22:00:00", "UTC"), cal) == "OPEN"
    assert codes(epoch("2026-03-08T22:00:00", "UTC")) == {"WEEKEND_BLACKOUT"}
    assert market_phase(epoch("2026-11-01T23:00:00", "UTC"), cal) == "OPEN"
    assert codes(epoch("2026-11-01T23:00:00", "UTC")) == {"WEEKEND_BLACKOUT"}


def test_next_flat_by_finds_next_entry_cutoff():
    cal = load_risk().calendar
    monday_utc = epoch("2026-12-14T00:00:00", "UTC")
    assert next_flat_by(monday_utc, cal) == epoch("2026-12-14T16:30:00")
    friday_after_cutoff = epoch("2026-12-11T16:00:00")
    assert next_flat_by(friday_after_cutoff, cal) == epoch("2026-12-14T16:30:00")
    friday_before_cutoff = epoch("2026-12-11T14:00:00")
    assert next_flat_by(friday_before_cutoff, cal) == epoch("2026-12-11T15:00:00")


def test_tick_and_bar_freshness_boundaries():
    risk = load_risk()
    now = 1000
    assert freshness_vetoes(MarketState(now, 1, 2, 970, 640), risk) == []
    assert [code for code, _ in freshness_vetoes(MarketState(now, 1, 2, 969, 640), risk)] == ["STALE_TICK"]
    assert [code for code, _ in freshness_vetoes(MarketState(now, 1, 2, 1006, 1000), risk)] == ["STALE_TICK"]
    assert [code for code, _ in freshness_vetoes(MarketState(now, 1, 2, 1000, 639), risk)] == ["STALE_BAR"]
    assert [code for code, _ in freshness_vetoes(MarketState(now, 1, 2, None, None), risk)] == ["STALE_TICK", "STALE_BAR"]


def test_spread_limits_use_decimal_boundaries():
    risk = load_risk()
    assert spread_vetoes(Decimal("100"), Decimal("100.60"), Decimal("8"), risk) == []
    assert [code for code, _ in spread_vetoes(100, 100.601, 8, risk)] == ["SPREAD_WIDE"]
    assert [code for code, _ in spread_vetoes(100, 100.45, 4, risk)] == ["SPREAD_VS_STOP"]


def test_calendar_cli_counts_bars_in_closed_windows(tmp_path, monkeypatch, capsys):
    database = tmp_path / "synthetic.sqlite"
    in_break = epoch("2026-12-09T17:00:00")
    open_time = epoch("2026-12-09T12:00:00")
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE bars (
                symbol TEXT, timeframe TEXT, time INTEGER, open REAL, high REAL,
                low REAL, close REAL, tick_volume INTEGER, spread INTEGER,
                real_volume INTEGER, PRIMARY KEY(symbol, timeframe, time)
            ) WITHOUT ROWID"""
        )
        for value in (in_break, open_time):
            connection.execute(
                "INSERT INTO bars VALUES (?, 'M5', ?, 1, 2, 0.5, 1, 1, 1, 1)",
                ("XAUUSDm", value),
            )
    monkeypatch.setattr("goldsentinel.risk.filters._database_path", lambda _: database)
    assert main(["--verify-calendar"]) == 1
    output = capsys.readouterr().out
    assert "TOTAL BARS CHECKED: 2" in output
    assert "VIOLATIONS: 1" in output
    assert datetime.fromtimestamp(in_break, timezone.utc).isoformat() in output
