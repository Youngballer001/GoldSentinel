"""ANALYSIS ONLY: this software gives decision support, not financial advice. Trading gold CFDs can lose more than intended. Demo first."""

import argparse
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from goldsentinel.utils.config import RiskCalendarSettings, RiskConfig, load_risk, load_settings


SAFETY_BANNER = (
    "ANALYSIS ONLY: this software gives decision support, not financial advice. "
    "Trading gold CFDs can lose more than intended. Demo first."
)
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


@dataclass(frozen=True)
class MarketState:
    now_utc: int
    bid: float
    ask: float
    tick_time_utc: int | None
    last_bar_close_utc: int | None


def _local(now_utc: int, cal: RiskCalendarSettings) -> datetime:
    return datetime.fromtimestamp(int(now_utc), timezone.utc).astimezone(ZoneInfo(cal.tz))


def _time_seconds(value: str) -> int:
    hours, minutes = (int(part) for part in value.split(":"))
    return hours * 3600 + minutes * 60


def _weekday_index(day: str) -> int:
    return _WEEKDAYS.index(day)


def _weekly_position(value: datetime) -> int:
    return (
        value.weekday() * 86400
        + value.hour * 3600
        + value.minute * 60
        + value.second
    )


def _weekly_boundary(day: str, wall_time: str) -> int:
    return _weekday_index(day) * 86400 + _time_seconds(wall_time)


def _is_weekly_closed(local: datetime, cal: RiskCalendarSettings) -> bool:
    current = _weekly_position(local)
    close = _weekly_boundary(cal.weekly_close.day, cal.weekly_close.time)
    opened = _weekly_boundary(cal.weekly_open.day, cal.weekly_open.time)
    if close <= opened:
        return close <= current < opened
    return current >= close or current < opened


def market_phase(now_utc: int, cal: RiskCalendarSettings) -> str:
    local = _local(now_utc, cal)
    if _is_weekly_closed(local, cal):
        return "WEEKEND_CLOSED"
    if local.weekday() < 4:
        current = local.hour * 3600 + local.minute * 60 + local.second
        if _time_seconds(cal.daily_break.start) <= current < _time_seconds(cal.daily_break.end):
            return "DAILY_BREAK"
    return "OPEN"


def entry_blockers(now_utc: int, cal: RiskCalendarSettings) -> list[tuple[str, str]]:
    local = _local(now_utc, cal)
    phase = market_phase(now_utc, cal)
    blockers: list[tuple[str, str]] = []
    if phase != "OPEN":
        blockers.append(("MARKET_CLOSED", f"market phase is {phase}"))
        return blockers

    current_seconds = local.hour * 3600 + local.minute * 60 + local.second
    if local.weekday() < 4:
        start = _time_seconds(cal.daily_break.start) - cal.rollover_blackout.before_min * 60
        end = _time_seconds(cal.daily_break.end) + cal.rollover_blackout.after_min * 60
        if start <= current_seconds < end:
            blockers.append(("ROLLOVER_BLACKOUT", "daily rollover blackout"))

    close_day = _weekday_index(cal.weekly_close.day)
    if local.weekday() == close_day:
        cutoff = _time_seconds(cal.friday_cutoff)
        close = _time_seconds(cal.weekly_close.time)
        if cutoff <= current_seconds < close:
            blockers.append(("WEEKEND_BLACKOUT", "Friday pre-close blackout"))

    open_day = _weekday_index(cal.weekly_open.day)
    if local.weekday() == open_day:
        opened = _time_seconds(cal.weekly_open.time)
        blackout_end = opened + cal.sunday_open_blackout_min * 60
        if opened <= current_seconds < blackout_end:
            blockers.append(("WEEKEND_BLACKOUT", "weekly-open blackout"))
    return blockers


def next_flat_by(now_utc: int, cal: RiskCalendarSettings) -> int:
    local = _local(now_utc, cal)
    first_date = local.date()
    candidates: list[int] = []
    for day_offset in range(8):
        candidate_date = first_date + timedelta(days=day_offset)
        weekday = candidate_date.weekday()
        if weekday < 4:
            start_seconds = (
                _time_seconds(cal.daily_break.start)
                - cal.rollover_blackout.before_min * 60
            )
            target_day = candidate_date
            if start_seconds < 0:
                target_day -= timedelta(days=1)
                start_seconds += 86400
            target_time = time(start_seconds // 3600, (start_seconds % 3600) // 60)
        elif weekday == _weekday_index(cal.weekly_close.day):
            target_day = candidate_date
            cutoff = _time_seconds(cal.friday_cutoff)
            target_time = time(cutoff // 3600, (cutoff % 3600) // 60)
        else:
            continue
        wall = datetime.combine(target_day, target_time, tzinfo=ZoneInfo(cal.tz))
        epoch = int(wall.astimezone(timezone.utc).timestamp())
        if epoch >= int(now_utc):
            candidates.append(epoch)
    if not candidates:
        raise ValueError("could not determine the next entry cutoff")
    return min(candidates)


def freshness_vetoes(market: MarketState, risk: RiskConfig) -> list[tuple[str, str]]:
    vetoes: list[tuple[str, str]] = []
    if (
        market.tick_time_utc is None
        or market.now_utc - market.tick_time_utc > risk.max_tick_age_s
        or market.tick_time_utc - market.now_utc > 5
    ):
        vetoes.append(("STALE_TICK", "tick is missing, stale, or more than 5 seconds in the future"))
    if (
        market.last_bar_close_utc is None
        or market.now_utc - market.last_bar_close_utc > risk.max_bar_staleness_s
        or market.last_bar_close_utc - market.now_utc > 5
    ):
        vetoes.append(("STALE_BAR", "last closed M5 bar is missing, stale, or more than 5 seconds in the future"))
    return vetoes


def spread_vetoes(
    bid: Decimal | float | int,
    ask: Decimal | float | int,
    risk_distance: Decimal | float | int,
    risk: RiskConfig,
) -> list[tuple[str, str]]:
    bid_d = bid if isinstance(bid, Decimal) else Decimal(str(bid))
    ask_d = ask if isinstance(ask, Decimal) else Decimal(str(ask))
    distance_d = risk_distance if isinstance(risk_distance, Decimal) else Decimal(str(risk_distance))
    if ask_d < bid_d or distance_d <= 0:
        raise ValueError("quote must be ordered and risk_distance must be positive")
    spread = ask_d - bid_d
    vetoes: list[tuple[str, str]] = []
    if spread > Decimal(str(risk.max_spread)):
        vetoes.append(("SPREAD_WIDE", f"spread {spread} exceeds {risk.max_spread}"))
    if spread > Decimal(str(risk.max_spread_stop_fraction)) * distance_d:
        vetoes.append(
            (
                "SPREAD_VS_STOP",
                f"spread {spread} exceeds {risk.max_spread_stop_fraction} of stop distance",
            )
        )
    return vetoes


def _database_path(configured: str) -> Path:
    path = Path(configured)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    return path


def main(argv: list[str] | None = None) -> int:
    print(SAFETY_BANNER)
    parser = argparse.ArgumentParser(description="Offline market-calendar verification")
    parser.add_argument("--verify-calendar", action="store_true")
    parser.add_argument("--symbol")
    args = parser.parse_args(argv)
    if not args.verify_calendar:
        parser.error("--verify-calendar is required")
    settings = load_settings()
    risk = load_risk()
    symbol = args.symbol or settings.symbol
    db_path = _database_path(settings.data.db_path)
    if not db_path.is_file():
        print(f"ERROR: bar store does not exist: {db_path}")
        return 1

    from goldsentinel.data.store import BarStore
    from goldsentinel.data.timeframes import parse

    with BarStore(db_path) as store:
        bars = store.load_bars(symbol, parse("M5"))
    violations: list[int] = []
    for epoch in bars["time"].tolist():
        if market_phase(int(epoch), risk.calendar) != "OPEN":
            violations.append(int(epoch))
    print(f"TOTAL BARS CHECKED: {len(bars)}")
    print(f"VIOLATIONS: {len(violations)}")
    new_york = ZoneInfo("America/New_York")
    for epoch in violations[:10]:
        utc = datetime.fromtimestamp(epoch, timezone.utc)
        local = utc.astimezone(new_york)
        print(f"VIOLATION | UTC={utc.isoformat()} | New York={local.isoformat()}")
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
