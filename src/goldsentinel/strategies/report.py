"""Print offline strategy votes from stored closed bars."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from goldsentinel.data.store import BarStore
from goldsentinel.data.timeframes import closed_bars_only, parse
from goldsentinel.strategies.base import StrategyContext
from goldsentinel.strategies.levels import LevelsStrategy
from goldsentinel.strategies.momentum import MomentumStrategy
from goldsentinel.strategies.session import SessionStrategy
from goldsentinel.strategies.structure_break import StructureBreakStrategy
from goldsentinel.strategies.trend import TrendStrategy
from goldsentinel.strategies.volatility import VolatilityStrategy
from goldsentinel.utils.config import load_settings
from goldsentinel.utils.timeutils import now_utc_epoch, utc_to_display


_REPORT_TIMEFRAMES = ("D1", "H4", "H1", "M15", "M5")


def _parse_as_of(value: str) -> int:
    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "as-of must be an ISO-8601 datetime with a timezone"
        ) from exc
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError(
            "as-of must be an ISO-8601 datetime with a timezone"
        )
    return int(parsed.astimezone(timezone.utc).timestamp())


def _database_path(configured_path: str) -> Path:
    path = Path(configured_path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    return path


def _load_closed(
    store: BarStore,
    symbol: str,
    tf_name: str,
    as_of_utc: int,
    count: int,
) -> pd.DataFrame:
    tf = parse(tf_name)
    newest = store.load_bars(
        symbol,
        tf,
        end_utc=as_of_utc,
        limit=count + 1,
        newest=True,
    )
    return closed_bars_only(newest, tf, as_of_utc).tail(count).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        description="Print offline strategy votes from stored closed bars"
    )
    parser.add_argument("--as-of", type=_parse_as_of)
    parser.add_argument("--symbol", default=settings.symbol)
    args = parser.parse_args(argv)
    if not isinstance(args.symbol, str) or not args.symbol.strip():
        parser.error("--symbol must not be empty")
    as_of_utc = args.as_of if args.as_of is not None else now_utc_epoch()

    db_path = _database_path(settings.data.db_path)
    if not db_path.is_file():
        print(f"ERROR: bar store does not exist: {db_path}")
        return 1

    with BarStore(db_path) as store:
        histories = {
            name: _load_closed(store, args.symbol, name, as_of_utc, 1500)
            for name in _REPORT_TIMEFRAMES
        }
        h1_bars = _load_closed(store, args.symbol, "H1", as_of_utc, 2500)

    context = StrategyContext(
        strategies=settings.strategies,
        sessions=settings.sessions,
        h1_bars=h1_bars,
    )
    strategies = (
        TrendStrategy(),
        StructureBreakStrategy(),
        LevelsStrategy(),
        MomentumStrategy(),
        VolatilityStrategy(),
        SessionStrategy(),
    )
    utc_time = utc_to_display(as_of_utc, "UTC").isoformat()
    display_time = utc_to_display(as_of_utc, settings.display_timezone).isoformat()
    print(f"SYMBOL: {args.symbol}")
    print(f"AS OF UTC: {utc_time}")
    print(f"AS OF {settings.display_timezone}: {display_time}")
    print("TIMEFRAME | MODULE | VOTE | CONFIDENCE | VALID | VETO | REASONS")

    for tf_name in _REPORT_TIMEFRAMES:
        tf = parse(tf_name)
        bars = histories[tf_name]
        for strategy in strategies:
            result = strategy.evaluate(bars, tf, as_of_utc, context)
            reasons = "; ".join(result.reasons[:2]).replace("\n", " ")
            print(
                f"{tf_name} | {result.name} | {result.vote:+.2f} | "
                f"{result.confidence:.2f} | {result.valid} | {result.veto} | {reasons}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
