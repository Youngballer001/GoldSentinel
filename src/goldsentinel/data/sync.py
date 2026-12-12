"""Market history synchronization command."""

import argparse
from collections import Counter
import sys

import pandas as pd

from goldsentinel.utils.config import load_settings
from goldsentinel.utils.timeutils import (
    now_utc_epoch,
    utc_to_display,
    verify_server_offset,
)

from .mt5_client import Mt5Client
from .store import BarStore
from .timeframes import Timeframe, chunk_ranges, closed_bars_only, parse
from .validator import ValidationReport, gap_report, validate_bars


BACKFILL_TOLERANCE_SECONDS = 7 * 86400


def plan_sync_segments(
    first_stored: int | None,
    last_stored: int | None,
    requested_start: int,
    now_utc: int,
    tf: Timeframe,
    backfill_searched_start: int | None = None,
) -> list[tuple[str, int, int]]:
    if first_stored is None:
        return [("FRESH", int(requested_start), int(now_utc))]

    segments: list[tuple[str, int, int]] = []
    should_backfill = int(first_stored) > int(requested_start) + BACKFILL_TOLERANCE_SECONDS
    already_searched = (
        backfill_searched_start is not None
        and int(requested_start) + BACKFILL_TOLERANCE_SECONDS
        >= int(backfill_searched_start)
    )
    if should_backfill and not already_searched:
        segments.append(
            (
                "BACKFILL",
                int(requested_start),
                int(first_stored) - int(tf.seconds),
            )
        )

    if last_stored is not None:
        forward_start = int(last_stored) + int(tf.seconds)
        if forward_start <= int(now_utc):
            segments.append(("FORWARD", forward_start, int(now_utc)))
    return segments


def _display_epoch(epoch: int, timezone_name: str) -> str:
    return utc_to_display(int(epoch), timezone_name).isoformat()


def freshness_message(
    stored_bar_time: int | None,
    latest_bar_time: int | None,
    offset_inconclusive: bool,
) -> str:
    if stored_bar_time is None or latest_bar_time is None:
        result = "no latest closed bar available"
        return f"WARN freshness: {result}" if offset_inconclusive else f"FAIL freshness: {result}"
    if stored_bar_time == latest_bar_time:
        return "PASS freshness: stored data matches latest closed bar"
    behind_seconds = max(0, int(latest_bar_time) - int(stored_bar_time))
    result = f"stored data is {behind_seconds} seconds behind latest closed bar"
    return f"WARN freshness: {result}" if offset_inconclusive else f"FAIL freshness: {result}"


def window_message(
    first_bar_time: int | None,
    requested_start: int,
    tf,
) -> str:
    if first_bar_time is not None and int(first_bar_time) < int(requested_start) - tf.seconds:
        return "FAIL window shift: first bar is before the requested start"
    return "PASS window: first bar is within the requested range"


def report_history_depth(
    first_bar_time: int,
    requested_start: int,
    years_available: float,
    requested_years: int,
) -> None:
    if int(first_bar_time) > int(requested_start) + BACKFILL_TOLERANCE_SECONDS:
        print(
            f"INFO: broker holds less history than requested "
            f"(first bar={_display_epoch(first_bar_time, 'UTC')}, "
            f"{years_available:.2f} years available, "
            f"{requested_years} years requested)"
        )


def short_gap_hour_breakdown(gaps: list[dict]) -> str:
    counts = Counter(
        (int(gap["start_utc"]) % 86400) // 3600
        for gap in gaps
        if gap["kind"] == "GAP_SHORT"
    )
    return ", ".join(
        f"{hour:02d}:{count}"
        for hour, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:5]
    ) or "none"


def store_validation_message(
    bars: pd.DataFrame,
    tf: Timeframe,
    offset_hours: float,
) -> tuple[str, bool]:
    report: ValidationReport = validate_bars(bars, tf, offset_hours)
    errors = [
        f"{issue.code}={issue.count}"
        for issue in report.issues
        if issue.severity == "ERROR"
    ]
    if errors:
        return f"STORE VALIDATION {tf.name}: FAIL ({', '.join(errors)})", False
    return f"STORE VALIDATION {tf.name}: PASS", True


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Synchronize MT5 bars into SQLite")
    parser.add_argument("--years", type=int, default=settings.data.history_years)
    parser.add_argument("--timeframes", default=",".join(settings.timeframes))
    parser.add_argument("--symbol", default=settings.symbol)
    args = parser.parse_args(argv)

    if args.years < 1 or args.years > 15:
        print("ERROR: --years must be between 1 and 15", file=sys.stderr)
        return 2

    names = [item.strip().upper() for item in args.timeframes.split(",") if item.strip()]
    if not names:
        print("ERROR: --timeframes must not be empty", file=sys.stderr)
        return 2
    try:
        timeframes = [parse(name) for name in names]
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.symbol or not args.symbol.strip():
        print("ERROR: --symbol must be a non-empty string", file=sys.stderr)
        return 2

    db_path = settings.data.db_path
    if not db_path.startswith("/") and ":" not in db_path:
        from pathlib import Path
        root = Path(__file__).resolve().parents[3]
        db_path = str(root / db_path)

    structural_errors = False
    offset_inconclusive = False
    try:
        with BarStore(db_path) as store:
            with Mt5Client(settings) as client:
                client.ensure_symbol(args.symbol)
                tick = client.get_tick(args.symbol)
                now = now_utc_epoch()
                tick_server = int(tick["time_utc"]) + int(
                    settings.mt5.server_utc_offset_hours * 3600
                )
                configured = settings.mt5.server_utc_offset_hours
                offset_status, offset_detail = verify_server_offset(
                    tick_server,
                    configured,
                    now,
                )
                if offset_status == "INCONCLUSIVE":
                    offset_inconclusive = True
                    print(
                        f"WARN: server UTC offset not verifiable now ({offset_detail}); "
                        "using the configured value locked in the store"
                    )
                elif offset_status == "MISMATCH":
                    print(f"FAIL: {offset_detail}")
                    return 2
                elif offset_status == "VERIFIED":
                    print(f"PASS: server UTC offset verified: {configured:g}")
                else:
                    print(
                        f"ERROR: unexpected server UTC offset status: {offset_status}",
                        file=sys.stderr,
                    )
                    return 1

                for tf in timeframes:
                    timeframe_now = now_utc_epoch()
                    requested_history_start = timeframe_now - args.years * 365 * 86400
                    coverage_before = store.coverage(args.symbol, tf)
                    first_before = coverage_before["first"] if coverage_before else None
                    last_before = coverage_before["last"] if coverage_before else None
                    meta_key = f"backfill_searched:{args.symbol}:{tf.name}"
                    searched_value = store.get_meta(meta_key)
                    searched_start = int(searched_value) if searched_value is not None else None
                    segments = plan_sync_segments(
                        first_before,
                        last_before,
                        requested_history_start,
                        timeframe_now,
                        tf,
                        searched_start,
                    )
                    inserted = 0
                    first_fetched_time = None
                    for segment_name, segment_start, segment_end in segments:
                        chunks = chunk_ranges(segment_start, segment_end, tf)
                        print(
                            f"SYNC {tf.name} {segment_name}: {len(chunks)} chunk(s), "
                            f"start={segment_start} UTC"
                        )
                        for index, (chunk_start, chunk_end) in enumerate(chunks, start=1):
                            df = client.fetch_range(
                                args.symbol,
                                tf,
                                chunk_start,
                                chunk_end,
                            )
                            df = closed_bars_only(df, tf, timeframe_now)
                            if not df.empty:
                                chunk_first_time = int(df["time"].min())
                                if first_fetched_time is None or chunk_first_time < first_fetched_time:
                                    first_fetched_time = chunk_first_time
                                inserted += store.upsert_bars(
                                    args.symbol,
                                    tf,
                                    df,
                                    configured,
                                )
                            print(
                                f"  {segment_name.lower()} chunk {index}/{len(chunks)} "
                                f"{chunk_start}-{chunk_end}: "
                                f"{len(df)} closed bars"
                            )
                        if segment_name == "BACKFILL":
                            store.set_meta(meta_key, str(requested_history_start))

                    coverage = store.coverage(args.symbol, tf)
                    all_bars = store.load_bars(args.symbol, tf)
                    validation_message, store_valid = store_validation_message(
                        all_bars,
                        tf,
                        configured,
                    )
                    print(validation_message)
                    if not store_valid:
                        structural_errors = True

                    if coverage is None:
                        print(
                            f"COVERAGE {tf.name}: no bars stored "
                            "(broker may hold no history)"
                        )
                    else:
                        first = coverage["first"]
                        last = coverage["last"]
                        years_available = (last - first) / (365 * 86400)
                        print(
                            f"COVERAGE {tf.name}: first={first} "
                            f"({ _display_epoch(first, settings.display_timezone) }), "
                            f"last={last} "
                            f"({ _display_epoch(last, settings.display_timezone) }), "
                            f"bars={coverage['count']}, "
                            f"years_available={years_available:.2f}"
                        )
                        report_history_depth(
                            first,
                            requested_history_start,
                            years_available,
                            args.years,
                        )
                        gaps = gap_report(all_bars, tf)
                        short_count = sum(1 for gap in gaps if gap["kind"] == "GAP_SHORT")
                        closure_count = sum(1 for gap in gaps if gap["kind"] == "GAP_CLOSURE")
                        print(
                            f"GAPS {tf.name}: GAP_SHORT={short_count}, "
                            f"GAP_CLOSURE={closure_count}"
                        )
                        print(
                            "GAP_SHORT by start hour (UTC): "
                            f"{short_gap_hour_breakdown(gaps)}"
                        )
                        longest = sorted(
                            gaps,
                            key=lambda gap: (
                                gap["end_utc"] - gap["start_utc"],
                            ),
                            reverse=True,
                        )[:5]
                        if longest:
                            print("  five longest gaps:")
                            for gap in longest:
                                print(
                                    f"    {gap['start_utc']}-"
                                    f"{gap['end_utc']} "
                                    f"missing_bars={gap['missing_bars']} "
                                    f"kind={gap['kind']}"
                                )
                        else:
                            print("  no gaps")
                    print(f"UPSERTED {tf.name}: {inserted} row(s)")
                    latest = client.fetch_latest(args.symbol, tf, 1)
                    latest_time = int(latest["time"].iloc[-1]) if not latest.empty else None
                    stored_latest = store.last_bar_time(args.symbol, tf)
                    freshness = freshness_message(
                        stored_latest,
                        latest_time,
                        offset_inconclusive,
                    )
                    print(freshness)
                    if freshness.startswith("FAIL"):
                        structural_errors = True

                    window = window_message(first_fetched_time, requested_history_start, tf)
                    print(window)
                    if window.startswith("FAIL"):
                        structural_errors = True
    except KeyboardInterrupt:
        print("\nSync interrupted by Ctrl+C; previously committed chunks remain stored.")
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 1 if structural_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
