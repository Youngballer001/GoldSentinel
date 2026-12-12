"""Print a stored-bar indicator snapshot without connecting to MT5."""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from goldsentinel.data.store import BarStore
from goldsentinel.data.timeframes import closed_bars_only, parse
from goldsentinel.utils.config import load_settings
from goldsentinel.utils.timeutils import now_utc_epoch, utc_to_display
from goldsentinel.indicators.adx import adx
from goldsentinel.indicators.atr import atr
from goldsentinel.indicators.bollinger import bollinger
from goldsentinel.indicators.ema import ema
from goldsentinel.indicators.macd import macd
from goldsentinel.indicators.roc import roc
from goldsentinel.indicators.rsi import rsi
from goldsentinel.indicators.sma import sma
from goldsentinel.structure.swings import find_swings, label_swings, swings_known_at


def _format_number(value: Any) -> str:
    if pd.isna(value):
        return "nan"
    return f"{float(value):.2f}"


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Print indicators for stored closed bars")
    parser.add_argument("--timeframe", default="D1")
    parser.add_argument("--last", type=int, default=3)
    parser.add_argument("--symbol", default=settings.symbol)
    args = parser.parse_args(argv)
    if args.last < 1:
        parser.error("--last must be an integer >= 1")
    if not args.symbol or not args.symbol.strip():
        parser.error("--symbol must not be empty")
    try:
        timeframe = parse(args.timeframe)
    except ValueError as exc:
        parser.error(str(exc))

    db_path = settings.data.db_path
    if not db_path.startswith("/") and ":" not in db_path:
        db_path = str(Path(__file__).resolve().parents[3] / db_path)

    with BarStore(db_path) as store:
        newest = store.load_bars(args.symbol, timeframe, limit=1000, newest=True)
    closed = closed_bars_only(newest, timeframe, now_utc_epoch())
    if closed.empty:
        print(f"ERROR: no closed bars stored for {args.symbol} {timeframe.name}")
        return 1

    close = closed["close"]
    macd_values = macd(close, 12, 26, 9)
    adx_values = adx(closed, 14)
    bollinger_values = bollinger(close, 20, 2.0)
    indicators = pd.DataFrame(
        {
            "ema20": ema(close, 20),
            "ema50": ema(close, 50),
            "sma20": sma(close, 20),
            "rsi14": rsi(close, 14),
            "atr14": atr(closed, 14),
            "macd": macd_values["macd"],
            "macd_signal": macd_values["signal"],
            "macd_hist": macd_values["hist"],
            "adx14": adx_values["adx"],
            "plus_di": adx_values["plus_di"],
            "minus_di": adx_values["minus_di"],
            "bb_mid": bollinger_values["mid"],
            "bb_upper": bollinger_values["upper"],
            "bb_lower": bollinger_values["lower"],
            "roc12": roc(close, 12),
        },
        index=closed.index,
    )
    displayed = pd.concat([closed, indicators], axis=1)
    selected = displayed.tail(args.last)
    print(f"SNAPSHOT {args.symbol} {timeframe.name}: {len(selected)} closed bar(s)")
    print(
        "UTC | DISPLAY | O | H | L | C | EMA20 | EMA50 | SMA20 | RSI14 | ATR14 | "
        "MACD | SIGNAL | HIST | ADX14 | +DI | -DI | BB_MID | BB_UPPER | BB_LOWER | ROC12"
    )
    for _, row in selected.iterrows():
        timestamp = int(row["time"])
        utc = utc_to_display(timestamp, "UTC").isoformat()
        local = utc_to_display(timestamp, settings.display_timezone).isoformat()
        values = [
            row["open"],
            row["high"],
            row["low"],
            row["close"],
            row["ema20"],
            row["ema50"],
            row["sma20"],
            row["rsi14"],
            row["atr14"],
            row["macd"],
            row["macd_signal"],
            row["macd_hist"],
            row["adx14"],
            row["plus_di"],
            row["minus_di"],
            row["bb_mid"],
            row["bb_upper"],
            row["bb_lower"],
            row["roc12"],
        ]
        print(f"{utc} | {local} | " + " | ".join(_format_number(value) for value in values))

    as_of = int(closed["time"].iloc[-1]) + timeframe.seconds
    swings = find_swings(closed, timeframe.seconds, 3, 3)
    confirmed = label_swings(swings_known_at(swings, as_of)).tail(3)
    print("LAST 3 CONFIRMED SWINGS (3/3):")
    if confirmed.empty:
        print("  none")
    else:
        for pivot_time, kind, price, label in zip(
            confirmed["pivot_time"].to_numpy(dtype="int64"),
            confirmed["kind"].to_numpy(dtype="object"),
            confirmed["price"].to_numpy(dtype="float64"),
            confirmed["label"].to_numpy(dtype="object"),
        ):
            pivot_utc = utc_to_display(int(pivot_time), "UTC").isoformat()
            print(
                f"  {pivot_utc} | {kind} | price={price:.2f} | "
                f"label={label or '-'}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
