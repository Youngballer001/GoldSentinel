"""Tests for the stored-bar indicator snapshot command."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from goldsentinel.data.store import BarStore
from goldsentinel.data.timeframes import parse
from goldsentinel.indicators import snapshot
from goldsentinel.utils.timeutils import utc_to_display


def test_snapshot_prints_closed_stored_bars_without_mt5(tmp_path, monkeypatch, capsys):
    timeframe = parse("M5")
    last_time = 1_700_000_000 // timeframe.seconds * timeframe.seconds
    times = np.arange(last_time - 119 * timeframe.seconds, last_time + 1, timeframe.seconds)
    close = 2000 + np.arange(len(times)) * 0.1 + np.sin(np.arange(len(times)) / 5)
    frame = pd.DataFrame(
        {
            "time": times,
            "open": close - 0.1,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "tick_volume": np.ones(len(times), dtype="int64"),
            "spread": np.zeros(len(times), dtype="int64"),
            "real_volume": np.ones(len(times), dtype="int64"),
        }
    )
    db_path = Path(tmp_path) / "snapshot.sqlite"
    with BarStore(db_path) as store:
        store.upsert_bars("XAUUSD", timeframe, frame, 0)

    settings = SimpleNamespace(
        symbol="XAUUSD",
        display_timezone="Africa/Nairobi",
        data=SimpleNamespace(db_path=str(db_path)),
    )
    monkeypatch.setattr(snapshot, "load_settings", lambda: settings)
    monkeypatch.setattr(
        snapshot,
        "now_utc_epoch",
        lambda: int(times[-1]) + timeframe.seconds - 1,
    )

    assert snapshot.main(["--timeframe", "M5", "--last", "2"]) == 0
    output = capsys.readouterr().out
    assert "SNAPSHOT XAUUSD M5: 2 closed bar(s)" in output
    assert "EMA20" in output and "EMA50" in output and "SMA20" in output
    assert "RSI14" in output and "ATR14" in output and "MACD" in output
    assert "ADX14" in output and "BB_UPPER" in output and "ROC12" in output
    assert "LAST 3 CONFIRMED SWINGS (3/3):" in output
    assert utc_to_display(int(times[-1]), "UTC").isoformat() not in output


def test_snapshot_rejects_nonpositive_last(monkeypatch):
    monkeypatch.setattr(
        snapshot,
        "load_settings",
        lambda: SimpleNamespace(symbol="XAUUSD"),
    )
    try:
        snapshot.main(["--last", "0"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("snapshot accepted --last 0")
