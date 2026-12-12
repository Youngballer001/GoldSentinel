"""Tests for strategies/report.py."""

from dataclasses import replace

from goldsentinel.data.store import BarStore
from goldsentinel.data.timeframes import parse
from goldsentinel.strategies import report
from goldsentinel.utils.config import load_settings

from .test_base import make_bars


def test_report_reads_only_store_and_prints_all_timeframes(tmp_path, monkeypatch, capsys):
    settings = load_settings()
    db_path = tmp_path / "report.sqlite"
    monkeypatch.setattr(
        report,
        "load_settings",
        lambda: replace(settings, data=replace(settings.data, db_path=str(db_path))),
    )
    base = 1704067200
    with BarStore(db_path) as store:
        for name in ("D1", "H4", "H1", "M15", "M5"):
            tf = parse(name)
            bars = make_bars(
                [100.0, 100.5, 100.25, 101.0, 100.75],
                tf_name=name,
                start_utc=base,
            )
            store.upsert_bars("XAUUSD", tf, bars, 0.0)

    as_of_text = "2024-01-07T00:00:00Z"
    assert report.main(["--as-of", as_of_text, "--symbol", "XAUUSD"]) == 0
    output = capsys.readouterr().out
    assert "AS OF UTC: 2024-01-07T00:00:00+00:00" in output
    assert "AS OF Africa/Nairobi: 2024-01-07T03:00:00+03:00" in output
    assert output.count(" | trend | ") == 5
    assert output.count(" | structure | ") == 5
    assert output.count(" | levels | ") == 5
    assert output.count(" | momentum | ") == 5
    assert output.count(" | volatility | ") == 5
    assert output.count(" | session | ") == 5
