"""Tests for data/store.py. Added in Phase 1."""

import pandas as pd
import pytest

from goldsentinel.data.store import BarStore, DataValidationError, StoreError
from goldsentinel.data.timeframes import parse


def bars(times, spreads=None):
    if spreads is None:
        spreads = [10] * len(times)
    return pd.DataFrame(
        {
            "time": times,
            "open": [100.0] * len(times),
            "high": [101.0] * len(times),
            "low": [99.0] * len(times),
            "close": [100.5] * len(times),
            "tick_volume": [10] * len(times),
            "spread": spreads,
            "real_volume": [5] * len(times),
        }
    )


def test_idempotent_upsert_and_order(tmp_path):
    tf = parse("M5")
    with BarStore(tmp_path / "bars.sqlite") as store:
        assert store.upsert_bars("XAU", tf, bars([0, 300, 600]), 0) >= 1
        assert store.upsert_bars("XAU", tf, bars([0, 300, 600]), 0) >= 1
        loaded = store.load_bars("XAU", tf)
        assert loaded["time"].tolist() == [0, 300, 600]


def test_range_limit_and_newest(tmp_path):
    tf = parse("M5")
    with BarStore(tmp_path / "bars.sqlite") as store:
        store.upsert_bars("XAU", tf, bars([0, 300, 600, 900]), 0)
        assert store.load_bars("XAU", tf, start_utc=300, end_utc=600)["time"].tolist() == [300, 600]
        assert store.load_bars("XAU", tf, limit=2)["time"].tolist() == [0, 300]
        assert store.load_bars("XAU", tf, limit=2, newest=True)["time"].tolist() == [600, 900]


def test_invalid_data_not_written(tmp_path):
    tf = parse("M5")
    invalid = bars([0, 300])
    invalid.loc[1, "open"] = 0
    with BarStore(tmp_path / "bars.sqlite") as store:
        with pytest.raises(DataValidationError):
            store.upsert_bars("XAU", tf, invalid, 0)
        assert store.coverage("XAU", tf) is None


def test_offset_lock(tmp_path):
    tf = parse("M5")
    with BarStore(tmp_path / "bars.sqlite") as store:
        store.upsert_bars("XAU", tf, bars([0]), 0)
        with pytest.raises(StoreError, match="offset"):
            store.upsert_bars("XAU", tf, bars([300]), 2)


def test_spread_summary(tmp_path):
    tf = parse("M5")
    with BarStore(tmp_path / "bars.sqlite") as store:
        store.upsert_bars("XAU", tf, bars([0, 300, 600, 900], [10, 20, 30, 40]), 0)
        summary = store.spread_summary("XAU", tf, point_size=0.01)
        assert summary["max"] == 40
        assert summary["mean"] == 25.0
        assert summary["median"] == 25.0
        assert summary["mean_price"] == 0.25


def test_meta_round_trip_and_persistence(tmp_path):
    db_path = tmp_path / "bars.sqlite"
    with BarStore(db_path) as store:
        assert store.get_meta("backfill_searched:XAU:M5") is None
        store.set_meta("backfill_searched:XAU:M5", "1700000000")
        assert store.get_meta("backfill_searched:XAU:M5") == "1700000000"

    with BarStore(db_path) as store:
        assert store.get_meta("backfill_searched:XAU:M5") == "1700000000"
