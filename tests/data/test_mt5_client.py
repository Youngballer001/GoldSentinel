"""Tests for data/mt5_client.py. Added in Phase 1."""

from datetime import timezone
from types import SimpleNamespace

import numpy as np
import pytest

from goldsentinel.data.mt5_client import Mt5Client, Mt5DataError
from goldsentinel.data.timeframes import parse


class FakeSettings:
    def __init__(self, offset=0):
        self.mt5 = SimpleNamespace(terminal_path=None, server_utc_offset_hours=offset)


def structured(times):
    dtype = np.dtype([
        ("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
        ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
        ("real_volume", "i8"),
    ])
    return np.array(
        [(int(t), 100.0, 101.0, 99.0, 100.5, 10, 2, 5) for t in times],
        dtype=dtype,
    )


class RangeFake:
    TIMEFRAME_M5 = 5

    def __init__(self, responses):
        self.responses = list(responses)
        self.last_error_value = ("test",)
        self.range_args = []

    def copy_rates_range(self, *args):
        self.range_args.append(args)
        response = self.responses.pop(0)
        return response

    def last_error(self):
        return self.last_error_value


def test_range_retry_then_success():
    fake = RangeFake([None, structured([1_700_000_000, 1_700_000_300])])
    client = Mt5Client(FakeSettings(), fake)
    df = client.fetch_range("XAU", parse("M5"), 1_700_000_000, 1_700_000_600)
    assert df["time"].tolist() == [1_700_000_000, 1_700_000_300]


def test_range_error_after_retries():
    fake = RangeFake([None, None, None])
    client = Mt5Client(FakeSettings(), fake)
    with pytest.raises(Mt5DataError, match="3 attempts"):
        client.fetch_range("XAU", parse("M5"), 1_700_000_000, 1_700_000_600)


def test_empty_array():
    fake = RangeFake([np.array([], dtype=structured([]).dtype)])
    client = Mt5Client(FakeSettings(), fake)
    df = client.fetch_range("XAU", parse("M5"), 1_700_000_000, 1_700_000_600)
    assert df.empty
    assert list(df.columns) == [
        "time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"
    ]


def test_nonzero_offset_conversion():
    fake = RangeFake([structured([1_700_000_000 + 7200])])
    client = Mt5Client(FakeSettings(offset=2), fake)
    df = client.fetch_range("XAU", parse("M5"), 1_700_000_000, 1_700_000_600)
    assert df["time"].iloc[0] == 1_700_000_000


@pytest.mark.parametrize("offset", [0, 3])
def test_range_datetimes_are_utc_aware_and_use_server_epochs(offset):
    start_utc = 1_700_000_000
    end_utc = start_utc + 600
    fake = RangeFake([np.array([], dtype=structured([]).dtype)])
    client = Mt5Client(FakeSettings(offset=offset), fake)

    client.fetch_range("XAU", parse("M5"), start_utc, end_utc)

    _, _, start_dt, end_dt = fake.range_args[0]
    assert start_dt.tzinfo == timezone.utc
    assert end_dt.tzinfo == timezone.utc
    assert start_dt.timestamp() == start_utc + offset * 3600
    assert end_dt.timestamp() == end_utc + offset * 3600


def test_symbol_not_found():
    fake = SimpleNamespace(
        symbol_info=lambda symbol: None,
    )
    client = Mt5Client(FakeSettings(), fake)
    with pytest.raises(Mt5DataError, match="Symbol not found"):
        client.ensure_symbol("BAD")


def test_duplicate_and_sorting():
    fake = RangeFake([structured([1_700_000_300, 1_700_000_000, 1_700_000_300])])
    client = Mt5Client(FakeSettings(), fake)
    df = client.fetch_range("XAU", parse("M5"), 1_700_000_000, 1_700_000_600)
    assert df["time"].tolist() == [1_700_000_000, 1_700_000_300]


def test_fetch_latest_returns_requested_closed_bar(monkeypatch):
    now = 1_700_000_600
    latest_closed_open = now - 300
    forming_open = now
    fake = SimpleNamespace(
        TIMEFRAME_M5=5,
        copy_rates_from_pos=lambda *args: structured([latest_closed_open, forming_open]),
    )
    client = Mt5Client(FakeSettings(), fake)
    monkeypatch.setattr("goldsentinel.utils.timeutils.now_utc_epoch", lambda: now)

    df = client.fetch_latest("XAU", parse("M5"), 1)

    assert df["time"].tolist() == [latest_closed_open]
