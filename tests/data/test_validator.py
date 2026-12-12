"""Tests for data/validator.py. Added in Phase 1."""

import numpy as np
import pandas as pd
import pytest

from goldsentinel.data.timeframes import parse
from goldsentinel.data.validator import gap_report, validate_bars


def clean_df(times=None):
    if times is None:
        times = [0, 300, 600]
    return pd.DataFrame(
        {
            "time": times,
            "open": [100.0] * len(times),
            "high": [101.0] * len(times),
            "low": [99.0] * len(times),
            "close": [100.5] * len(times),
            "tick_volume": [10] * len(times),
            "spread": [2] * len(times),
            "real_volume": [5] * len(times),
        }
    )


def codes(df, tf_name="M5"):
    report = validate_bars(df, parse(tf_name), 0)
    return {issue.code for issue in report.issues}


def test_clean_data_ok():
    assert validate_bars(clean_df(), parse("M5"), 0).ok


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda df: df.drop(columns=["close"]), "MISSING_COLUMNS"),
        (lambda df: df.iloc[::-1].reset_index(drop=True), "NOT_SORTED"),
        (lambda df: df.assign(time=[0, 0, 600]), "DUPLICATE_TIMES"),
        (lambda df: df.assign(open=[100.0, np.nan, 100.0]), "NAN_VALUES"),
        (lambda df: df.assign(open=[100.0, 0.0, 100.0]), "NONPOSITIVE_PRICE"),
        (lambda df: df.assign(high=[100.0, 100.0, 100.0]), "BAD_OHLC"),
        (lambda df: df.assign(time=[1, 301, 601]), "MISALIGNED"),
        (lambda df: df.assign(spread=[2, -1, 2]), "NEGATIVE_VALUES"),
    ],
)
def test_error_codes(mutation, code):
    assert code in codes(mutation(clean_df()))


def test_inf_is_nan_values():
    df = clean_df().assign(close=[100.0, np.inf, 100.0])
    assert "NAN_VALUES" in codes(df)


def test_short_gap_and_closure_gap():
    short = clean_df([0, 900, 1200])
    assert "GAP_SHORT" in codes(short)
    closure = clean_df([0, 10800, 11100])
    assert "GAP_CLOSURE" in codes(closure)
    gaps = gap_report(closure, parse("M5"))
    assert gaps and gaps[0]["kind"] == "GAP_CLOSURE"


def test_empty_data_warns_and_ok():
    df = pd.DataFrame(columns=list(clean_df().columns))
    report = validate_bars(df, parse("M5"), 0)
    assert "EMPTY" in {issue.code for issue in report.issues}
    assert report.ok
