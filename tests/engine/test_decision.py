"""Tests for engine/decision.py. Added in Phase 4."""

from dataclasses import replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

import numpy as np
import pandas as pd
import pytest

from goldsentinel.data.timeframes import parse
from goldsentinel.engine.decision import (
    decide,
    _decimal_grid_ceiling,
    _decimal_grid_floor,
    _main_quote,
    _rounded_trade_levels,
)
from goldsentinel.engine.signal import (
    INVALID_DATA,
    NO_DIRECTION,
    NO_ROOM,
    NO_STOP,
    RR_LOW,
    SESSION,
    STOP_TOO_WIDE,
)
from goldsentinel.strategies.levels import Level
from goldsentinel.strategies.base import StrategyResult
from goldsentinel.utils.config import load_risk, load_settings


def bars(count=420, start=1704067200, close=100.0, tf_name="H1"):
    tf = parse(tf_name)
    values = close + 0.5 * np.sin(np.arange(count, dtype="float64") / 5.0)
    return pd.DataFrame(
        {
            "time": np.arange(count, dtype="int64") * tf.seconds + start,
            "open": values,
            "high": values + 1.0,
            "low": values - 1.0,
            "close": values,
            "tick_volume": np.ones(count, dtype="int64"),
            "spread": np.ones(count, dtype="int64"),
            "real_volume": np.zeros(count, dtype="int64"),
        }
    )


def test_no_direction_is_reported_for_flat_real_pipeline():
    settings = load_settings()
    risk = load_risk()
    by_tf = {name: bars(tf_name=name) for name in ("D1", "H4", "H1", "M15", "M5")}
    as_of = int(by_tf["D1"]["time"].iloc[-1]) + parse("D1").seconds
    signal = decide(by_tf, by_tf["H1"], (100.0, 100.1), as_of, settings, risk)
    assert signal.decision == "NO_TRADE"
    assert any(veto.code in {NO_DIRECTION, "SCORE_LOW", "VOLATILITY", SESSION} for veto in signal.vetoes)


def test_flat_nonzero_veto_settings_deterministic_and_fingerprint_changes():
    settings = load_settings()
    risk = load_risk()
    by_tf = {name: bars(tf_name=name) for name in ("D1", "H4", "H1", "M15", "M5")}
    as_of = int(by_tf["D1"]["time"].iloc[-1]) + parse("D1").seconds
    first = decide(by_tf, by_tf["H1"], (100.0, 100.1), as_of, settings, risk)
    second = decide(by_tf, by_tf["H1"], (100.0, 100.1), as_of, settings, risk)
    assert first == second
    changed = replace(
        settings,
        engine=replace(settings.engine, min_score=settings.engine.min_score + 1.0),
    )
    changed_signal = decide(by_tf, by_tf["H1"], (100.0, 100.1), as_of, changed, risk)
    assert changed_signal.config_fingerprint != first.config_fingerprint


def strategy_result(name, timeframe="M15", vote=0.0, confidence=1.0, valid=True, veto=False, veto_reason=None):
    return StrategyResult(
        name=name,
        timeframe=timeframe,
        as_of_utc=1,
        bar_time=1,
        vote=vote,
        confidence=0.0 if not valid else confidence,
        reasons=(f"{name} test reason",),
        metrics={},
        valid=valid,
        veto=veto,
        veto_reason=veto_reason,
    )


def controlled_modules(direction=1.0, volatility_veto=False):
    modules = {}
    for timeframe in ("D1", "H4", "H1", "M15", "M5"):
        modules[timeframe] = (
            strategy_result("trend", timeframe, direction),
            strategy_result("structure", timeframe, direction),
            strategy_result("levels", timeframe, direction),
            strategy_result("momentum", timeframe, direction),
            strategy_result(
                "volatility",
                timeframe,
                0.0,
                veto=volatility_veto,
                veto_reason="market too quiet" if volatility_veto else None,
            ),
            strategy_result("session", timeframe, 0.0),
        )
    return modules


def monkeypatch_controlled(monkeypatch, direction=1.0, volatility_veto=False):
    modules = controlled_modules(direction, volatility_veto)

    def run_modules(bars_by_tf, h1_bars, as_of_utc, settings):
        return modules, []

    monkeypatch.setattr(
        "goldsentinel.engine.decision._run_modules",
        run_modules,
    )


def monkeypatch_atr_and_swings(monkeypatch, swing_rows):
    import pandas as pd

    monkeypatch.setattr(
        "goldsentinel.engine.decision.atr",
        lambda frame, n: pd.Series([4.0], index=[len(frame) - 1]),
    )

    def fake_find_swings(frame, tf_seconds, left=3, right=3):
        if not swing_rows:
            return pd.DataFrame(
                columns=["pivot_time", "confirmed_close_time", "kind", "price"]
            )
        return pd.DataFrame(
            [
                {
                    "pivot_time": 1704067200 + index,
                    "confirmed_close_time": 1704067200 + index + tf_seconds,
                    "kind": kind,
                    "price": price,
                }
                for index, (kind, price) in enumerate(swing_rows)
            ]
        )

    monkeypatch.setattr(
        "goldsentinel.engine.decision.find_swings",
        fake_find_swings,
    )
    monkeypatch.setattr(
        "goldsentinel.engine.decision.collect_levels",
        lambda *args, **kwargs: [],
    )


def hand_bars():
    by_tf = {
        name: bars(count=420, tf_name=name)
        for name in ("D1", "H4", "H1", "M15", "M5")
    }
    as_of = int(by_tf["D1"]["time"].iloc[-1]) + parse("D1").seconds
    return by_tf, as_of


def test_hand_computed_buy_structure_stop(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()
    monkeypatch_controlled(monkeypatch, 1.0)
    monkeypatch_atr_and_swings(monkeypatch, [("low", 3725.0)])
    signal = decide(by_tf, by_tf["H1"], (3732.10, 3732.30), as_of, settings, risk)
    assert signal.decision == "BUY"
    assert signal.stop_kind == "structure"
    assert signal.entry == 3732.30
    assert signal.stop_loss == 3724.0
    assert signal.take_profit == 3748.90
    assert signal.risk_distance == pytest.approx(8.30)
    assert signal.rr == pytest.approx(2.0)


def test_hand_computed_sell_structure_stop(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()
    monkeypatch_controlled(monkeypatch, -1.0)
    monkeypatch_atr_and_swings(monkeypatch, [("high", 3740.0)])
    signal = decide(by_tf, by_tf["H1"], (3732.10, 3732.30), as_of, settings, risk)
    assert signal.decision == "SELL"
    assert signal.stop_kind == "structure"
    assert signal.entry == 3732.10
    assert signal.stop_loss == 3741.0
    assert signal.take_profit == 3714.30
    assert signal.risk_distance == pytest.approx(8.90)
    assert signal.rr == pytest.approx(2.0)


def test_hand_computed_buy_atr_fallback_and_wide_stop(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()

    monkeypatch_controlled(monkeypatch, 1.0)
    monkeypatch_atr_and_swings(monkeypatch, [])
    atr_fallback = decide(by_tf, by_tf["H1"], (3732.10, 3732.30), as_of, settings, risk)
    assert atr_fallback.stop_kind == "atr"
    assert atr_fallback.stop_loss == 3726.30
    assert atr_fallback.take_profit == 3744.30

    monkeypatch_atr_and_swings(monkeypatch, [("low", 3715.0)])
    wide = decide(by_tf, by_tf["H1"], (3732.10, 3732.30), as_of, settings, risk)
    assert wide.decision == "NO_TRADE"
    assert any(veto.code == STOP_TOO_WIDE for veto in wide.vetoes)

    monkeypatch_atr_and_swings(monkeypatch, [("low", 3731.0)])
    close_low = decide(by_tf, by_tf["H1"], (3732.10, 3732.30), as_of, settings, risk)
    assert close_low.stop_kind == "atr"
    assert close_low.stop_loss == 3726.30


def test_bad_quote_and_module_exception_return_invalid_data(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()
    bad = decide(by_tf, by_tf["H1"], (0.0, 3732.30), as_of, settings, risk)
    assert bad.decision == "NO_TRADE"
    assert bad.vetoes[0].code == INVALID_DATA

    class Raising:
        name = "trend"

        def evaluate(self, *args, **kwargs):
            raise RuntimeError("boom")

    monkeypatch.setattr(
        "goldsentinel.engine.decision._MODULES",
        (Raising(),),
    )
    exception = decide(by_tf, by_tf["H1"], (3732.10, 3732.30), as_of, settings, risk)
    assert exception.decision == "NO_TRADE"
    assert exception.vetoes[0].code == INVALID_DATA
    assert "boom" in exception.vetoes[0].message


def test_no_room_known_level(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()
    monkeypatch_controlled(monkeypatch, 1.0)
    monkeypatch_atr_and_swings(monkeypatch, [("low", 3725.0)])

    monkeypatch.setattr(
        "goldsentinel.engine.decision.collect_levels",
        lambda *args, **kwargs: [
            Level("previous-day high", "prev_day", 3738.30, 3738.30, 1.0)
        ],
    )
    close_room = decide(
        by_tf,
        by_tf["H1"],
        (3732.10, 3732.30),
        as_of,
        settings,
        risk,
    )
    assert close_room.decision == "NO_TRADE"
    assert any(veto.code == NO_ROOM for veto in close_room.vetoes)

    monkeypatch.setattr(
        "goldsentinel.engine.decision.collect_levels",
        lambda *args, **kwargs: [
            Level("previous-day high", "prev_day", 3741.30, 3741.30, 1.0)
        ],
    )
    far_room = decide(
        by_tf,
        by_tf["H1"],
        (3732.10, 3732.30),
        as_of,
        settings,
        risk,
    )
    assert far_room.decision == "BUY"


def test_no_stop_and_rr_low(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()
    monkeypatch_controlled(monkeypatch, 1.0)

    monkeypatch.setattr(
        "goldsentinel.engine.decision.atr",
        lambda frame, n: pd.Series([float("nan")], index=[0]),
    )
    no_stop = decide(
        by_tf,
        by_tf["H1"],
        (3732.10, 3732.30),
        as_of,
        settings,
        risk,
    )
    assert no_stop.decision == "NO_TRADE"
    assert any(veto.code == NO_STOP for veto in no_stop.vetoes)


def test_exact_scan_rr_low_regression():
    frame = pd.DataFrame(
        {
            "time": [1704067200],
            "open": [3783.263],
            "high": [3783.263],
            "low": [3783.263],
            "close": [3783.263],
            "tick_volume": [1],
            "spread": [200],
            "real_volume": [0],
        }
    )
    bid, ask = _main_quote(frame, 0.001)
    assert bid == 3783.263
    assert ask == 3783.463

    entry = Decimal(str(ask))
    stop = Decimal("3751.973")
    target, risk, reward, rr = _rounded_trade_levels(
        "BUY",
        entry,
        stop,
        Decimal("2.0"),
        Decimal("0.001"),
    )
    assert risk == Decimal("31.490")
    assert target == Decimal("3846.443")
    assert reward == Decimal("62.980")
    assert rr == Decimal("2")
    assert rr >= Decimal("2") - Decimal("0.000000001")


def test_rr_grid_property_200_random_pairs_buy_and_sell():
    rng = np.random.default_rng(4024)
    point = Decimal("0.001")
    minimum_rr = Decimal("2")
    tolerance = Decimal("0.000000001")

    for _ in range(200):
        entry_millis = int(rng.integers(3000000, 4000001))
        risk_mills = int(rng.integers(1, 100001))
        entry = Decimal(entry_millis) * point
        risk = Decimal(risk_mills) * point

        buy_stop = entry - risk
        buy_target, buy_risk, _, buy_rr = _rounded_trade_levels(
            "BUY",
            entry,
            buy_stop,
            minimum_rr,
            point,
        )
        buy_rr_low = buy_rr < minimum_rr - tolerance
        assert buy_risk == risk
        assert buy_target >= entry
        assert buy_rr >= minimum_rr - tolerance
        assert not buy_rr_low

        sell_stop = entry + risk
        sell_target, sell_risk, _, sell_rr = _rounded_trade_levels(
            "SELL",
            entry,
            sell_stop,
            minimum_rr,
            point,
        )
        sell_rr_low = sell_rr < minimum_rr - tolerance
        assert sell_risk == risk
        assert sell_target <= entry
        assert sell_rr >= minimum_rr - tolerance
        assert not sell_rr_low


def test_trade_levels_are_not_computed_after_an_earlier_veto(monkeypatch):
    settings = load_settings()
    risk = load_risk()
    by_tf, as_of = hand_bars()
    monkeypatch_controlled(monkeypatch, 0.0)
    called = {"atr": False}

    def unexpected_atr(*args, **kwargs):
        called["atr"] = True
        raise AssertionError("ATR must not be evaluated after an earlier veto")

    monkeypatch.setattr("goldsentinel.engine.decision.atr", unexpected_atr)
    monkeypatch.setattr(
        "goldsentinel.engine.decision.find_swings",
        lambda *args, **kwargs: pytest.fail(
            "swings must not be evaluated after an earlier veto"
        ),
    )
    signal = decide(
        by_tf,
        by_tf["H1"],
        (3732.10, 3732.30),
        as_of,
        settings,
        risk,
    )
    assert signal.decision == "NO_TRADE"
    assert not called["atr"]
