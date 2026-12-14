"""Tests for engine/confluence.py. Added in Phase 4."""

import pytest

from goldsentinel.engine.confluence import agreement, bias, confluence, direction, score, tf_score
from goldsentinel.strategies.base import StrategyResult


def result(name, vote=0.0, confidence=1.0, valid=True):
    return StrategyResult(
        name=name,
        timeframe="H1",
        as_of_utc=1,
        bar_time=1,
        vote=vote,
        confidence=0.0 if not valid else confidence,
        reasons=("test",),
        metrics={},
        valid=valid,
    )


def test_tf_score_hand_computed():
    results = (
        result("trend", 0.5, 1.0),
        result("structure", -0.2, 1.0),
        result("levels", 0.0, 1.0),
        result("momentum", 1.0, 1.0),
    )
    weights = {"trend": 0.3, "structure": 0.3, "levels": 0.2, "momentum": 0.2}
    assert tf_score(results, weights) == pytest.approx(0.29)


def test_confluence_bias_direction_score_and_agreement():
    tf_scores = {"D1": 0.2, "H4": -0.4, "H1": 0.1, "M15": 0.5, "M5": 0.0}
    tf_weights = {"D1": 0.15, "H4": 0.25, "H1": 0.25, "M15": 0.20, "M5": 0.15}
    assert confluence(tf_scores, tf_weights) == pytest.approx(0.055)
    assert bias(tf_scores, {"D1": 0.4, "H4": 0.6}) == pytest.approx(-0.16)
    assert direction(tf_scores, tf_weights) == 1
    assert score(0.055) == pytest.approx(5.5)
    assert agreement(tf_scores, 1) == 3


def test_invalid_module_result_raises():
    results = (
        result("trend", valid=False),
        result("structure", 1.0),
        result("levels", 1.0),
        result("momentum", 1.0),
    )
    with pytest.raises(ValueError, match="invalid"):
        tf_score(results, {"trend": 0.3, "structure": 0.3, "levels": 0.2, "momentum": 0.2})
