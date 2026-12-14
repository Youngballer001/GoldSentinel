"""Tests for engine/signal.py. Added in Phase 4."""

import pytest

from goldsentinel.engine.signal import BANNER, Signal, Veto


def test_no_trade_signal_cannot_have_trade_fields():
    with pytest.raises(ValueError, match="NO_TRADE"):
        Signal(
            decision="NO_TRADE",
            score=0.0,
            confluence=0.0,
            bias=0.0,
            as_of_utc=1,
            last_bar_time=None,
            quote_bid=1.0,
            quote_ask=1.001,
            entry=1.002,
            stop_loss=None,
            take_profit=None,
            risk_distance=None,
            reward_distance=None,
            rr=None,
            tf_scores={},
            module_results=(),
            vetoes=(Veto("NO_DIRECTION", "flat"),),
            reasons=("none",),
            stop_kind=None,
            config_fingerprint="0123456789ab",
        )


def test_buy_requires_all_trade_fields_and_renderer_banner():
    signal = Signal(
        decision="BUY",
        score=60.0,
        confluence=0.6,
        bias=0.5,
        as_of_utc=1704067200,
        last_bar_time=1704063600,
        quote_bid=100.0,
        quote_ask=100.1,
        entry=100.1,
        stop_loss=99.0,
        take_profit=102.3,
        risk_distance=1.1,
        reward_distance=2.2,
        rr=2.0,
        tf_scores={"D1": 0.6},
        module_results=(),
        vetoes=(),
        reasons=("D1 trend: bullish",),
        stop_kind="structure",
        config_fingerprint="0123456789ab",
    )
    with pytest.raises(ValueError, match="take_profit"):
        Signal(
            **{
                **signal.__dict__,
                "take_profit": None,
            }
        )
    from goldsentinel.engine.signal import render

    text = render(signal, "Africa/Nairobi")
    assert "DECISION: BUY" in text
    assert "R:R 2.00" in text
    assert BANNER in text


def test_buy_stop_and_target_orientation_and_no_trade_veto_invariants():
    common = {
        "decision": "BUY",
        "score": 60.0,
        "confluence": 0.6,
        "bias": 0.5,
        "as_of_utc": 1704067200,
        "last_bar_time": 1704063600,
        "quote_bid": 100.0,
        "quote_ask": 100.1,
        "entry": 100.1,
        "stop_loss": 100.2,
        "take_profit": 102.3,
        "risk_distance": 0.1,
        "reward_distance": 2.2,
        "rr": 22.0,
        "tf_scores": {"D1": 0.6},
        "module_results": (),
        "vetoes": (),
        "reasons": ("D1 trend: bullish",),
        "stop_kind": "structure",
        "config_fingerprint": "0123456789ab",
    }
    with pytest.raises(ValueError, match="stop"):
        Signal(**common)

    with pytest.raises(ValueError, match="NO_TRADE"):
        Signal(
            decision="NO_TRADE",
            score=0.0,
            confluence=0.0,
            bias=0.0,
            as_of_utc=1,
            last_bar_time=None,
            quote_bid=1.0,
            quote_ask=1.001,
            entry=None,
            stop_loss=None,
            take_profit=None,
            risk_distance=None,
            reward_distance=None,
            rr=None,
            tf_scores={},
            module_results=(),
            vetoes=(),
            reasons=(),
            stop_kind=None,
            config_fingerprint="0123456789ab",
        )
