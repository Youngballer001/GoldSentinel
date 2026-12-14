"""Tests for utils/config.py. Added in Phase 0."""

from pathlib import Path
from dataclasses import FrozenInstanceError

import pytest
import yaml

from goldsentinel.utils.config import ConfigError, load_risk, load_settings


def write_yaml(path: Path, data):
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture
def valid_settings():
    return {
        "symbol": "XAUUSD",
        "timeframes": ["D1", "H4", "H1", "M15", "M5"],
        "display_timezone": "Africa/Nairobi",
        "mt5": {"terminal_path": None, "server_utc_offset_hours": 0},
        "data": {"db_path": "data/goldsentinel.sqlite", "history_years": 5},
        "logging": {"level": "INFO"},
        "sessions": {
            "asia": {"tz": "Asia/Tokyo", "start": "09:00", "end": "15:00"},
            "london": {"tz": "Europe/London", "start": "08:00", "end": "16:30"},
            "new_york": {"tz": "America/New_York", "start": "08:00", "end": "17:00"},
        },
        "strategies": {
            "trend": {
                "ema_fast": 20,
                "ema_mid": 50,
                "ema_slow": 200,
                "adx_n": 14,
                "adx_lo": 15.0,
                "adx_hi": 30.0,
            },
            "structure": {
                "left": 3,
                "right": 3,
                "atr_n": 14,
                "bos_recent_bars": 5,
                "min_swings": 4,
            },
            "levels": {
                "atr_n": 14,
                "proximity_atr": 0.5,
                "wick_ratio": 0.5,
                "sr_tol_atr": 0.5,
                "sr_min_touches": 2,
                "swing_lookback_bars": 500,
            },
            "momentum": {
                "atr_n": 14,
                "rsi_n": 14,
                "macd_fast": 12,
                "macd_slow": 26,
                "macd_signal": 9,
                "roc_n": 12,
                "rsi_scale": 20.0,
                "macd_scale": 0.15,
                "roc_scale": 1.0,
                "overext_hi": 70.0,
                "overext_lo": 30.0,
            },
            "volatility": {
                "atr_n": 14,
                "lookback_bars": 500,
                "low_pct": 10.0,
                "high_pct": 95.0,
            },
            "session": {"allowed": ["london", "new_york"]},
        },
        "instrument": {
            "point": 0.001,
            "contract_size": 100,
            "tick_size": 0.001,
            "tick_value": 0.1,
            "volume_min": 0.01,
            "volume_step": 0.01,
            "volume_max": 200.0,
        },
        "engine": {
            "tf_weights": {"D1": 0.15, "H4": 0.25, "H1": 0.25, "M15": 0.20, "M5": 0.15},
            "module_weights": {"trend": 0.30, "structure": 0.30, "levels": 0.20, "momentum": 0.20},
            "bias_weights": {"D1": 0.4, "H4": 0.6},
            "bias_neutral": 0.10,
            "setup_neutral": 0.10,
            "min_score": 40.0,
            "veto_volatility_timeframes": ["H1", "M15", "M5"],
            "stop": {
                "timeframe": "M15",
                "atr_n": 14,
                "atr_mult": 1.5,
                "min_atr": 0.8,
                "max_atr": 3.0,
                "buffer_atr": 0.25,
                "swing_left": 3,
                "swing_right": 3,
            },
            "target": {
                "r_multiple": None,
                "clearance_r": 1.0,
                "clearance_min_weight": 0.8,
            },
        },
    }


@pytest.fixture
def valid_risk():
    return {
        "risk_per_trade_pct": 1.0,
        "min_reward_risk": 2.0,
        "max_trades_per_day": 3,
        "max_consecutive_losses": 2,
        "daily_loss_limit_pct": 2.0,
        "total_loss_budget": 1000.0,
        "allow_real_account": False,
        "max_open_positions": 1,
        "stop_slippage_allowance": 0.30,
        "margin_use_max_pct": 30.0,
        "max_spread": 0.60,
        "max_spread_stop_fraction": 0.10,
        "max_entry_drift": 1.00,
        "max_tick_age_s": 30,
        "max_bar_staleness_s": 360,
        "calendar": {
            "tz": "America/New_York",
            "daily_break": {"start": "17:00", "end": "18:00"},
            "rollover_blackout": {"before_min": 30, "after_min": 30},
            "weekly_close": {"day": "Friday", "time": "17:00"},
            "weekly_open": {"day": "Sunday", "time": "18:00"},
            "friday_cutoff": "15:00",
            "sunday_open_blackout_min": 60,
        },
    }


def test_valid_configs_load(tmp_path, valid_settings, valid_risk):
    settings_path = tmp_path / "settings.yaml"
    risk_path = tmp_path / "risk.yaml"
    write_yaml(settings_path, valid_settings)
    write_yaml(risk_path, valid_risk)

    settings = load_settings(settings_path)
    risk = load_risk(risk_path)

    assert settings.symbol == "XAUUSD"
    assert settings.sessions["london"].tz == "Europe/London"
    assert settings.sessions["london"].start == "08:00"
    assert settings.strategies.trend.ema_slow == 200
    assert settings.strategies.session.allowed == ("london", "new_york")
    assert risk.total_loss_budget == 1000.0
    with pytest.raises(FrozenInstanceError):
        settings.strategies.trend.ema_slow = 10


@pytest.mark.parametrize("bad_symbol", ["", "   ", None, 123])
def test_symbol_must_be_non_empty_string(tmp_path, valid_settings, bad_symbol):
    valid_settings["symbol"] = bad_symbol
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="symbol"):
        load_settings(path)


@pytest.mark.parametrize(
    "bad_timeframes",
    [None, [], ["M6"], ["H1", "H1"]],
)
def test_timeframes_validation(tmp_path, valid_settings, bad_timeframes):
    valid_settings["timeframes"] = bad_timeframes
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="timeframes"):
        load_settings(path)


@pytest.mark.parametrize("bad_timezone", ["", "Mars/Olympus"])
def test_display_timezone_validation(tmp_path, valid_settings, bad_timezone):
    valid_settings["display_timezone"] = bad_timezone
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="display_timezone"):
        load_settings(path)


@pytest.mark.parametrize("bad_level", ["TRACE", "", None])
def test_logging_level_validation(tmp_path, valid_settings, bad_level):
    valid_settings["logging"]["level"] = bad_level
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="logging.level"):
        load_settings(path)


@pytest.mark.parametrize("bad_terminal", [123, [], True])
def test_terminal_path_validation(tmp_path, valid_settings, bad_terminal):
    valid_settings["mt5"]["terminal_path"] = bad_terminal
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="mt5.terminal_path"):
        load_settings(path)


@pytest.mark.parametrize("key,value", [
    ("risk_per_trade_pct", 0),
    ("risk_per_trade_pct", 2.1),
    ("risk_per_trade_pct", True),
    ("min_reward_risk", 0.9),
    ("min_reward_risk", False),
    ("max_trades_per_day", 0),
    ("max_trades_per_day", True),
    ("max_consecutive_losses", 0),
    ("max_consecutive_losses", 1.5),
    ("daily_loss_limit_pct", 0),
    ("daily_loss_limit_pct", 10.1),
    ("daily_loss_limit_pct", False),
    ("total_loss_budget", 0),
    ("total_loss_budget", True),
])
def test_risk_validation(tmp_path, valid_risk, key, value):
    valid_risk[key] = value
    path = tmp_path / "risk.yaml"
    write_yaml(path, valid_risk)
    with pytest.raises(ConfigError, match=key):
        load_risk(path)


def test_null_total_loss_budget_fails(tmp_path, valid_risk):
    valid_risk["total_loss_budget"] = None
    path = tmp_path / "risk.yaml"
    write_yaml(path, valid_risk)
    with pytest.raises(ConfigError, match="total_loss_budget.*set by the user"):
        load_risk(path)


def test_missing_total_loss_budget_fails(tmp_path, valid_risk):
    del valid_risk["total_loss_budget"]
    path = tmp_path / "risk.yaml"
    write_yaml(path, valid_risk)
    with pytest.raises(ConfigError, match="total_loss_budget"):
        load_risk(path)


def test_unknown_settings_key_fails(tmp_path, valid_settings):
    valid_settings["unexpected"] = 1
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="unexpected"):
        load_settings(path)


def test_unknown_risk_key_fails(tmp_path, valid_risk):
    valid_risk["unexpected"] = 1
    path = tmp_path / "risk.yaml"
    write_yaml(path, valid_risk)
    with pytest.raises(ConfigError, match="unexpected"):
        load_risk(path)


@pytest.mark.parametrize("offset", [True, "0", -12.1, 14.1, 0.1])
def test_server_offset_validation(tmp_path, valid_settings, offset):
    valid_settings["mt5"]["server_utc_offset_hours"] = offset
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="server_utc_offset_hours"):
        load_settings(path)


@pytest.mark.parametrize("db_path", ["", "   ", None, 123])
def test_db_path_validation(tmp_path, valid_settings, db_path):
    valid_settings["data"]["db_path"] = db_path
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="data.db_path"):
        load_settings(path)


@pytest.mark.parametrize("years", [True, 0, 16, 1.5])
def test_history_years_validation(tmp_path, valid_settings, years):
    valid_settings["data"]["history_years"] = years
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="data.history_years"):
        load_settings(path)


@pytest.mark.parametrize(
    ("name", "settings"),
    [
        ("bad timezone", {"tz": "Mars/Olympus", "start": "08:00", "end": "16:00"}),
        ("bad start", {"tz": "Europe/London", "start": "8:00", "end": "16:00"}),
        ("bad end", {"tz": "Europe/London", "start": "08:00", "end": "16:0"}),
        ("equal hours", {"tz": "Europe/London", "start": "08:00", "end": "08:00"}),
        ("reverse hours", {"tz": "Europe/London", "start": "16:00", "end": "08:00"}),
    ],
)
def test_session_settings_validation(tmp_path, valid_settings, name, settings):
    valid_settings["sessions"] = {"london": settings}
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="sessions"):
        load_settings(path)


@pytest.mark.parametrize(
    "sessions",
    [
        {},
        {"london": {"tz": "Europe/London", "start": "08:00", "end": "16:00", "extra": True}},
        {"tokyo": {"tz": "Asia/Tokyo", "start": "09:00", "end": "15:00"}},
    ],
)
def test_sessions_require_at_least_one_known_session_and_no_unknown_keys(
    tmp_path, valid_settings, sessions
):
    valid_settings["sessions"] = sessions
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="sessions"):
        load_settings(path)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("trend", "ema_fast"),
        ("trend", "ema_mid"),
        ("trend", "ema_slow"),
        ("trend", "adx_n"),
        ("structure", "left"),
        ("structure", "right"),
        ("structure", "atr_n"),
        ("structure", "bos_recent_bars"),
        ("structure", "min_swings"),
        ("levels", "atr_n"),
        ("levels", "sr_min_touches"),
        ("levels", "swing_lookback_bars"),
        ("momentum", "atr_n"),
        ("momentum", "rsi_n"),
        ("momentum", "macd_fast"),
        ("momentum", "macd_slow"),
        ("momentum", "macd_signal"),
        ("momentum", "roc_n"),
        ("volatility", "atr_n"),
        ("volatility", "lookback_bars"),
    ],
)
@pytest.mark.parametrize("bad_value", [0, True, 1.5])
def test_strategy_integer_settings_must_be_positive_integers(
    tmp_path, valid_settings, section, key, bad_value
):
    valid_settings["strategies"][section][key] = bad_value
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match=f"strategies\\.{section}\\.{key}"):
        load_settings(path)


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("trend", "adx_lo"),
        ("trend", "adx_hi"),
        ("levels", "proximity_atr"),
        ("levels", "wick_ratio"),
        ("levels", "sr_tol_atr"),
        ("momentum", "rsi_scale"),
        ("momentum", "macd_scale"),
        ("momentum", "roc_scale"),
        ("momentum", "overext_lo"),
        ("momentum", "overext_hi"),
    ],
)
@pytest.mark.parametrize("bad_value", [0, False, float("nan")])
def test_strategy_positive_float_settings(
    tmp_path, valid_settings, section, key, bad_value
):
    valid_settings["strategies"][section][key] = bad_value
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match=f"strategies\\.{section}\\.{key}"):
        load_settings(path)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("trend", "ema_fast", 50, "ema_fast < ema_mid < ema_slow"),
        ("trend", "adx_hi", 15.0, "adx_lo"),
        ("momentum", "macd_fast", 26, "macd_fast"),
        ("momentum", "overext_lo", 70.0, "overext_lo"),
        ("volatility", "low_pct", 95.0, "low_pct"),
        ("volatility", "high_pct", 101.0, "high_pct"),
        ("volatility", "low_pct", -1.0, "low_pct"),
    ],
)
def test_strategy_ordering_and_percentage_validation(
    tmp_path, valid_settings, section, key, value, message
):
    valid_settings["strategies"][section][key] = value
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match=message):
        load_settings(path)


@pytest.mark.parametrize(
    ("section", "extra_key"),
    [
        ("trend", "unexpected"),
        ("structure", "unexpected"),
        ("levels", "unexpected"),
        ("momentum", "unexpected"),
        ("volatility", "unexpected"),
        ("session", "unexpected"),
        ("strategies", "unexpected"),
    ],
)
def test_strategy_unknown_keys_are_rejected(
    tmp_path, valid_settings, section, extra_key
):
    if section == "strategies":
        valid_settings[section][extra_key] = 1
    else:
        valid_settings["strategies"][section][extra_key] = 1
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="unknown key"):
        load_settings(path)


@pytest.mark.parametrize(
    "allowed",
    [["tokyo"], ["london", "london"], "london", [True]],
)
def test_strategy_allowed_sessions_must_name_configured_sessions(
    tmp_path, valid_settings, allowed
):
    valid_settings["strategies"]["session"]["allowed"] = allowed
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="strategies.session.allowed"):
        load_settings(path)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("tf_weights", "D1", 0.0),
        ("tf_weights", "extra", 0.1),
        ("module_weights", "trend", 0.0),
        ("bias_weights", "D1", 0.0),
    ],
)
def test_engine_weight_rules(tmp_path, valid_settings, section, key, value):
    valid_settings["engine"][section][key] = value
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="engine"):
        load_settings(path)


def test_engine_min_atr_must_be_below_max_atr(tmp_path, valid_settings):
    valid_settings["engine"]["stop"]["min_atr"] = 3.0
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="min_atr"):
        load_settings(path)


def test_engine_r_multiple_must_be_null_or_at_least_one(tmp_path, valid_settings):
    valid_settings["engine"]["target"]["r_multiple"] = 0.5
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="r_multiple"):
        load_settings(path)


@pytest.mark.parametrize("bad_point", [0, -0.001, True, float("nan"), float("inf")])
def test_instrument_point_must_be_positive_finite(tmp_path, valid_settings, bad_point):
    valid_settings["instrument"]["point"] = bad_point
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="instrument.point"):
        load_settings(path)


@pytest.mark.parametrize("bad_contract", [0, -100, True, float("nan")])
def test_instrument_contract_must_be_positive_finite(tmp_path, valid_settings, bad_contract):
    valid_settings["instrument"]["contract_size"] = bad_contract
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="instrument.contract_size"):
        load_settings(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tick_size", 0),
        ("tick_value", float("inf")),
        ("volume_min", 0),
        ("volume_step", False),
        ("volume_max", -1),
    ],
)
def test_instrument_execution_specs_must_be_positive_finite(
    tmp_path, valid_settings, key, value
):
    valid_settings["instrument"][key] = value
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match=f"instrument\\.{key}"):
        load_settings(path)


def test_instrument_volume_minimum_must_align_with_step(tmp_path, valid_settings):
    valid_settings["instrument"]["volume_min"] = 0.015
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="volume_min.*multiple"):
        load_settings(path)


def test_instrument_volume_maximum_must_not_be_below_minimum(tmp_path, valid_settings):
    valid_settings["instrument"]["volume_max"] = 0.005
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="volume_max"):
        load_settings(path)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("allow_real_account", 0),
        ("max_open_positions", 0),
        ("stop_slippage_allowance", 0),
        ("margin_use_max_pct", 101),
        ("max_spread", -1),
        ("max_spread_stop_fraction", 1.1),
        ("max_entry_drift", float("nan")),
        ("max_tick_age_s", True),
        ("max_bar_staleness_s", 0),
    ],
)
def test_new_risk_fields_are_validated(tmp_path, valid_risk, key, value):
    valid_risk[key] = value
    path = tmp_path / "risk.yaml"
    write_yaml(path, valid_risk)
    with pytest.raises(ConfigError, match=key):
        load_risk(path)


@pytest.mark.parametrize(
    "calendar",
    [
        {"tz": "Mars/Olympus"},
        {"daily_break": {"start": "5:00", "end": "18:00"}},
        {"weekly_close": {"day": "Funday", "time": "17:00"}},
        {"rollover_blackout": {"before_min": 0, "after_min": 30}},
        {"unexpected": True},
    ],
)
def test_calendar_rules_are_validated(tmp_path, valid_risk, calendar):
    for key, value in calendar.items():
        if isinstance(value, dict) and key in valid_risk["calendar"]:
            valid_risk["calendar"][key].update(value)
        else:
            valid_risk["calendar"][key] = value
    path = tmp_path / "risk.yaml"
    write_yaml(path, valid_risk)
    with pytest.raises(ConfigError, match="calendar"):
        load_risk(path)


@pytest.mark.parametrize("bad_neutral", [-0.1, 1.1, True, float("nan")])
def test_engine_neutral_thresholds_must_be_in_unit_interval(tmp_path, valid_settings, bad_neutral):
    valid_settings["engine"]["bias_neutral"] = bad_neutral
    valid_settings["engine"]["setup_neutral"] = 0.1
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="bias_neutral"):
        load_settings(path)


@pytest.mark.parametrize("bad_score", [-1, 101, True, float("nan")])
def test_engine_min_score_must_be_in_zero_to_one_hundred(tmp_path, valid_settings, bad_score):
    valid_settings["engine"]["min_score"] = bad_score
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="min_score"):
        load_settings(path)


@pytest.mark.parametrize(
    ("path_keys", "bad_value"),
    [
        (("stop", "atr_n"), True),
        (("stop", "swing_left"), 0),
        (("stop", "swing_right"), 1.5),
        (("stop", "atr_mult"), 0),
        (("stop", "buffer_atr"), True),
        (("target", "clearance_r"), 0),
        (("target", "clearance_min_weight"), 0),
        (("target", "clearance_min_weight"), 1.1),
    ],
)
def test_engine_trade_numbers_must_be_valid(tmp_path, valid_settings, path_keys, bad_value):
    section, key = path_keys
    valid_settings["engine"][section][key] = bad_value
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError):
        load_settings(path)


@pytest.mark.parametrize(
    "bad_tfs",
    [["M6"], ["H1", "H1"], "M15", [True]],
)
def test_engine_veto_volatility_timeframes_must_be_valid_unique_list(tmp_path, valid_settings, bad_tfs):
    valid_settings["engine"]["veto_volatility_timeframes"] = bad_tfs
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="veto_volatility"):
        load_settings(path)


def test_engine_stop_timeframe_must_be_valid(tmp_path, valid_settings):
    valid_settings["engine"]["stop"]["timeframe"] = "M3"
    path = tmp_path / "settings.yaml"
    write_yaml(path, valid_settings)
    with pytest.raises(ConfigError, match="stop.timeframe"):
        load_settings(path)
