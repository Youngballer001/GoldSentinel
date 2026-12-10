"""Tests for utils/config.py. Added in Phase 0."""

from pathlib import Path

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
        "mt5": {"terminal_path": None},
        "logging": {"level": "INFO"},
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
    }


def test_valid_configs_load(tmp_path, valid_settings, valid_risk):
    settings_path = tmp_path / "settings.yaml"
    risk_path = tmp_path / "risk.yaml"
    write_yaml(settings_path, valid_settings)
    write_yaml(risk_path, valid_risk)

    settings = load_settings(settings_path)
    risk = load_risk(risk_path)

    assert settings.symbol == "XAUUSD"
    assert risk.total_loss_budget == 1000.0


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
