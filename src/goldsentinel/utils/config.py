"""YAML config loader. Implemented in Phase 0."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml


class ConfigError(Exception):
    """Raised when a configuration file is invalid."""


@dataclass(frozen=True)
class Mt5Settings:
    terminal_path: str | None
    server_utc_offset_hours: float


@dataclass(frozen=True)
class DataSettings:
    db_path: str
    history_years: int


@dataclass(frozen=True)
class LoggingSettings:
    level: str


@dataclass(frozen=True)
class SessionSettings:
    tz: str
    start: str
    end: str


@dataclass(frozen=True)
class Settings:
    symbol: str
    timeframes: list[str]
    display_timezone: str
    mt5: Mt5Settings
    data: DataSettings
    logging: LoggingSettings
    sessions: dict[str, SessionSettings]


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_pct: float
    min_reward_risk: float
    max_trades_per_day: int
    max_consecutive_losses: int
    daily_loss_limit_pct: float
    total_loss_budget: float


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise ConfigError("Project root: pyproject.toml was not found")


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"{path}: file not found") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: root must be a mapping")
    return data


def _unknown_keys(path: Path, data: dict[str, Any], allowed: set[str], context: str = "") -> None:
    unknown = sorted(set(data) - allowed, key=str)
    if unknown:
        prefix = f"{context}." if context else ""
        raise ConfigError(f"{path}: unknown key '{prefix}{unknown[0]}'")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _mapping(path: Path, value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{path}: key '{key}' must be a mapping")
    return value


def load_settings(path: str | Path | None = None) -> Settings:
    config_path = Path(path) if path is not None else _project_root() / "config" / "settings.yaml"
    config_path = config_path.resolve()
    data = _read_yaml(config_path)
    _unknown_keys(
        config_path,
        data,
        {"symbol", "timeframes", "display_timezone", "mt5", "data", "logging", "sessions"},
    )

    symbol = data.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        raise ConfigError(f"{config_path}: key 'symbol' must be a non-empty string")

    timeframes = data.get("timeframes")
    allowed_timeframes = {"D1", "H4", "H1", "M15", "M5", "M1"}
    if not isinstance(timeframes, list) or not timeframes:
        raise ConfigError(f"{config_path}: key 'timeframes' must be a non-empty list")
    if any(not isinstance(item, str) or item not in allowed_timeframes for item in timeframes):
        raise ConfigError(
            f"{config_path}: key 'timeframes' entries must be one of D1, H4, H1, M15, M5, M1"
        )
    if len(timeframes) != len(set(timeframes)):
        raise ConfigError(f"{config_path}: key 'timeframes' must not contain duplicates")

    timezone_name = data.get("display_timezone")
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        raise ConfigError(f"{config_path}: key 'display_timezone' must be a valid IANA name")
    try:
        ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(
            f"{config_path}: key 'display_timezone' must be a valid IANA name"
        ) from exc

    mt5 = _mapping(config_path, data.get("mt5"), "mt5")
    _unknown_keys(config_path, mt5, {"terminal_path", "server_utc_offset_hours"}, "mt5")
    terminal_path = mt5.get("terminal_path")
    if terminal_path is not None and not isinstance(terminal_path, str):
        raise ConfigError(f"{config_path}: key 'mt5.terminal_path' must be null or a string")
    server_offset = mt5.get("server_utc_offset_hours", 0)
    if not _is_number(server_offset) or not -12 <= server_offset <= 14:
        raise ConfigError(
            f"{config_path}: key 'mt5.server_utc_offset_hours' must be a number between -12 and 14"
        )
    if round(float(server_offset) * 4) != float(server_offset) * 4:
        raise ConfigError(
            f"{config_path}: key 'mt5.server_utc_offset_hours' must be a multiple of 0.25"
        )

    data_settings = _mapping(config_path, data.get("data", {}), "data")
    _unknown_keys(config_path, data_settings, {"db_path", "history_years"}, "data")
    db_path = data_settings.get("db_path", "data/goldsentinel.sqlite")
    if not isinstance(db_path, str) or not db_path.strip():
        raise ConfigError(f"{config_path}: key 'data.db_path' must be a non-empty string")
    history_years = data_settings.get("history_years", 5)
    if isinstance(history_years, bool) or not isinstance(history_years, int) or not 1 <= history_years <= 15:
        raise ConfigError(
            f"{config_path}: key 'data.history_years' must be an integer between 1 and 15"
        )

    logging = _mapping(config_path, data.get("logging"), "logging")
    _unknown_keys(config_path, logging, {"level"}, "logging")
    log_level = logging.get("level")
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ConfigError(
            f"{config_path}: key 'logging.level' must be one of DEBUG, INFO, WARNING, ERROR"
        )

    sessions_data = _mapping(config_path, data.get("sessions"), "sessions")
    if not sessions_data:
        raise ConfigError(f"{config_path}: key 'sessions' must define at least one session")
    allowed_sessions = {"asia", "london", "new_york"}
    unknown_sessions = [
        key
        for key in sessions_data
        if not isinstance(key, str) or key not in allowed_sessions
    ]
    if unknown_sessions:
        raise ConfigError(
            f"{config_path}: unknown key 'sessions.{unknown_sessions[0]}'"
        )
    sessions: dict[str, SessionSettings] = {}
    for name, value in sessions_data.items():
        session = _mapping(config_path, value, f"sessions.{name}")
        _unknown_keys(config_path, session, {"tz", "start", "end"}, f"sessions.{name}")
        missing_fields = {"tz", "start", "end"} - set(session)
        if missing_fields:
            field_name = sorted(missing_fields)[0]
            raise ConfigError(
                f"{config_path}: key 'sessions.{name}.{field_name}' is required"
            )

        session_tz = session["tz"]
        if not isinstance(session_tz, str) or not session_tz.strip():
            raise ConfigError(
                f"{config_path}: key 'sessions.{name}.tz' must be a valid IANA name"
            )
        try:
            ZoneInfo(session_tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ConfigError(
                f"{config_path}: key 'sessions.{name}.tz' must be a valid IANA name"
            ) from exc

        session_times = {}
        for field in ("start", "end"):
            time_value = session[field]
            if not isinstance(time_value, str) or re.fullmatch(
                r"(?:[01]\d|2[0-3]):[0-5]\d",
                time_value,
            ) is None:
                raise ConfigError(
                    f"{config_path}: key 'sessions.{name}.{field}' must be an HH:MM string"
                )
            hour, minute = (int(part) for part in time_value.split(":"))
            session_times[field] = hour * 60 + minute
        if session_times["start"] >= session_times["end"]:
            raise ConfigError(
                f"{config_path}: key 'sessions.{name}.start' must be before end"
            )
        sessions[name] = SessionSettings(
            tz=session_tz,
            start=session["start"],
            end=session["end"],
        )

    return Settings(
        symbol=symbol.strip(),
        timeframes=list(timeframes),
        display_timezone=timezone_name,
        mt5=Mt5Settings(
            terminal_path=terminal_path,
            server_utc_offset_hours=float(server_offset),
        ),
        data=DataSettings(db_path=db_path.strip(), history_years=history_years),
        logging=LoggingSettings(level=log_level),
        sessions=sessions,
    )


def load_risk(path: str | Path | None = None) -> RiskConfig:
    config_path = Path(path) if path is not None else _project_root() / "config" / "risk.yaml"
    config_path = config_path.resolve()
    data = _read_yaml(config_path)
    allowed = {
        "risk_per_trade_pct",
        "min_reward_risk",
        "max_trades_per_day",
        "max_consecutive_losses",
        "daily_loss_limit_pct",
        "total_loss_budget",
    }
    _unknown_keys(config_path, data, allowed)

    risk_per_trade_pct = data.get("risk_per_trade_pct")
    if not _is_number(risk_per_trade_pct) or not 0 < risk_per_trade_pct <= 2:
        raise ConfigError(
            f"{config_path}: key 'risk_per_trade_pct' must be a number greater than 0 and at most 2"
        )

    min_reward_risk = data.get("min_reward_risk")
    if not _is_number(min_reward_risk) or min_reward_risk < 1:
        raise ConfigError(f"{config_path}: key 'min_reward_risk' must be a number greater than or equal to 1")

    max_trades = data.get("max_trades_per_day")
    if isinstance(max_trades, bool) or not isinstance(max_trades, int) or max_trades < 1:
        raise ConfigError(f"{config_path}: key 'max_trades_per_day' must be an integer greater than or equal to 1")

    max_losses = data.get("max_consecutive_losses")
    if isinstance(max_losses, bool) or not isinstance(max_losses, int) or max_losses < 1:
        raise ConfigError(
            f"{config_path}: key 'max_consecutive_losses' must be an integer greater than or equal to 1"
        )

    daily_loss = data.get("daily_loss_limit_pct")
    if not _is_number(daily_loss) or not 0 < daily_loss <= 10:
        raise ConfigError(
            f"{config_path}: key 'daily_loss_limit_pct' must be a number greater than 0 and at most 10"
        )

    total_loss_budget = data.get("total_loss_budget")
    if total_loss_budget is None:
        raise ConfigError(
            f"{config_path}: key 'total_loss_budget' must be set by the user to a number greater than 0"
        )
    if not _is_number(total_loss_budget) or total_loss_budget <= 0:
        raise ConfigError(
            f"{config_path}: key 'total_loss_budget' must be a number greater than 0; the user must set it"
        )

    return RiskConfig(
        risk_per_trade_pct=float(risk_per_trade_pct),
        min_reward_risk=float(min_reward_risk),
        max_trades_per_day=max_trades,
        max_consecutive_losses=max_losses,
        daily_loss_limit_pct=float(daily_loss),
        total_loss_budget=float(total_loss_budget),
    )
