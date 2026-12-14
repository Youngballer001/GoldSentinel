"""Connection/health self-check, run as python -m goldsentinel.check. Implemented in Phase 0."""

import argparse
import struct
import sys

from goldsentinel.utils.config import ConfigError, load_risk, load_settings


def python_check() -> tuple[str, str]:
    version_ok = sys.version_info >= (3, 11)
    bits = struct.calcsize("P") * 8
    if version_ok and bits == 64:
        return "PASS", f"Python {sys.version.split()[0]} ({bits}-bit)"
    return "FAIL", f"Python {sys.version.split()[0]} ({bits}-bit); require Python >= 3.11 and 64-bit"


def config_check() -> tuple[str, str, object | None]:
    try:
        settings = load_settings()
        risk = load_risk()
        return "PASS", "Settings and risk configuration loaded", (settings, risk)
    except ConfigError as exc:
        return "FAIL", str(exc), None


def mt5_connect_check(state: dict) -> tuple[str, str]:
    try:
        import MetaTrader5 as mt5
    except ImportError:
        return "FAIL", "MetaTrader5 package is not installed"
    state["mt5"] = mt5
    settings = state.get("settings")
    terminal_path = settings.mt5.terminal_path if settings is not None else None
    initialized = mt5.initialize(path=terminal_path) if terminal_path else mt5.initialize()
    if initialized:
        state["connected"] = True
        return "PASS", "Connected to MetaTrader 5"
    return "FAIL", f"MT5 initialize failed: {mt5.last_error()}"


def account_check(state: dict) -> tuple[str, str]:
    mt5 = state.get("mt5")
    if mt5 is None or not state.get("connected"):
        return "FAIL", "Account unavailable because MT5 is not connected"
    account = mt5.account_info()
    if account is None:
        return "FAIL", f"MT5 account_info failed: {mt5.last_error()}"
    login = getattr(account, "login", "unknown")
    server = getattr(account, "server", "unknown")
    currency = getattr(account, "currency", "unknown")
    leverage = getattr(account, "leverage", "unknown")
    balance = getattr(account, "balance", "unknown")
    equity = getattr(account, "equity", "unknown")
    trade_mode = getattr(account, "trade_mode", None)
    if trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO:
        account_type = "DEMO"
        status = "PASS"
        suffix = ""
    elif trade_mode == mt5.ACCOUNT_TRADE_MODE_REAL:
        account_type = "REAL"
        status = "WARN" if state["allow_real"] else "FAIL"
        suffix = " (REAL trading requires --allow-real)" if status == "FAIL" else " (--allow-real accepted)"
    elif trade_mode == mt5.ACCOUNT_TRADE_MODE_CONTEST:
        account_type = "CONTEST"
        status = "WARN"
        suffix = ""
    else:
        account_type = "UNKNOWN"
        status = "WARN"
        suffix = f" (trade_mode={trade_mode})"
    message = (
        f"{account_type} | login={login}, server={server}, currency={currency}, "
        f"leverage={leverage}, balance={balance}, equity={equity}{suffix}"
    )
    currency_upper = currency.upper() if isinstance(currency, str) else ""
    if currency_upper.startswith("USC") or currency_upper in {"USX", "CENTS", "CENT"}:
        message += "; WARN: amounts are in cents"
    return status, message


def symbol_check(state: dict) -> tuple[str, str]:
    mt5 = state.get("mt5")
    if mt5 is None or not state.get("connected"):
        return "FAIL", "Symbol unavailable because MT5 is not connected"
    settings = state["settings"]
    symbol = settings.symbol
    info = mt5.symbol_info(symbol)
    if info is None:
        matches = []
        symbols = mt5.symbols_get()
        if symbols:
            matches = [item.name for item in symbols if item.name.startswith("XAUUSD")]
        if matches:
            return "FAIL", f"Symbol '{symbol}' does not exist; XAUUSD matches: {', '.join(matches)}"
        return "FAIL", f"Symbol '{symbol}' does not exist; no names starting with XAUUSD were found"
    if not info.visible:
        if not mt5.symbol_select(symbol, True):
            return "FAIL", f"Symbol '{symbol}' exists but could not be made visible"
        info = mt5.symbol_info(symbol)
        if info is None or not info.visible:
            return "FAIL", f"Symbol '{symbol}' exists but is not visible"

    spread = mt5.symbols_get(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if spread:
        point = info.point
        spread_points = round((tick.ask - tick.bid) / point) if tick and point else "unknown"
    else:
        spread_points = "unknown"

    trade_mode_names = {
        getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", -1): "DISABLED",
        getattr(mt5, "SYMBOL_TRADE_MODE_LONGONLY", -1): "LONGONLY",
        getattr(mt5, "SYMBOL_TRADE_MODE_SHORTONLY", -1): "SHORTONLY",
        getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", -1): "CLOSEONLY",
        getattr(mt5, "SYMBOL_TRADE_MODE_FULL", -1): "FULL",
    }
    trade_mode = trade_mode_names.get(info.trade_mode, str(info.trade_mode))
    message = (
        f"Symbol={symbol}, description={info.description}, digits={info.digits}, point={info.point}, "
        f"trade_contract_size={info.trade_contract_size}, volume_min={info.volume_min}, "
        f"volume_step={info.volume_step}, volume_max={info.volume_max}, "
        f"trade_tick_size={info.trade_tick_size}, trade_tick_value={info.trade_tick_value}, "
        f"trade_stops_level={info.trade_stops_level}, spread={spread_points} points, "
        f"trade_mode={trade_mode}"
    )

    if info.trade_mode == getattr(mt5, "SYMBOL_TRADE_MODE_FULL", None):
        status = "PASS"
    elif info.trade_mode == getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", None):
        status = "WARN"
        message += "; market appears to be in CLOSEONLY mode"
    else:
        status = "FAIL"
        message += f"; not fully tradable: trade_mode={trade_mode}"
    message += "; WARN: volume_min risk cannot be judged yet (Phase 5)" if status == "PASS" else ""
    return status, message


def instrument_check(state: dict) -> tuple[str, str]:
    """Compare configured instrument specifications with the MT5 symbol."""
    mt5 = state.get("mt5")
    if mt5 is None or not state.get("connected"):
        return "FAIL", "Instrument unavailable because MT5 is not connected"
    settings = state["settings"]
    info = mt5.symbol_info(settings.symbol)
    if info is None:
        return "FAIL", f"Instrument unavailable for {settings.symbol}"
    import math

    fields = (
        ("point", settings.instrument.point, info.point),
        ("contract_size", settings.instrument.contract_size, info.trade_contract_size),
        ("tick_size", settings.instrument.tick_size, info.trade_tick_size),
        ("tick_value", settings.instrument.tick_value, info.trade_tick_value),
        ("volume_min", settings.instrument.volume_min, info.volume_min),
        ("volume_step", settings.instrument.volume_step, info.volume_step),
        ("volume_max", settings.instrument.volume_max, info.volume_max),
    )
    mismatches = []
    details = []
    for name, configured, actual in fields:
        configured_value = float(configured)
        actual_value = float(actual)
        details.append(f"{name}={configured_value}/{actual_value}")
        if not math.isclose(
            configured_value,
            actual_value,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            mismatches.append(name)
    message = "configured/MT5 " + ", ".join(details)
    if mismatches:
        return "FAIL", f"{message}; mismatches: {', '.join(mismatches)}"
    return "PASS", message


def data_sanity_check(state: dict) -> tuple[str, str]:
    mt5 = state.get("mt5")
    if mt5 is None or not state.get("connected"):
        return "FAIL", "Data unavailable because MT5 is not connected"
    settings = state["settings"]
    timeframes = {
        "M1": getattr(mt5, "TIMEFRAME_M1", None),
        "M5": getattr(mt5, "TIMEFRAME_M5", None),
        "M15": getattr(mt5, "TIMEFRAME_M15", None),
        "H1": getattr(mt5, "TIMEFRAME_H1", None),
        "H4": getattr(mt5, "TIMEFRAME_H4", None),
        "D1": getattr(mt5, "TIMEFRAME_D1", None),
    }
    counts = []
    failed = []
    for name in settings.timeframes:
        rates = mt5.copy_rates_from_pos(settings.symbol, timeframes[name], 0, 10)
        if rates is None or len(rates) == 0:
            failed.append(name)
        else:
            counts.append(f"{name}={len(rates)}")
    if failed:
        return "FAIL", f"No bars returned for: {', '.join(failed)}"
    return "PASS", "Bar counts: " + ", ".join(counts)


def tick_check(state: dict) -> tuple[str, str]:
    mt5 = state.get("mt5")
    if mt5 is None or not state.get("connected"):
        return "WARN", "Last tick unavailable because MT5 is not connected"
    tick = mt5.symbol_info_tick(state["settings"].symbol)
    if tick is None:
        return "WARN", "No tick available; market may be closed"
    return "PASS", f"Tick bid={tick.bid}, ask={tick.ask}, timestamp={tick.time}"


def print_check(status: str, label: str, message: str) -> None:
    print(f"{status} | {label}: {message}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-real", action="store_true")
    args = parser.parse_args()

    results = []
    status, message = python_check()
    print_check(status, "Python", message)
    results.append(status)

    status, message, configs = config_check()
    print_check(status, "Config", message)
    results.append(status)

    state = {"allow_real": args.allow_real, "connected": False}
    if configs is not None:
        state["settings"], state["risk"] = configs

    try:
        status, message = mt5_connect_check(state)
        print_check(status, "MT5 connect", message)
        results.append(status)

        status, message = account_check(state)
        print_check(status, "Account", message)
        results.append(status)

        status, message = symbol_check(state)
        print_check(status, "Symbol", message)
        results.append(status)

        status, message = instrument_check(state)
        print_check(status, "Instrument", message)
        results.append(status)

        status, message = data_sanity_check(state)
        print_check(status, "Data sanity", message)
        results.append(status)

        status, message = tick_check(state)
        print_check(status, "Last tick", message)
        results.append(status)
    finally:
        if state.get("mt5") is not None:
            try:
                state["mt5"].shutdown()
            except Exception:
                pass

    fail_count = results.count("FAIL")
    warn_count = results.count("WARN")
    pass_count = results.count("PASS")
    print(f"SUMMARY | PASS={pass_count} WARN={warn_count} FAIL={fail_count}")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
