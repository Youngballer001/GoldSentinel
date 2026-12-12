"""MT5 connection wrapper. Implemented in Phase 1."""

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from goldsentinel.utils.timeutils import (
    server_epoch_to_utc_epoch,
    utc_epoch_to_server_epoch,
)

from .timeframes import Timeframe, closed_bars_only
from .validator import STANDARD_COLUMNS


class Mt5ConnectionError(Exception):
    """Raised when an MT5 terminal cannot be initialized."""


class Mt5DataError(Exception):
    """Raised when market data cannot be obtained."""


class Mt5Client:
    def __init__(self, settings: Any, mt5_module: Any | None = None):
        self.settings = settings
        self._mt5 = mt5_module
        self.connected = False

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5
            except ImportError as exc:
                raise Mt5ConnectionError("MetaTrader5 package is not available") from exc
            self._mt5 = mt5
        return self._mt5

    def __enter__(self) -> "Mt5Client":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.connected:
                self.mt5.shutdown()
        finally:
            self.connected = False

    def connect(self) -> None:
        mt5 = self.mt5
        terminal_path = getattr(self.settings.mt5, "terminal_path", None)
        for attempt in range(3):
            try:
                initialized = mt5.initialize(path=terminal_path) if terminal_path else mt5.initialize()
            except Exception as exc:
                initialized = False
                last_error_detail = exc
            else:
                last_error_detail = mt5.last_error() if hasattr(mt5, "last_error") else None
            if initialized:
                self.connected = True
                return
            if attempt < 2:
                time.sleep(0.1 * (attempt + 1))
        last_error_detail = mt5.last_error() if hasattr(mt5, "last_error") else None
        raise Mt5ConnectionError(
            f"MT5 initialize failed after 3 attempts; last_error={last_error_detail!r}"
        )

    def ensure_symbol(self, symbol: str) -> None:
        mt5 = self.mt5
        info = mt5.symbol_info(symbol)
        if info is None:
            raise Mt5DataError(f"Symbol not found: {symbol}")
        visible = getattr(info, "visible", True)
        if not visible:
            if hasattr(mt5, "symbol_select") and mt5.symbol_select(symbol, True):
                return
            raise Mt5DataError(f"Unable to select symbol in Market Watch: {symbol}")

    def symbol_specs(self, symbol: str) -> dict[str, float | int]:
        mt5 = self.mt5
        info = mt5.symbol_info(symbol)
        if info is None:
            raise Mt5DataError(f"Symbol not found: {symbol}")
        return {
            "digits": int(getattr(info, "digits")),
            "point": float(getattr(info, "point")),
            "contract_size": float(getattr(info, "trade_contract_size")),
            "volume_min": float(getattr(info, "volume_min")),
            "volume_step": float(getattr(info, "volume_step")),
            "volume_max": float(getattr(info, "volume_max")),
            "tick_size": float(getattr(info, "trade_tick_size", getattr(info, "point"))),
            "tick_value": float(getattr(info, "trade_tick_value", 0.0)),
            "stops_level": int(getattr(info, "trade_stops_level", 0)),
        }

    def get_tick(self, symbol: str) -> dict[str, float | int]:
        mt5 = self.mt5
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise Mt5DataError(f"No tick available for symbol: {symbol}")
        offset = float(self.settings.mt5.server_utc_offset_hours)
        server_time = int(getattr(tick, "time"))
        time_utc = server_epoch_to_utc_epoch(server_time, offset)
        return {
            "bid": float(getattr(tick, "bid")),
            "ask": float(getattr(tick, "ask")),
            "time_utc": time_utc,
        }

    def spread_points(self, symbol: str) -> int:
        tick = self.mt5.symbol_info_tick(symbol)
        info = self.mt5.symbol_info(symbol)
        if tick is None or info is None:
            raise Mt5DataError(f"Cannot calculate spread for symbol: {symbol}")
        point = float(getattr(info, "point"))
        if point <= 0:
            raise Mt5DataError(f"Invalid point size for symbol: {symbol}")
        return int(round((float(getattr(tick, "ask")) - float(getattr(tick, "bid"))) / point))

    def _empty_df(self) -> pd.DataFrame:
        df = pd.DataFrame(columns=STANDARD_COLUMNS)
        return df.astype(
            {
                "time": "int64",
                "open": "float64",
                "high": "float64",
                "low": "float64",
                "close": "float64",
                "tick_volume": "int64",
                "spread": "int64",
                "real_volume": "int64",
            }
        )

    def _convert_array(self, values: Any) -> pd.DataFrame:
        if values is None:
            return self._empty_df()
        array = np.asarray(values)
        if array.size == 0:
            return self._empty_df()
        names = set(getattr(array.dtype, "names", ()) or ())
        required = {"time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"}
        missing = required - names
        if missing:
            raise Mt5DataError(f"MT5 returned incomplete bar fields: {', '.join(sorted(missing))}")
        offset = float(self.settings.mt5.server_utc_offset_hours)
        rows = []
        for row in array:
            server_time = int(row["time"])
            rows.append(
                {
                    "time": server_epoch_to_utc_epoch(server_time, offset),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "tick_volume": int(row["tick_volume"]),
                    "spread": int(row["spread"]),
                    "real_volume": int(row["real_volume"]),
                }
            )
        df = pd.DataFrame(rows, columns=STANDARD_COLUMNS)
        df = df.drop_duplicates(subset=["time"], keep="last")
        df = df.sort_values("time", kind="stable")
        return df.astype(
            {
                "time": "int64",
                "open": "float64",
                "high": "float64",
                "low": "float64",
                "close": "float64",
                "tick_volume": "int64",
                "spread": "int64",
                "real_volume": "int64",
            }
        )

    def fetch_range(
        self,
        symbol: str,
        tf: Timeframe,
        start_utc: int,
        end_utc: int,
    ) -> pd.DataFrame:
        mt5 = self.mt5
        offset = float(self.settings.mt5.server_utc_offset_hours)
        server_start_epoch = utc_epoch_to_server_epoch(int(start_utc), offset)
        server_end_epoch = utc_epoch_to_server_epoch(int(end_utc), offset)
        # MT5 expects UTC-aware datetimes whose epoch equals server-local time encoded as UTC.
        start_dt = datetime.fromtimestamp(server_start_epoch, tz=timezone.utc)
        end_dt = datetime.fromtimestamp(server_end_epoch, tz=timezone.utc)
        mt5_attr = getattr(mt5, tf.mt5_attr)
        for attempt in range(3):
            values = mt5.copy_rates_range(symbol, mt5_attr, start_dt, end_dt)
            if values is not None:
                return self._convert_array(values)
            if attempt < 2:
                time.sleep(0.1 * (attempt + 1))
        last_error = mt5.last_error() if hasattr(mt5, "last_error") else None
        raise Mt5DataError(f"copy_rates_range returned None after 3 attempts; last_error={last_error!r}")

    def fetch_latest(self, symbol: str, tf: Timeframe, count: int) -> pd.DataFrame:
        mt5 = self.mt5
        mt5_attr = getattr(mt5, tf.mt5_attr)
        requested_count = int(count)
        if requested_count < 1:
            raise ValueError("count must be a positive integer")
        # Position zero is the forming bar; request one extra so `count` closed bars remain.
        values = mt5.copy_rates_from_pos(symbol, mt5_attr, 0, requested_count + 1)
        df = self._convert_array(values)
        from goldsentinel.utils.timeutils import now_utc_epoch
        closed = closed_bars_only(df, tf, now_utc_epoch())
        return closed.tail(requested_count).copy()
