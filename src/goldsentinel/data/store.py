"""SQLite/Parquet storage. Implemented in Phase 1."""

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .timeframes import Timeframe
from .validator import STANDARD_COLUMNS, ValidationReport, validate_bars


class StoreError(Exception):
    """Raised when storage operation or offset locking fails."""


class DataValidationError(StoreError):
    """Raised when bars contain structural validation errors."""


class BarStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.connection: sqlite3.Connection | None = None

    def __enter__(self) -> "BarStore":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.db_path))
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS bars (
                symbol TEXT,
                timeframe TEXT,
                time INTEGER,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                tick_volume INTEGER,
                spread INTEGER,
                real_volume INTEGER,
                PRIMARY KEY(symbol, timeframe, time)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT
            );
            """
        )
        self.connection.commit()

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def _con(self) -> sqlite3.Connection:
        if self.connection is None:
            raise StoreError("BarStore is not open")
        return self.connection

    def get_meta(self, key: str) -> str | None:
        row = self._con().execute(
            "SELECT value FROM meta WHERE key = ?",
            (key,),
        ).fetchone()
        return str(row[0]) if row is not None else None

    def set_meta(self, key: str, value: str) -> None:
        con = self._con()
        try:
            con.execute(
                """
                INSERT INTO meta(key, value) VALUES(?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, value),
            )
            con.commit()
        except Exception:
            con.rollback()
            raise

    def upsert_bars(
        self,
        symbol: str,
        tf: Timeframe,
        df: pd.DataFrame,
        offset_hours: float,
    ) -> int:
        report = validate_bars(df, tf, float(offset_hours))
        if not report.ok:
            errors = [f"{issue.code}: {issue.message}" for issue in report.issues if issue.severity == "ERROR"]
            raise DataValidationError("; ".join(errors))

        con = self._con()
        offset_text = str(float(offset_hours))
        row = con.execute(
            "SELECT value FROM meta WHERE key = 'server_utc_offset_hours'"
        ).fetchone()
        if row is not None and float(row[0]) != float(offset_hours):
            raise StoreError(
                f"server UTC offset lock mismatch: stored {row[0]}, requested {offset_text}"
            )

        clean = df.copy()
        clean = clean[STANDARD_COLUMNS]
        clean = clean.sort_values("time", kind="stable").drop_duplicates("time", keep="last")
        sql = """
            INSERT INTO bars(symbol, timeframe, time, open, high, low, close,
                             tick_volume, spread, real_volume)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol, timeframe, time) DO UPDATE SET
                open=excluded.open,
                high=excluded.high,
                low=excluded.low,
                close=excluded.close,
                tick_volume=excluded.tick_volume,
                spread=excluded.spread,
                real_volume=excluded.real_volume
        """
        try:
            if row is None:
                con.execute(
                    "INSERT INTO meta(key, value) VALUES('server_utc_offset_hours', ?)",
                    (offset_text,),
                )
            cursor = con.executemany(
                sql,
                [
                    (
                        symbol,
                        tf.name,
                        int(row.time),
                        float(row.open),
                        float(row.high),
                        float(row.low),
                        float(row.close),
                        int(row.tick_volume),
                        int(row.spread),
                        int(row.real_volume),
                    )
                    for row in clean.itertuples(index=False)
                ],
            )
            con.commit()
            return cursor.rowcount if cursor.rowcount >= 0 else len(clean)
        except Exception:
            con.rollback()
            raise

    def load_bars(
        self,
        symbol: str,
        tf: Timeframe,
        start_utc: int | None = None,
        end_utc: int | None = None,
        limit: int | None = None,
        newest: bool = False,
    ) -> pd.DataFrame:
        clauses = ["symbol = ?", "timeframe = ?"]
        params: list[Any] = [symbol, tf.name]
        if start_utc is not None:
            clauses.append("time >= ?")
            params.append(int(start_utc))
        if end_utc is not None:
            clauses.append("time <= ?")
            params.append(int(end_utc))
        order = "DESC" if newest else "ASC"
        sql = (
            "SELECT time, open, high, low, close, tick_volume, spread, real_volume "
            "FROM bars WHERE " + " AND ".join(clauses) + f" ORDER BY time {order}"
        )
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise StoreError("limit must be a non-negative integer")
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._con().execute(sql, params).fetchall()
        if newest:
            rows = list(reversed(rows))
        df = pd.DataFrame(rows, columns=STANDARD_COLUMNS)
        return self._standard_df(df)

    def _standard_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            df = pd.DataFrame(columns=STANDARD_COLUMNS)
        return df.reindex(columns=STANDARD_COLUMNS).astype(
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

    def last_bar_time(self, symbol: str, tf: Timeframe) -> int | None:
        row = self._con().execute(
            "SELECT MAX(time) FROM bars WHERE symbol = ? AND timeframe = ?",
            (symbol, tf.name),
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def coverage(self, symbol: str, tf: Timeframe) -> dict[str, int] | None:
        row = self._con().execute(
            "SELECT MIN(time), MAX(time), COUNT(*) FROM bars WHERE symbol = ? AND timeframe = ?",
            (symbol, tf.name),
        ).fetchone()
        if row is None or row[2] == 0:
            return None
        return {"first": int(row[0]), "last": int(row[1]), "count": int(row[2])}

    def spread_summary(
        self,
        symbol: str,
        tf: Timeframe,
        since_utc: int | None = None,
        point_size: float | None = None,
    ) -> dict[str, float | int]:
        clauses = ["symbol = ?", "timeframe = ?"]
        params: list[Any] = [symbol, tf.name]
        if since_utc is not None:
            clauses.append("time >= ?")
            params.append(int(since_utc))
        rows = self._con().execute(
            "SELECT spread FROM bars WHERE " + " AND ".join(clauses),
            params,
        ).fetchall()
        if not rows:
            result: dict[str, float | int] = {
                "mean": 0.0,
                "median": 0.0,
                "p95": 0.0,
                "max": 0,
            }
        else:
            values = np.asarray([int(row[0]) for row in rows], dtype=np.int64)
            result = {
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "max": int(np.max(values)),
            }
        if point_size is not None:
            point_size = float(point_size)
            result.update(
                {
                    "mean_price": result["mean"] * point_size,
                    "median_price": result["median"] * point_size,
                    "p95_price": result["p95"] * point_size,
                    "max_price": result["max"] * point_size,
                }
            )
        return result
