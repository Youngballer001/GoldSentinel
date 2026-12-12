"""common strategy module interface: vote, confidence, reasons. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Direction | A bounded vote expresses buy, sell, or neutral bias; strategies never trade. |
| Timing | Only bars closed by the explicit UTC evaluation time can be used. |
| Missing data | Return an invalid neutral result rather than guessing. |
| Decision engine | Phase 4 must treat every valid=False result as NO TRADE. |
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from numbers import Integral, Real
from typing import Mapping

import pandas as pd

from goldsentinel.data.store import DataValidationError
from goldsentinel.data.timeframes import Timeframe, closed_bars_only
from goldsentinel.data.validator import validate_bars
from goldsentinel.utils.config import SessionSettings, StrategiesSettings


@dataclass(frozen=True)
class StrategyResult:
    name: str
    timeframe: str
    as_of_utc: int
    bar_time: int | None
    vote: float
    confidence: float
    reasons: tuple[str, ...]
    metrics: dict[str, float | str | bool]
    valid: bool
    veto: bool = False
    veto_reason: str | None = None

    def __post_init__(self) -> None:
        for field_name, value, lower, upper in (
            ("vote", self.vote, -1.0, 1.0),
            ("confidence", self.confidence, 0.0, 1.0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(float(value))
                or not lower <= value <= upper
            ):
                raise ValueError(f"{field_name} must be finite and between {lower} and {upper}")
        if not self.valid and (self.vote != 0 or self.confidence != 0):
            raise ValueError("invalid results must have vote=0 and confidence=0")
        if not isinstance(self.metrics, dict):
            raise TypeError("metrics must be a dict")
        for key, value in self.metrics.items():
            if not isinstance(key, str):
                raise TypeError("metric names must be strings")
            if isinstance(value, str) or isinstance(value, bool):
                continue
            if (
                not isinstance(value, Real)
                or isinstance(value, Integral)
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"metric '{key}' must be a finite float, string, or bool")


@dataclass(frozen=True)
class StrategyContext:
    strategies: StrategiesSettings
    sessions: Mapping[str, SessionSettings]
    h1_bars: pd.DataFrame | None = None


class Strategy(ABC):
    name: str

    @abstractmethod
    def min_bars(self, cfg: StrategiesSettings) -> int:
        """Return the minimum number of closed bars required by the strategy."""

    @abstractmethod
    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        """Evaluate only bars closed at as_of_utc."""

    @staticmethod
    def _closed_validated(
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
    ) -> pd.DataFrame:
        if not isinstance(bars, pd.DataFrame):
            raise DataValidationError("bars must be a DataFrame")
        try:
            closed = closed_bars_only(bars, tf, as_of_utc)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise DataValidationError(f"could not select closed bars: {exc}") from exc
        report = validate_bars(closed, tf, 0.0)
        errors = [issue for issue in report.issues if issue.severity == "ERROR"]
        if errors:
            details = "; ".join(f"{issue.code}: {issue.message}" for issue in errors)
            raise DataValidationError(details)
        return closed

    def prepare(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        needed: int,
    ) -> pd.DataFrame | None:
        """Close-filter and validate bars, returning None when fewer than needed remain."""
        if isinstance(needed, bool) or not isinstance(needed, Integral) or needed < 0:
            raise ValueError("needed must be an integer >= 0")
        closed = self._closed_validated(bars, tf, as_of_utc)
        return closed if len(closed) >= needed else None

    def insufficient_result(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        needed: int,
    ) -> StrategyResult:
        """Build the standard invalid result for an insufficient closed-bar history."""
        closed = self._closed_validated(bars, tf, as_of_utc)
        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=None,
            vote=0.0,
            confidence=0.0,
            reasons=(f"insufficient data: need {needed} closed bars, have {len(closed)}",),
            metrics={},
            valid=False,
        )


def invalid_result(
    name: str,
    tf: Timeframe,
    as_of_utc: int,
    reason: str,
    metrics: dict[str, float | str | bool] | None = None,
) -> StrategyResult:
    return StrategyResult(
        name=name,
        timeframe=tf.name,
        as_of_utc=int(as_of_utc),
        bar_time=None,
        vote=0.0,
        confidence=0.0,
        reasons=(reason,),
        metrics=metrics or {},
        valid=False,
    )
