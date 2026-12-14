"""reaction at key levels. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Level set | Check prior-day/week, session, swing-zone, and round-number levels. |
| Rejection | Score a close beyond a level when the matching wick and ATR proximity qualify. |
| Missing context | Skip unavailable H1-derived levels and report that context is missing. |
"""

import math
from dataclasses import dataclass
from typing import Mapping

import pandas as pd

from goldsentinel.data.timeframes import Timeframe, closed_bars_only, parse
from goldsentinel.indicators.atr import atr
from goldsentinel.structure.levels import (
    previous_day_levels,
    previous_week_levels,
    round_levels,
    session_levels,
    sr_zones,
)
from goldsentinel.structure.swings import find_swings, swings_known_at
from goldsentinel.utils.config import StrategiesSettings

from .base import Strategy, StrategyContext, StrategyResult, invalid_result

_ROUND_WEIGHTS = {10: 0.2, 50: 0.4, 100: 0.6}


@dataclass(frozen=True)
class Level:
    name: str
    kind: str
    low: float
    high: float
    weight: float

    def __post_init__(self) -> None:
        if self.kind not in {"prev_day", "prev_week", "session", "sr_zone", "round"}:
            raise ValueError(f"unknown level kind: {self.kind}")
        if not math.isfinite(float(self.low)) or not math.isfinite(float(self.high)):
            raise ValueError("level low/high must be finite")
        if self.low > self.high:
            raise ValueError("level low must not exceed level high")
        if not math.isfinite(float(self.weight)) or self.weight <= 0:
            raise ValueError("level weight must be positive and finite")


def collect_levels(
    h1_bars,
    swings,
    as_of_utc,
    price,
    atr_value,
    sessions_cfg,
    levels_cfg,
) -> list[Level]:
    """Collect prior-day/week, session, S/R-zone and round-number levels."""
    if isinstance(sessions_cfg, object) and hasattr(sessions_cfg, "sessions"):
        sessions_cfg = sessions_cfg.sessions
    if isinstance(levels_cfg, object) and hasattr(levels_cfg, "levels"):
        levels_cfg = levels_cfg.levels
    if not isinstance(sessions_cfg, Mapping):
        raise ValueError("sessions_cfg must be a session-name mapping")
    if not hasattr(levels_cfg, "sr_tol_atr") or not hasattr(levels_cfg, "sr_min_touches"):
        raise ValueError("levels_cfg must contain sr_tol_atr and sr_min_touches")

    levels: list[Level] = []
    h1_closed = (
        closed_bars_only(h1_bars, parse("H1"), int(as_of_utc))
        if h1_bars is not None
        else None
    )
    if h1_closed is not None and not h1_closed.empty:
        previous_day = previous_day_levels(h1_closed, int(as_of_utc))
        previous_week = previous_week_levels(h1_closed, int(as_of_utc))
        if previous_day is not None:
            levels.extend([
                Level("previous-day high", "prev_day", float(previous_day["high"]), float(previous_day["high"]), 1.0),
                Level("previous-day low", "prev_day", float(previous_day["low"]), float(previous_day["low"]), 1.0),
            ])
        if previous_week is not None:
            levels.extend([
                Level("previous-week high", "prev_week", float(previous_week["high"]), float(previous_week["high"]), 1.0),
                Level("previous-week low", "prev_week", float(previous_week["low"]), float(previous_week["low"]), 1.0),
            ])
        for name in sessions_cfg:
            if name in sessions_cfg:
                session = session_levels(h1_closed, int(as_of_utc), name, sessions_cfg)
                if session is not None:
                    levels.extend([
                        Level(f"{name} session high", "session", float(session["high"]), float(session["high"]), 0.6),
                        Level(f"{name} session low", "session", float(session["low"]), float(session["low"]), 0.6),
                    ])

    atr_number = float(atr_value)
    if (
        isinstance(swings, pd.DataFrame)
        and math.isfinite(atr_number)
        and atr_number >= 0
    ):
        zones = sr_zones(
            swings,
            atr_number,
            float(levels_cfg.sr_tol_atr),
            int(levels_cfg.sr_min_touches),
        )
        for zone in zones:
            levels.append(
                Level(
                    f"support/resistance zone {float(zone['low']):.2f}-{float(zone['high']):.2f}",
                    "sr_zone",
                    float(zone["low"]),
                    float(zone["high"]),
                    0.8,
                )
            )

    numeric_price = float(price)
    for round_level in round_levels(numeric_price, (10, 50, 100)):
        step = int(round_level["step"])
        below = float(round_level["below"])
        above = float(round_level["above"])
        levels.append(Level(f"{step}-unit round level below", "round", below, below, _ROUND_WEIGHTS[step]))
        levels.append(Level(f"{step}-unit round level above", "round", above, above, _ROUND_WEIGHTS[step]))
    return levels


class LevelsStrategy(Strategy):
    name = "levels"

    def min_bars(self, cfg: StrategiesSettings) -> int:
        return cfg.levels.atr_n + 5

    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        settings = ctx.strategies.levels
        needed = self.min_bars(ctx.strategies)
        closed = self.prepare(bars, tf, as_of_utc, needed)
        if closed is None:
            return self.insufficient_result(bars, tf, as_of_utc, needed)

        atr_value = float(atr(closed, settings.atr_n).iloc[-1])
        if not math.isfinite(atr_value):
            return invalid_result(self.name, tf, as_of_utc, "insufficient indicator data: ATR is undefined")
        last = closed.iloc[-1]
        open_price = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        close = float(last["close"])
        bar_range = high - low

        missing_context: list[str] = []
        h1_bars = ctx.h1_bars
        if h1_bars is None:
            missing_context.append("H1 context bars are unavailable")
        else:
            closed_h1 = self._closed_validated(h1_bars, parse("H1"), as_of_utc)
            if len(closed_h1) < 2:
                missing_context.append("H1 context is too short for derived levels")
            else:
                if previous_day_levels(closed_h1, as_of_utc) is None:
                    missing_context.append("previous-day levels are unavailable")
                if previous_week_levels(closed_h1, as_of_utc) is None:
                    missing_context.append("previous-week levels are unavailable")
                for name in ctx.sessions:
                    if session_levels(closed_h1, as_of_utc, name, ctx.sessions) is None:
                        missing_context.append(f"{name} session levels are unavailable")

        swing_history = closed.tail(settings.swing_lookback_bars)
        swings = swings_known_at(
            find_swings(swing_history, tf.seconds),
            as_of_utc,
        )
        collected = collect_levels(
            h1_bars,
            swings,
            as_of_utc,
            close,
            atr_value,
            ctx.sessions,
            settings,
        )
        levels = [
            (level.name, level.low, level.high, level.weight)
            for level in collected
        ]

        reasons: list[str] = []
        score = 0.0
        reacting_levels = 0
        proximity = settings.proximity_atr * atr_value
        if bar_range > 0:
            for name, zone_low, zone_high, weight in levels:
                bullish = (
                    zone_low - proximity <= low <= zone_high + proximity
                    and close > zone_high
                    and min(open_price, close) - low >= settings.wick_ratio * bar_range
                )
                bearish = (
                    zone_low - proximity <= high <= zone_high + proximity
                    and close < zone_low
                    and high - max(open_price, close) >= settings.wick_ratio * bar_range
                )
                if bullish:
                    score += weight
                    reacting_levels += 1
                    reasons.append(f"bullish rejection at {name} {zone_low:.2f}")
                elif bearish:
                    score -= weight
                    reacting_levels += 1
                    reasons.append(f"bearish rejection at {name} {zone_high:.2f}")

        if not reasons:
            reasons.append("no reaction at key levels")
        if missing_context:
            reasons.append("Missing H1-derived levels: " + "; ".join(missing_context) + ".")

        vote = min(1.0, max(-1.0, score))
        confidence = min(1.0, abs(score)) * min(1.0, reacting_levels / 2.0)
        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=int(last["time"]),
            vote=float(vote),
            confidence=float(confidence),
            reasons=tuple(reasons),
            metrics={
                "score": float(score),
                "atr": atr_value,
                "reacting_levels": float(reacting_levels),
                "levels_missing": bool(missing_context),
                "levels_checked": float(len(levels)),
            },
            valid=True,
        )
