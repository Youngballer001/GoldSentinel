"""momentum strategy. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Inputs | Normalize RSI, MACD histogram, and rate of change using configured scales. |
| Vote | Average the clipped components; agreement measures how many support its sign. |
| Extension | Reduce confidence when RSI reaches a configured overbought or oversold bound. |
"""

import math

import pandas as pd

from goldsentinel.data.timeframes import Timeframe
from goldsentinel.indicators.atr import atr
from goldsentinel.indicators.macd import macd
from goldsentinel.indicators.roc import roc
from goldsentinel.indicators.rsi import rsi
from goldsentinel.utils.config import StrategiesSettings

from .base import Strategy, StrategyContext, StrategyResult, invalid_result


def _clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def _scaled(value: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0 if value == 0 else math.copysign(1.0, value)
    return _clip(value / denominator, -1.0, 1.0)


class MomentumStrategy(Strategy):
    name = "momentum"

    def min_bars(self, cfg: StrategiesSettings) -> int:
        settings = cfg.momentum
        return settings.macd_slow + settings.macd_signal + settings.roc_n + 5

    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        settings = ctx.strategies.momentum
        needed = self.min_bars(ctx.strategies)
        closed = self.prepare(bars, tf, as_of_utc, needed)
        if closed is None:
            return self.insufficient_result(bars, tf, as_of_utc, needed)

        close = closed["close"]
        rsi_value = float(rsi(close, settings.rsi_n).iloc[-1])
        macd_hist = float(
            macd(close, settings.macd_fast, settings.macd_slow, settings.macd_signal)[
                "hist"
            ].iloc[-1]
        )
        atr_value = float(atr(closed, settings.atr_n).iloc[-1])
        roc_value = float(roc(close, settings.roc_n).iloc[-1])
        close_value = float(close.iloc[-1])
        if not all(
            math.isfinite(value)
            for value in (rsi_value, macd_hist, atr_value, roc_value, close_value)
        ):
            return invalid_result(self.name, tf, as_of_utc, "insufficient indicator data: momentum value is undefined")

        rsi_component = _clip(
            (rsi_value - 50.0) / settings.rsi_scale,
            -1.0,
            1.0,
        )
        macd_component = _scaled(macd_hist, atr_value * settings.macd_scale)
        roc_denominator = (
            (atr_value / close_value * 100.0)
            * math.sqrt(settings.roc_n)
            * settings.roc_scale
        )
        roc_component = _scaled(roc_value, roc_denominator)
        components = (rsi_component, macd_component, roc_component)
        vote = sum(components) / len(components)
        if vote == 0:
            agreement = 0.0
        else:
            direction = 1 if vote > 0 else -1
            agreement = sum(
                (1 if component > 0 else -1 if component < 0 else 0) == direction
                for component in components
            ) / len(components)
        overextended = rsi_value >= settings.overext_hi or rsi_value <= settings.overext_lo
        confidence = abs(vote) * agreement * (0.7 if overextended else 1.0)
        reasons = [
            f"RSI component {rsi_component:.2f}, MACD component {macd_component:.2f}, ROC component {roc_component:.2f}"
        ]
        if overextended:
            reasons.append("RSI overextended: momentum may fade")
        else:
            reasons.append(f"momentum components agree {agreement:.0%} with the vote")

        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=int(closed["time"].iloc[-1]),
            vote=float(vote),
            confidence=float(confidence),
            reasons=tuple(reasons),
            metrics={
                "rsi": rsi_value,
                "macd_hist": macd_hist,
                "atr": atr_value,
                "roc": roc_value,
                "rsi_component": float(rsi_component),
                "macd_component": float(macd_component),
                "roc_component": float(roc_component),
                "agreement": float(agreement),
                "overextended": bool(overextended),
            },
            valid=True,
        )
