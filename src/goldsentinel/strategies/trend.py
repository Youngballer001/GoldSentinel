"""trend strategy. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Alignment | Compare close and configured fast, middle, and slow EMAs. |
| Trend strength | Scale the alignment vote and confidence by configured ADX bounds. |
| Direction check | Halve both outputs when directional indicators disagree with alignment. |
"""

import math

import pandas as pd

from goldsentinel.data.timeframes import Timeframe
from goldsentinel.indicators.adx import adx
from goldsentinel.indicators.ema import ema
from goldsentinel.utils.config import StrategiesSettings

from .base import Strategy, StrategyContext, StrategyResult, invalid_result


class TrendStrategy(Strategy):
    name = "trend"

    def min_bars(self, cfg: StrategiesSettings) -> int:
        settings = cfg.trend
        return settings.ema_slow + 2 * settings.adx_n + 5

    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        settings = ctx.strategies.trend
        needed = self.min_bars(ctx.strategies)
        closed = self.prepare(bars, tf, as_of_utc, needed)
        if closed is None:
            return self.insufficient_result(bars, tf, as_of_utc, needed)

        close = closed["close"]
        fast = ema(close, settings.ema_fast).iloc[-1]
        middle = ema(close, settings.ema_mid).iloc[-1]
        slow = ema(close, settings.ema_slow).iloc[-1]
        adx_values = adx(closed, settings.adx_n).iloc[-1]
        adx_value = float(adx_values["adx"])
        plus_di = float(adx_values["plus_di"])
        minus_di = float(adx_values["minus_di"])
        if not all(math.isfinite(float(value)) for value in (fast, middle, slow, adx_value, plus_di, minus_di)):
            return invalid_result(self.name, tf, as_of_utc, "insufficient indicator data: ADX is undefined")

        price = float(close.iloc[-1])
        fast_value, mid_value, slow_value = float(fast), float(middle), float(slow)
        bull = int(price > fast_value) + int(fast_value > mid_value) + int(mid_value > slow_value)
        bear = int(price < fast_value) + int(fast_value < mid_value) + int(mid_value < slow_value)
        align = (bull - bear) / 3.0
        strength = min(1.0, max(0.0, (adx_value - settings.adx_lo) / (settings.adx_hi - settings.adx_lo)))
        vote = align * (0.25 + 0.75 * strength)
        confidence = abs(align) * (0.3 + 0.7 * strength)
        reasons: list[str] = []
        if bull == 3:
            reasons.append(
                f"close above EMA{settings.ema_fast} > EMA{settings.ema_mid} > EMA{settings.ema_slow}"
            )
        elif bear == 3:
            reasons.append(
                f"close below EMA{settings.ema_fast} < EMA{settings.ema_mid} < EMA{settings.ema_slow}"
            )
        elif align > 0:
            reasons.append(f"bullish EMA alignment ({bull} of 3 conditions)")
        elif align < 0:
            reasons.append(f"bearish EMA alignment ({bear} of 3 conditions)")
        else:
            reasons.append("EMAs are not directionally aligned")

        if adx_value < settings.adx_lo:
            adx_description = "weak trend"
        elif adx_value < settings.adx_hi:
            adx_description = "moderate trend"
        else:
            adx_description = "strong trend"
        reasons.append(f"ADX {adx_value:.1f}: {adx_description}")
        di_difference = plus_di - minus_di
        di_direction = 1 if di_difference > 0 else -1 if di_difference < 0 else 0
        align_direction = 1 if align > 0 else -1 if align < 0 else 0
        if align_direction != 0 and di_direction != align_direction:
            vote *= 0.5
            confidence *= 0.5
            reasons.append("directional indicators disagree with EMA alignment; vote and confidence halved")

        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=int(closed["time"].iloc[-1]),
            vote=float(vote),
            confidence=float(confidence),
            reasons=tuple(reasons),
            metrics={
                "ema_fast": fast_value,
                "ema_mid": mid_value,
                "ema_slow": slow_value,
                "adx": adx_value,
                "plus_di": plus_di,
                "minus_di": minus_di,
                "align": float(align),
            },
            valid=True,
        )
