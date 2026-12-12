"""volatility regime. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Percentile | Rank current ATR in the configured lookback using a mid-rank for ties. |
| Regime | Compare the percentile with configured low and high bounds. |
| Veto | High volatility is chaotic; low volatility is too quiet; NORMAL is non-vetoing. |
"""

import math

import numpy as np
import pandas as pd

from goldsentinel.data.timeframes import Timeframe
from goldsentinel.indicators.atr import atr
from goldsentinel.utils.config import StrategiesSettings

from .base import Strategy, StrategyContext, StrategyResult, invalid_result


class VolatilityStrategy(Strategy):
    name = "volatility"

    def min_bars(self, cfg: StrategiesSettings) -> int:
        settings = cfg.volatility
        return min(settings.lookback_bars, 100) + settings.atr_n

    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        settings = ctx.strategies.volatility
        needed = self.min_bars(ctx.strategies)
        closed = self.prepare(bars, tf, as_of_utc, needed)
        if closed is None:
            return self.insufficient_result(bars, tf, as_of_utc, needed)

        atr_values = atr(closed, settings.atr_n).dropna().tail(settings.lookback_bars)
        if atr_values.empty or not np.isfinite(atr_values.to_numpy(dtype="float64")).all():
            return invalid_result(self.name, tf, as_of_utc, "insufficient indicator data: ATR is undefined")
        current_atr = float(atr_values.iloc[-1])
        history = atr_values.to_numpy(dtype="float64")
        ties = np.isclose(history, current_atr, rtol=1e-9, atol=1e-12)
        lower_values = (history < current_atr) & ~ties
        atr_pct = 100.0 * (
            int(lower_values.sum()) + 0.5 * int(ties.sum())
        ) / len(history)
        if not math.isfinite(atr_pct):
            return invalid_result(self.name, tf, as_of_utc, "insufficient indicator data: ATR percentile is undefined")

        if atr_pct >= settings.high_pct:
            regime = "HIGH"
            veto = True
            veto_reason = "volatility too high/chaotic"
            confidence = 0.0
        elif atr_pct <= settings.low_pct:
            regime = "LOW"
            veto = True
            veto_reason = "market too quiet"
            confidence = 0.0
        else:
            regime = "NORMAL"
            veto = False
            veto_reason = None
            confidence = 1.0
        if veto:
            reason = veto_reason or "volatility regime veto"
        else:
            reason = f"ATR percentile {atr_pct:.1f}: {regime.lower()} volatility"
        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=int(closed["time"].iloc[-1]),
            vote=0.0,
            confidence=confidence,
            reasons=(reason,),
            metrics={
                "atr": current_atr,
                "atr_pct": float(atr_pct),
                "regime": regime,
            },
            valid=True,
            veto=veto,
            veto_reason=veto_reason,
        )
