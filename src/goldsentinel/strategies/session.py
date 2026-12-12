"""session/liquidity filter vote. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Allowed hours | Keep only currently active sessions named in strategy configuration. |
| Overlap | London/New York overlap raises confidence when both are allowed. |
| Veto | No active allowed session means no-trade veto. |
"""

import pandas as pd

from goldsentinel.data.timeframes import Timeframe
from goldsentinel.structure.sessions import active_sessions
from goldsentinel.utils.config import StrategiesSettings

from .base import Strategy, StrategyContext, StrategyResult


class SessionStrategy(Strategy):
    name = "session"

    def min_bars(self, cfg: StrategiesSettings) -> int:
        return 0

    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        self.prepare(bars, tf, as_of_utc, self.min_bars(ctx.strategies))
        active = active_sessions(as_of_utc, ctx.sessions)
        allowed_active = [
            name for name in active if name in ctx.strategies.session.allowed
        ]
        if {"london", "new_york"}.issubset(allowed_active):
            confidence = 1.0
        elif allowed_active:
            confidence = 0.7
        else:
            confidence = 0.0
        veto = not allowed_active
        reasons = (
            (f"Active sessions: {', '.join(active)}.",)
            if active
            else ("No active sessions.",)
        )
        veto_reason = "outside allowed sessions" if veto else None
        if veto:
            reasons += ("outside allowed sessions",)
        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=None,
            vote=0.0,
            confidence=confidence,
            reasons=reasons,
            metrics={
                "active_sessions": ", ".join(active),
                "allowed_active_count": float(len(allowed_active)),
                "london_new_york_overlap": bool(
                    {"london", "new_york"}.issubset(allowed_active)
                ),
            },
            valid=True,
            veto=veto,
            veto_reason=veto_reason,
        )
