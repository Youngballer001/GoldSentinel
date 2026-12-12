"""market structure, BOS/CHoCH. Implemented in Phase 3.

| Rule | Behavior |
|---|---|
| Swings | Use only confirmed pivots and compare the latest labelled highs and lows. |
| Breaks | Scan recent closed bars against swing levels known when each bar opened. |
| Vote | Combine structural state with the latest BOS/CHoCH direction. |
"""

import math

import pandas as pd

from goldsentinel.data.timeframes import Timeframe
from goldsentinel.indicators.atr import atr
from goldsentinel.structure.swings import find_swings, label_swings, swings_known_at
from goldsentinel.utils.config import StrategiesSettings

from .base import Strategy, StrategyContext, StrategyResult, invalid_result


def _clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


class StructureBreakStrategy(Strategy):
    name = "structure"

    def min_bars(self, cfg: StrategiesSettings) -> int:
        settings = cfg.structure
        return settings.atr_n + settings.left + settings.right + settings.min_swings

    def evaluate(
        self,
        bars: pd.DataFrame,
        tf: Timeframe,
        as_of_utc: int,
        ctx: StrategyContext,
    ) -> StrategyResult:
        settings = ctx.strategies.structure
        needed = self.min_bars(ctx.strategies)
        closed = self.prepare(bars, tf, as_of_utc, needed)
        if closed is None:
            return self.insufficient_result(bars, tf, as_of_utc, needed)

        known = swings_known_at(
            find_swings(closed, tf.seconds, settings.left, settings.right),
            as_of_utc,
        )
        labelled = label_swings(known)
        labelled_highs = labelled.loc[
            (labelled["kind"] == "high") & labelled["label"].notna()
        ]
        labelled_lows = labelled.loc[
            (labelled["kind"] == "low") & labelled["label"].notna()
        ]
        if (
            len(labelled_highs) < 2
            or len(labelled_lows) < 2
            or len(labelled) < settings.min_swings
        ):
            return invalid_result(
                self.name,
                tf,
                as_of_utc,
                (
                    "insufficient data: need 2 labelled highs, 2 labelled lows, "
                    f"and {settings.min_swings} confirmed swings; have "
                    f"{len(labelled_highs)} labelled highs, {len(labelled_lows)} "
                    f"labelled lows, and {len(labelled)} swings"
                ),
                {
                    "labelled_highs": float(len(labelled_highs)),
                    "labelled_lows": float(len(labelled_lows)),
                    "confirmed_swings": float(len(labelled)),
                },
            )

        last_high = labelled_highs.iloc[-1]
        last_low = labelled_lows.iloc[-1]
        high_label = str(last_high["label"])
        low_label = str(last_low["label"])
        if high_label == "HH" and low_label == "HL":
            state = 1.0
        elif high_label == "LH" and low_label == "LL":
            state = -1.0
        else:
            state = 0.0

        atr_value = float(atr(closed, settings.atr_n).iloc[-1])
        if not math.isfinite(atr_value):
            return invalid_result(
                self.name, tf, as_of_utc, "insufficient indicator data: ATR is undefined"
            )

        recent_start = max(0, len(closed) - settings.bos_recent_bars)
        latest_break: str | None = None
        latest_break_time: int | None = None
        for row in closed.iloc[recent_start:].itertuples(index=False):
            bar_time = int(row.time)
            known_by_open = known.loc[known["confirmed_close_time"] <= bar_time]
            highs = known_by_open.loc[known_by_open["kind"] == "high"]
            lows = known_by_open.loc[known_by_open["kind"] == "low"]
            up_break = (
                not highs.empty and float(row.close) > float(highs.iloc[-1]["price"])
            )
            down_break = (
                not lows.empty and float(row.close) < float(lows.iloc[-1]["price"])
            )
            if up_break or down_break:
                latest_break = "up" if up_break else "down"
                latest_break_time = bar_time

        if latest_break == "up":
            break_label = "BOS up" if state >= 0 else "CHoCH up"
            break_vote = 0.5
        elif latest_break == "down":
            break_label = "BOS down" if state <= 0 else "CHoCH down"
            break_vote = -0.5
        else:
            break_label = ""
            break_vote = 0.0

        vote = _clip(0.5 * state + break_vote, -1.0, 1.0)
        range_confirmed = (
            float(last_high["price"]) - float(last_low["price"]) >= 2.0 * atr_value
        )
        confidence = (
            0.4 * float(state != 0)
            + 0.4 * float(latest_break is not None)
            + 0.2 * float(range_confirmed)
        )
        reasons: list[str] = []
        if state > 0:
            reasons.append("Swing structure is HH/HL (bullish).")
        elif state < 0:
            reasons.append("Swing structure is LH/LL (bearish).")
        else:
            reasons.append("Swing structure has no aligned HH/HL or LH/LL state.")
        if break_label:
            reasons.append(f"{break_label} on bar {latest_break_time}.")
        else:
            reasons.append("No reference break in the recent closed-bar window.")

        return StrategyResult(
            name=self.name,
            timeframe=tf.name,
            as_of_utc=int(as_of_utc),
            bar_time=int(closed["time"].iloc[-1]),
            vote=float(vote),
            confidence=float(confidence),
            reasons=tuple(reasons),
            metrics={
                "state": state,
                "break": break_label,
                "atr": atr_value,
                "last_high": float(last_high["price"]),
                "last_low": float(last_low["price"]),
                "range_confirmed": bool(range_confirmed),
            },
            valid=True,
        )
