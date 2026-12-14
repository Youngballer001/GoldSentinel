"""signal object with reasons and vetoes. Implemented in Phase 4.

| Rule | Behavior |
|---|---|
| Invariants | BUY/SELL have zero vetoes and complete, consistent trade levels. |
| Veto order | Vetoes are retained in the canonical Phase 4 safety order. |
| Rendering | Print scores, reasons, vetoes, UTC/display times and the safety banner. |

ANALYSIS ONLY: spread, news, position size and loss-limit filters arrive in Phase 5. A BUY/SELL here is a candidate, not yet safe to act on.
"""

from dataclasses import dataclass
import math
from numbers import Real

from goldsentinel.strategies.base import StrategyResult
from goldsentinel.utils.timeutils import utc_to_display


INVALID_DATA = "INVALID_DATA"
NO_DIRECTION = "NO_DIRECTION"
BIAS_CONTRADICTS = "BIAS_CONTRADICTS"
SETUP_OPPOSES = "SETUP_OPPOSES"
TRIGGER_OPPOSES = "TRIGGER_OPPOSES"
VOLATILITY = "VOLATILITY"
SESSION = "SESSION"
SCORE_LOW = "SCORE_LOW"
NO_STOP = "NO_STOP"
STOP_TOO_WIDE = "STOP_TOO_WIDE"
RR_LOW = "RR_LOW"
NO_ROOM = "NO_ROOM"

VETO_ORDER = (
    INVALID_DATA,
    NO_DIRECTION,
    BIAS_CONTRADICTS,
    SETUP_OPPOSES,
    TRIGGER_OPPOSES,
    VOLATILITY,
    SESSION,
    SCORE_LOW,
    NO_STOP,
    STOP_TOO_WIDE,
    RR_LOW,
    NO_ROOM,
)
VETO_RANK = {code: index for index, code in enumerate(VETO_ORDER)}

BANNER = (
    "ANALYSIS ONLY: spread, news, position size and loss-limit filters arrive "
    "in Phase 5. A BUY/SELL here is a candidate, not yet safe to act on."
)


@dataclass(frozen=True)
class Veto:
    code: str
    message: str


@dataclass(frozen=True)
class Signal:
    decision: str
    score: float
    confluence: float
    bias: float
    as_of_utc: int
    last_bar_time: int | None
    quote_bid: float
    quote_ask: float
    entry: float | None
    stop_loss: float | None
    take_profit: float | None
    risk_distance: float | None
    reward_distance: float | None
    rr: float | None
    tf_scores: dict[str, float]
    module_results: tuple[StrategyResult, ...]
    vetoes: tuple[Veto, ...]
    reasons: tuple[str, ...]
    stop_kind: str | None
    config_fingerprint: str

    def __post_init__(self) -> None:
        if self.decision not in {"BUY", "SELL", "NO_TRADE"}:
            raise ValueError("decision must be BUY, SELL, or NO_TRADE")
        if isinstance(self.as_of_utc, bool) or not isinstance(self.as_of_utc, int):
            raise ValueError("as_of_utc must be an integer")
        if self.last_bar_time is not None and (
            isinstance(self.last_bar_time, bool)
            or not isinstance(self.last_bar_time, int)
        ):
            raise ValueError("last_bar_time must be an integer or None")
        for name, value in (
            ("score", self.score),
            ("confluence", self.confluence),
            ("bias", self.bias),
            ("quote_bid", self.quote_bid),
            ("quote_ask", self.quote_ask),
        ):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= float(self.score) <= 100:
            raise ValueError("score must be between 0 and 100")
        if not -1 <= float(self.confluence) <= 1:
            raise ValueError("confluence must be between -1 and 1")
        if not -1 <= float(self.bias) <= 1:
            raise ValueError("bias must be between -1 and 1")
        if len(self.config_fingerprint) != 12:
            raise ValueError("config_fingerprint must contain 12 characters")
        if self.stop_kind not in {None, "structure", "atr"}:
            raise ValueError("stop_kind must be structure, atr, or None")
        if not isinstance(self.tf_scores, dict):
            raise TypeError("tf_scores must be a dict")
        if not isinstance(self.module_results, tuple):
            raise TypeError("module_results must be a tuple")
        if not isinstance(self.reasons, tuple):
            raise TypeError("reasons must be a tuple")

        sorted_vetoes = tuple(
            sorted(
                self.vetoes,
                key=lambda veto: (
                    VETO_RANK.get(veto.code, len(VETO_ORDER)),
                    veto.code,
                    veto.message,
                ),
            )
        )
        object.__setattr__(self, "vetoes", sorted_vetoes)
        if not isinstance(sorted_vetoes, tuple):
            raise TypeError("vetoes must be a tuple")

        trade_fields = (
            self.entry,
            self.stop_loss,
            self.take_profit,
            self.risk_distance,
            self.reward_distance,
            self.rr,
        )
        if self.decision in {"BUY", "SELL"}:
            if sorted_vetoes:
                raise ValueError("BUY/SELL requires zero vetoes")
            if self.stop_kind not in {"structure", "atr"}:
                raise ValueError("BUY/SELL requires a stop_kind")
            for name, value in zip(
                (
                    "entry",
                    "stop_loss",
                    "take_profit",
                    "risk_distance",
                    "reward_distance",
                    "rr",
                ),
                trade_fields,
            ):
                if value is None or isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(f"{name} must be set and finite")
                if not math.isfinite(float(value)):
                    raise ValueError(f"{name} must be set and finite")
            entry = float(self.entry)
            stop = float(self.stop_loss)
            target = float(self.take_profit)
            risk = float(self.risk_distance)
            reward = float(self.reward_distance)
            rr = float(self.rr)
            if risk <= 0 or reward <= 0 or rr <= 0:
                raise ValueError("risk, reward and rr must be positive")
            if self.decision == "BUY":
                if not stop < entry < target:
                    raise ValueError("BUY requires stop < entry < take_profit")
            else:
                if not target < entry < stop:
                    raise ValueError("SELL requires take_profit < entry < stop")
        else:
            if not sorted_vetoes:
                raise ValueError("NO_TRADE requires at least one veto")
            if any(value is not None for value in trade_fields) or self.stop_kind is not None:
                raise ValueError("NO_TRADE requires every trade field to be None")


def render(signal: Signal, display_tz: str) -> str:
    utc = utc_to_display(signal.as_of_utc, "UTC").isoformat()
    local = utc_to_display(signal.as_of_utc, display_tz).isoformat()
    rr = f"{signal.rr:.2f}" if signal.rr is not None else "n/a"
    lines = [
        f"ANALYSIS TIME: UTC={utc} | {display_tz}={local}",
        f"DECISION: {signal.decision}  Score: {signal.score:.0f}/100  R:R {rr}",
    ]
    if signal.decision in {"BUY", "SELL"}:
        lines.append(
            f"Entry={signal.entry:.3f}  Stop={signal.stop_loss:.3f} "
            f"Target={signal.take_profit:.3f}  Risk={signal.risk_distance:.3f} "
            f"Reward={signal.reward_distance:.3f}"
        )
    lines.append(
        "TF scores: "
        + ", ".join(
            f"{name}={value:+.3f}"
            for name, value in signal.tf_scores.items()
        )
    )
    lines.append("Reasons:")
    if signal.reasons:
        lines.extend(f"  - {reason}" for reason in signal.reasons)
    else:
        lines.append("  - none")
    lines.append("Vetoes:")
    if signal.vetoes:
        lines.extend(f"  - {veto.code}: {veto.message}" for veto in signal.vetoes)
    else:
        lines.append("  - none")
    lines.append(BANNER)
    return "\n".join(lines)
