"""BUY/SELL/NO TRADE decision, entry, SL, TP. Implemented in Phase 4.

| Rule | Behavior |
|---|---|
| Evidence | Run all six strategy modules at five timeframes using one explicit as-of time. |
| Vetoes | Collect applicable vetoes in canonical safety order before trade levels. |
| Levels | Use Decimal point-grid arithmetic for structure stops, ATR stops and targets. |
| Safety | Spread, news, position sizing and loss limits are intentionally absent here. |

RR_LOW is not produced for a null target R-multiple after point-grid rounding: entry,
stop and 2.0R rewards are all calculated as Decimal values on the instrument point grid.
The offline ask is also grid-exact; binary quote arithmetic must not shorten the risk.

ANALYSIS ONLY: spread, news, position size and loss-limit filters arrive in Phase 5. A BUY/SELL here is a candidate, not yet safe to act on.
"""

import argparse
from bisect import bisect_right
from dataclasses import asdict
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, getcontext
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from goldsentinel.data.store import BarStore
from goldsentinel.data.timeframes import closed_bars_only, parse
from goldsentinel.indicators.atr import atr
from goldsentinel.strategies.base import StrategyContext, StrategyResult
from goldsentinel.strategies.levels import (
    Level,
    LevelsStrategy,
    collect_levels,
)
from goldsentinel.strategies.momentum import MomentumStrategy
from goldsentinel.strategies.session import SessionStrategy
from goldsentinel.strategies.structure_break import StructureBreakStrategy
from goldsentinel.strategies.trend import TrendStrategy
from goldsentinel.strategies.volatility import VolatilityStrategy
from goldsentinel.structure.swings import find_swings, swings_known_at
from goldsentinel.utils.config import RiskConfig, Settings, load_risk, load_settings
from goldsentinel.utils.timeutils import now_utc_epoch, utc_to_display
import goldsentinel.strategies.base as strategy_base_module

from .confluence import bias, confluence, score, tf_score
from .signal import (
    BANNER,
    BIAS_CONTRADICTS,
    INVALID_DATA,
    NO_DIRECTION,
    NO_ROOM,
    NO_STOP,
    RR_LOW,
    SCORE_LOW,
    SESSION,
    SETUP_OPPOSES,
    STOP_TOO_WIDE,
    TRIGGER_OPPOSES,
    VOLATILITY,
    Signal,
    Veto,
    VETO_ORDER,
    render,
)


_TIMEFRAMES = ("D1", "H4", "H1", "M15", "M5")
_DIRECTIONAL_NAMES = ("trend", "structure", "levels", "momentum")
_MODULES = (
    TrendStrategy(),
    StructureBreakStrategy(),
    LevelsStrategy(),
    MomentumStrategy(),
    VolatilityStrategy(),
    SessionStrategy(),
)
_SLICE_TIME_CACHE: dict[tuple[int, str], np.ndarray | None] = {}
_VALIDATION_CACHE: dict[
    tuple[str, int, float, str],
    object,
] = {}
_ORIGINAL_VALIDATE_BARS = strategy_base_module.validate_bars


def _frame_validation_key(
    frame: pd.DataFrame,
    tf,
    offset_hours: float,
) -> tuple[str, int, float, str]:
    digest = sha256()
    if frame is None:
        return (tf.name, 0, float(offset_hours), "")
    digest.update(str(len(frame)).encode("ascii"))
    for column in (
        "time",
        "open",
        "high",
        "low",
        "close",
        "tick_volume",
        "spread",
        "real_volume",
    ):
        if column not in frame:
            digest.update(f"|missing:{column}".encode("ascii"))
            continue
        try:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
                dtype="float64",
                na_value=np.nan,
            )
            digest.update(values.tobytes())
        except (TypeError, ValueError, OverflowError):
            digest.update(str(frame[column].tolist()).encode("utf-8"))
    return (
        tf.name,
        len(frame),
        float(offset_hours),
        digest.hexdigest(),
    )


def _cached_validate_bars(
    frame: pd.DataFrame,
    tf,
    offset_hours: float,
):
    key = _frame_validation_key(frame, tf, offset_hours)
    if key not in _VALIDATION_CACHE:
        _VALIDATION_CACHE[key] = _ORIGINAL_VALIDATE_BARS(
            frame,
            tf,
            float(offset_hours),
        )
    return _VALIDATION_CACHE[key]


getcontext().prec = 28


def _sign(value: float) -> int:
    if float(value) > 0:
        return 1
    if float(value) < 0:
        return -1
    return 0


def _sort_vetoes(vetoes) -> tuple[Veto, ...]:
    rank = {
        INVALID_DATA: 0,
        NO_DIRECTION: 1,
        BIAS_CONTRADICTS: 2,
        SETUP_OPPOSES: 3,
        TRIGGER_OPPOSES: 4,
        VOLATILITY: 5,
        SESSION: 6,
        SCORE_LOW: 7,
        NO_STOP: 8,
        STOP_TOO_WIDE: 9,
        RR_LOW: 10,
        NO_ROOM: 11,
    }
    return tuple(sorted(vetoes, key=lambda veto: (rank.get(veto.code, 12), veto.code, veto.message)))


def _config_fingerprint(settings: Settings, risk: RiskConfig) -> str:
    payload = {
        "strategies": asdict(settings.strategies),
        "engine": asdict(settings.engine),
        "instrument": asdict(settings.instrument),
        "risk.min_reward_risk": float(risk.min_reward_risk),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _invalid_result(
    tf_name: str,
    module_name: str,
    as_of_utc: int,
    error: BaseException,
) -> StrategyResult:
    return StrategyResult(
        name=module_name,
        timeframe=tf_name,
        as_of_utc=int(as_of_utc),
        bar_time=None,
        vote=0.0,
        confidence=0.0,
        reasons=(str(error),),
        metrics={},
        valid=False,
    )


def _run_modules(
    bars_by_tf: dict[str, pd.DataFrame | None],
    h1_bars: pd.DataFrame | None,
    as_of_utc: int,
    settings: Settings,
) -> tuple[dict[str, tuple[StrategyResult, ...]], list[tuple[str, str, str]]]:
    strategy_base_module.validate_bars = _cached_validate_bars
    context = StrategyContext(
        strategies=settings.strategies,
        sessions=settings.sessions,
        h1_bars=h1_bars,
    )
    collected: dict[str, tuple[StrategyResult, ...]] = {}
    failures: list[tuple[str, str, str]] = []
    for tf_name in _TIMEFRAMES:
        tf = parse(tf_name)
        bars = bars_by_tf.get(tf_name)
        if bars is None:
            bars = pd.DataFrame(
                columns=[
                    "time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "tick_volume",
                    "spread",
                    "real_volume",
                ]
            )
        results: list[StrategyResult] = []
        for module in _MODULES:
            try:
                result = module.evaluate(bars, tf, as_of_utc, context)
            except Exception as exc:
                result = _invalid_result(tf_name, module.name, as_of_utc, exc)
            results.append(result)
            if not result.valid:
                detail = result.reasons[0] if result.reasons else "invalid module result"
                failures.append((tf_name, module.name, detail))
        collected[tf_name] = tuple(results)
    return collected, failures


def _last_closed_m5(
    bars_by_tf: dict[str, pd.DataFrame | None],
    as_of_utc: int,
) -> int | None:
    bars = bars_by_tf.get("M5")
    if not isinstance(bars, pd.DataFrame) or bars.empty or "time" not in bars:
        return None
    try:
        closed = closed_bars_only(bars, parse("M5"), int(as_of_utc))
    except (KeyError, TypeError, ValueError):
        return None
    if closed.empty:
        return None
    times = pd.to_numeric(closed["time"], errors="coerce")
    if times.isna().any():
        return None
    return int(times.iloc[-1])


def _decimal_grid_floor(value: Decimal, point: Decimal) -> Decimal:
    units = (value / point).to_integral_value(rounding=ROUND_FLOOR)
    return units * point


def _decimal_grid_ceiling(value: Decimal, point: Decimal) -> Decimal:
    units = (value / point).to_integral_value(rounding=ROUND_CEILING)
    return units * point


def _rounded_trade_levels(
    direction_text: str,
    entry: Decimal,
    stop: Decimal,
    r_multiple: Decimal,
    point: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    if direction_text == "BUY":
        risk = entry - stop
        target = _decimal_grid_floor(
            entry + r_multiple * risk,
            point,
        )
        reward = target - entry
    else:
        risk = stop - entry
        target = _decimal_grid_ceiling(
            entry - r_multiple * risk,
            point,
        )
        reward = entry - target
    if risk <= 0:
        return target, risk, reward, Decimal("0")
    rr = reward / risk
    return target, risk, reward, rr


def _supporting_reasons(
    module_results: dict[str, tuple[StrategyResult, ...]],
    tf_scores: dict[str, float],
    tf_weights: dict[str, float],
    module_weights: dict[str, float],
    direction_value: int,
) -> tuple[str, ...]:
    supporters: list[tuple[float, str]] = []
    for tf_name in _TIMEFRAMES:
        by_name = {result.name: result for result in module_results[tf_name]}
        for name in _DIRECTIONAL_NAMES:
            result = by_name[name]
            if _sign(result.vote) == direction_value:
                contribution = (
                    float(tf_weights[tf_name])
                    * float(module_weights[name])
                    * abs(float(result.vote) * float(result.confidence))
                )
                reason = result.reasons[0] if result.reasons else "supporting result"
                supporters.append(
                    (contribution, f"{tf_name} {name}: {reason}")
                )
    supporters.sort(key=lambda item: (-item[0], item[1]))
    return tuple(text for _, text in supporters[:5])


def _no_trade(
    *,
    as_of_utc: int,
    last_bar_time: int | None,
    quote_bid: float,
    quote_ask: float,
    score_value: float,
    confluence_value: float,
    bias_value: float,
    tf_scores: dict[str, float],
    module_results: tuple[StrategyResult, ...],
    vetoes: tuple[Veto, ...],
    fingerprint: str,
) -> Signal:
    return Signal(
        decision="NO_TRADE",
        score=float(score_value),
        confluence=float(confluence_value),
        bias=float(bias_value),
        as_of_utc=int(as_of_utc),
        last_bar_time=last_bar_time,
        quote_bid=float(quote_bid),
        quote_ask=float(quote_ask),
        entry=None,
        stop_loss=None,
        take_profit=None,
        risk_distance=None,
        reward_distance=None,
        rr=None,
        tf_scores=tf_scores,
        module_results=module_results,
        vetoes=_sort_vetoes(vetoes),
        reasons=("No trade: " + "; ".join(veto.message for veto in vetoes),),
        stop_kind=None,
        config_fingerprint=fingerprint,
    )


def decide(
    bars_by_tf: dict[str, pd.DataFrame | None],
    h1_bars: pd.DataFrame | None,
    quote: tuple[float, float],
    as_of_utc: int,
    settings: Settings,
    risk: RiskConfig,
) -> Signal:
    bid = float(quote[0])
    ask = float(quote[1])
    fingerprint = _config_fingerprint(settings, risk)
    last_m5 = _last_closed_m5(bars_by_tf, as_of_utc)
    module_results: tuple[StrategyResult, ...] = tuple()
    zero_scores = {name: 0.0 for name in _TIMEFRAMES}

    if (
        not math.isfinite(bid)
        or not math.isfinite(ask)
        or bid <= 0
        or ask < bid
    ):
        veto = Veto(INVALID_DATA, "bad quote: bid must be positive and ask >= bid")
        return _no_trade(
            as_of_utc=as_of_utc,
            last_bar_time=last_m5,
            quote_bid=bid if math.isfinite(bid) else 0.0,
            quote_ask=ask if math.isfinite(ask) else 0.0,
            score_value=0.0,
            confluence_value=0.0,
            bias_value=0.0,
            tf_scores=zero_scores,
            module_results=module_results,
            vetoes=(veto,),
            fingerprint=fingerprint,
        )

    modules_by_tf, failures = _run_modules(
        bars_by_tf,
        h1_bars,
        as_of_utc,
        settings,
    )
    module_results = tuple(
        result
        for tf_name in _TIMEFRAMES
        for result in modules_by_tf[tf_name]
    )
    if failures:
        details = "; ".join(
            f"{tf_name}/{module_name}: {detail}"
            for tf_name, module_name, detail in failures
        )
        veto = Veto(INVALID_DATA, details)
        return _no_trade(
            as_of_utc=as_of_utc,
            last_bar_time=last_m5,
            quote_bid=bid,
            quote_ask=ask,
            score_value=0.0,
            confluence_value=0.0,
            bias_value=0.0,
            tf_scores=zero_scores,
            module_results=module_results,
            vetoes=(veto,),
            fingerprint=fingerprint,
        )

    tf_scores = {
        tf_name: tf_score(
            modules_by_tf[tf_name],
            settings.engine.module_weights,
        )
        for tf_name in _TIMEFRAMES
    }
    confluence_value = confluence(
        tf_scores,
        settings.engine.tf_weights,
    )
    bias_value = bias(tf_scores, settings.engine.bias_weights)
    direction_value = _sign(confluence_value)
    score_value = score(confluence_value)

    vetoes: list[Veto] = []
    if direction_value == 0:
        vetoes.append(Veto(NO_DIRECTION, "confluence is exactly neutral"))
    if (
        _sign(bias_value) == -direction_value
        and direction_value != 0
        and abs(bias_value) >= settings.engine.bias_neutral
    ):
        vetoes.append(
            Veto(
                BIAS_CONTRADICTS,
                f"D1/H4 bias {bias_value:+.3f} opposes direction",
            )
        )
    if (
        _sign(tf_scores["M15"]) == -direction_value
        and direction_value != 0
        and abs(tf_scores["M15"]) >= settings.engine.setup_neutral
    ):
        vetoes.append(
            Veto(
                SETUP_OPPOSES,
                f"M15 score {tf_scores['M15']:+.3f} opposes direction",
            )
        )
    if (
        _sign(tf_scores["M5"]) == -direction_value
        and direction_value != 0
        and abs(tf_scores["M5"]) >= settings.engine.setup_neutral
    ):
        vetoes.append(
            Veto(
                TRIGGER_OPPOSES,
                f"M5 score {tf_scores['M5']:+.3f} opposes direction",
            )
        )
    for tf_name in settings.engine.veto_volatility_timeframes:
        result = next(
            result
            for result in modules_by_tf[tf_name]
            if result.name == "volatility"
        )
        if result.veto:
            vetoes.append(
                Veto(
                    VOLATILITY,
                    f"{tf_name}: {result.veto_reason or 'volatility veto'}",
                )
            )
    m5_session = next(
        result
        for result in modules_by_tf["M5"]
        if result.name == "session"
    )
    if m5_session.veto:
        vetoes.append(
            Veto(
                SESSION,
                m5_session.veto_reason or "outside allowed sessions",
            )
        )
    if score_value < settings.engine.min_score:
        vetoes.append(
            Veto(
                SCORE_LOW,
                f"score {score_value:.1f} is below {settings.engine.min_score:.1f}",
            )
        )

    entry_decimal: Decimal | None = None
    stop_decimal: Decimal | None = None
    target_decimal: Decimal | None = None
    risk_decimal: Decimal | None = None
    reward_decimal: Decimal | None = None
    rr_decimal: Decimal | None = None
    stop_kind: str | None = None

    if not vetoes:
        direction_text = "BUY" if direction_value > 0 else "SELL"
        entry_decimal = Decimal(str(ask if direction_text == "BUY" else bid))
        point = Decimal(str(settings.instrument.point))
        stop_settings = settings.engine.stop
        stop_tf = parse(stop_settings.timeframe)
        stop_bars = bars_by_tf.get(stop_settings.timeframe)
        if stop_bars is None:
            vetoes.append(
                Veto(NO_STOP, f"{stop_settings.timeframe} bars are unavailable")
            )
        else:
            closed_stop = closed_bars_only(
                stop_bars,
                stop_tf,
                int(as_of_utc),
            )
            atr_series = atr(closed_stop, stop_settings.atr_n)
            atr_value = (
                float(atr_series.iloc[-1])
                if not atr_series.empty
                else float("nan")
            )
            if not math.isfinite(atr_value) or atr_value <= 0:
                vetoes.append(Veto(NO_STOP, "ATR is invalid or unavailable"))
            else:
                atr_decimal = Decimal(str(atr_value))
                if direction_text == "BUY":
                    swings = find_swings(
                        closed_stop,
                        stop_tf.seconds,
                        stop_settings.swing_left,
                        stop_settings.swing_right,
                    )
                    known = swings_known_at(swings, int(as_of_utc))
                    candidates = known.loc[
                        (known["kind"] == "low")
                        & (
                            pd.to_numeric(known["price"], errors="coerce")
                            < float(entry_decimal)
                        )
                    ].copy()
                    candidate_stop: Decimal | None = None
                    if not candidates.empty:
                        if "pivot_time" in candidates:
                            candidates = candidates.sort_values(
                                ["pivot_time", "confirmed_close_time"],
                                kind="stable",
                            )
                        candidate = candidates.iloc[-1]
                        candidate_low = Decimal(str(float(candidate["price"])))
                        candidate_stop = (
                            candidate_low
                            - Decimal(str(stop_settings.buffer_atr)) * atr_decimal
                        )
                        distance = entry_decimal - candidate_stop
                        if distance > Decimal(str(stop_settings.max_atr)) * atr_decimal:
                            vetoes.append(
                                Veto(
                                    STOP_TOO_WIDE,
                                    "structure stop exceeds max ATR risk",
                                )
                            )
                        elif distance >= Decimal(str(stop_settings.min_atr)) * atr_decimal:
                            stop_decimal = candidate_stop
                            stop_kind = "structure"
                    if stop_decimal is None and not any(
                        veto.code == STOP_TOO_WIDE for veto in vetoes
                    ):
                        stop_decimal = (
                            entry_decimal
                            - Decimal(str(stop_settings.atr_mult)) * atr_decimal
                        )
                        stop_kind = "atr"
                else:
                    swings = find_swings(
                        closed_stop,
                        stop_tf.seconds,
                        stop_settings.swing_left,
                        stop_settings.swing_right,
                    )
                    known = swings_known_at(swings, int(as_of_utc))
                    candidates = known.loc[
                        (known["kind"] == "high")
                        & (
                            pd.to_numeric(known["price"], errors="coerce")
                            > float(entry_decimal)
                        )
                    ].copy()
                    candidate_stop = None
                    if not candidates.empty:
                        if "pivot_time" in candidates:
                            candidates = candidates.sort_values(
                                ["pivot_time", "confirmed_close_time"],
                                kind="stable",
                            )
                        candidate = candidates.iloc[-1]
                        candidate_high = Decimal(str(float(candidate["price"])))
                        candidate_stop = (
                            candidate_high
                            + Decimal(str(stop_settings.buffer_atr)) * atr_decimal
                        )
                        distance = candidate_stop - entry_decimal
                        if distance > Decimal(str(stop_settings.max_atr)) * atr_decimal:
                            vetoes.append(
                                Veto(
                                    STOP_TOO_WIDE,
                                    "structure stop exceeds max ATR risk",
                                )
                            )
                        elif distance >= Decimal(str(stop_settings.min_atr)) * atr_decimal:
                            stop_decimal = candidate_stop
                            stop_kind = "structure"
                    if stop_decimal is None and not any(
                        veto.code == STOP_TOO_WIDE for veto in vetoes
                    ):
                        stop_decimal = (
                            entry_decimal
                            + Decimal(str(stop_settings.atr_mult)) * atr_decimal
                        )
                        stop_kind = "atr"

                if stop_decimal is not None:
                    if direction_text == "BUY":
                        stop_decimal = _decimal_grid_floor(stop_decimal, point)
                        risk_decimal = entry_decimal - stop_decimal
                    else:
                        stop_decimal = _decimal_grid_ceiling(stop_decimal, point)
                        risk_decimal = stop_decimal - entry_decimal
                    if risk_decimal <= 0:
                        vetoes.append(
                            Veto(NO_STOP, "rounded stop distance is not positive")
                        )
                        stop_decimal = None
                        risk_decimal = None
                        stop_kind = None

                if not vetoes and stop_decimal is not None and risk_decimal is not None:
                    r_multiple = (
                        Decimal(str(settings.engine.target.r_multiple))
                        if settings.engine.target.r_multiple is not None
                        else Decimal(str(risk.min_reward_risk))
                    )
                    target_decimal, risk_decimal, reward_decimal, rr_decimal = (
                        _rounded_trade_levels(
                            direction_text,
                            entry_decimal,
                            stop_decimal,
                            r_multiple,
                            point,
                        )
                    )
                    if reward_decimal <= 0:
                        vetoes.append(
                            Veto(RR_LOW, "rounded target does not provide positive reward")
                        )
                    else:
                        minimum_rr = Decimal(str(risk.min_reward_risk))
                        if rr_decimal < minimum_rr - Decimal("0.000000001"):
                            vetoes.append(
                                Veto(
                                    RR_LOW,
                                    f"rounded R:R {rr_decimal:.3f} is below {minimum_rr:.3f}",
                                )
                            )

                if not vetoes and target_decimal is not None:
                    m15_bars = bars_by_tf.get("M15")
                    m15_swings = pd.DataFrame(
                        columns=["pivot_time", "confirmed_close_time", "kind", "price"]
                    )
                    m15_atr = float("nan")
                    if isinstance(m15_bars, pd.DataFrame) and not m15_bars.empty:
                        closed_m15 = closed_bars_only(
                            m15_bars,
                            parse("M15"),
                            int(as_of_utc),
                        )
                        m15_swings = swings_known_at(
                            find_swings(
                                closed_m15,
                                parse("M15").seconds,
                                settings.strategies.structure.left,
                                settings.strategies.structure.right,
                            ),
                            int(as_of_utc),
                        )
                        m15_series = atr(
                            closed_m15,
                            settings.strategies.levels.atr_n,
                        )
                        if not m15_series.empty:
                            m15_atr = float(m15_series.iloc[-1])
                    levels = collect_levels(
                        h1_bars,
                        m15_swings,
                        int(as_of_utc),
                        float(entry_decimal),
                        m15_atr,
                        settings.sessions,
                        settings.strategies.levels,
                    )
                    closest: tuple[Level, Decimal] | None = None
                    for level in levels:
                        if isinstance(level, Level):
                            level_name = level.name
                            level_low = level.low
                            level_high = level.high
                            level_weight = level.weight
                        elif isinstance(level, dict):
                            level_name = str(level["name"])
                            level_low = float(level["low"])
                            level_high = float(level["high"])
                            level_weight = float(level["weight"])
                        else:
                            level_name = str(level[0])
                            level_low = float(level[1])
                            level_high = float(level[2])
                            level_weight = float(level[3])
                        if level_weight < settings.engine.target.clearance_min_weight:
                            continue
                        if direction_text == "BUY" and level_low > float(entry_decimal):
                            gap = Decimal(str(level_low)) - entry_decimal
                            if closest is None or gap < closest[1]:
                                closest = ((level_name, level_low, level_high, level_weight), gap)
                        elif direction_text == "SELL" and level_high < float(entry_decimal):
                            gap = entry_decimal - Decimal(str(level_high))
                            if closest is None or gap < closest[1]:
                                closest = ((level_name, level_low, level_high, level_weight), gap)
                    if closest is not None:
                        level, gap = closest
                        level_name = level[0] if not isinstance(level, Level) else level.name
                        clearance = (
                            Decimal(str(settings.engine.target.clearance_r))
                            * risk_decimal
                        )
                        if gap < clearance:
                            gap_r = gap / risk_decimal
                            vetoes.append(
                                Veto(
                                    NO_ROOM,
                                    f"{level_name} is only {gap_r:.2f}R beyond entry",
                                )
                            )

    if vetoes:
        vetoes = _sort_vetoes(vetoes)
        return _no_trade(
            as_of_utc=as_of_utc,
            last_bar_time=last_m5,
            quote_bid=bid,
            quote_ask=ask,
            score_value=score_value,
            confluence_value=confluence_value,
            bias_value=bias_value,
            tf_scores=tf_scores,
            module_results=module_results,
            vetoes=vetoes,
            fingerprint=fingerprint,
        )

    decision_text = "BUY" if direction_value > 0 else "SELL"
    reasons = _supporting_reasons(
        modules_by_tf,
        tf_scores,
        settings.engine.tf_weights,
        settings.engine.module_weights,
        direction_value,
    )
    return Signal(
        decision=decision_text,
        score=float(score_value),
        confluence=float(confluence_value),
        bias=float(bias_value),
        as_of_utc=int(as_of_utc),
        last_bar_time=last_m5,
        quote_bid=bid,
        quote_ask=ask,
        entry=float(entry_decimal),
        stop_loss=float(stop_decimal),
        take_profit=float(target_decimal),
        risk_distance=float(risk_decimal),
        reward_distance=float(reward_decimal),
        rr=float(rr_decimal),
        tf_scores=tf_scores,
        module_results=module_results,
        vetoes=tuple(),
        reasons=reasons,
        stop_kind=stop_kind,
        config_fingerprint=fingerprint,
    )


def _parse_iso(value: str) -> int:
    from datetime import datetime, timezone

    try:
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "timestamps must be ISO-8601 with an optional timezone"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp())


def _database_path(configured: str) -> Path:
    path = Path(configured)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[3] / path
    return path


def _slice_closed(
    bars: pd.DataFrame,
    tf_name: str,
    as_of_utc: int,
    limit: int | None = None,
) -> pd.DataFrame:
    if bars is None or bars.empty or "time" not in bars:
        return pd.DataFrame()
    cache_key = (id(bars), tf_name)
    global _SLICE_TIME_CACHE
    try:
        values = _SLICE_TIME_CACHE[cache_key]
    except KeyError:
        times = pd.to_numeric(bars["time"], errors="coerce")
        if times.isna().any():
            _SLICE_TIME_CACHE[cache_key] = None
            values = None
        else:
            values = times.to_numpy(dtype="int64")
            _SLICE_TIME_CACHE[cache_key] = values
    if values is None:
        return pd.DataFrame()
    tf = parse(tf_name)
    index = bisect_right(values, int(as_of_utc) - tf.seconds)
    if index <= 0:
        return pd.DataFrame()
    selected = bars.iloc[:index]
    if limit is not None:
        selected = selected.tail(limit)
    return selected.reset_index(drop=True)


def _main_quote(
    m5_closed: pd.DataFrame,
    point: float,
) -> tuple[float, float]:
    if m5_closed.empty:
        return 0.0, 0.0
    bid_decimal = Decimal(str(float(m5_closed["close"].iloc[-1])))
    spread_points = (
        Decimal(str(int(m5_closed["spread"].iloc[-1])))
        if "spread" in m5_closed
        else Decimal("0")
    )
    point_decimal = Decimal(str(point))
    ask_decimal = bid_decimal + spread_points * point_decimal
    return float(bid_decimal), float(ask_decimal)


def load_offline_signal(
    as_of_utc: int,
    symbol: str | None = None,
    settings: Settings | None = None,
    risk: RiskConfig | None = None,
) -> Signal:
    """Load stored closed bars and produce the ordinary offline candidate signal."""
    settings = settings or load_settings()
    risk = risk or load_risk()
    symbol = symbol or settings.symbol
    db_path = _database_path(settings.data.db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f"bar store does not exist: {db_path}")
    with BarStore(db_path) as store:
        stored = {
            tf_name: store.load_bars(
                symbol,
                parse(tf_name),
                end_utc=as_of_utc,
                newest=False,
            )
            for tf_name in _TIMEFRAMES
        }
        h1_context = store.load_bars(
            symbol,
            parse("H1"),
            end_utc=as_of_utc,
            newest=False,
        )
    bars_by_tf = {
        tf_name: _slice_closed(
            stored[tf_name],
            tf_name,
            as_of_utc,
            2500 if tf_name == "H1" else 1500,
        )
        for tf_name in _TIMEFRAMES
    }
    h1_bars = _slice_closed(h1_context, "H1", as_of_utc, 2500)
    quote = _main_quote(bars_by_tf["M5"], settings.instrument.point)
    return decide(bars_by_tf, h1_bars, quote, as_of_utc, settings, risk)


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    risk = load_risk()
    parser = argparse.ArgumentParser(
        description="Offline Phase 4 GoldSentinel confluence and decision engine"
    )
    parser.add_argument("--as-of", type=_parse_iso)
    parser.add_argument("--symbol", default=settings.symbol)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--from", dest="scan_from", type=_parse_iso)
    parser.add_argument("--to", dest="scan_to", type=_parse_iso)
    parser.add_argument("--step-minutes", type=int, default=15)
    args = parser.parse_args(argv)

    print(BANNER)
    if args.scan:
        if args.scan_from is None or args.scan_to is None:
            parser.error("--scan requires --from and --to")
        if args.step_minutes < 1:
            parser.error("--step-minutes must be >= 1")
        if args.scan_from > args.scan_to:
            parser.error("--from must be before or equal to --to")

    as_of = args.as_of if args.as_of is not None else now_utc_epoch()
    db_path = _database_path(settings.data.db_path)
    if not db_path.is_file():
        print(f"ERROR: bar store does not exist: {db_path}")
        return 1

    if not args.scan:
        signal = load_offline_signal(as_of, args.symbol, settings, risk)
        print(render(signal, settings.display_timezone))
        return 0

    with BarStore(db_path) as store:
        stored = {}
        for tf_name in _TIMEFRAMES:
            stored[tf_name] = store.load_bars(
                args.symbol,
                parse(tf_name),
                end_utc=args.scan_to,
                newest=False,
            )
        h1_context = store.load_bars(
            args.symbol,
            parse("H1"),
            end_utc=args.scan_to,
            newest=False,
        )

    step_seconds = args.step_minutes * 60
    counts = {"BUY": 0, "SELL": 0, "NO_TRADE": 0}
    veto_histogram: dict[str, int] = {}
    step_scores: list[float] = []
    risk_distances: list[float] = []
    rr_values: list[float] = []
    structure_stops = 0
    atr_stops = 0
    trade_signals: list[Signal] = []
    m15_nonzero = {
        "trend": 0,
        "structure": 0,
        "levels": 0,
        "momentum": 0,
        "volatility": 0,
        "session": 0,
    }
    steps_run = 0
    skipped = 0

    cursor = args.scan_from
    while cursor <= args.scan_to:
        bars_by_tf = {
            tf_name: _slice_closed(
                stored[tf_name],
                tf_name,
                cursor,
                2500 if tf_name == "H1" else 1500,
            )
            for tf_name in _TIMEFRAMES
        }
        h1_bars = _slice_closed(h1_context, "H1", cursor, 2500)
        m5_closed = bars_by_tf["M5"]
        if m5_closed.empty:
            skipped += 1
        else:
            last_closed = int(m5_closed["time"].iloc[-1])
            if cursor - last_closed > 30 * 60:
                skipped += 1
            else:
                quote = _main_quote(m5_closed, settings.instrument.point)
                signal = decide(
                    bars_by_tf,
                    h1_bars,
                    quote,
                    cursor,
                    settings,
                    risk,
                )
                steps_run += 1
                counts[signal.decision] += 1
                for veto in set(signal.vetoes):
                    veto_histogram[veto.code] = veto_histogram.get(veto.code, 0) + 1
                if signal.confluence != 0:
                    step_scores.append(signal.score)
                if signal.decision in {"BUY", "SELL"}:
                    if signal.risk_distance is not None:
                        risk_distances.append(signal.risk_distance)
                    if signal.rr is not None:
                        rr_values.append(signal.rr)
                    if signal.stop_kind == "structure":
                        structure_stops += 1
                    elif signal.stop_kind == "atr":
                        atr_stops += 1
                    if len(trade_signals) < 5:
                        trade_signals.append(signal)
                m15_results = tuple(
                    result
                    for result in signal.module_results
                    if result.timeframe == "M15"
                )
                for result in m15_results:
                    if result.valid and result.vote != 0:
                        m15_nonzero[result.name] += 1
        cursor += step_seconds

    def percentile(values: list[float], percentile_value: float) -> float:
        if not values:
            return float("nan")
        array = np.asarray(sorted(values), dtype="float64")
        index = (len(array) - 1) * percentile_value
        lower = int(math.floor(index))
        upper = int(math.ceil(index))
        if lower == upper:
            return float(array[lower])
        return float(
            array[lower]
            + (array[upper] - array[lower]) * (index - lower)
        )

    def median(values: list[float]) -> float:
        if not values:
            return float("nan")
        if not values:
            return float("nan")
        return float(np.median(np.asarray(sorted(values), dtype="float64")))

    trade_count = counts["BUY"] + counts["SELL"]
    print(
        f"SCAN: steps run={steps_run} skipped={skipped} "
        f"BUY={counts['BUY']} SELL={counts['SELL']} NO_TRADE={counts['NO_TRADE']}"
    )
    print(
        "VETOES: "
        + ", ".join(
            f"{code}={veto_histogram.get(code, 0)}"
            for code in VETO_ORDER
        )
    )
    print(
        "SCORE: "
        f"p50={percentile(step_scores, 0.50):.1f} "
        f"p90={percentile(step_scores, 0.90):.1f} "
        f"p99={percentile(step_scores, 0.99):.1f} "
        f"max={percentile(step_scores, 1.00):.1f}"
    )
    structure_share = (
        structure_stops / trade_count
        if trade_count
        else 0.0
    )
    print(
        "TRADES: "
        f"median risk_distance={median(risk_distances):.3f} "
        f"median rr={median(rr_values):.2f} "
        f"structure={structure_share:.1%}"
    )
    print(
        "M15 NON-ZERO VOTES: "
        + ", ".join(
            f"{name}={count}"
            for name, count in m15_nonzero.items()
        )
    )
    print("EXAMPLES:")
    if not trade_signals:
        print("  none")
    else:
        for signal in trade_signals:
            utc = utc_to_display(signal.as_of_utc, "UTC").isoformat()
            print(
                f"  {utc} {signal.decision} score={signal.score:.1f} "
                f"entry={signal.entry:.3f} stop={signal.stop_loss:.3f} "
                f"target={signal.take_profit:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
