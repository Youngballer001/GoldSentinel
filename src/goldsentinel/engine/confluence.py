"""multi-timeframe weighted confluence. Implemented in Phase 4.

| Rule | Behavior |
|---|---|
| TF score | Weight directional module vote-confidence contributions. |
| Confluence | Weight the five timeframe scores by configured TF weights. |
| Bias | Use only D1 and H4 with configured bias weights. |
| Safety | Invalid module results raise ValueError before an engine decision is formed. |

ANALYSIS ONLY: spread, news, position size and loss-limit filters arrive in Phase 5. A BUY/SELL here is a candidate, not yet safe to act on.
"""

from typing import Mapping

from goldsentinel.strategies.base import StrategyResult


DIRECTIONAL = ("trend", "structure", "levels", "momentum")
_DIRECTIONAL_MODULES = DIRECTIONAL


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def tf_score(
    results_for_tf: tuple[StrategyResult, ...],
    module_weights: Mapping[str, float],
) -> float:
    by_name = {result.name: result for result in results_for_tf}
    missing = [name for name in _DIRECTIONAL_MODULES if name not in by_name]
    if missing:
        raise ValueError(
            f"missing directional module result(s): {', '.join(missing)}"
        )
    for result in results_for_tf:
        if not result.valid:
            raise ValueError(
                f"invalid module result: {result.timeframe}/{result.name}"
            )
    result = sum(
        float(module_weights[name])
        * float(by_name[name].vote)
        * float(by_name[name].confidence)
        for name in _DIRECTIONAL_MODULES
        if name in by_name
    )
    return max(-1.0, min(1.0, float(result)))


def confluence(
    tf_scores: Mapping[str, float],
    tf_weights: Mapping[str, float],
) -> float:
    value = sum(
        float(tf_weights[name]) * float(tf_scores[name])
        for name in ("D1", "H4", "H1", "M15", "M5")
        if name in tf_scores
    )
    return max(-1.0, min(1.0, float(value)))


def bias(
    tf_scores: Mapping[str, float],
    bias_weights: Mapping[str, float],
) -> float:
    value = sum(
        float(bias_weights[name]) * float(tf_scores[name])
        for name in ("D1", "H4")
        if name in tf_scores
    )
    return max(-1.0, min(1.0, float(value)))


def direction(tf_scores: Mapping[str, float], tf_weights: Mapping[str, float]) -> int:
    return _sign(confluence(tf_scores, tf_weights))


def score(confluence_value: float) -> float:
    return 100.0 * abs(float(confluence_value))


def agreement(
    tf_scores: Mapping[str, float],
    direction_value: int,
) -> int:
    return sum(
        1
        for value in tf_scores.values()
        if _sign(float(value)) == direction_value and direction_value != 0
    )
