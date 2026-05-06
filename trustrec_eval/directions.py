"""Metric direction utilities."""

from __future__ import annotations

HIGHER_IS_BETTER = {
    "BLEU-4",
    "ROUGE-L",
    "BERTScore",
    "GPT_score",
    "FMR",
    "FCR",
    "N-FCR-P",
    "N-FCR-R",
    "N-FCR-F1",
}

LOWER_IS_BETTER = {
    "DIV",
    "F-EHR",
    "P-EHR",
}

METRIC_DIRECTIONS = {
    **{metric: "higher" for metric in HIGHER_IS_BETTER},
    **{metric: "lower" for metric in LOWER_IS_BETTER},
}


def direction_for(metric: str, fallback: str = "higher") -> str:
    """Return the optimization direction for a metric."""

    return METRIC_DIRECTIONS.get(metric, fallback)


def orient_score(metric: str, value: float, direction: str | None = None) -> float:
    """Convert a raw score to a higher-is-better orientation."""

    metric_direction = direction or direction_for(metric)
    if metric_direction == "higher":
        return float(value)
    if metric_direction == "lower":
        return -float(value)
    raise ValueError(f"Unknown metric direction: {metric_direction}")


def metric_prefers_original(
    metric: str,
    original_score: float,
    perturbed_score: float,
    direction: str | None = None,
    tie_threshold: float = 0.0,
) -> bool:
    """Return whether the metric ranks the original above the perturbed item."""

    original = orient_score(metric, original_score, direction)
    perturbed = orient_score(metric, perturbed_score, direction)
    return (original - perturbed) > tie_threshold
