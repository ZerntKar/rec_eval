"""Controlled perturbation meta-evaluation utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from .directions import direction_for, orient_score

CONTROL_FAMILIES = {"Control"}


def row_delta(row: dict[str, Any]) -> float:
    metric = str(row["Metric"])
    direction = str(row.get("Direction") or direction_for(metric))
    original = orient_score(metric, float(row["OriginalScore"]), direction)
    perturbed = orient_score(metric, float(row["PerturbedScore"]), direction)
    return original - perturbed


def summarize_perturbations(
    rows: Iterable[dict[str, Any]],
    stability_threshold: float = 0.05,
) -> list[dict[str, Any]]:
    """Summarize sensitivity and pairwise correctness by metric/family."""

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["Metric"]), str(row["Family"]))].append(row)

    summaries: list[dict[str, Any]] = []
    for (metric, family), group in sorted(grouped.items()):
        deltas = [row_delta(row) for row in group]
        if family in CONTROL_FAMILIES:
            correct = [abs(delta) <= stability_threshold for delta in deltas]
        else:
            correct = [delta > 0 for delta in deltas]
        summaries.append(
            {
                "Metric": metric,
                "Family": family,
                "N": len(group),
                "Sensitivity": sum(deltas) / len(deltas) if deltas else 0.0,
                "Correct": sum(correct) / len(correct) if correct else 0.0,
            }
        )
    return summaries


def compute_selectivity(summaries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute target sensitivity minus control sensitivity for each metric."""

    by_metric: dict[str, dict[str, float]] = defaultdict(dict)
    for row in summaries:
        by_metric[str(row["Metric"])][str(row["Family"])] = float(row["Sensitivity"])

    output: list[dict[str, Any]] = []
    for metric, family_scores in sorted(by_metric.items()):
        control = family_scores.get("Control", 0.0)
        for family, sensitivity in family_scores.items():
            if family == "Control":
                continue
            output.append(
                {
                    "Metric": metric,
                    "Family": family,
                    "TargetSensitivity": sensitivity,
                    "ControlSensitivity": control,
                    "Selectivity": sensitivity - control,
                }
            )
    return output

