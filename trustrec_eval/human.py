"""Human agreement utilities."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable

from .directions import direction_for, orient_score


def majority_labels(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Return majority label per (pair_id, criterion)."""

    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for row in rows:
        pair_id = str(row.get("pair_id") or row.get("PairID"))
        criterion = str(row.get("criterion") or row.get("Criterion"))
        label = str(row.get("label") or row.get("Label")).strip().lower()
        grouped[(pair_id, criterion)].append(label)

    labels: dict[tuple[str, str], str] = {}
    for key, values in grouped.items():
        counts = Counter(values)
        labels[key] = counts.most_common(1)[0][0]
    return labels


def metric_pair_preferences(rows: Iterable[dict[str, Any]], tie_threshold: float = 0.0) -> dict[tuple[str, str], str]:
    """Return metric preferences keyed by (pair_id, metric)."""

    prefs: dict[tuple[str, str], str] = {}
    for row in rows:
        pair_id = str(row.get("pair_id") or row.get("PairID") or row.get("SampleID"))
        metric = str(row.get("Metric"))
        direction = str(row.get("Direction") or direction_for(metric))
        original = orient_score(metric, float(row["OriginalScore"]), direction)
        perturbed = orient_score(metric, float(row["PerturbedScore"]), direction)
        delta = original - perturbed
        if abs(delta) <= tie_threshold:
            label = "tie"
        elif delta > 0:
            label = "original"
        else:
            label = "perturbed"
        prefs[(pair_id, metric)] = label
    return prefs


def metric_human_agreement(
    annotations: Iterable[dict[str, Any]],
    metric_pairs: Iterable[dict[str, Any]],
    tie_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Compute metric-human agreement for each metric and criterion."""

    human = majority_labels(annotations)
    metric_prefs = metric_pair_preferences(metric_pairs, tie_threshold=tie_threshold)
    grouped: dict[tuple[str, str], list[bool]] = defaultdict(list)

    for (pair_id, criterion), human_label in human.items():
        for (metric_pair_id, metric), metric_label in metric_prefs.items():
            if metric_pair_id != pair_id:
                continue
            grouped[(metric, criterion)].append(metric_label == human_label)

    rows: list[dict[str, Any]] = []
    for (metric, criterion), matches in sorted(grouped.items()):
        rows.append(
            {
                "Metric": metric,
                "Criterion": criterion,
                "N": len(matches),
                "Agreement": sum(matches) / len(matches) if matches else 0.0,
            }
        )
    return rows


def fleiss_kappa(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Fleiss' kappa per criterion."""

    by_criterion: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    labels: set[str] = set()
    for row in rows:
        pair_id = str(row.get("pair_id") or row.get("PairID"))
        criterion = str(row.get("criterion") or row.get("Criterion"))
        label = str(row.get("label") or row.get("Label")).strip().lower()
        by_criterion[criterion][pair_id][label] += 1
        labels.add(label)

    output: list[dict[str, Any]] = []
    for criterion, items in sorted(by_criterion.items()):
        item_counts = list(items.values())
        if not item_counts:
            output.append({"Criterion": criterion, "FleissKappa": 0.0, "N": 0})
            continue
        n_raters = max(sum(counts.values()) for counts in item_counts)
        if n_raters <= 1:
            output.append({"Criterion": criterion, "FleissKappa": 0.0, "N": len(item_counts)})
            continue

        p_i = []
        label_totals = Counter()
        for counts in item_counts:
            total = sum(counts.values())
            label_totals.update(counts)
            p_i.append((sum(value * value for value in counts.values()) - total) / (total * (total - 1)))
        p_bar = sum(p_i) / len(p_i)
        grand_total = sum(label_totals.values())
        p_e = sum((label_totals[label] / grand_total) ** 2 for label in labels)
        kappa = (p_bar - p_e) / (1 - p_e) if p_e != 1 else 0.0
        output.append({"Criterion": criterion, "FleissKappa": kappa, "N": len(item_counts)})
    return output

