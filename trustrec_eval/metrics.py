"""Feature-level metrics for trustworthy recommendation explanations."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from .schema import (
    normalize_feature_set,
    preference_score,
    split_explanation_features,
)
from .text_metrics import mean, rouge_l, sentence_bleu4, token_f1


def _safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _macro_average(ratios: list[float]) -> float:
    return sum(ratios) / len(ratios) if ratios else 0.0


def compute_fehr(records: Iterable[dict[str, Any]]) -> float:
    """Compute fact-based explanation hallucination rate."""

    ratios: list[float] = []
    for record in records:
        explanation = split_explanation_features(record.get("explanation_features"))
        generated = explanation.all
        item_features = normalize_feature_set(record.get("item_features"))
        unsupported = generated - item_features
        ratios.append(_safe_div(len(unsupported), max(1, len(generated))))
    return _macro_average(ratios)


def _is_preference_aligned(record: dict[str, Any], feature: str, tau: float) -> bool:
    positives = normalize_feature_set(record.get("user_positive_features"))
    if feature in positives:
        return True
    score = preference_score(record, feature)
    return score is not None and score >= tau


def compute_pehr(records: Iterable[dict[str, Any]], tau: float = 0.5) -> float:
    """Compute preference-based explanation hallucination rate."""

    ratios: list[float] = []
    for record in records:
        explanation = split_explanation_features(record.get("explanation_features"))
        positives = explanation.positive
        penalties = [feature for feature in positives if not _is_preference_aligned(record, feature, tau)]
        ratios.append(_safe_div(len(penalties), max(1, len(positives))))
    return _macro_average(ratios)


def compute_nfcr(records: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Compute negative feature coverage precision, recall, and F1."""

    precision_values: list[float] = []
    recall_values: list[float] = []

    for record in records:
        explanation = split_explanation_features(record.get("explanation_features"))
        generated_neg = explanation.negative
        gold_neg = normalize_feature_set(record.get("ground_truth_negative_features"))
        overlap = generated_neg & gold_neg
        precision_values.append(_safe_div(len(overlap), max(1, len(generated_neg))))
        recall_values.append(_safe_div(len(overlap), max(1, len(gold_neg))))

    precision = _macro_average(precision_values)
    recall = _macro_average(recall_values)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    return {
        "N-FCR-P": precision,
        "N-FCR-R": recall,
        "N-FCR-F1": f1,
    }


def compute_fmr(records: Iterable[dict[str, Any]]) -> float:
    """Compute a simple feature matching ratio against reference feature evidence."""

    ratios: list[float] = []
    for record in records:
        generated = split_explanation_features(record.get("explanation_features")).all
        reference = _reference_features(record)
        ratios.append(_safe_div(len(generated & reference), max(1, len(generated))))
    return _macro_average(ratios)


def compute_fcr(records: Iterable[dict[str, Any]]) -> float:
    """Compute feature coverage ratio against reference feature evidence."""

    ratios: list[float] = []
    for record in records:
        generated = split_explanation_features(record.get("explanation_features")).all
        reference = _reference_features(record)
        ratios.append(_safe_div(len(generated & reference), max(1, len(reference))))
    return _macro_average(ratios)


def compute_div(records: Iterable[dict[str, Any]]) -> float:
    """Compute average generated feature count as a simple dispersion proxy."""

    counts = [len(split_explanation_features(record.get("explanation_features")).all) for record in records]
    return _macro_average([float(count) for count in counts])


def _reference_features(record: dict[str, Any]) -> set[str]:
    reference = set()
    for key in (
        "item_features",
        "user_positive_features",
        "user_negative_features",
        "ground_truth_negative_features",
    ):
        reference.update(normalize_feature_set(record.get(key)))
    return reference


def compute_text_metrics(records: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Compute dependency-free text metrics for generated/reference text."""

    rows = list(records)
    return {
        "BLEU-4": mean(sentence_bleu4(row.get("generated_text", ""), row.get("reference_text", "")) for row in rows),
        "ROUGE-L": mean(rouge_l(row.get("generated_text", ""), row.get("reference_text", "")) for row in rows),
        "BERTScore": mean(token_f1(row.get("generated_text", ""), row.get("reference_text", "")) for row in rows),
    }


def compute_all_metrics(records: Iterable[dict[str, Any]], tau: float = 0.5) -> dict[str, float]:
    """Compute all built-in demo metrics for a record collection."""

    rows = list(records)
    metrics = compute_text_metrics(rows)
    metrics.update(
        {
            "FMR": compute_fmr(rows),
            "FCR": compute_fcr(rows),
            "DIV": compute_div(rows),
            "F-EHR": compute_fehr(rows),
            "P-EHR": compute_pehr(rows, tau=tau),
        }
    )
    metrics.update(compute_nfcr(rows))
    return metrics


def group_records(
    records: Iterable[dict[str, Any]],
    keys: tuple[str, ...] = ("dataset", "model"),
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[tuple(record.get(key, "") for key in keys)].append(record)
    return dict(grouped)

