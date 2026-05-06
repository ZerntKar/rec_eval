"""Feature schema normalization for TrustRec-Eval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable


_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")


def normalize_feature(feature: Any) -> str:
    """Normalize a feature string for exact matching."""

    if isinstance(feature, dict):
        feature = feature.get("feature") or feature.get("name") or ""
    text = str(feature).strip().lower()
    text = _PUNCT_RE.sub("", text)
    text = _SPACE_RE.sub(" ", text)
    return text


def normalize_feature_set(features: Any) -> set[str]:
    """Normalize a heterogeneous feature collection into a set."""

    if features is None or features == "":
        return set()
    if isinstance(features, str):
        return {normalize_feature(part) for part in features.split(";") if normalize_feature(part)}
    if isinstance(features, dict):
        merged: set[str] = set()
        for value in features.values():
            merged.update(normalize_feature_set(value))
        return merged
    if isinstance(features, Iterable):
        normalized = {normalize_feature(item) for item in features}
        return {item for item in normalized if item}
    return {normalize_feature(features)}


@dataclass(frozen=True)
class ExplanationFeatures:
    positive: set[str]
    negative: set[str]
    neutral: set[str]

    @property
    def all(self) -> set[str]:
        return set().union(self.positive, self.negative, self.neutral)


def split_explanation_features(raw: Any) -> ExplanationFeatures:
    """Parse explanation features into positive, negative, and neutral sets."""

    if raw is None or raw == "":
        return ExplanationFeatures(set(), set(), set())

    if isinstance(raw, dict):
        return ExplanationFeatures(
            positive=normalize_feature_set(raw.get("positive", [])),
            negative=normalize_feature_set(raw.get("negative", [])),
            neutral=normalize_feature_set(raw.get("neutral", [])),
        )

    positive: set[str] = set()
    negative: set[str] = set()
    neutral: set[str] = set()

    if isinstance(raw, Iterable) and not isinstance(raw, str):
        for item in raw:
            if isinstance(item, dict):
                feature = normalize_feature(item)
                polarity = str(item.get("polarity", item.get("sentiment", "neutral"))).lower()
                if not feature:
                    continue
                if polarity.startswith("pos"):
                    positive.add(feature)
                elif polarity.startswith("neg") or polarity in {"risk", "warning"}:
                    negative.add(feature)
                else:
                    neutral.add(feature)
            else:
                neutral.add(normalize_feature(item))
    else:
        neutral = normalize_feature_set(raw)

    return ExplanationFeatures(positive, negative, {item for item in neutral if item})


def preference_score(record: dict[str, Any], feature: str) -> float | None:
    """Return an optional semantic/user preference score for a feature."""

    scores = record.get("preference_scores") or record.get("feature_preference_scores") or {}
    if not isinstance(scores, dict):
        return None
    normalized_scores = {normalize_feature(key): value for key, value in scores.items()}
    value = normalized_scores.get(normalize_feature(feature))
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

