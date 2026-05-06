"""Lightweight text metrics with optional dependency fallbacks."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def sentence_bleu4(candidate: str, reference: str) -> float:
    """Compute a simple smoothed sentence BLEU-4 score in percent."""

    cand = tokenize(candidate)
    ref = tokenize(reference)
    if not cand or not ref:
        return 0.0

    precisions = []
    for n in range(1, 5):
        cand_counts = _ngrams(cand, n)
        ref_counts = _ngrams(ref, n)
        overlap = sum(min(count, ref_counts[gram]) for gram, count in cand_counts.items())
        total = max(1, sum(cand_counts.values()))
        precisions.append((overlap + 1.0) / (total + 1.0))

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / 4.0)
    bp = 1.0 if len(cand) > len(ref) else math.exp(1.0 - len(ref) / max(1, len(cand)))
    return 100.0 * bp * geo_mean


def rouge_l(candidate: str, reference: str) -> float:
    """Compute ROUGE-L F1 in percent."""

    cand = tokenize(candidate)
    ref = tokenize(reference)
    if not cand or not ref:
        return 0.0
    lcs = _lcs_len(cand, ref)
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 100.0 * (2 * precision * recall) / (precision + recall)


def _lcs_len(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def token_f1(candidate: str, reference: str) -> float:
    """A dependency-free semantic-similarity placeholder for demos."""

    cand = Counter(tokenize(candidate))
    ref = Counter(tokenize(reference))
    if not cand or not ref:
        return 0.0
    overlap = sum(min(count, ref[token]) for token, count in cand.items())
    precision = overlap / sum(cand.values())
    recall = overlap / sum(ref.values())
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0

