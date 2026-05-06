"""Small plotting helpers with dependency-free SVG fallbacks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable


def write_metric_heatmap(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    records = list(rows)
    metrics = [key for key in records[0].keys() if key not in {"dataset", "model", "Dataset", "Model"}] if records else []
    models = [str(row.get("model") or row.get("Model")) for row in records]
    _write_text_svg(path, "Metric behavior heatmap", [f"{model}: {', '.join(metrics[:6])}" for model in models])


def write_mismatch_scatter(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    records = list(rows)
    lines = []
    for row in records:
        text_quality = _mean_numeric(row, ["BLEU-4", "ROUGE-L", "BERTScore"])
        risk = _mean_numeric(row, ["F-EHR", "P-EHR"])
        lines.append(f"{row.get('model') or row.get('Model')}: text={text_quality:.3f}, risk={risk:.3f}")
    _write_text_svg(path, "Text quality vs faithfulness risk", lines)


def write_perturbation_plot(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    records = list(rows)
    lines = [
        f"{row.get('Metric')} / {row.get('Family')}: sens={float(row.get('Sensitivity', 0)):.3f}, acc={float(row.get('Correct', 0)):.3f}"
        for row in records[:20]
    ]
    _write_text_svg(path, "Controlled perturbation sensitivity", lines)


def write_human_agreement_plot(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    records = list(rows)
    lines = [
        f"{row.get('Metric')} / {row.get('Criterion')}: {float(row.get('Agreement', 0)):.3f}"
        for row in records[:20]
    ]
    _write_text_svg(path, "Metric-human agreement", lines)


def write_correlation_plot(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    records = list(rows)
    numeric_keys = [key for key, value in records[0].items() if _is_number(value)] if records else []
    lines = [f"Numeric metrics: {', '.join(numeric_keys)}"]
    _write_text_svg(path, "Metric complementarity correlation", lines)


def _mean_numeric(row: dict[str, Any], keys: list[str]) -> float:
    values = []
    for key in keys:
        try:
            values.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return sum(values) / len(values) if values else math.nan


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _write_text_svg(path: str | Path, title: str, lines: list[str]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    height = max(180, 46 + 20 * len(lines))
    safe_title = _escape(title)
    body = [f'<text x="20" y="28" font-size="16" font-family="Arial" font-weight="bold">{safe_title}</text>']
    for idx, line in enumerate(lines[:30]):
        body.append(f'<text x="20" y="{58 + idx * 20}" font-size="12" font-family="Arial">{_escape(line)}</text>')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{height}" viewBox="0 0 900 {height}">'
        '<rect width="100%" height="100%" fill="white"/>'
        + "".join(body)
        + "</svg>"
    )
    target.write_text(svg, encoding="utf-8")


def _escape(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

