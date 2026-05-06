#!/usr/bin/env python
"""Generate lightweight reproduction figures from CSV summaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trustrec_eval.io import read_records
from trustrec_eval.plotting import (
    write_correlation_plot,
    write_human_agreement_plot,
    write_metric_heatmap,
    write_mismatch_scatter,
    write_perturbation_plot,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", required=True, help="Metric summary CSV.")
    parser.add_argument("--perturbation", required=True, help="Perturbation summary CSV.")
    parser.add_argument("--human", help="Metric-human agreement CSV.")
    parser.add_argument("--outdir", required=True, help="Output directory for figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metric_rows = read_records(args.metrics)
    perturbation_rows = read_records(args.perturbation)
    human_rows = read_records(args.human) if args.human else []

    write_metric_heatmap(metric_rows, outdir / "metric_behavior_heatmap.svg")
    write_mismatch_scatter(metric_rows, outdir / "metric_mismatch_scatter.svg")
    write_perturbation_plot(perturbation_rows, outdir / "controlled_perturbation_sensitivity.svg")
    write_correlation_plot(metric_rows, outdir / "metric_complementarity_correlation.svg")
    if human_rows:
        write_human_agreement_plot(human_rows, outdir / "metric_human_agreement.svg")

    print(f"Wrote figures to {outdir}")


if __name__ == "__main__":
    main()
