#!/usr/bin/env python
"""Compute agreement between metric preferences and human pairwise labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trustrec_eval.human import fleiss_kappa, metric_human_agreement
from trustrec_eval.io import read_records, write_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, help="Human annotation CSV/JSONL.")
    parser.add_argument("--metric-pairs", required=True, help="Metric pair CSV/JSONL.")
    parser.add_argument("--output", required=True, help="Metric-human agreement CSV.")
    parser.add_argument("--kappa-output", help="Optional Fleiss kappa output CSV.")
    parser.add_argument("--tie-threshold", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotations = read_records(args.annotations)
    metric_pairs = read_records(args.metric_pairs)
    agreement = metric_human_agreement(annotations, metric_pairs, tie_threshold=args.tie_threshold)
    write_csv(agreement, args.output)
    print(f"Wrote metric-human agreement to {Path(args.output)}")
    if args.kappa_output:
        kappa = fleiss_kappa(annotations)
        write_csv(kappa, args.kappa_output)
        print(f"Wrote Fleiss kappa to {Path(args.kappa_output)}")


if __name__ == "__main__":
    main()
