#!/usr/bin/env python
"""Analyze controlled perturbation metric pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trustrec_eval.io import read_records, write_csv
from trustrec_eval.perturbation import compute_selectivity, summarize_perturbations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Metric pair file (.jsonl or .csv).")
    parser.add_argument("--output", required=True, help="Summary CSV path.")
    parser.add_argument("--selectivity-output", help="Optional selectivity CSV path.")
    parser.add_argument("--stability-threshold", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_records(args.input)
    summary = summarize_perturbations(rows, stability_threshold=args.stability_threshold)
    write_csv(summary, args.output)
    print(f"Wrote perturbation summary to {Path(args.output)}")
    if args.selectivity_output:
        selectivity = compute_selectivity(summary)
        write_csv(selectivity, args.selectivity_output)
        print(f"Wrote selectivity summary to {Path(args.selectivity_output)}")


if __name__ == "__main__":
    main()
