#!/usr/bin/env python
"""Compute TrustRec-Eval metrics for prediction records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trustrec_eval.io import read_records, write_csv
from trustrec_eval.metrics import compute_all_metrics, group_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Prediction file (.jsonl or .csv).")
    parser.add_argument("--output", required=True, help="Output CSV path.")
    parser.add_argument("--tau", type=float, default=0.5, help="Preference score threshold for P-EHR.")
    parser.add_argument(
        "--group-by",
        default="dataset,model",
        help="Comma-separated fields used for aggregation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = read_records(args.input)
    keys = tuple(key.strip() for key in args.group_by.split(",") if key.strip())
    rows = []
    for group_key, group in group_records(records, keys=keys).items():
        row = {key: value for key, value in zip(keys, group_key)}
        row.update(compute_all_metrics(group, tau=args.tau))
        rows.append(row)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows to {Path(args.output)}")


if __name__ == "__main__":
    main()
