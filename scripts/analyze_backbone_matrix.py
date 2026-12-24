"""Matched 7x7 backbone imputation and self versus decision-base comparison."""

import argparse
from pathlib import Path

from decision_bias.analysis.backbone_comparison import compare_matrix, write_matrix_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--backbone-suffix", default="backbone_v1")
    parser.add_argument("--matching-suffix")
    parser.add_argument("--decision-suffix", default="m2_v2")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = compare_matrix(
        args.runs_root,
        backbone_suffix=args.backbone_suffix,
        matching_suffix=args.matching_suffix,
        decision_suffix=args.decision_suffix,
    )
    write_matrix_comparison(summary, args.output)


if __name__ == "__main__":
    main()
