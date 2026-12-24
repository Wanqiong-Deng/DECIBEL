"""Offline paired module contrasts on common frozen cases and conditions."""

import argparse
from pathlib import Path

from decision_bias.analysis.backbone_comparison import compare, write_comparison

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--runs-root", type=Path, required=True)
parser.add_argument("--decision-suffix", default="")
parser.add_argument("--backbone-suffix", default="backbone_v1")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
write_comparison(
    compare(
        args.runs_root, decision_suffix=args.decision_suffix, backbone_suffix=args.backbone_suffix
    ),
    args.output,
)
