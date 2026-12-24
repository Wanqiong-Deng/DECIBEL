"""Reproduce the final fixed-panel snapshot and paper analyses, CPU only."""

import argparse
import subprocess
import sys
from pathlib import Path

from decision_bias.analysis import panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "archive",
            "snapshot",
            "compact",
            "analyze",
            "backbones",
            "derive",
            "figures",
            "finalize",
            "postprocess",
            "template",
            "followup",
            "followup-closeness",
            "pooled",
            "all",
        ),
    )
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--area", type=Path, default=Path(".."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("../snapshots/panel_20261116"))
    parser.add_argument("--jev-snapshot", type=Path, default=Path("results/jev_1_13_main_20261110"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backbone-version")
    parser.add_argument("--backbone-versions", default="v1,v2")
    parser.add_argument("--snapshot-id", default=panel.SNAPSHOT)
    parser.add_argument("--base-archive", type=Path, default=Path("../snapshots/panel_20261116"))
    parser.add_argument("--base-cache", type=Path, default=Path("../artifacts/panel_20261116"))
    parser.add_argument("--panel-reference", type=Path, default=Path("results/panel_20261116"))
    args = parser.parse_args()
    default_snapshot = (
        "panel_followup_20261118"
        if args.action.startswith("followup")
        else "panel_pooled_20261124"
        if args.action == "pooled"
        else panel.SNAPSHOT
    )
    args.output = args.output or Path("results") / default_snapshot
    args.cache = args.cache or Path("../artifacts") / default_snapshot
    if args.action == "archive":
        panel.archive_snapshot(
            args.runs_root,
            args.area,
            args.archive,
            workers=args.workers,
            jev_snapshot=None if args.backbone_version else args.jev_snapshot,
            backbone_version=args.backbone_version,
            snapshot_id=args.snapshot_id,
        )
    elif args.action == "snapshot":
        panel.light_snapshot(
            args.runs_root,
            args.output,
            args.archive,
            args.area,
            backbone_version=args.backbone_version,
            snapshot_id=args.snapshot_id,
        )
        panel.compact_manifests(args.output, args.archive)
        print("Light snapshot bytes:", panel.refresh_manifest(args.output))
    elif args.action == "template":
        from decision_bias.analysis.backbone_template import analyze

        analyze(
            args.runs_root,
            args.base_archive,
            args.area,
            args.output,
            args.cache,
            args.base_cache,
            version=args.backbone_version or "v2m",
            workers=args.workers,
        )
    elif args.action == "compact":
        panel.compact_manifests(args.output, args.archive)
    elif args.action == "postprocess":
        print(panel.refresh_postprocessing(args.output, args.cache))
    elif args.action == "pooled":
        from decision_bias.analysis.pooled import analyze

        analyze(args.base_cache, args.cache, Path("results"), args.output)
    elif args.action == "followup":
        from decision_bias.analysis.followup import analyze

        analyze(
            args.runs_root,
            args.area,
            args.output,
            args.cache,
            args.base_cache,
            args.panel_reference,
            workers=args.workers,
        )
    elif args.action == "followup-closeness":
        from decision_bias.analysis.followup import analyze_closeness

        analyze_closeness(
            args.runs_root, args.output, args.cache, args.panel_reference, workers=args.workers
        )
    if args.action in ("analyze", "all"):
        panel.analyze_panel(
            args.runs_root,
            args.output,
            args.jev_snapshot,
            args.cache,
            args.area,
            workers=args.workers,
            backbone_versions=tuple(args.backbone_versions.split(",")),
        )
    if args.action in ("backbones", "derive", "all"):
        if args.action in ("backbones", "all"):
            for version in args.backbone_versions.split(","):
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/compare_backbones.py",
                        "--runs-root",
                        str(args.runs_root),
                        "--backbone-suffix",
                        "backbone_" + version,
                        "--output",
                        str(args.output / "analysis/backbones" / ("comparison_" + version)),
                    ],
                    check=True,
                )
            subprocess.run(
                [
                    sys.executable,
                    "scripts/analyze_backbone_matrix.py",
                    "--runs-root",
                    str(args.runs_root),
                    "--output",
                    str(args.output / "analysis/backbones/matrix_v1"),
                ],
                check=True,
            )
        panel.derived_backbone_comparisons(
            args.cache, args.output / "analysis", versions=tuple(args.backbone_versions.split(","))
        )
    if args.action in ("figures", "all"):
        panel.figures(args.output)
    if args.action in ("finalize", "all"):
        panel.finalize(args.output)


if __name__ == "__main__":
    main()
