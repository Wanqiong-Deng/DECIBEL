"""CLI arguments for offline result sharing; no environment or credential loading."""

from pathlib import Path

from decision_bias.core.config import REPO_ROOT


def _path(value):
    return (REPO_ROOT / Path(value)).absolute()


def register(commands):
    parser = commands.add_parser(
        "results", help="offline immutable result snapshots and verification"
    )
    actions = parser.add_subparsers(dest="results_action", required=True)
    export = actions.add_parser("export")
    export.add_argument("--run-dir", type=_path, action="append", required=True)
    export.add_argument("--snapshot-id", required=True)
    export.add_argument("--output-root", type=_path, default=REPO_ROOT / "results")
    export.add_argument("--evidence-root", action="append", default=[], metavar="RUN_ID=DIR")
    export.add_argument("--input", type=_path, action="append", default=[])
    verify = actions.add_parser("verify")
    verify.add_argument("--snapshot-dir", type=_path, required=True)
    restore = actions.add_parser(
        "restore-inputs", help="copy snapshot inputs back into artifacts/ (decompressed)"
    )
    restore.add_argument("--snapshot-dir", type=_path, action="append", required=True)


def handle(args):
    if args.results_action == "restore-inputs":
        from decision_bias.results.snapshot import restore_inputs

        return restore_inputs(args.snapshot_dir, REPO_ROOT)
    if args.results_action == "verify":
        from decision_bias.results.snapshot import verify_snapshot

        return verify_snapshot(args.snapshot_dir)
    from decision_bias.results.snapshot import export_snapshot

    roots = {}
    for value in args.evidence_root:
        run_id, sep, path = value.partition("=")
        if not sep or not run_id or not path or run_id in roots:
            raise ValueError("evidence-root requires one unique RUN_ID=DIR binding")
        roots[run_id] = _path(path)
    return export_snapshot(
        args.run_dir,
        args.snapshot_id,
        args.output_root,
        evidence_roots=roots,
        inputs=args.input,
    )
