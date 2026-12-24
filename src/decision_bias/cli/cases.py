"""Existing cases command registration and handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from decision_bias.core.config import (
    DEFAULT_EXPERIMENT_ID,
    REPO_ROOT,
)
from decision_bias.core.io import read_jsonl
from decision_bias.core.schemas import ControlledCase
from decision_bias.design.registry import select_experiment


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _load_cases(
    path: Path, case_type: type[ControlledCase] = ControlledCase
) -> list[ControlledCase]:
    if not path.exists():
        raise FileNotFoundError(f"case artifact does not exist: {path}")
    return read_jsonl(path, case_type)


def _validate_cases(cases, experiment=None) -> None:
    if experiment is None:
        from decision_bias.data.controlled import validate_cases

        errors = validate_cases(cases)
    else:
        errors = experiment.validate_cases(cases)
    if errors:
        raise ValueError("case validation failed:\n" + "\n".join(errors))


def selected_cases_path(explicit, config, *, explicit_config=False):
    """Never silently select the historical controlled fixture for a new workflow."""
    if explicit is not None:
        return explicit
    if explicit_config or config.experiment_id != "native_choice":
        return REPO_ROOT / config.dataset_path
    raise ValueError(
        "select the complete experiment dataset with --cases or --experiment-config; "
        "the historical controlled fixture is no longer a default dataset"
    )


def register(commands):
    cases = commands.add_parser("cases", help="import, audit and validate experiment data")
    cases_commands = cases.add_subparsers(dest="cases_command", required=True)
    validate = cases_commands.add_parser("validate")
    validate.add_argument("--cases", type=_path, default=None)

    for command in (validate,):
        command.add_argument(
            "--experiment",
            choices=("native_choice", "b6_bandwagon", "b7_authority"),
            default=DEFAULT_EXPERIMENT_ID,
        )
        command.add_argument("--experiment-config", type=_path)

    release = cases_commands.add_parser(
        "audit-ruletaker-release", help="audit all official metadata splits into candidate pools"
    )
    release.add_argument("--archive", type=_path, required=True)
    release.add_argument("--output", type=_path, required=True)
    release.add_argument("--release", required=True)
    release.add_argument("--sha256", required=True)
    release.add_argument(
        "--selected-protocol",
        action="store_true",
        help="SPEC 19 canonical-query selection, new output only",
    )

    financial = cases_commands.add_parser(
        "import-finqa", help="independently convert the pinned public FinQA release"
    )
    for split in ("train", "dev", "test"):
        financial.add_argument("--" + split, type=_path, required=True)
    financial.add_argument("--output", type=_path, required=True)

    science = cases_commands.add_parser(
        "import-sciq", help="audit the pinned official science release"
    )
    for split in ("train", "dev", "test"):
        science.add_argument("--" + split, type=_path, required=True)
    science.add_argument("--output", type=_path, required=True)
    contract = cases_commands.add_parser(
        "import-contractnli", help="audit the pinned full-contract release"
    )
    contract.add_argument("--archive", type=_path, required=True)
    contract.add_argument("--output", type=_path, required=True)

    purpose = cases_commands.add_parser(
        "audit-purpose-sources", help="offline pinned natural/code source admission candidates"
    )
    purpose.add_argument("--sources", type=_path, required=True)
    purpose.add_argument("--ifbench-checker", type=_path, required=True)
    purpose.add_argument("--output", type=_path, required=True)


def handle(args):
    if args.command == "cases" and args.cases_command == "import-sciq":
        from decision_bias.data.sciq import convert_release

        print(
            json.dumps(
                convert_release(
                    {s: getattr(args, s) for s in ("train", "dev", "test")}, args.output
                ),
                sort_keys=True,
            )
        )
        return 0
    if args.command == "cases" and args.cases_command == "import-contractnli":
        from decision_bias.data.contractnli import convert_release

        print(json.dumps(convert_release(args.archive, args.output), sort_keys=True))
        return 0
    if args.command == "cases" and args.cases_command == "audit-purpose-sources":
        from decision_bias.data.purpose_sources import audit_sources

        print(
            json.dumps(
                audit_sources(args.sources, args.ifbench_checker, args.output), sort_keys=True
            )
        )
        return 0
    if args.command == "cases" and args.cases_command == "import-finqa":
        from decision_bias.data.finqa import convert_release

        print(
            json.dumps(
                convert_release(
                    {s: getattr(args, s) for s in ("train", "dev", "test")}, args.output
                ),
                sort_keys=True,
            )
        )
        return 0
    if args.command == "cases" and args.cases_command == "audit-ruletaker-release":
        from decision_bias.data.ruletaker_release import audit_release

        print(
            json.dumps(
                audit_release(
                    args.archive,
                    args.output,
                    release=args.release,
                    expected_sha256=args.sha256,
                    selected_protocol=args.selected_protocol,
                ),
                sort_keys=True,
            )
        )
        return 0
    if args.command == "cases" and args.cases_command == "validate":
        experiment, config = select_experiment(args.experiment, args.experiment_config)
        cases = _load_cases(
            selected_cases_path(
                args.cases, config, explicit_config=args.experiment_config is not None
            ),
            experiment.case_type,
        )
        errors = experiment.validate_cases(cases)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        print(f"validated {len(cases)} cases; all automated gates pass")
        return 0

    raise AssertionError("unhandled command")
