"""Command-line interface for controlled cases, manifests, runs, and analysis."""

from __future__ import annotations

import argparse
import json

from decision_bias.cli import cases as cases_commands
from decision_bias.cli import perturbations as social_commands
from decision_bias.cli import runs as run_commands
from decision_bias.cli.cases import _path
from decision_bias.core.api_config import ROLES, api_status, load_api_config
from decision_bias.core.config import (
    load_local_env,
)


def _build_parser() -> argparse.ArgumentParser:
    from decision_bias.core.module_labels import MODULE_NAMES

    parser = argparse.ArgumentParser(
        prog="jev-bias", description="; ".join(dict.fromkeys(MODULE_NAMES.values()))
    )
    commands = parser.add_subparsers(dest="command", required=True)

    from decision_bias.cli.sources import register

    register(commands)
    from decision_bias.cli.identity import register as register_identity

    register_identity(commands)
    api = commands.add_parser("api", help="inspect non-secret API configuration without network")
    api_commands = api.add_subparsers(dest="api_command", required=True)
    status = api_commands.add_parser("status", help="local validation, not an authentication test")
    status.add_argument("--config", type=_path)
    status.add_argument("--require", choices=ROLES, action="append", default=[])

    cases_commands.register(commands)
    social_commands.register(commands)
    run_commands.register(commands)
    from decision_bias.cli import smoke as smoke_commands

    smoke_commands.register(commands)
    from decision_bias.cli import results as result_commands

    result_commands.register(commands)
    return parser


def _handle(args: argparse.Namespace) -> int:
    if args.command == "results":
        from decision_bias.cli.results import handle

        print(json.dumps(handle(args), ensure_ascii=False, sort_keys=True))
        return 0
    if args.command == "identity":
        from decision_bias.cli.identity import handle

        print(json.dumps(handle(args), ensure_ascii=False, sort_keys=True))
        return 0
    if args.command in ("sources", "b8"):
        from decision_bias.cli.sources import handle

        print(json.dumps(handle(args), ensure_ascii=False, sort_keys=True))
        return 0

    if args.command == "api":
        report = api_status(load_api_config(args.config))
        print(json.dumps(report, indent=2, sort_keys=True))
        return (
            0
            if all(report["roles"][role]["ready_for_request_validation"] for role in args.require)
            else 1
        )

    if args.command == "models":
        from decision_bias.cli.smoke import list_models

        print(list_models())
        return 0
    if args.command == "smoke":
        from decision_bias.cli.smoke import smoke

        return smoke(args)
    if args.command == "cases":
        return cases_commands.handle(args)
    if args.command == "perturbations":
        return social_commands.handle(args)
    if args.command in ("manifest", "run", "target-run", "analyze", "analyze-family"):
        return run_commands.handle(args)
    raise AssertionError("unhandled command")


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command != "results":
        load_local_env()
    try:
        raise SystemExit(_handle(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
