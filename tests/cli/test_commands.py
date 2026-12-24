from __future__ import annotations

import re
import shlex

import pytest

from decision_bias.cli import _build_parser
from tests.support.resources import REPO_ROOT


def test_runbook_commands_match_current_cli():
    runbook = REPO_ROOT / "docs" / "RUNBOOK.md"
    commands = re.findall(
        r"^(?:\.venv/bin/)?jev-bias .+$", runbook.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert commands, "the runbook must document actual CLI commands"
    parser = _build_parser()
    parsed = [parser.parse_args(shlex.split(command)[1:]) for command in commands]
    assert {args.command for args in parsed} == {
        "cases",
        "manifest",
        "run",
        "analyze",
        "analyze-family",
        "perturbations",
        "api",
        "results",
        "sources",
        "identity",
        "target-run",
    }
    runs = [args for args in parsed if args.command == "run"]
    assert any(args.dry_run for args in runs)
    assert not any(args.live and args.smoke for args in runs)
    assert any(args.live and not args.smoke for args in runs)


@pytest.mark.parametrize(
    "args",
    [
        ["review", "verify"],
        ["manifest", "build", "--reviews", "old.jsonl"],
        ["run", "--dry-run", "--reviews", "old.jsonl"],
    ],
)
def test_removed_review_commands_are_not_exposed(args):
    with pytest.raises(SystemExit) as error:
        _build_parser().parse_args(args)
    assert error.value.code == 2
