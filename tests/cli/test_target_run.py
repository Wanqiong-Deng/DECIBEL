from __future__ import annotations

import json

from decision_bias.core.io import write_jsonl
from decision_bias.data.controlled import generate_cases


def test_target_cli_materializes_only(tmp_path, capsys):
    from decision_bias.cli import _build_parser, _handle

    cases = tmp_path / "selected.jsonl"
    write_jsonl(cases, generate_cases())
    args = _build_parser().parse_args(
        [
            "target-run",
            "--target",
            "openai_luna",
            "--dry-run",
            "--cases",
            str(cases),
            "--smoke",
            "--run-id",
            "offline_cli",
            "--run-dir",
            str(tmp_path),
        ]
    )
    assert _handle(args) == 0
    assert json.loads(capsys.readouterr().out)["planned"] == 32
    assert not (tmp_path / "raw_calls.jsonl").exists()
