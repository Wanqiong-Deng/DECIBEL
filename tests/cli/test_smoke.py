"""`models` and `smoke` resolve every configured model; offline smoke needs no server."""

from __future__ import annotations

from decision_bias.cli import _build_parser, _handle


def test_models_lists_every_configured_judge_and_generator(capsys):
    assert _handle(_build_parser().parse_args(["models"])) == 0
    table = capsys.readouterr().out
    for name in ("jev_1_13", "openai_luna", "open_jev_9b", "d1_3b", "decider_12b"):
        assert name in table
    for name in ("gpt-6-luna", "claude-haiku-5-5", "qwen35_9b", "gemma4_12b"):
        assert name in table


def test_offline_smoke_of_all_models_has_no_failures(tmp_path, capsys):
    args = ["smoke", "--all", "--offline", "--max-cases", "1", "--output-dir", str(tmp_path)]
    assert _handle(_build_parser().parse_args(args)) == 0
    lines = capsys.readouterr().out.splitlines()[1:]
    statuses = {line.split()[2] for line in lines}
    assert statuses <= {"pass", "skipped", "n/a"}
    assert any(line.split()[1] == "generation" for line in lines)
