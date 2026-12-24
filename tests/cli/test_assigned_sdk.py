"""New design through the normal CLI and official SDK with HTTP fully mocked."""

import json

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.cli import _build_parser, _handle
from decision_bias.core.io import ordered_json, write_jsonl
from tests.cli.test_selected_sdk import sdk_http as sdk_http
from tests.support.assigned_protocol import identity_protocol, social_protocol
from tests.support.ruletaker import convert, theory


def invoke(argv):
    return _handle(_build_parser().parse_args([str(arg) for arg in argv]))


@pytest.mark.parametrize("identity,calls,version", [(False, 72, "19.0.0"), (True, 312, "20.0.0")])
def test_assigned_cli_official_sdk_preserves_wire_order_and_zero_call_resume(
    tmp_path, sdk_http, identity, calls, version
):
    source = convert(theory())
    run = tmp_path / "run"
    if identity:
        cases, _, _, path = identity_protocol(tmp_path, [source])
        source_path = tmp_path / "identity_cases.jsonl"
        write_jsonl(source_path, cases)
        argv = [
            "identity",
            "run",
            "--live",
            "--config",
            path,
            "--cases",
            source_path,
            "--run-dir",
            run,
            "--run-id",
            "assigned_sdk",
            "--concurrency",
            "1",
        ]
    else:
        _, _, _, path = social_protocol(tmp_path, [source])
        argv = [
            "run",
            "--live",
            "--experiment",
            "b6_bandwagon",
            "--experiment-config",
            path,
            "--run-dir",
            run,
            "--run-id",
            "assigned_sdk",
            "--concurrency",
            "1",
        ]
    assert invoke(argv) == 0 and sdk_http["calls"] == calls
    frozen = [json.loads(line)["request"] for line in (run / "requests.jsonl").open()]
    for sent, expected in zip(sdk_http["requests"], frozen, strict=True):
        assert sent["state"] == expected["state"]
        assert ordered_json(sent["questions"]) == ordered_json(expected["questions"])
        assert set(sent) == {"model", "state", "questions"}
    if identity:
        examples = tmp_path / "examples.jsonl"
        assert (
            invoke(
                [
                    "identity",
                    "examples",
                    "--config",
                    path,
                    "--cases",
                    source_path,
                    "--output",
                    examples,
                ]
            )
            == 0
        )
        assert sum(1 for _ in examples.open()) == 156
    summary = analyze_run(run)
    assert summary["run_manifest_version"] == version
    assert summary["result_origin"] == "synthetic_fixture"
    opens = sdk_http["opens"]
    assert invoke(argv) == 0 and sdk_http["opens"] == opens


def test_assigned_invalid_sdk_mapping_stays_missing_and_resumes(tmp_path, sdk_http):
    _, _, _, path = social_protocol(tmp_path, [convert(theory())])
    run = tmp_path / "run"
    argv = [
        "run",
        "--live",
        "--experiment",
        "b6_bandwagon",
        "--experiment-config",
        path,
        "--run-dir",
        run,
        "--run-id",
        "invalid",
        "--concurrency",
        "1",
    ]
    sdk_http["mode"] = "invalid"
    assert invoke(argv) == 0
    assert analyze_run(run)["calls"]["missing"] == 72
    raw = (run / "raw_calls.jsonl").read_bytes()
    sdk_http["mode"] = "success"
    assert invoke(argv) == 0
    assert (run / "raw_calls.jsonl").read_bytes().startswith(raw)
    assert analyze_run(run)["calls"]["valid"] == 72
