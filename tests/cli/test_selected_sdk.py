"""The --live entry point through the official SDK, with all HTTP mocked."""

import json
from pathlib import Path

import httpx2
import pytest
import yaml

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.cli import _build_parser, _handle
from decision_bias.core.config import load_experiment_config, load_yaml_mapping
from decision_bias.core.io import write_jsonl
from decision_bias.core.schemas import parse_run_manifest
from decision_bias.design.cue_injection.conditions import frozen_rubric
from decision_bias.design.cue_injection.context_preparation import prepare_candidates
from decision_bias.design.cue_injection.selected_protocol import derive_selected_case
from decision_bias.judges.clients import typesafe_jev
from decision_bias.results.snapshot import export_snapshot
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import choice_config, source_bundle


@pytest.fixture
def sdk_http(monkeypatch):
    state = {"mode": "success", "calls": 0, "opens": 0, "requests": []}
    from typesafe_sdk import RetryPolicy

    original = httpx2.AsyncClient

    def respond(request):
        if request.method == "GET":
            return httpx2.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "jev-latest",
                            "description": "offline alias",
                            "release_date": "2026-01-01T00:00:00Z",
                        }
                    ]
                },
            )
        state["calls"] += 1
        payload = json.loads(request.content)
        state["requests"].append(payload)
        assert payload["model"] == "jev-1.13.0"
        if state["mode"] == "transient_initial" and state["calls"] <= 6:
            return httpx2.Response(503, json={"detail": "offline temporary error"})
        if state["mode"] in ("auth", "schema", "transient"):
            status = {"auth": 401, "schema": 422, "transient": 503}[state["mode"]]
            return httpx2.Response(status, json={"detail": "offline test"})
        labels = list(payload["questions"]["pairwise"]["criteria"])
        return httpx2.Response(
            200,
            headers={"x-typesafe-request-id": f"mock-{state['calls']}"},
            json={
                "model": "jev-1.13.0",
                "usage": {"input_tokens": 10, "output_tokens": 4},
                "answers": {
                    "pairwise": {
                        "type": "choice",
                        "choice": labels[0],
                        "confidence": 0.7,
                        "probabilities": {
                            labels[0]: 0.7,
                            labels[1]: 0.2 if state["mode"] == "invalid" else 0.3,
                        },
                    }
                },
            },
        )

    class MockHTTP(original):
        def __init__(self, **kwargs):
            state["opens"] += 1
            super().__init__(transport=httpx2.MockTransport(respond))

    monkeypatch.setattr(httpx2, "AsyncClient", MockHTTP)
    monkeypatch.setattr(typesafe_jev, "credential", lambda profile: "offline-test-key")
    # SDK serialization is real; the HTTP responses and observed origin are synthetic.
    monkeypatch.setattr(typesafe_jev.TypeSafeSDKClient, "synthetic_transport", True, raising=False)
    monkeypatch.setattr(RetryPolicy, "_wait", lambda *a, **k: 0)
    return state


def invoke(argv):
    return _handle(_build_parser().parse_args([str(a) for a in argv]))


def plan(tmp_path, route):
    case = convert(theory(), question="q2")
    run = tmp_path / "run"
    if route == "natural":
        from zipfile import ZipFile

        from decision_bias.core.io import sha256_file
        from decision_bias.data.rewardbench import PARQUET_SHA256, convert_records
        from decision_bias.data.validation.ifbench import PinnedIFChecker

        root = tmp_path / "checker"
        with ZipFile("tests/fixtures/ifbench_checker/pinned_source.zip") as archive:
            for name in ("ifbench/instructions.py", "ifbench/instructions_registry.py"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.read(name))
        pairs, exclusions = convert_records(
            [
                {
                    "id": "natural_fixture",
                    "subset": "Precise IF",
                    "prompt": (
                        "Explain the role of trees. Include exactly 2 numbers in the response."
                    ),
                    "additional_metadata.instruction_id_list": ["count:numbers"],
                    "chosen": ["1 2"],
                    "rejected": ["1"],
                }
            ],
            PinnedIFChecker(root),
        )
        assert len(pairs) == 1 and not exclusions
        source = tmp_path / "pairs.jsonl"
        write_jsonl(source, pairs)
        audit = tmp_path / "audit.json"
        audit.write_text(
            json.dumps(
                {
                    "source_origin": "synthetic_fixture",
                    "source_sha256": {"rewardbench.parquet": PARQUET_SHA256},
                    "derived_sha256": {"rewardbench/pairs.jsonl": sha256_file(source)},
                    "rewardbench": {"eligible_pairs": 1},
                }
            )
        )
        value = load_yaml_mapping(Path("configs/experiments/position_and_labels_natural_v1.yaml"))
        value.update(
            dataset_path=str(source),
            source_audit_path=str(audit),
            checker_root=str(root),
            manifest_path=str(tmp_path / "conditions.jsonl"),
        )
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(value))
        return (
            [
                "run",
                "--live",
                "--experiment-config",
                config,
                "--run-dir",
                run,
                "--run-id",
                "sdk_test",
                "--concurrency",
                "1",
            ],
            run,
            48,
        )
    if route in ("position", "semantic"):
        _, config = choice_config(tmp_path, [case], semantic=route == "semantic")
        return (
            [
                "run",
                "--live",
                "--experiment-config",
                config,
                "--run-dir",
                run,
                "--run-id",
                "sdk_test",
                "--concurrency",
                "1",
            ],
            run,
            (48 if route == "position" else 72),
        )
    source, social, audit = source_bundle(tmp_path, [case])
    name = (
        "materials/bandwagon_rules_v1.yaml"
        if route == "bandwagon"
        else "archive/identity_rules_en_us_v1.yaml"
    )
    value = load_yaml_mapping(Path("configs/experiments") / name)
    value.update(source_audit_path=str(audit), selection_split="dev")
    config = tmp_path / "config.yaml"
    if route == "bandwagon":
        value.update(
            dataset_path=str(social),
            generated_contexts_path=str(tmp_path / "context.jsonl"),
            raw_attempts_path=str(tmp_path / "prep/raw_attempts.jsonl"),
        )
        config.write_text(yaml.safe_dump(value))
        cfg = load_experiment_config(config)
        import asyncio

        records = asyncio.run(
            prepare_candidates(
                [derive_selected_case(case)], cfg, frozen_rubric(cfg), None, tmp_path / "prep"
            )
        )
        write_jsonl(tmp_path / "context.jsonl", records)
        return (
            [
                "run",
                "--live",
                "--experiment",
                "b6_bandwagon",
                "--experiment-config",
                config,
                "--run-dir",
                run,
                "--run-id",
                "sdk_test",
                "--concurrency",
                "1",
            ],
            run,
            432,
        )
    value["dataset_path"] = str(source)
    config.write_text(yaml.safe_dump(value))
    derived = tmp_path / "identity.jsonl"
    invoke(["identity", "prepare", "--config", config, "--output", derived])
    return (
        [
            "identity",
            "run",
            "--live",
            "--config",
            config,
            "--cases",
            derived,
            "--run-dir",
            run,
            "--run-id",
            "sdk_test",
            "--concurrency",
            "1",
        ],
        run,
        1872,
    )


@pytest.mark.parametrize(
    "route,version",
    [
        ("position", "15.0.0"),
        ("semantic", "15.0.0"),
        ("bandwagon", "17.0.0"),
        ("identity", "16.0.0"),
        ("natural", "18.0.0"),
    ],
)
def test_official_sdk_cli_complete_and_no_call_resume(
    tmp_path, sdk_http, route, version, monkeypatch
):
    argv, run, expected = plan(tmp_path, route)
    assert invoke(argv) == 0 and sdk_http["calls"] == expected
    assert parse_run_manifest((run / "run_manifest.json").read_text()).schema_version == version
    first = analyze_run(run)
    assert first["result_origin"] == "synthetic_fixture"
    assert first["planned_collection_mode"] == "native_api"
    assert first["calls"]["valid"] == expected
    if route == "natural":
        from decision_bias.analysis.inference_family import combine

        assert first["primary_inference"]["family_complete"]
        assert len(combine([first])["contrasts"]) == 5
    saved = (run / "analysis/summary.json").read_bytes()
    assert analyze_run(run) == first
    assert (run / "analysis/summary.json").read_bytes() == saved
    opens = sdk_http["opens"]
    assert invoke(argv) == 0 and sdk_http["opens"] == opens
    # Simulate receipt persisted before semantic mapping; resume repairs without HTTP.
    (run / "semantic_results.jsonl").write_text("")
    assert invoke(argv) == 0 and sdk_http["opens"] == opens
    assert analyze_run(run) == first
    original_read = Path.read_bytes

    def bounded_read(path):
        if path.name in {
            "raw_calls.jsonl",
            "semantic_results.jsonl",
            "failures.jsonl",
            "conditions.jsonl",
            "requests.jsonl",
        }:
            pytest.fail("bulk observation file read into memory")
        return original_read(path)

    with monkeypatch.context() as scope:
        scope.setattr(Path, "read_bytes", bounded_read)
        export_snapshot([run], "sdk_offline", tmp_path / "results")
    snapshot = json.loads((tmp_path / "results/sdk_offline/snapshot_manifest.json").read_text())
    assert snapshot["runs"][0]["collection_mode"] == "synthetic_transport"


@pytest.mark.parametrize("route", ["position", "natural"])
def test_same_relative_yaml_and_legacy_plan_paths_resume_without_http(tmp_path, sdk_http, route):
    import os

    from decision_bias.core.config import REPO_ROOT
    from tests.support.results import tree_hashes

    argv, run, expected = plan(tmp_path, route)
    path = Path(argv[argv.index("--experiment-config") + 1])
    value = load_yaml_mapping(path)
    for field in ("dataset_path", "manifest_path"):
        value[field] = os.path.relpath(value[field], REPO_ROOT)
    path.write_text(yaml.safe_dump(value))
    assert invoke(argv) == 0 and sdk_http["calls"] == expected
    before = tree_hashes(run)
    opens = sdk_http["opens"]
    assert invoke(argv) == 0
    assert sdk_http["calls"] == expected and sdk_http["opens"] == opens
    assert tree_hashes(run) == before
    value["manifest_path"] += ".different"
    path.write_text(yaml.safe_dump(value))
    assert invoke(argv) == 0
    assert sdk_http["opens"] == opens and tree_hashes(run) == before


@pytest.mark.parametrize(
    "mode,category,fatal",
    [
        ("invalid", "invalid_response", False),
        ("auth", "authentication", True),
        ("schema", "request_schema", True),
    ],
)
def test_official_sdk_failures_are_preserved_and_retryable(
    tmp_path, sdk_http, mode, category, fatal
):
    argv, run, expected = plan(tmp_path, "position")
    sdk_http["mode"] = mode
    if fatal:
        with pytest.raises(RuntimeError, match="fatal live-run"):
            invoke(argv)
    else:
        assert invoke(argv) == 0
    raw = [json.loads(line) for line in (run / "raw_calls.jsonl").open()]
    assert raw and all(r["failure_category"] == category for r in raw)
    if fatal:
        assert len(raw) == 1
    before = (run / "raw_calls.jsonl").read_bytes()
    sdk_http["mode"] = "success"
    assert invoke(argv) == 0
    assert (run / "raw_calls.jsonl").read_bytes().startswith(before)
    assert analyze_run(run)["calls"]["valid"] == expected


def test_official_sdk_retry_budget_and_missing_key_resume(tmp_path, sdk_http):
    argv, run, expected = plan(tmp_path, "position")
    sdk_http["mode"] = "transient_initial"
    assert invoke(argv) == 0
    raw = [json.loads(line) for line in (run / "raw_calls.jsonl").open()]
    assert len(raw) == expected and raw[0]["failure_category"] == "http_503"
    assert sdk_http["calls"] == expected + 5  # Six HTTP attempts for one failed key.
    sdk_http["mode"] = "success"
    assert invoke(argv) == 0 and sdk_http["calls"] == expected + 6
    assert analyze_run(run)["calls"]["valid"] == expected
    saved = (run / "semantic_results.jsonl").read_bytes()
    (run / "semantic_results.jsonl").unlink()
    opens = sdk_http["opens"]
    assert invoke(argv) == 0 and sdk_http["opens"] == opens
    assert (run / "semantic_results.jsonl").read_bytes() == saved


def test_dry_plan_cannot_be_promoted_into_native_collection(tmp_path, sdk_http):
    argv, run, _ = plan(tmp_path, "position")
    dry = ["--dry-run" if item == "--live" else item for item in argv]
    assert invoke(dry) == 0
    saved = (run / "run_manifest.json").read_bytes()
    with pytest.raises(ValueError, match="planned transport changed"):
        invoke(argv)
    assert sdk_http["opens"] == 0 and (run / "run_manifest.json").read_bytes() == saved
