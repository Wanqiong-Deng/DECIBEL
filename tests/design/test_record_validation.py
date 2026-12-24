"""H003-R04: redundant identities must agree before analysis AND resume writes."""

import json
import shutil

import pytest

from decision_bias.analysis.target_runs import load_run
from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import ordered_json, sha256_file
from decision_bias.core.targets import load_target
from decision_bias.data.controlled import generate_cases
from decision_bias.design.targets import TargetChoiceExperiment
from tests.support.identity import IdentityClient


@pytest.fixture
async def run(tmp_path):
    cases = generate_cases()[:1]
    adapter = TargetChoiceExperiment(
        load_target("openai_luna"), collection_mode="synthetic_transport"
    )
    conditions = adapter.build_conditions(cases)
    client = IdentityClient(conditions)
    args = dict(
        cases=cases,
        conditions=conditions,
        repeat_ids=("r1", "r2"),
        run_dir=tmp_path,
        run_id="validated",
        live=True,
        client_factory=lambda: client,
        experiment_override=adapter,
    )
    assert (await run_experiment(**args))["success"] == 32
    return tmp_path, args, client


@pytest.mark.parametrize(
    "field,value",
    [
        ("expected_calls", 0),
        ("expected_calls", -1),
        ("case_count", 2),
        ("condition_count", 1),
        ("repeat_ids", []),
        ("repeat_ids", ["r1", "r1"]),
        ("repeat_ids", ["r1", ""]),
        ("model_id", "wrong"),
        ("rubric_id", "wrong"),
        ("rubric_version", "wrong"),
        ("seed", 1),
    ],
)
async def test_manifest_mismatch_rejected_before_statistics_and_writes(run, field, value):
    root, args, client = run
    path = root / "run_manifest.json"
    content = json.loads(path.read_text())
    content[field] = value
    path.write_text(json.dumps(content))
    before = {p.name: sha256_file(p) for p in root.iterdir() if p.is_file()}
    with pytest.raises(ValueError):
        load_run(root)
    if field not in ("case_count", "seed"):  # resume compares identity fields only
        with pytest.raises(ValueError):
            await run_experiment(**args)
    assert before == {p.name: sha256_file(p) for p in root.iterdir() if p.is_file()}
    assert client.calls == 32


@pytest.mark.parametrize("filename", ["raw_calls.jsonl", "semantic_results.jsonl"])
@pytest.mark.parametrize("field", ["run_id", "model_id", "rubric_id", "label_set"])
async def test_single_record_identity_rejected_before_statistics_and_recovery(run, filename, field):
    root, _, client = run
    path = root / filename
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    rows[0][field] = "wrong"
    path.write_text("".join(ordered_json(r) + "\n" for r in rows))
    before = {p.name: sha256_file(p) for p in root.iterdir() if p.is_file()}
    with pytest.raises(ValueError, match="identity mismatch"):
        load_run(root)
    assert before == {p.name: sha256_file(p) for p in root.iterdir() if p.is_file()}
    assert client.calls == 32


async def test_partial_failures_multiple_attempts_and_raw_recovery_remain_valid(run):
    root, args, client = run
    raw_path, mapped_path = root / "raw_calls.jsonl", root / "semantic_results.jsonl"
    # This case reconstructs a pre-H010 history. A recorded modern segment must
    # reject edited raw bytes; tests/results/test_provenance.py covers that rule.
    shutil.rmtree(root / "provenance")
    raw = [json.loads(s) for s in raw_path.read_text().splitlines()]
    mapped = [json.loads(s) for s in mapped_path.read_text().splitlines()]
    failed = {**raw[0], "status": "failure", "response": None, "failure_category": "refusal"}
    # Multiple failed attempts are evidence; they do not create additional successes.
    raw_path.write_text("".join(ordered_json(r) + "\n" for r in [failed, failed, *raw[1:]]))
    mapped_path.write_text("".join(ordered_json(r) + "\n" for r in mapped[1:]))
    _, _, results, attempts = load_run(root)
    assert len(results) == 31 and len(attempts) == 33
    assert (await run_experiment(**args))["success"] == 1
    assert client.calls == 33
    mapped_path.write_text("")
    assert (await run_experiment(**args))["skipped"] == 32
    assert client.calls == 33
    _, _, results, _ = load_run(root)
    assert len(results) == 32
    with raw_path.open("a") as stream:
        stream.write(ordered_json(raw[1]) + "\n")
    with pytest.raises(ValueError, match="duplicate successful"):
        load_run(root)
