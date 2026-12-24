from __future__ import annotations

import json

import httpx2
import pytest

from decision_bias.analysis.target_runs import analyze_run
from decision_bias.collection.runner import execution_key, run_experiment
from decision_bias.core.io import ordered_json
from decision_bias.core.targets import load_target
from decision_bias.data.controlled import generate_cases
from decision_bias.design.targets import TargetChoiceExperiment
from decision_bias.judges.registry import client_factory
from tests.support.providers import native_answer as native_answer


@pytest.mark.parametrize("target_id", ["openai_luna", "cloudflare_clef"])
async def test_actual_http_body_all_presentations_resume_and_analysis(
    tmp_path, monkeypatch, target_id
):
    snapshot = load_target(target_id)
    monkeypatch.setenv(snapshot.profile.api_key_env, "synthetic-key-never-log")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "synthetic-account")
    monkeypatch.setattr("decision_bias.judges.clients.http_transport.load_local_env", lambda: None)
    adapter = TargetChoiceExperiment(snapshot, collection_mode="synthetic_transport")
    cases = generate_cases()[:1]
    conditions = adapter.build_conditions(cases)
    captured = []

    async def handle(request):
        assert request.method == "POST" and "/models" not in request.url.path
        body = json.loads(request.content)
        captured.append(request.content.decode())
        return httpx2.Response(
            200,
            json=native_answer(body, snapshot.target.provider),
            headers={"x-request-id": "synthetic-request"},
        )

    factory = client_factory(snapshot, transport=httpx2.MockTransport(handle))
    args = dict(
        cases=cases,
        conditions=conditions,
        repeat_ids=("r1", "r2"),
        run_dir=tmp_path,
        run_id="synthetic",
        live=True,
        concurrency=3,
        client_factory=factory,
        experiment_override=adapter,
    )
    first = await run_experiment(**args)
    assert first["success"] == 32
    assert len(captured) == 32
    assert {s for s in captured} == {ordered_json(c.request) for c in conditions}
    assert (await run_experiment(**args))["skipped"] == 32
    # Recover a crash between raw success and mapping without another HTTP call.
    (tmp_path / "semantic_results.jsonl").write_text("")
    assert (await run_experiment(**args))["skipped"] == 32
    assert len(captured) == 32
    summary = analyze_run(tmp_path)
    assert summary["coverage"]["complete_cells"] == 16
    before = {p.name: p.read_bytes() for p in (tmp_path / "analysis").iterdir()}
    assert analyze_run(tmp_path) == summary
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "analysis").iterdir()}
    for path in tmp_path.rglob("*.json*"):
        assert "synthetic-key-never-log" not in path.read_text()
    changed = snapshot.model_copy(update={"config_hash": "changed"})
    changed_adapter = TargetChoiceExperiment(changed)
    with pytest.raises(ValueError):
        await run_experiment(**{**args, "experiment_override": changed_adapter})
    # A result from another target can never share the execution key.
    other = TargetChoiceExperiment(load_target("jev_1_13")).build_conditions(cases)[0]
    assert execution_key("synthetic", other, "r1") != execution_key(
        "synthetic", conditions[0], "r1"
    )


async def test_real_transport_cannot_be_unlocked_by_synthetic_mode(tmp_path):
    snapshot = load_target("openai_luna")
    adapter = TargetChoiceExperiment(snapshot, collection_mode="synthetic_transport")
    cases = generate_cases()[:1]
    with pytest.raises(ValueError, match="live collection is not enabled"):
        await run_experiment(
            cases=cases,
            conditions=adapter.build_conditions(cases),
            repeat_ids=("r1",),
            run_dir=tmp_path,
            run_id="blocked",
            live=True,
            experiment_override=adapter,
            client_factory=client_factory(snapshot),
        )
    assert not (tmp_path / "raw_calls.jsonl").exists()
