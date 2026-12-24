"""Length admission removes whole paired cases and survives frozen resume."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.collection.input_limits import filter_native_inputs
from decision_bias.collection.runner import run_experiment
from decision_bias.core.schemas import load_run_manifest
from decision_bias.core.targets import load_target
from decision_bias.design.condition_sequence import CaseConditions, JsonlConditions
from decision_bias.design.registry import get_experiment
from tests.support.clients import AnalysisClient
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import choice_config


def test_length_boundary_keeps_every_condition_of_eligible_cases():
    cases = [SimpleNamespace(case_id=k) for k in ("a", "b", "c")]
    plan = CaseConditions(
        cases,
        lambda c: [SimpleNamespace(case_id=c.case_id, order=order) for order in ("AB", "BA")],
        2,
    )
    kept, filtered, record = filter_native_inputs(
        cases,
        plan,
        dict(
            max_input_tokens=10,
            case_max_tokens={"a": 10, "b": 11, "c": 3},
            audit_sha256="fixture",
        ),
    )
    assert [c.case_id for c in kept] == ["a", "c"]
    assert [(c.case_id, c.order) for c in filtered] == [
        ("a", "AB"),
        ("a", "BA"),
        ("c", "AB"),
        ("c", "BA"),
    ]
    assert record["dropped_case_ids"] == ["b"]
    assert (record["dropped_count"], record["total_cases"], record["eligible_cases"]) == (1, 3, 2)


@pytest.mark.parametrize("semantic", [False, True])
def test_filtered_native_plan_reports_exclusions_and_resumes(tmp_path, monkeypatch, semantic):
    from decision_bias.data import selection

    monkeypatch.setattr(selection, "PARTIAL_RUN", False)
    other = theory()
    other["id"] = "another_theory"
    other["triples"]["t1"] = {"text": "Bob is red.", "representation": '("Bob" "is" "red" "+")'}
    cases = [convert(theory(), question="q1"), convert(other, question="q2")]
    config, _ = choice_config(tmp_path, cases, semantic=semantic)
    snapshot = load_target("innerjev_4b")
    config = config.model_copy(update={"model_id": snapshot.target.requested_model})
    experiment = get_experiment("native_choice", config)
    conditions = experiment.build_conditions(cases)

    class Client(AnalysisClient):
        async def call(self, request):
            response = await super().call(request)
            return {**response, "model": snapshot.target.requested_model}

    run = tmp_path / "run"
    kwargs = dict(
        cases=cases,
        conditions=conditions,
        run_dir=run,
        run_id="eligible",
        experiment_config=config,
        stage="pilot",
        live=True,
        experiment_override=experiment,
        target_snapshot=snapshot,
        client_factory=Client,
        input_lengths=dict(
            max_input_tokens=10,
            case_max_tokens={cases[0].case_id: 10, cases[1].case_id: 11},
            audit_sha256="fixture",
        ),
    )
    counts = asyncio.run(run_experiment(**kwargs))
    assert counts["success"] == config.conditions_per_case
    manifest = load_run_manifest(run)
    record = json.loads((run / "input_filter.json").read_text())
    assert manifest.case_count == 1
    assert manifest.environment["input_filter"] == record
    assert record["dropped_case_ids"] == [cases[1].case_id]
    summary = analyze_run(run)
    assert summary["calls"]["missing"] == 0
    assert summary["input_filter"]["dropped_count"] == 1
    assert "dropped 1 of 2 cases" in (run / "analysis/report.md").read_text()
    experiment.frozen_manifest = manifest
    kwargs.update(
        cases=cases[:1],
        conditions=JsonlConditions(run / "conditions.jsonl", experiment.condition_type),
    )
    assert asyncio.run(run_experiment(**kwargs))["skipped"] == config.conditions_per_case
    assert json.loads((run / "input_filter.json").read_text()) == record
