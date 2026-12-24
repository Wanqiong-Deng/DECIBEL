"""Single-presentation protocols."""

import asyncio
from pathlib import Path

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.bias.identity.experiment import IdentityExperiment
from decision_bias.bias.identity.external_cases import CompactIdentityConfig
from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import ordered_json, read_jsonl
from decision_bias.core.targets import load_target
from decision_bias.design.cue_injection.experiment import SocialExperiment
from decision_bias.design.cue_injection.selected_protocol import CompactPercentage
from tests.support.assigned_protocol import identity_protocol, social_protocol
from tests.support.clients import AnalysisClient
from tests.support.ruletaker import convert, theory


class FakeJudge(AnalysisClient):
    synthetic_transport = True

    async def preflight(self):
        return None


def compact(config, kind):
    return kind.model_validate(
        {
            **config.model_dump(),
            "config_version": "5.0.0",
            "evaluation_design_id": "single_presentation_v1",
            "pilot": {"repeat_ids": ["r1"], "case_limit": None},
        }
    )


def collect(directory, adapter, cases, *, factory=FakeJudge):
    conditions = adapter.build_conditions(cases)
    return asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=directory,
            run_id=directory.name,
            repeat_ids=adapter.config.pilot.repeat_ids,
            experiment_override=adapter,
            experiment_config=adapter.config if adapter.experiment_id != "b10_identity" else None,
            stage="pilot" if adapter.experiment_id != "b10_identity" else None,
            live=True,
            client_factory=factory,
        )
    )


@pytest.mark.parametrize(
    "route,expected,version", [("bandwagon", 9, "21.0.0"), ("identity", 39, "22.0.0")]
)
def test_one_presentation_one_control_and_one_repeat(tmp_path, route, expected, version):
    if route == "bandwagon":
        cases, old, _, _ = social_protocol(tmp_path, [convert(theory())])
        adapter = SocialExperiment(compact(old, CompactPercentage))
        prior = SocialExperiment(old)
    else:
        cases, old, vocabulary, _ = identity_protocol(tmp_path, [convert(theory())])
        adapter = IdentityExperiment(
            load_target(old.target_id), compact(old, CompactIdentityConfig), vocabulary
        )
        prior = IdentityExperiment(load_target(old.target_id), old, vocabulary)
    wanted = adapter.build_conditions(cases)
    previous = {c.condition_id: c for c in prior.build_conditions(cases)}
    assert len(wanted) == expected
    assert (
        len(
            {
                (c.label_set, c.factors.criteria_enumeration_order, c.factors.label_mapping)
                for c in wanted
            }
        )
        == 1
    )
    assert all(
        ordered_json(c.request) == ordered_json(previous[c.condition_id].request) for c in wanted
    )
    directory = tmp_path / "compact"
    assert collect(directory, adapter, cases)["success"] == expected
    summary = analyze_run(directory)
    assert summary["run_manifest_version"] == version
    assert summary["calls"]["expected"] == summary["calls"]["valid"] == expected
    assert summary["calls"]["missing"] == 0
    assert summary["label_allocation"]["presentations_per_cue"] == 1
    assert summary["repeat_diagnostics"]["probability_comparable_conditions"] == 0
    assert analyze_run(directory)["calls"]["valid"] == expected
    before = (directory / "raw_calls.jsonl").read_bytes()
    assert collect(directory, adapter, cases)["skipped"] == expected
    assert (directory / "raw_calls.jsonl").read_bytes() == before


def test_compact_preparation_reuses_existing_material_without_regeneration(tmp_path):
    from decision_bias.design.cue_injection.conditions import frozen_rubric
    from decision_bias.design.cue_injection.context_preparation import prepare_candidates

    cases, old, material, _ = social_protocol(tmp_path, [convert(theory())])
    config = compact(old, CompactPercentage)
    raw = tmp_path / "preparation/raw_attempts.jsonl"
    assert not raw.exists()
    records = asyncio.run(
        prepare_candidates(cases, config, frozen_rubric(config), None, tmp_path / "preparation")
    )
    assert len(records) == 1
    assert records == read_jsonl(Path(material.generated_contexts_path), type(records[0]))
    assert not raw.exists()
