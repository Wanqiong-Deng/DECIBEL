import asyncio
from pathlib import Path

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.collection.runner import run_experiment
from decision_bias.core.config import load_experiment_config
from decision_bias.core.io import write_jsonl
from decision_bias.design.cue_injection.conditions import frozen_rubric
from decision_bias.design.cue_injection.context_preparation import prepare_candidates
from decision_bias.design.cue_injection.experiment import SocialExperiment
from decision_bias.design.cue_injection.selected_protocol import derive_selected_case
from tests.support.clients import AnalysisClient
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import source_bundle


class FakeJudge(AnalysisClient):
    synthetic_transport = True


def test_selected_percentage_full_graph_and_no_generation_provider(tmp_path):
    source = convert(theory())
    _, source_path, audit = source_bundle(tmp_path, [source])
    case = derive_selected_case(source)
    prep = tmp_path / "preparation"
    frozen = tmp_path / "frozen.jsonl"
    config = load_experiment_config(
        Path("configs/experiments/materials/bandwagon_rules_v1.yaml")
    ).model_copy(
        update={
            "dataset_path": str(source_path),
            "source_audit_path": str(audit),
            "selection_split": "dev",
            "generated_contexts_path": str(frozen),
            "raw_attempts_path": str(prep / "raw_attempts.jsonl"),
        }
    )
    records = asyncio.run(prepare_candidates([case], config, frozen_rubric(config), None, prep))
    assert len(records) == 1 and records[0].semantic_validation is None
    assert records[0].origin == "local_template"
    write_jsonl(frozen, records)
    experiment = SocialExperiment(config)
    conditions = experiment.build_conditions([case])
    assert len(conditions) == 144
    run = tmp_path / "run"
    result = asyncio.run(
        run_experiment(
            cases=[case],
            conditions=conditions,
            repeat_ids=("r1", "r2", "r3"),
            run_dir=run,
            run_id="selected_percentage",
            experiment_config=config,
            stage="pilot",
            live=True,
            experiment_override=experiment,
            client_factory=FakeJudge,
        )
    )
    assert result["success"] == 432
    summary = analyze_run(run)
    assert summary["primary_inference"]["contrasts"]["bandwagon"]["included_group_count"] == 1
    assert summary["primary_inference"]["family_complete"] is False
