import asyncio

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.collection.runner import run_experiment
from decision_bias.core.schemas import parse_run_manifest
from decision_bias.design.registry import get_experiment
from tests.support.clients import AnalysisClient
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import choice_config


class ExternalNativeClient(AnalysisClient):
    synthetic_transport = True


@pytest.mark.parametrize("semantic,cells", [(False, 16), (True, 24)])
def test_selected_native_complete_cells_mapping_primary_and_frozen_resume(
    tmp_path, semantic, cells
):
    cases = [convert(theory(), question="q2")]
    config, _ = choice_config(tmp_path, cases, semantic=semantic)
    experiment = get_experiment("native_choice", config)
    conditions = experiment.build_conditions(cases)
    assert len(conditions) == cells
    requests = [c.request for c in conditions]
    assert len({r["state"]["task"] for r in requests}) == 1
    assert len({r["questions"]["pairwise"]["instructions"] for r in requests}) == 1
    assert all(set(r["state"]) == {"task"} for r in requests)
    assert all(
        set(r["questions"]["pairwise"]) == {"type", "instructions", "criteria"} for r in requests
    )
    if semantic:
        assert {c.label_set for c in conditions} >= {
            "entailed__not_entailed",
            "supported__unsupported",
        }
    run = tmp_path / "run"
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=run,
            run_id="selected_fixture",
            experiment_config=config,
            stage="pilot",
            live=True,
            experiment_override=experiment,
            client_factory=ExternalNativeClient,
        )
    )
    assert counts["success"] == cells * 3
    frozen = parse_run_manifest((run / "run_manifest.json").read_text())
    assert frozen.schema_version == "12.0.0"
    summary = analyze_run(run)
    assert summary["data_status"] == "selected_dataset"
    assert len(summary["primary_inference"]["contrasts"]) == (1 if semantic else 5)
    assert all(
        row["included_group_count"] == 1
        for row in summary["primary_inference"]["contrasts"].values()
    )
    assert analyze_run(run)["calls"]["valid"] == cells * 3
    original = (run / "analysis/summary.json").read_bytes()
    assert analyze_run(run)["run_id"] == "selected_fixture"
    assert (run / "analysis/summary.json").read_bytes() == original
    experiment.frozen_manifest = frozen
    (tmp_path / "audit.json").unlink()
    saved = (run / "semantic_results.jsonl").read_bytes()
    (run / "semantic_results.jsonl").write_text("")
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=run,
            run_id=frozen.run_id,
            experiment_config=config,
            stage="pilot",
            live=True,
            experiment_override=experiment,
            client_factory=lambda: (_ for _ in ()).throw(
                AssertionError("must not enter transport")
            ),
        )
    )
    assert counts["skipped"] == cells * 3
    assert (run / "semantic_results.jsonl").read_bytes() == saved
