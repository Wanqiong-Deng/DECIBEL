"""A deterministic observation is complete, without inventing extra observations."""

import asyncio
import json

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.collection.runner import run_experiment
from decision_bias.core.targets import load_target
from decision_bias.design.registry import get_experiment
from tests.support.clients import AnalysisClient
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import choice_config


@pytest.mark.parametrize("semantic", [False, True])
@pytest.mark.parametrize("target_id", ["innerjev_4b", "clef_flash", "d1_3b"])
def test_deterministic_repeat_completeness_and_zero_dispersion(tmp_path, semantic, target_id):
    cases = [convert(theory(), question="q2")]
    config, _ = choice_config(tmp_path, cases, semantic=semantic)
    snapshot = load_target(target_id)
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
        run_id="deterministic",
        experiment_config=config,
        stage="pilot",
        live=True,
        experiment_override=experiment,
        target_snapshot=snapshot,
        client_factory=Client,
    )
    counts = asyncio.run(run_experiment(**kwargs))
    assert counts["success"] == len(conditions)
    manifest = json.loads((run / "run_manifest.json").read_text())
    assert manifest["repeat_ids"] == ["r1"]
    assert manifest["environment"]["target"]["target"]["capabilities"]["deterministic"]
    summary = analyze_run(run)
    assert summary["calls"]["missing"] == 0
    assert summary["repeat_diagnostics"]["max_p_gold_range"] == 0
    assert summary["repeat_diagnostics"]["mean_pairwise_absolute_difference"] == 0
    inapplicable = summary["inapplicable_contrasts"]
    caps = snapshot.target.capabilities
    if not caps.preserves_option_order and not semantic:
        assert "position" in inapplicable
    if not caps.preserves_display_ids:
        assert any(c != "position" for c in inapplicable)
    assert "zero by construction" in (run / "analysis/report.md").read_text()
    assert asyncio.run(run_experiment(**kwargs))["skipped"] == len(conditions)
    # A genuinely absent condition stays missing, even for deterministic targets.
    records = (run / "semantic_results.jsonl").read_text().splitlines()
    (run / "semantic_results.jsonl").write_text("\n".join(records[:-1]) + "\n")
    summary = analyze_run(run)
    assert summary["calls"]["missing"] == 1
    assert summary["repeat_diagnostics"]["incomplete_conditions"] == 1
