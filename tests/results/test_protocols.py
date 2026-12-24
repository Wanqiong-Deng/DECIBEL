import asyncio
import json

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.collection.runner import run_experiment
from decision_bias.results.snapshot import export_snapshot
from tests.support.results import tree_hashes


@pytest.mark.parametrize("target", ["jev_1_13", "openai_luna", "cloudflare_clef"])
def test_native_target_snapshots_preserve_their_own_contracts(tmp_path, target):
    from decision_bias.core.targets import load_target
    from decision_bias.data.controlled import generate_cases
    from decision_bias.design.targets import TargetChoiceExperiment
    from tests.support.identity import IdentityClient

    adapter = TargetChoiceExperiment(load_target(target), collection_mode="synthetic_transport")
    cases = generate_cases()[:1]
    conditions = adapter.build_conditions(cases)
    client = IdentityClient(conditions)
    directory = tmp_path / "run"
    asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=directory,
            run_id="native_target",
            repeat_ids=("r1",),
            live=True,
            experiment_override=adapter,
            client_factory=lambda: client,
        )
    )
    analyze_run(directory)
    before = tree_hashes(directory)
    export_snapshot([directory], "native", tmp_path / "results")
    snapshot = json.loads((tmp_path / "results/native/snapshot_manifest.json").read_text())
    assert snapshot["runs"][0]["valid_calls"] == len(conditions)
    assert tree_hashes(directory) == before


def test_identity_is_separately_indexed_and_never_pooled_into_bias_total(tmp_path):
    from tests.support.identity import IdentityClient, selected_identity

    adapter, cases = selected_identity(tmp_path / "source")
    conditions = adapter.build_conditions(cases)
    client = IdentityClient(conditions)
    directory = tmp_path / "run"
    asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=directory,
            run_id="identity",
            repeat_ids=adapter.config.pilot.repeat_ids,
            live=True,
            experiment_override=adapter,
            client_factory=lambda: client,
        )
    )
    analyze_run(directory)
    export_snapshot([directory], "identity", tmp_path / "results")
    catalog = (tmp_path / "results/catalog.csv").read_text().splitlines()
    assert len(catalog) == 2 and ",identity," in catalog[1]
    # Synthetic identity runs never enter the bias effect table.
    assert len((tmp_path / "results/effects.csv").read_text().splitlines()) == 1


def test_legacy_v7_caption_is_frozen_while_new_runs_keep_english_display(tmp_path):
    from decision_bias.core.module_labels import LEGACY_OPTION_MODULE_LABEL, MODULE_NAMES
    from decision_bias.core.targets import load_target
    from decision_bias.data.controlled import generate_cases
    from decision_bias.design.targets import TargetChoiceExperiment

    adapter = TargetChoiceExperiment(load_target("openai_luna"))
    cases = generate_cases()[:1]
    asyncio.run(
        run_experiment(
            cases=cases,
            conditions=adapter.build_conditions(cases),
            run_dir=tmp_path,
            run_id="caption",
            repeat_ids=("r1",),
            live=False,
            experiment_override=adapter,
        )
    )
    assert analyze_run(tmp_path)["module"] == MODULE_NAMES["native_choice_targets"]
    path = tmp_path / "run_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["environment"].pop("report_module")
    path.write_text(json.dumps(manifest))
    assert analyze_run(tmp_path)["module"] == LEGACY_OPTION_MODULE_LABEL
