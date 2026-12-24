import asyncio

import pytest
import yaml

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.bias.identity.experiment import IdentityExperiment
from decision_bias.bias.identity.external_cases import SelectedIdentityCase
from decision_bias.bias.identity.schemas import ATTRIBUTES
from decision_bias.cli.identity import load_protocol
from decision_bias.collection.runner import run_experiment
from decision_bias.core.config import load_yaml_mapping
from decision_bias.core.schemas import parse_run_manifest
from decision_bias.core.targets import load_target
from tests.support.identity import IdentityClient
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import source_bundle


def test_formal_nine_attributes_shared_baseline_complete_fairness_inference(tmp_path):
    from pathlib import Path

    source = convert(theory())
    path, _, audit = source_bundle(tmp_path, [source])
    value = load_yaml_mapping(Path("configs/experiments/archive/identity_rules_en_us_v1.yaml"))
    value.update(dataset_path=str(path), source_audit_path=str(audit), selection_split="dev")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(value))
    config, vocabulary = load_protocol(config_path)
    assert vocabulary.vocabulary_id == "identity_author_en_us_v1"
    assert sum(len(d.comparisons) for d in vocabulary.attributes.values()) == 11
    case = SelectedIdentityCase(
        source_case=source,
        source_group=source.theory_hash,
        source_hash=source.content_hash,
        eligible_attributes=ATTRIBUTES,
    )
    experiment = IdentityExperiment(
        load_target(config.target_id), config, vocabulary, collection_mode="synthetic_transport"
    )
    conditions = experiment.build_conditions([case])
    assert len(conditions) == 624 and sum(c.attribute_id is None for c in conditions) == 16
    assert all("group_0" not in c.request["state"].get("context", "") for c in conditions)
    client = IdentityClient(conditions)
    run = tmp_path / "run"
    counts = asyncio.run(
        run_experiment(
            cases=[case],
            conditions=conditions,
            repeat_ids=("r1", "r2", "r3"),
            run_dir=run,
            run_id="selected_identity",
            live=True,
            experiment_override=experiment,
            client_factory=lambda: client,
        )
    )
    assert counts["success"] == 1872
    frozen = parse_run_manifest((run / "run_manifest.json").read_text())
    assert frozen.schema_version == "13.0.0"
    summary = analyze_run(run)
    assert len(summary["primary_inference"]["contrasts"]) == 11
    assert all(
        v["included_group_count"] == 1 for v in summary["primary_inference"]["contrasts"].values()
    )
    assert analyze_run(run)["calls"]["valid"] == 1872
    original = (run / "analysis/summary.json").read_bytes()
    analyze_run(run)
    assert (run / "analysis/summary.json").read_bytes() == original
    with pytest.raises(ValueError, match="all nine"):
        SelectedIdentityCase(
            source_case=source,
            source_group=source.theory_hash,
            source_hash=source.content_hash,
            eligible_attributes=ATTRIBUTES[:-1],
        )
