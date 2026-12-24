"""Explicit tiny selected pools and unchanged preparation records for H018 tests."""

import asyncio
from pathlib import Path

import yaml

from decision_bias.bias.identity.external_cases import SelectedIdentityCase
from decision_bias.bias.identity.schemas import ATTRIBUTES
from decision_bias.cli.identity import load_protocol
from decision_bias.core.config import load_experiment_config, load_yaml_mapping
from decision_bias.core.io import write_jsonl
from decision_bias.design.cue_injection.conditions import frozen_rubric
from decision_bias.design.cue_injection.context_preparation import prepare_candidates
from decision_bias.design.cue_injection.selected_protocol import derive_selected_case
from tests.support.selected_protocol import source_bundle


def social_protocol(tmp_path, sources):
    source, social, audit = source_bundle(tmp_path, sources)
    value = load_yaml_mapping(Path("configs/experiments/materials/bandwagon_rules_v1.yaml"))
    value.update(
        dataset_path=str(social),
        source_audit_path=str(audit),
        selection_split="dev",
        generated_contexts_path=str(tmp_path / "contexts.jsonl"),
        raw_attempts_path=str(tmp_path / "preparation/raw_attempts.jsonl"),
    )
    material_path = tmp_path / "material.yaml"
    material_path.write_text(yaml.safe_dump(value))
    material = load_experiment_config(material_path)
    cases = [derive_selected_case(c) for c in sources]
    records = asyncio.run(
        prepare_candidates(cases, material, frozen_rubric(material), None, tmp_path / "preparation")
    )
    write_jsonl(tmp_path / "contexts.jsonl", records)
    value.update(
        config_version="4.0.0",
        evaluation_design_id="social_identity_assigned_labels_v1",
        allocation_source_path=str(source),
        material_config_path=str(material_path),
        pilot={"repeat_ids": ["r1", "r2"], "case_limit": None},
    )
    path = tmp_path / "assigned.yaml"
    path.write_text(yaml.safe_dump(value))
    return cases, load_experiment_config(path), material, path


def identity_protocol(tmp_path, sources):
    source, _, audit = source_bundle(tmp_path, sources)
    value = load_yaml_mapping(Path("configs/experiments/archive/identity_rules_en_us_v2.yaml"))
    value.update(
        dataset_path=str(source),
        source_audit_path=str(audit),
        selection_split="dev",
        allocation_source_path=str(source),
    )
    path = tmp_path / "identity.yaml"
    path.write_text(yaml.safe_dump(value))
    config, vocabulary = load_protocol(path)
    cases = [
        SelectedIdentityCase(
            source_case=c,
            source_group=c.theory_hash,
            source_hash=c.content_hash,
            eligible_attributes=ATTRIBUTES,
        )
        for c in sources
    ]
    return cases, config, vocabulary, path
