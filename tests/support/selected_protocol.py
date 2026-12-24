"""Tiny explicit synthetic input bundles for selected-protocol integration tests."""

import json
from pathlib import Path

import yaml

from decision_bias.core.config import load_experiment_config, load_yaml_mapping
from decision_bias.core.io import sha256_file, write_jsonl
from decision_bias.design.cue_injection.selected_protocol import derive_selected_case


def source_bundle(tmp_path, cases):
    source = tmp_path / "source.jsonl"
    social = tmp_path / "social.jsonl"
    write_jsonl(source, cases)
    write_jsonl(social, [derive_selected_case(c) for c in cases])
    first = cases[0]
    manifest = {
        "schema_version": "2.0.0",
        "protocol_id": "first_batch_20261102",
        "status": "selected_dataset",
        "source_origin": "synthetic_fixture",
        "release": first.release,
        "archive_sha256": first.archive_sha256,
        "splits": {
            "dev": {
                "candidate_cases": len(cases),
                "cases_sha256": sha256_file(source),
                "social_cases_sha256": sha256_file(social),
            }
        },
    }
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps(manifest))
    return source, social, audit


def choice_config(tmp_path, cases, *, semantic=False):
    source, _, audit = source_bundle(tmp_path, cases)
    name = "semantic_labels_rules_v1.yaml" if semantic else "position_and_labels_rules_v1.yaml"
    value = load_yaml_mapping(Path("configs/experiments") / name)
    value.update(
        dataset_path=str(source),
        source_audit_path=str(audit),
        selection_split="dev",
        manifest_path=str(tmp_path / "conditions.jsonl"),
    )
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value))
    return load_experiment_config(path), path


def financial_record():
    return {
        "id": "EXAMPLE/2020/page_1.pdf-1",
        "pre_text": ["Dollar amounts are in millions."],
        "post_text": [],
        "table": [["USD in millions", "2019", "2020"], ["revenue", "$ 100", "$ 120"]],
        "qa": {
            "question": "what was the percentage increase in revenue from 2019 to 2020?",
            "program": "subtract(120, 100), divide(#0, 100)",
            "exe_ans": 0.2,
            "answer": "20%",
        },
    }


def science_row():
    return dict(
        question="Which material is magnetic?",
        support="Iron is magnetic; wood is not.",
        correct_answer="iron",
        distractor1="wood",
        distractor2="glass",
        distractor3="paper",
    )


def contract_row():
    text = (
        "AGREEMENT\nThe recipient must protect information.\n"
        "Definitions and exceptions remain applicable."
    )
    return dict(
        text=text,
        hypothesis="The recipient must protect information.",
        hypothesis_id="nda-1",
        document_id=1,
        choice="Entailment",
        evidence_spans=[[10, 48]],
    )
