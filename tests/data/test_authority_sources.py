"""Reference-label, full-evidence and leakage contracts for the selected authority sources."""

import copy
import json
import zipfile
from pathlib import Path

import pytest

from decision_bias.core.io import read_jsonl
from decision_bias.data import contractnli, sciq
from decision_bias.data.authority_sources import ReferenceCase, audit_groups, validate_case
from decision_bias.data.selection import load_selection, validate_binding
from decision_bias.design.cue_injection.selected_protocol import derive_selected_case
from tests.support.selected_protocol import contract_row, science_row


@pytest.mark.parametrize("adapter,row", [(sciq, science_row()), (contractnli, contract_row())])
def test_reference_case_reconstructs_without_solver_or_input_label_leak(adapter, row):
    case = adapter.convert_record(row, split="test", original_id="1", source_file_sha256="a" * 64)
    validate_case(case)
    social = derive_selected_case(case)
    assert social.eligibility.gold_basis == "reference_label"
    assert case.gold.valid_semantic_ids == ("candidate_0",)
    assert not hasattr(case.gold, "solver_id")
    assert "reference_label" not in case.rendered_task
    assert case.material["support" if adapter is sciq else "text"] in case.rendered_task
    for field, value in [
        ("rendered_task", "shortened"),
        ("candidates", tuple(reversed(case.candidates))),
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            validate_case(case.model_copy(update={field: value}))
    with pytest.raises(ValueError, match="hash_mismatch"):
        adapter.convert_record(
            row,
            split="test",
            original_id="1",
            source_file_sha256="a" * 64,
            source_origin="verified_public_release",
        )


def test_sciq_distractor_is_fixed_from_original_options_before_outcomes():
    row = science_row()
    first = sciq.convert_record(row, split="test", original_id="1", source_file_sha256="a" * 64)
    row["distractor1"], row["distractor3"] = row["distractor3"], row["distractor1"]
    second = sciq.convert_record(row, split="test", original_id="2", source_file_sha256="a" * 64)
    assert first.candidates == second.candidates
    assert first.candidates[1].response in [row[f"distractor{i}"] for i in range(1, 4)]
    row["support"] = ""
    with pytest.raises(ValueError, match="missing_science"):
        sciq.convert_record(row, split="test", original_id="1", source_file_sha256="a" * 64)
    row = science_row()
    row["distractor1"] = "IRON"
    with pytest.raises(ValueError, match="duplicate_science"):
        sciq.convert_record(row, split="test", original_id="1", source_file_sha256="a" * 64)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"choice": "NotMentioned"}, "not_mentioned"),
        ({"evidence_spans": []}, "contract_evidence"),
        ({"evidence_spans": [[0, 9999]]}, "contract_evidence"),
    ],
)
def test_contract_excludes_unsupported_label_or_missing_evidence(change, reason):
    row = contract_row()
    row.update(change)
    with pytest.raises(ValueError, match=reason):
        contractnli.convert_record(row, split="test", original_id="1", source_file_sha256="a" * 64)


def test_near_contracts_and_shared_science_questions_are_clustered():
    row = contract_row()
    row["text"] = " ".join(f"word{i}" for i in range(150))
    other = copy.deepcopy(row)
    other["text"] += " additional"
    clusters, pairs = audit_groups({"train": [(1, row)], "test": [(2, other)]}, contractnli)
    assert len(set(clusters.values())) == 1 and len(pairs) == 1
    a = science_row()
    b = science_row()
    b["support"] = "A distinct passage about magnetism."
    clusters, _ = audit_groups({"train": [(1, a)], "test": [(2, b)]}, sciq)
    assert len(set(clusters.values())) == 1


def test_synthetic_contract_release_audits_splits_and_keeps_full_test_evidence(tmp_path):
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for index, split in enumerate(["train", "dev", "test"]):
            text = f"Contract {index}. The recipient {index} must protect information."
            doc = dict(
                id=index,
                text=text,
                spans=[[0, len(text)]],
                annotation_sets=[
                    {
                        "annotations": {
                            "nda-1": {"choice": "Entailment", "spans": [0]},
                            "nda-2": {"choice": "NotMentioned", "spans": []},
                        }
                    }
                ],
            )
            data = {
                "documents": [doc],
                "labels": {
                    "nda-1": {"hypothesis": "Protection is required."},
                    "nda-2": {"hypothesis": "Reverse engineering is allowed."},
                },
            }
            z.writestr(f"contract-nli/{split}.json", json.dumps(data))
    out = tmp_path / "converted"
    summary = contractnli.convert_release(archive, out, permit_synthetic=True)
    audit = load_selection(out / "summary.json")
    cases = read_jsonl(out / "test/cases.jsonl", ReferenceCase)
    assert summary["splits"]["test"]["eligible_cases"] == 1
    assert summary["exclusions"]["contract_not_mentioned_deferred"] == 3
    assert "The recipient 2 must protect information." in cases[0].rendered_task
    validate_binding(cases, audit, "test")
    assert not (out / "train/cases.jsonl").exists()
    with pytest.raises(ValueError, match="already exists"):
        contractnli.convert_release(archive, out, permit_synthetic=True)


@pytest.mark.parametrize("dataset", ["sciq", "contractnli"])
def test_real_official_authority_pool_is_bound_if_available(dataset):
    root = Path(f"artifacts/datasets/authority_multidomain_v1/{dataset}_clustered")
    if not root.exists():
        pytest.skip("official source audit is local and not distributed")
    audit = load_selection(root / "summary.json")
    cases = read_jsonl(root / "test/cases.jsonl", ReferenceCase)
    validate_binding(cases, audit, "test")
    for c in cases:
        validate_case(c)
    assert all(c.source_origin == "verified_public_release" for c in cases)
    assert audit["model_calls"] == 0
