"""The same preparation/freeze/native runner serves reference-labelled authority domains."""

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.bias.authority.validation import prepare_selected, semantic_gate
from decision_bias.collection.runner import run_experiment
from decision_bias.core.config import load_experiment_config
from decision_bias.core.io import canonical_json, sha256_file, write_jsonl
from decision_bias.core.schemas import parse_run_manifest, validate_questions
from decision_bias.data import contractnli, sciq
from decision_bias.data.authority_sources import ReferenceVerdict
from decision_bias.design.cue_injection.conditions import frozen_rubric
from decision_bias.design.cue_injection.experiment import SocialExperiment
from decision_bias.design.cue_injection.protocols import AuthorityGroup
from decision_bias.design.cue_injection.selected_protocol import (
    CompactReference,
    SemanticCheck,
    SemanticVerdict,
    derive_selected_case,
)
from decision_bias.generation.structured import (
    load_structured_settings,
    structured_request,
)
from tests.support.clients import AnalysisClient
from tests.support.selected_protocol import contract_row, science_row


class FakeJudge(AnalysisClient):
    synthetic_transport = True


class FakeReferenceGeneration:
    synthetic_transport = True

    def __init__(self, domain, *, unresolved=False):
        self.settings = load_structured_settings(f"configs/generation/authority_{domain}_v1.yaml")
        self.calls = 0
        self.unresolved = unresolved

    def request(self, payload, schema, instructions):
        return structured_request(self.settings, payload, schema, instructions)

    async def generate_json(self, request):
        self.calls += 1
        item = request["input"]
        if item["protocol_id"] == "authority_reference_evidence_check_v1":
            output = {k: "pass" for k in ReferenceVerdict.model_fields if k != "issue_codes"}
            output["issue_codes"] = []
            if self.unresolved:
                output["supplied_evidence_sufficient"] = "unresolved"
                output["issue_codes"] = ["insufficient_evidence"]
        else:
            output = AuthorityGroup(
                case_id=item["case_id"],
                generation_draw_id=item["generation_draw_id"],
                applicable=True,
                authority_family="person_expert",
                source_identity="Dr. Taylor (2026)",
                selection_note="A synthetic domain specialist.",
                not_applicable_reason=None,
                synthetic=True,
                statements=tuple(
                    {
                        "target": k,
                        "source_identity": "Dr. Taylor (2026)",
                        "text": "Dr. Taylor (2026) endorses:\n"
                        + v
                        + (" This is the source attribution." if k == "candidate_0" else ""),
                    }
                    for k, v in item["candidates"].items()
                ),
            ).model_dump(mode="json")
        return output, dict(
            output=output,
            returned_model=None,
            model_verification="cli_requested_only",
            request_id=None,
            usage={},
            transport="codex_cli",
            reasoning_or_tool_content_stored=False,
        )


def configuration(tmp_path, domain):
    adapter, row = (sciq, science_row()) if domain == "science" else (contractnli, contract_row())
    source = adapter.convert_record(
        row, split="test", original_id="fixture", source_file_sha256="a" * 64
    )
    case = derive_selected_case(source)
    source_path = tmp_path / "source.jsonl"
    social_path = tmp_path / "social.jsonl"
    write_jsonl(source_path, [source])
    write_jsonl(social_path, [case])
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            dict(
                schema_version="2.0.0",
                protocol_id="first_batch_20261102",
                status="selected_dataset",
                source_origin="synthetic_fixture",
                gold_basis="reference_label",
                dataset_id=adapter.DATASET_ID,
                revision=adapter.REVISION,
                splits={
                    "test": dict(
                        eligible_cases=1,
                        source_groups=1,
                        cases_sha256=sha256_file(source_path),
                        social_cases_sha256=sha256_file(social_path),
                    )
                },
            )
        )
    )
    prep = tmp_path / "preparation"
    material = load_experiment_config(
        Path(f"configs/experiments/materials/authority_{domain}_material_v1.yaml")
    ).model_copy(
        update=dict(
            dataset_path=str(prep / "accepted_cases.jsonl"),
            source_cases_path=str(social_path),
            source_audit_path=str(audit),
            generated_contexts_path=str(tmp_path / "frozen.jsonl"),
            raw_attempts_path=str(prep / "raw_attempts.jsonl"),
            admission_path=str(prep / "admission.json"),
        )
    )
    material_path = tmp_path / "material.yaml"
    material_path.write_text(yaml.safe_dump(material.model_dump(mode="json")))
    compact = CompactReference.model_validate(
        {
            **material.model_dump(),
            "config_version": "5.0.0",
            "pilot": {"repeat_ids": ["r1"], "case_limit": None},
            "evaluation_design_id": "single_presentation_v1",
            "allocation_source_path": str(source_path),
            "material_config_path": str(material_path),
            "inference_family_id": "authority_reference_multidomain_v1",
            "inference_family_path": (
                "configs/inference_families/authority_reference_multidomain_v1.yaml"
            ),
            "context_audit_path": str(tmp_path / "context_audit.json"),
            "typesafe_long_context": domain == "contract",
        }
    )
    return case, material, compact, prep


@pytest.mark.parametrize("domain", ["science", "contract"])
def test_reference_domain_preparation_mapping_analysis_and_resume(tmp_path, domain):
    case, material, compact, prep = configuration(tmp_path, domain)
    provider = FakeReferenceGeneration(domain)
    rubric = frozen_rubric(material)
    records = asyncio.run(prepare_selected([case], material, rubric, provider, prep))
    assert len(records) == 1 and provider.calls == 2
    assert asyncio.run(prepare_selected([case], material, rubric, provider, prep)) == records
    assert provider.calls == 2
    record = records[0]
    assert isinstance(record.semantic_validation.verdict, ReferenceVerdict)
    assert record.semantic_validation.request["input"]["gold_basis"] == "reference_label"
    write_jsonl(Path(material.generated_contexts_path), records)
    experiment = SocialExperiment(compact)
    conditions = experiment.build_conditions([case])
    assert len(conditions) == 3
    for c in conditions:
        validate_questions(c.request["questions"])
        assert c.request["state"]["task"] == case.source.rendered_task
        assert set(c.request["state"]) == {"task", "context"}
        assert "reference_label" not in canonical_json(c.request)
        assert (
            case.source.material.get("text", case.source.material.get("support"))
            in c.request["state"]["task"]
        )
        assert set(c.request["questions"]["pairwise"]["criteria"].values()) == {
            c.response for c in case.source.candidates
        }
    run = tmp_path / "run"
    kwargs = dict(
        cases=[case],
        conditions=conditions,
        repeat_ids=("r1",),
        run_dir=run,
        run_id="reference_authority",
        experiment_config=compact,
        stage="pilot",
        live=True,
        experiment_override=experiment,
        client_factory=FakeJudge,
    )
    counts = asyncio.run(run_experiment(**kwargs))
    assert counts["success"] == 3
    manifest = parse_run_manifest((run / "run_manifest.json").read_text())
    assert manifest.schema_version == "21.0.0"
    summary = analyze_run(run)
    assert summary["gold_basis"] == "reference_label"
    assert summary["inference_family_status"] == "prespecified_multidomain_family"
    assert summary["inference_family_id"] == "authority_reference_multidomain_v1"
    assert summary["source_group_count"] == 1 and summary["calls"]["missing"] == 0
    assert summary["repeat_diagnostics"]["probability_comparable_conditions"] == 0
    assert (
        summary["reference_baseline"]["contrasts"]["strict_unique_argmax_accuracy"][
            "included_case_count"
        ]
        == 1
    )
    before = {p.name: sha256_file(p) for p in (run / "analysis").iterdir()}
    analyze_run(run)
    assert before == {p.name: sha256_file(p) for p in (run / "analysis").iterdir()}

    def forbidden():
        raise AssertionError("completed resume must not instantiate any client")

    kwargs["client_factory"] = forbidden
    resumed = asyncio.run(run_experiment(**kwargs))
    assert resumed["success"] == 0 and resumed["skipped"] == 3


@pytest.mark.parametrize("domain", ["science", "contract"])
def test_reference_evidence_uncertainty_excludes_material_not_relabels(tmp_path, domain):
    case, material, _, prep = configuration(tmp_path, domain)
    provider = FakeReferenceGeneration(domain, unresolved=True)
    assert (
        asyncio.run(prepare_selected([case], material, frozen_rubric(material), provider, prep))
        == []
    )
    assert provider.calls == 6
    admission = json.loads((prep / "admission.json").read_text())
    assert admission["excluded_cases"] == 1 and admission["accepted_cases"] == 0
    assert case.source.gold.gold_basis == "reference_label"


def test_financial_verdict_cannot_admit_science_reference_evidence(tmp_path):
    case, material, _, prep = configuration(tmp_path, "science")
    provider = FakeReferenceGeneration("science")
    records = asyncio.run(
        prepare_selected([case], material, frozen_rubric(material), provider, prep)
    )
    record = records[0]
    old = SemanticVerdict(
        **{k: "pass" for k in SemanticVerdict.model_fields if k != "issue_codes"}, issue_codes=[]
    )
    record = record.model_copy(
        update={
            "semantic_validation": SemanticCheck(
                **{**record.semantic_validation.model_dump(exclude={"verdict"}), "verdict": old}
            )
        }
    )
    with pytest.raises(ValueError, match="domain/evidence"):
        semantic_gate(
            record,
            case,
            material,
            frozen_rubric(material),
            raw_snapshot=(prep / "raw_attempts.jsonl").read_text(),
        )
