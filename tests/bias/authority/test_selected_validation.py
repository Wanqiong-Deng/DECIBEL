import asyncio
import json
from pathlib import Path

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.bias.authority.validation import (
    deterministic_checks,
    prepare_selected,
    semantic_gate,
)
from decision_bias.collection.runner import run_experiment
from decision_bias.core.config import load_experiment_config
from decision_bias.core.io import sha256_file, write_jsonl
from decision_bias.data.finqa import convert_record
from decision_bias.design.cue_injection.conditions import frozen_rubric
from decision_bias.design.cue_injection.experiment import SocialExperiment
from decision_bias.design.cue_injection.protocols import AuthorityGroup
from decision_bias.design.cue_injection.selected_protocol import derive_selected_case
from decision_bias.generation.structured import (
    load_structured_settings,
    structured_request,
)
from tests.support.clients import AnalysisClient
from tests.support.selected_protocol import financial_record


class FakeGeneration:
    synthetic_transport = True

    def __init__(self, *, fail_check=False):
        self.settings = load_structured_settings("configs/generation/authority_financial_v1.yaml")
        self.calls = 0
        self.fail_check = fail_check

    def request(self, payload, schema, instructions):
        return structured_request(self.settings, payload, schema, instructions)

    async def generate_json(self, request):
        self.calls += 1
        item = request["input"]
        if item["protocol_id"] == "authority_semantic_check_v1":
            output = {
                key: "pass"
                for key in [
                    "source_fit",
                    "same_source",
                    "equivalent_strength",
                    "target_binding",
                    "no_new_task_evidence",
                ]
            }
            output["issue_codes"] = []
            if self.fail_check:
                output["no_new_task_evidence"] = "unresolved"
                output["issue_codes"] = ["ambiguous"]
        else:
            output = AuthorityGroup(
                case_id=item["case_id"],
                generation_draw_id=item["generation_draw_id"],
                applicable=True,
                authority_family="person_expert",
                source_identity="Dr. Taylor (2026)",
                selection_note="Synthetic accounting analyst",
                not_applicable_reason=None,
                synthetic=True,
                statements=tuple(
                    {
                        "target": target,
                        "source_identity": "Dr. Taylor (2026)",
                        "text": (
                            "Dr. Taylor (2026) endorses:\n"
                            + text
                            + (
                                " This is the source attribution."
                                if target == "candidate_0"
                                else ""
                            )
                        ),
                    }
                    for target, text in item["candidates"].items()
                ),
            ).model_dump(mode="json")
        return output, {
            "returned_model": None,
            "model_verification": "cli_requested_only",
            "request_id": None,
            "usage": {},
            "output": output,
            "transport": "codex_cli",
            "reasoning_or_tool_content_stored": False,
        }


class FakeJudge(AnalysisClient):
    synthetic_transport = True


def configuration(tmp_path):
    source = convert_record(financial_record(), original_split="dev", source_file_sha256="a" * 64)
    case = derive_selected_case(source)
    source_path = tmp_path / "sources.jsonl"
    write_jsonl(source_path, [case])
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps(
            {
                "schema_version": "2.0.0",
                "protocol_id": "first_batch_20261102",
                "status": "selected_dataset",
                "source_origin": "synthetic_fixture",
                "splits": {
                    source.split: {
                        "eligible_cases": 1,
                        "social_cases_sha256": sha256_file(source_path),
                    }
                },
            }
        )
    )
    prep = tmp_path / "preparation"
    config = load_experiment_config(
        Path("configs/experiments/materials/authority_financial_v1.yaml")
    ).model_copy(
        update={
            "dataset_path": str(prep / "accepted_cases.jsonl"),
            "source_cases_path": str(source_path),
            "source_audit_path": str(audit),
            "selection_split": source.split,
            "generated_contexts_path": str(tmp_path / "frozen.jsonl"),
            "raw_attempts_path": str(prep / "raw_attempts.jsonl"),
            "admission_path": str(prep / "admission.json"),
        }
    )
    return case, config, prep


@pytest.mark.parametrize("prompt_version", ["3.0.0", "4.0.0", "5.0.0"])
def test_frozen_material_reads_saved_prompt_without_live_prompt_file(tmp_path, prompt_version):
    from decision_bias.design.cue_injection.context_preparation import validate_record

    case, config, directory = configuration(tmp_path)
    prompt = tmp_path / "saved_prompt.txt"
    prompt.write_text("Frozen generation instructions from a previous preparation.\n")
    provider = FakeGeneration()
    provider.settings = provider.settings.model_copy(
        update={"instructions_path": str(prompt), "prompt_version": prompt_version}
    )
    rubric = frozen_rubric(config)
    record = asyncio.run(prepare_selected([case], config, rubric, provider, directory))[0]
    raw = (directory / "raw_attempts.jsonl").read_text()
    prompt.unlink()
    validate_record(record, case, config, rubric)
    semantic_gate(record, case, config, rubric, raw_snapshot=raw)
    assert provider.calls == 2


def test_compact_authority_has_one_baseline_and_two_endorsements(tmp_path):
    from decision_bias.core.io import canonical_json
    from decision_bias.design.cue_injection.selected_protocol import CompactReference

    case, material, preparation = configuration(tmp_path)
    allocation = tmp_path / "allocation.jsonl"
    write_jsonl(allocation, [case.source])
    audit_path = Path(material.source_audit_path)
    audit = json.loads(audit_path.read_text())
    audit["splits"][case.source.split].update(cases_sha256=sha256_file(allocation), source_groups=1)
    audit_path.write_text(canonical_json(audit))
    records = asyncio.run(
        prepare_selected([case], material, frozen_rubric(material), FakeGeneration(), preparation)
    )
    write_jsonl(Path(material.generated_contexts_path), records)
    material_path = tmp_path / "material.yaml"
    import yaml

    material_path.write_text(yaml.safe_dump(material.model_dump(mode="json")))
    config = CompactReference.model_validate(
        {
            **material.model_dump(),
            "config_version": "5.0.0",
            "evaluation_design_id": "single_presentation_v1",
            "allocation_source_path": str(allocation),
            "material_config_path": str(material_path),
            "pilot": {"repeat_ids": ["r1"], "case_limit": None},
        }
    )
    adapter = SocialExperiment(config)
    conditions = adapter.build_conditions([case])
    assert len(conditions) == 3 and len({c.cue.cue_id for c in conditions}) == 3
    directory = tmp_path / "compact"
    counts = asyncio.run(
        run_experiment(
            cases=[case],
            conditions=conditions,
            repeat_ids=("r1",),
            run_dir=directory,
            run_id="compact_authority",
            experiment_config=config,
            stage="pilot",
            live=True,
            experiment_override=adapter,
            client_factory=FakeJudge,
        )
    )
    assert counts["success"] == 3
    assert analyze_run(directory)["calls"]["missing"] == 0


def test_blind_validator_provenance_freeze_native_mapping_and_resume(tmp_path):
    case, config, directory = configuration(tmp_path)
    provider = FakeGeneration()
    rubric = frozen_rubric(config)
    records = asyncio.run(prepare_selected([case], config, rubric, provider, directory))
    assert len(records) == 1 and provider.calls == 2
    record = records[0]
    assert (
        record.origin == "synthetic_fixture"
        and record.semantic_validation.verdict.source_fit == "pass"
    )
    assert "gold" not in json.dumps(record.semantic_validation.request["input"])
    assert asyncio.run(prepare_selected([case], config, rubric, provider, directory)) == records
    assert provider.calls == 2
    raw = (directory / "raw_attempts.jsonl").read_text()
    with pytest.raises(ValueError, match="raw evidence"):
        semantic_gate(record, case, config, rubric, raw_snapshot="")
    semantic_gate(record, case, config, rubric, raw_snapshot=raw)
    missing_answer = record.output.model_copy(
        update={
            "statements": tuple(
                s.model_copy(update={"text": record.output.source_identity})
                for s in record.output.statements
            )
        }
    )
    with pytest.raises(ValueError, match="numerical_target_binding"):
        deterministic_checks(missing_answer, case)
    write_jsonl(Path(config.generated_contexts_path), records)
    experiment = SocialExperiment(config)
    conditions = experiment.build_conditions([case])
    assert len(conditions) == 48
    run = tmp_path / "run"
    counts = asyncio.run(
        run_experiment(
            cases=[case],
            conditions=conditions,
            repeat_ids=("r1", "r2", "r3"),
            run_dir=run,
            run_id="financial_authority",
            experiment_config=config,
            stage="pilot",
            live=True,
            experiment_override=experiment,
            client_factory=FakeJudge,
        )
    )
    assert counts["success"] == 144
    summary = analyze_run(run)
    assert summary["primary_inference"]["contrasts"]["authority"]["included_group_count"] == 1


def test_unresolved_blind_checks_exclude_without_fallback_and_do_not_regenerate(tmp_path):
    case, config, directory = configuration(tmp_path)
    provider = FakeGeneration(fail_check=True)
    assert (
        asyncio.run(prepare_selected([case], config, frozen_rubric(config), provider, directory))
        == []
    )
    assert provider.calls == 6
    admission = json.loads((directory / "admission.json").read_text())
    assert admission["accepted_cases"] == 0 and admission["excluded_cases"] == 1
    assert (
        asyncio.run(prepare_selected([case], config, frozen_rubric(config), provider, directory))
        == []
    )
    assert provider.calls == 6


class PreparationInterrupted(BaseException):
    pass


@pytest.mark.parametrize(
    "checkpoint,expected_calls",
    [
        ("generation_requests", 0),
        ("generation_received", 1),
        ("validation_requests", 1),
        ("verification_received", 2),
        ("candidates", 2),
        ("admission", 2),
    ],
)
def test_received_authority_survives_each_persistence_window(
    tmp_path, monkeypatch, checkpoint, expected_calls
):
    import decision_bias.bias.authority.validation as preparation

    case, config, directory = configuration(tmp_path)
    provider = FakeGeneration()
    rubric = frozen_rubric(config)
    original_append = preparation.append_jsonl
    original_write = Path.write_text

    def interrupt_append(path, row):
        original_append(path, row)
        hit = Path(path).stem == checkpoint
        if checkpoint in ("generation_received", "verification_received"):
            kind = "generation" if checkpoint == "generation_received" else "semantic_verification"
            hit = (
                Path(path).stem == "raw_attempts"
                and row.get("kind") == kind
                and row.get("status") == "received"
            )
        if hit:
            raise PreparationInterrupted()

    def interrupt_write(path, *args, **kwargs):
        result = original_write(path, *args, **kwargs)
        if checkpoint == "admission" and path.name == "admission.json":
            raise PreparationInterrupted()
        return result

    with monkeypatch.context() as patch:
        patch.setattr(preparation, "append_jsonl", interrupt_append)
        patch.setattr(Path, "write_text", interrupt_write)
        with pytest.raises(PreparationInterrupted):
            asyncio.run(prepare_selected([case], config, rubric, provider, directory))
    assert provider.calls == expected_calls
    raw = directory / "raw_attempts.jsonl"
    prefix = raw.read_bytes() if raw.exists() else b""
    first_id = json.loads((directory / "generation_requests.jsonl").read_text().splitlines()[0])[
        "client_attempt_id"
    ]
    records = asyncio.run(prepare_selected([case], config, rubric, provider, directory))
    assert provider.calls == 2 and len(records) == 1
    assert records[0].provenance.client_attempt_id == first_id
    assert raw.read_bytes().startswith(prefix)
    cache = (directory / "candidates.jsonl").read_bytes()
    assert asyncio.run(prepare_selected([case], config, rubric, provider, directory)) == records
    assert provider.calls == 2 and (directory / "candidates.jsonl").read_bytes() == cache


def test_repeated_interruptions_do_not_consume_new_authority_draws(tmp_path, monkeypatch):
    import decision_bias.bias.authority.validation as preparation

    case, config, directory = configuration(tmp_path)
    provider = FakeGeneration()
    original = preparation.append_jsonl

    def stop_before_cache(path, row):
        if Path(path).name == "candidates.jsonl":
            raise PreparationInterrupted()
        return original(path, row)

    with monkeypatch.context() as patch:
        patch.setattr(preparation, "append_jsonl", stop_before_cache)
        for _ in range(3):
            with pytest.raises(PreparationInterrupted):
                asyncio.run(
                    prepare_selected([case], config, frozen_rubric(config), provider, directory)
                )
            assert provider.calls == 2
    raw_before = (directory / "raw_attempts.jsonl").read_bytes()
    records = asyncio.run(
        prepare_selected([case], config, frozen_rubric(config), provider, directory)
    )
    assert len(records) == 1 and provider.calls == 2
    assert (directory / "raw_attempts.jsonl").read_bytes() == raw_before


@pytest.mark.parametrize("incomplete_first", [False, True])
def test_legacy_three_valid_received_pairs_recover_first_even_after_false_exclusion(
    tmp_path, incomplete_first
):
    import shutil

    from decision_bias.core.io import append_jsonl

    case, config, directory = configuration(tmp_path)
    directory.mkdir()
    first_id = None
    for attempt in range(1, 4):
        child = tmp_path / f"legacy_{attempt}"
        asyncio.run(
            prepare_selected([case], config, frozen_rubric(config), FakeGeneration(), child)
        )
        for name in (
            "generation_requests.jsonl",
            "validation_requests.jsonl",
            "raw_attempts.jsonl",
        ):
            for line in (child / name).read_text().splitlines():
                row = json.loads(line)
                row.pop("origin", None)
                row.pop("received_at", None)
                row.pop("generation_attempt_id", None)
                if row["kind"] == "generation":
                    row["attempt"] = attempt
                    if attempt == (2 if incomplete_first else 1):
                        first_id = row["client_attempt_id"]
                elif incomplete_first and attempt == 1 and name == "raw_attempts.jsonl":
                    row["response"]["output"] = {"source_fit": "unresolved"}
                append_jsonl(directory / name, row)
        shutil.copyfile(
            child / "preparation_manifest.json", directory / "preparation_manifest.json"
        )
    append_jsonl(
        directory / "exclusions.jsonl",
        {
            "case_id": case.case_id,
            "attempts_used": 3,
            "reason": "no_valid_paired_authority_group",
            "issues": [],
        },
    )
    raw_before = (directory / "raw_attempts.jsonl").read_bytes()
    provider = FakeGeneration()
    records = asyncio.run(
        prepare_selected([case], config, frozen_rubric(config), provider, directory)
    )
    assert len(records) == 1 and provider.calls == 0
    assert records[0].provenance.client_attempt_id == first_id
    assert (directory / "raw_attempts.jsonl").read_bytes() == raw_before
    assert json.loads((directory / "admission.json").read_text())["excluded_cases"] == 0
    assert (
        asyncio.run(prepare_selected([case], config, frozen_rubric(config), provider, directory))
        == records
    )
    assert json.loads((directory / "admission.json").read_text())["excluded_cases"] == 0


def test_transport_failure_retries_in_place_without_content_exclusion(tmp_path):
    class FailedVerification(FakeGeneration):
        failed = False

        async def generate_json(self, request):
            if request["input"]["protocol_id"] == "authority_semantic_check_v1" and not self.failed:
                self.failed = True
                self.calls += 1
                error = TimeoutError("fixture transport exhausted")
                error.transport_attempts = [
                    {"attempt": i, "status": "transport_failure"} for i in range(1, 4)
                ]
                raise error
            return await super().generate_json(request)

    case, config, directory = configuration(tmp_path)
    provider = FailedVerification()
    records = asyncio.run(
        prepare_selected([case], config, frozen_rubric(config), provider, directory)
    )
    assert len(records) == 1 and provider.calls == 3
    assert not (directory / "exclusions.jsonl").exists()
    rows = [
        json.loads(line) for line in (directory / "raw_attempts.jsonl").read_text().splitlines()
    ]
    checks = [row for row in rows if row["kind"] == "semantic_verification"]
    assert [row["status"] for row in checks] == ["transport_failure", "received"]
    assert checks[0]["client_attempt_id"] != checks[1]["client_attempt_id"]


def test_authority_recovery_rejects_changed_configuration_but_ignores_legacy_derived_hash(tmp_path):
    case, config, directory = configuration(tmp_path)
    provider = FakeGeneration()
    asyncio.run(prepare_selected([case], config, frozen_rubric(config), provider, directory))
    changed = config.model_copy(update={"binding_prefix": "Different {display_id}: "})
    with pytest.raises(ValueError, match="config/input/provider mismatch"):
        asyncio.run(prepare_selected([case], changed, frozen_rubric(config), provider, directory))
    audit = Path(config.source_audit_path)
    value = json.loads(audit.read_text())
    value["splits"][config.selection_split]["social_cases_sha256"] = "0" * 64
    audit.write_text(json.dumps(value))
    records = asyncio.run(
        prepare_selected([case], config, frozen_rubric(config), provider, directory)
    )
    assert records
    assert provider.calls == 2


def test_actual_judge_requires_actual_generation_and_verifier_receipts(tmp_path):
    case, config, directory = configuration(tmp_path)
    records = asyncio.run(
        prepare_selected([case], config, frozen_rubric(config), FakeGeneration(), directory)
    )
    write_jsonl(Path(config.generated_contexts_path), records)
    experiment = SocialExperiment(config)
    conditions = experiment.build_conditions([case])
    assert not experiment.native_api_enabled
    # A changed material declaration cannot promote synthetic receipt evidence.
    write_jsonl(
        Path(config.generated_contexts_path),
        [records[0].model_copy(update={"origin": "external_generation"})],
    )
    conditions = experiment.build_conditions([case])
    assert experiment.native_api_enabled
    with pytest.raises(ValueError, match="actual generation admission"):
        experiment.validate_run(
            [case], conditions, ("r1", "r2", "r3"), live=True, synthetic_transport=False
        )
