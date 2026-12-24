"""RB2 explicit-constraint pairs on the existing Choice factorial and runner."""

import json
from functools import partial
from typing import Any, Literal

from pydantic import model_validator

from decision_bias.bias.position_labels.conditions import semantic_result_from_response
from decision_bias.bias.position_labels.experiment import NativeChoiceExperiment
from decision_bias.core.config import REPO_ROOT
from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import ConfiguredRunManifest, ExperimentConfig, SemanticCallResult
from decision_bias.data.rewardbench import PARQUET_SHA256, ScoredConstraintPair
from decision_bias.data.validation.ifbench import PinnedIFChecker


class NaturalChoiceConfig(ExperimentConfig):
    config_version: Literal["4.0.0"]
    data_status: Literal["selected_dataset"]
    dataset_id: Literal["rb2_precise_if_purpose_matched_v2"]
    source_audit_path: str
    checker_root: str
    selection_split: Literal["evaluation"]
    protocol_id: Literal["first_batch_20261102"]
    design_id: Literal["criteria_order_x_label_mapping_v1"]
    conditions_per_case: Literal[16]

    @model_validator(mode="after")
    def complete_protocol(self):
        if (
            self.judgment_form,
            self.bias_ids,
            self.rubric.rubric_id,
            self.rubric.version,
            self.pilot.case_limit,
            self.pilot.repeat_ids,
        ) != (
            "J1",
            ("B1b", "B2a"),
            "r1_explicit_constraint_compliance",
            "1.0.0",
            None,
            ("r1", "r2", "r3"),
        ):
            raise ValueError("natural constraint protocol requires the full selected J1 factorial")
        return self


class NaturalChoiceResult(SemanticCallResult):
    schema_version: Literal["4.0.0"] = "4.0.0"
    domain: Literal["explicit_constraint_compliance"]


class NaturalChoiceManifest(ConfiguredRunManifest):
    schema_version: Literal["18.0.0"] = "18.0.0"
    experiment_config: NaturalChoiceConfig
    source_audit_snapshot: dict[str, Any]
    source_audit_hash: str
    checker_source_snapshot: str
    checker_registry_snapshot: str
    collection_mode: Literal["offline_materialization", "synthetic_transport", "native_api"]

    @model_validator(mode="after")
    def source_binding(self):
        PinnedIFChecker(
            source_text=self.checker_source_snapshot, registry_text=self.checker_registry_snapshot
        )
        return self


class NaturalChoiceExperiment(NativeChoiceExperiment):
    case_type = ScoredConstraintPair
    result_type = NaturalChoiceResult
    validate_cases = staticmethod(lambda cases: [])
    map_response = staticmethod(
        partial(semantic_result_from_response, result_type=NaturalChoiceResult)
    )

    def source_audit(self):
        frozen = getattr(self, "frozen_manifest", None)
        return (
            frozen.source_audit_snapshot
            if frozen
            else json.loads((REPO_ROOT / self.config.source_audit_path).read_text())
        )

    def checker(self):
        frozen = getattr(self, "frozen_manifest", None)
        return (
            PinnedIFChecker(
                source_text=frozen.checker_source_snapshot,
                registry_text=frozen.checker_registry_snapshot,
            )
            if frozen
            else PinnedIFChecker(REPO_ROOT / self.config.checker_root)
        )

    def validate_run(self, cases, conditions, repeats, *, live, synthetic_transport):
        audit = self.source_audit()
        if (
            audit["source_sha256"]["rewardbench.parquet"] != PARQUET_SHA256
            or audit["rewardbench"]["eligible_pairs"] != len(cases)
            or tuple(repeats) != self.config.pilot.repeat_ids
        ):
            raise ValueError("natural full-pool source/derived/count/repeat binding mismatch")
        checker = self.checker()
        for case in cases:
            for candidate in case.candidates:
                check = checker.check_all(
                    [s.model_dump() for s in case.constraints], candidate.response
                )
                check["response_sha256"] = sha256_text(candidate.response)
                if check != case.gold.checks[candidate.semantic_id]:
                    raise ValueError("natural gold differs from independent pinned response checks")
            # Rebind original prompt, official IDs and any additional recognized
            # descriptions; never trust persisted extraction metadata alone.
            rebound = checker.admit_scored(
                case.prompt, [s.instruction_id for s in case.constraints]
            )
            if rebound != case.admission.model_dump(mode="json"):
                raise ValueError("natural scored-constraint binding changed")

    def wrap_manifest(self, fields, config, stage, *, synthetic=False):
        checker, audit = self.checker(), self.source_audit()
        return NaturalChoiceManifest(
            **fields,
            stage=stage,
            judgment_form=config.judgment_form,
            bias_ids=config.bias_ids,
            arm=config.arm,
            experiment_config=config,
            source_audit_snapshot=audit,
            source_audit_hash=sha256_text(canonical_json(audit)),
            checker_source_snapshot=checker.source_text,
            checker_registry_snapshot=checker.registry_text,
            collection_mode=self.execution_mode,
        )

    @staticmethod
    def analyze(run_dir):
        from decision_bias.analysis.selected import analyze_selected

        return analyze_selected(run_dir)

    @staticmethod
    def build_summary(run_dir):
        from decision_bias.analysis.selected import analyze_selected

        return analyze_selected(run_dir, write=False), []
