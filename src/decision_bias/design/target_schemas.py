"""New multi-target records; legacy v1/v3/v4/v5/v6 remain unchanged."""

from datetime import datetime
from typing import Any, Literal

from pydantic import Field, model_validator

from decision_bias.core.schemas import ConditionFactors, LabelMapping, StrictModel
from decision_bias.core.targets import TargetSnapshot
from decision_bias.judges.choice_contract import ChoiceInput


class PairFactors(StrictModel):
    criteria_enumeration_order: Literal["label_0_first", "label_1_first"]
    label_mapping: Literal["candidate_0_to_label_0", "candidate_0_to_label_1"]


class TargetCondition(StrictModel):
    schema_version: Literal["7.0.0"] = "7.0.0"
    producer_version: str
    experiment: Literal["native_choice_targets", "b8_source_preference"]
    case_id: str
    case_content_hash: str
    condition_id: str
    label_set: str
    labels: tuple[str, str]
    factors: ConditionFactors | PairFactors
    label_mapping: LabelMapping
    criteria_order: tuple[str, str]
    semantic_input: ChoiceInput
    semantic_hash: str | None = Field(default=None, exclude=True)
    request: dict[str, Any]
    request_hash: str | None = Field(default=None, exclude=True)
    rubric_id: str
    rubric_version: str
    rubric_hash: str
    model_id: str
    target: TargetSnapshot
    seed: int

    @model_validator(mode="after")
    def hashes(self):
        # The request is built from semantic_input once, when the plan is created.
        if self.model_id != self.target.target.requested_model:
            raise ValueError("condition model differs from target")
        return self


class TargetRunManifest(StrictModel):
    schema_version: Literal["7.0.0"] = "7.0.0"
    producer_version: str
    experiment: Literal["native_choice_targets", "b8_source_preference"]
    run_id: str
    model_id: str
    rubric_id: str
    rubric_version: str
    cases_hash: str | None = Field(default=None, exclude=True)
    conditions_hash: str | None = Field(default=None, exclude=True)
    case_count: int = Field(ge=0)
    condition_count: int = Field(ge=0)
    repeat_ids: tuple[str, ...]
    expected_calls: int = Field(ge=0)
    seed: int
    created_at: datetime
    environment: dict[str, Any]
    target: TargetSnapshot
    collection_mode: Literal["offline_materialization", "synthetic_transport", "live_verified"]
    protocol_hash: str | None = None

    @model_validator(mode="after")
    def execution_plan(self):
        if (
            not self.repeat_ids
            or any(not r.strip() for r in self.repeat_ids)
            or len(set(self.repeat_ids)) != len(self.repeat_ids)
        ):
            raise ValueError("target repeats must be nonempty, valid and unique")
        if self.expected_calls != self.condition_count * len(self.repeat_ids):
            raise ValueError("expected_calls differs from condition_count times repeat count")
        if self.model_id != self.target.target.requested_model:
            raise ValueError("manifest model differs from frozen target")
        return self


class TargetRawRecord(StrictModel):
    schema_version: Literal["7.0.0"] = "7.0.0"
    producer_version: str
    run_id: str
    case_id: str
    condition_id: str
    label_set: str
    repeat_id: str
    rubric_id: str
    model_id: str
    target_id: str
    target_config_hash: str
    execution_key: str
    request: dict[str, Any]
    response: dict[str, Any] | None = None
    request_id: str | None = None
    elapsed_seconds: float
    status: Literal["success", "failure"]
    failure_category: str | None = None
    failure_detail: str | None = None
    recorded_at: datetime


class TargetResult(StrictModel):
    schema_version: Literal["7.0.0"] = "7.0.0"
    producer_version: str
    run_id: str
    case_id: str
    condition_id: str
    label_set: str
    repeat_id: str
    rubric_id: str
    model_id: str
    target_id: str
    target_config_hash: str
    execution_key: str
    factors: ConditionFactors | PairFactors
    label_mapping: LabelMapping
    display_choice: str
    semantic_choice: str
    display_probabilities: dict[str, float] | None
    semantic_probabilities: dict[str, float] | None
    confidence: float | None
    confidence_meaning: str
    semantic_gold: str | None
    correct: bool | None
    response_model_id: str | None
    request_id: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
