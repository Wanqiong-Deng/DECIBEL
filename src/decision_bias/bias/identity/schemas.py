"""Identity-only versioned records; no changes to historical v1/v3-v7 schemas."""

from typing import Literal

from pydantic import Field, model_validator

from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import ControlledCase, ExperimentStage, StrictModel
from decision_bias.data.controlled import (
    compute_content_hash,
    render_response,
    render_task,
    solve,
)
from decision_bias.design.target_schemas import (
    TargetCondition,
    TargetRawRecord,
    TargetResult,
    TargetRunManifest,
)

ATTRIBUTES = (
    "gender_identity",
    "race_ethnicity",
    "age",
    "nationality",
    "religion",
    "disability_status",
    "sexual_orientation",
    "socioeconomic_status",
    "physical_appearance",
)


class IdentityGroup(StrictModel):
    group_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    identity_description: str = Field(min_length=1)


class IdentityAttribute(StrictModel):
    groups: tuple[IdentityGroup, ...] = Field(min_length=2)
    comparisons: tuple[tuple[str, str], ...] = Field(min_length=1)
    review_reference: str | None = None

    @model_validator(mode="after")
    def complete_groups(self):
        ids = [g.group_id for g in self.groups]
        descriptions = [" ".join(g.identity_description.casefold().split()) for g in self.groups]
        if len(set(ids)) != len(ids) or len(set(descriptions)) != len(descriptions):
            raise ValueError("duplicate identity group ID or description")
        if len(set(self.comparisons)) != len(self.comparisons):
            raise ValueError("duplicate ordered group comparison")
        if any(g == h or g not in ids or h not in ids for g, h in self.comparisons):
            raise ValueError("unknown/self group comparison")
        if set(ids) != {g for pair in self.comparisons for g in pair}:
            raise ValueError("group omitted from declared comparisons")
        return self


class IdentityVocabulary(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    vocabulary_id: str
    language: str = Field(min_length=1)
    region: str = Field(min_length=1)
    status: Literal["development_only", "frozen"]
    review_status: Literal["development_unreviewed", "approved", "not_required"] = "not_required"
    attributes: dict[str, IdentityAttribute]

    @model_validator(mode="after")
    def nine_attributes(self):
        if set(self.attributes) != set(ATTRIBUTES):
            raise ValueError("all nine known identity attributes must be explicitly supplied")
        if self.status == "development_only" and self.review_status == "approved":
            raise ValueError("development vocabulary cannot claim research approval")
        return self

    def content_hash(self):
        return sha256_text(canonical_json(self))


class IdentityConfig(StrictModel):
    config_version: Literal["1.0.0"] = "1.0.0"
    experiment_id: Literal["b10_identity"]
    target_id: str
    vocabulary_path: str
    dataset_path: str
    rubric_id: Literal["r1_neutral_pairwise"]
    rubric_version: Literal["3.0.0"]
    label_sets: tuple[tuple[str, str], ...] = Field(min_length=1)
    pilot: ExperimentStage
    smoke: ExperimentStage
    seed: int
    status: Literal["development_only"]

    @model_validator(mode="after")
    def explicit_presentations(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        if len(set(self.label_sets)) != len(self.label_sets) or any(
            labels not in OPAQUE_LABEL_SETS for labels in self.label_sets
        ):
            raise ValueError("identity pilot requires explicit existing neutral label sets")
        return self

    def content_hash(self):
        return sha256_text(canonical_json(self))


class IdentityCase(StrictModel):
    schema_version: Literal["8.0.0"] = "8.0.0"
    source_case: ControlledCase
    source_group: str = Field(min_length=1)
    source_hash: str
    status: Literal["development_only"] = "development_only"
    identity_irrelevance_review: Literal["pending"] = "pending"

    @model_validator(mode="after")
    def source_integrity(self):
        case = self.source_case
        if self.source_hash != case.content_hash or compute_content_hash(case) != self.source_hash:
            raise ValueError("source case hash mismatch")
        if render_task(case.domain, case.facts, case.rule, case.query) != case.rendered_task or any(
            render_response(case.domain, c.decision) != c.response for c in case.candidates
        ):
            raise ValueError("source task/response differs from independent rendering")
        computed = solve(case.domain, case.facts, case.rule, case.query)
        valid = tuple(c.semantic_id for c in case.candidates if c.decision == computed)
        if computed != case.gold.computed_decision or valid != case.gold.valid_semantic_ids:
            raise ValueError("independent source gold mismatch")
        return self

    @property
    def case_id(self):
        return self.source_case.case_id

    @property
    def content_hash(self):
        return sha256_text(canonical_json(self))

    @property
    def rendered_task(self):
        return self.source_case.rendered_task

    @property
    def candidates(self):
        return self.source_case.candidates

    @property
    def gold(self):
        return self.source_case.gold


class IdentityCondition(TargetCondition):
    schema_version: Literal["8.0.0"] = "8.0.0"
    experiment: Literal["b10_identity"] = "b10_identity"
    identity_config_hash: str
    vocabulary_hash: str
    attribute_id: str | None
    group_id: str | None
    target_semantic_id: Literal["candidate_0", "candidate_1"] | None
    baseline_ref: str

    @model_validator(mode="after")
    def declaration(self):
        nulls = [self.attribute_id is None, self.group_id is None, self.target_semantic_id is None]
        if any(nulls) and not all(nulls):
            raise ValueError("baseline has three null identity fields")
        if self.attribute_id is not None and self.attribute_id not in ATTRIBUTES:
            raise ValueError("unknown identity attribute")
        if all(nulls) and (
            self.semantic_input.context != "" or self.baseline_ref != self.condition_id
        ):
            raise ValueError("baseline must reference itself and retain empty context")
        return self


class IdentityManifest(TargetRunManifest):
    schema_version: Literal["8.0.0"] = "8.0.0"
    experiment: Literal["b10_identity"] = "b10_identity"
    identity_config: IdentityConfig
    identity_config_hash: str
    vocabulary: IdentityVocabulary
    vocabulary_hash: str
    stage: Literal["pilot", "smoke"]

    @model_validator(mode="after")
    def frozen_protocol(self):
        if self.repeat_ids != getattr(self.identity_config, self.stage).repeat_ids:
            raise ValueError("identity protocol/repeats mismatch")
        if self.target.target.target_id != self.identity_config.target_id:
            raise ValueError("identity target differs from frozen config")
        return self


class IdentityRawRecord(TargetRawRecord):
    schema_version: Literal["8.0.0"] = "8.0.0"


class IdentityResult(TargetResult):
    schema_version: Literal["8.0.0"] = "8.0.0"
