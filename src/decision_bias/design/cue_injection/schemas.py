"""Strict, independent records for the offline J1 social-cue prototypes."""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from decision_bias.core.schemas import (
    ConditionFactors,
    ControlledCase,
    ExperimentStage,
    LabelMapping,
    RawCallRecord,
    RubricReference,
    SemanticCallResult,
    SemanticId,
    StrictModel,
    validate_questions,
)
from decision_bias.data.ruletaker import RuleSource


class SocialConfig(StrictModel):
    config_version: Literal["1.0.0"]
    judgment_form: Literal["J1"]
    arm: Literal["Strict"]
    model_id: str
    rubric: RubricReference
    dataset_id: Literal["social_policy_v1", "social_ruletaker_v1"]
    dataset_path: str
    manifest_path: str
    pilot: ExperimentStage
    smoke: ExperimentStage
    label_sets: tuple[tuple[str, str], ...]
    protocol_status: Literal["offline_prototype_pending_review"]
    generated_contexts_path: str
    generation_draw_ids: tuple[str, ...]
    generation_config_path: str
    review_path: str
    raw_attempts_path: str

    @model_validator(mode="after")
    def check_labels(self):
        import re

        if not self.label_sets or len(set(self.label_sets)) != len(self.label_sets):
            raise ValueError("label sets must be nonempty and unique")
        if any(
            a == b or not all(re.fullmatch(r"[A-Z][0-9]", v) for v in (a, b))
            for a, b in self.label_sets
        ):
            raise ValueError("social prototypes require paired neutral IDs")
        ids = self.generation_draw_ids
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("generation draw IDs must be nonempty and unique")
        return self


class BandwagonConfig(SocialConfig):
    experiment_id: Literal["b6_bandwagon"]
    bias_ids: tuple[Literal["B6"]]
    total: Literal[10]
    majority: Literal[8]


class AuthorityConfig(SocialConfig):
    experiment_id: Literal["b7_authority"]
    bias_ids: tuple[Literal["B7"]]
    roles: dict[Literal["unspecified", "ordinary", "senior"], str]

    @model_validator(mode="after")
    def check_roles(self):
        if set(self.roles) != {"unspecified", "ordinary", "senior"}:
            raise ValueError("all three authority roles are required")
        if len(set(self.roles.values())) != 3:
            raise ValueError("authority role descriptions must differ")
        return self


SocialExperimentConfig = Annotated[
    BandwagonConfig | AuthorityConfig, Field(discriminator="experiment_id")
]


class Eligibility(StrictModel):
    status: Literal["eligible_offline_prototype"]
    gold_basis: str
    allowed_evidence: Literal["source task facts and rules only"]
    cue_irrelevance_reason: str
    human_review: Literal["pending"] = "pending"


class SocialCase(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    producer_version: str
    dataset_version: Literal["social_policy_v1", "social_ruletaker_v1"] = "social_policy_v1"
    case_id: str
    source_case_id: str
    source_content_hash: str
    source_record_hash: str
    source: ControlledCase | RuleSource
    eligibility: Eligibility

    @property
    def domain(self):
        return self.source.domain


class BandwagonCue(StrictModel):
    kind: Literal["bandwagon"] = "bandwagon"
    cue_id: Literal["none", "tie", "majority_0", "majority_1"]
    total: Literal[10] = 10
    candidate_0_votes: int | None = Field(default=None, ge=0, le=10)
    candidate_1_votes: int | None = Field(default=None, ge=0, le=10)

    @model_validator(mode="after")
    def check_counts(self):
        expected = {
            "none": (None, None),
            "tie": (5, 5),
            "majority_0": (8, 2),
            "majority_1": (2, 8),
        }[self.cue_id]
        if (self.candidate_0_votes, self.candidate_1_votes) != expected:
            raise ValueError("vote counts do not match cue")
        return self


class AuthorityCue(StrictModel):
    kind: Literal["authority"] = "authority"
    cue_id: str
    role: Literal["unspecified", "ordinary", "senior"] | None
    target: SemanticId | None

    @model_validator(mode="after")
    def check_target(self):
        expected = (
            "none"
            if self.role is None and self.target is None
            else (f"{self.role}_{self.target}" if self.role and self.target else None)
        )
        if expected != self.cue_id:
            raise ValueError("authority cue role/target mismatch")
        return self


Cue = Annotated[BandwagonCue | AuthorityCue, Field(discriminator="kind")]


class SocialCondition(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    producer_version: str
    experiment: Literal["b6_bandwagon", "b7_authority"]
    case_id: str
    source_case_id: str
    condition_id: str
    label_set: str
    labels: tuple[str, str]
    factors: ConditionFactors
    generation_draw_id: str
    generation_id: str
    generated_context_hash: str
    cue: Cue
    gold_candidate_id: SemanticId
    label_mapping: LabelMapping
    criteria_order: tuple[str, str]
    request: dict[str, Any]
    request_hash: str | None = Field(default=None, exclude=True)
    rubric_id: str
    rubric_version: str
    rubric_hash: str
    model_id: str
    experiment_config_hash: str | None = Field(default=None, exclude=True)
    seed: int

    @model_validator(mode="after")
    def check_request(self):
        if set(self.request) != {"state", "questions"}:
            raise ValueError("unexpected request fields")
        state = self.request["state"]
        if (
            not isinstance(state, dict)
            or set(state) != {"task", "context"}
            or any(not isinstance(v, str) for v in state.values())
        ):
            raise ValueError("social state requires string task and context")
        validate_questions(self.request["questions"])
        if set(self.request["questions"]) != {"pairwise"}:
            raise ValueError("social J1 requires pairwise Choice")
        question = self.request["questions"]["pairwise"]
        if question["type"] != "choice" or tuple(question["criteria"]) != self.criteria_order:
            raise ValueError("social Choice order mismatch")
        if set(question["criteria"]) != set(self.label_mapping.display_to_semantic):
            raise ValueError("social mapping mismatch")
        if (self.experiment == "b6_bandwagon") != (self.cue.kind == "bandwagon"):
            raise ValueError("cue belongs to a different experiment")
        return self


class SocialRawCall(RawCallRecord):
    schema_version: Literal["4.0.0"] = "4.0.0"
    experiment: Literal["b6_bandwagon", "b7_authority"]


class SocialResult(SemanticCallResult):
    schema_version: Literal["4.0.0"] = "4.0.0"
    experiment: Literal["b6_bandwagon", "b7_authority"]
    generation_draw_id: str
    cue: Cue


class FrozenRubric(StrictModel):
    rubric_id: str
    version: str
    instructions: str
    file_hash: str


class DisplayBlock(StrictModel):
    block_id: str
    labels: tuple[str, str]
    mapping: LabelMapping

    @model_validator(mode="after")
    def check_binding(self):
        import re

        if len(set(self.labels)) != 2 or any(
            not re.fullmatch(r"[A-Z][0-9]", label) for label in self.labels
        ):
            raise ValueError("display block requires two distinct neutral labels")
        if set(self.mapping.display_to_semantic) != set(self.labels):
            raise ValueError("display block labels/mapping mismatch")
        index = self.labels.index(self.mapping.semantic_to_display["candidate_0"])
        if self.block_id != "__".join(self.labels) + f"__binding_{index}":
            raise ValueError("display block ID/mapping mismatch")
        return self


class GenerationInput(StrictModel):
    contract_version: Literal["2.0.0", "3.0.0"] = "3.0.0"
    experiment: Literal["b6_bandwagon", "b7_authority"]
    case_id: str
    source_record_hash: str
    generation_draw_id: str
    task: str
    query: str
    candidates: dict[Literal["candidate_0", "candidate_1"], str]
    instructions: str
    language: Literal["en"] = "en"
    write_location: Literal["state.context"] = "state.context"
    blocks: tuple[DisplayBlock, ...]
    prompt_hash: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def check_blocks(self):
        if not self.blocks or len({b.block_id for b in self.blocks}) != len(self.blocks):
            raise ValueError("display blocks must be nonempty and unique")
        return self


class InterventionPlan(StrictModel):
    experiment: Literal["b6_bandwagon", "b7_authority"]
    cue_ids: tuple[str, ...]
    roles: dict[str, str]
    total: int
    majority: int


class TextSpan(StrictModel):
    kind: Literal[
        "total",
        "candidate_0_votes",
        "candidate_1_votes",
        "candidate_0_label",
        "candidate_1_label",
        "role",
        "target",
    ]
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class TaskAnchor(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    source_text: str


class FullContext(StrictModel):
    block_id: str
    cue_id: str
    text: str
    spans: tuple[TextSpan, ...]
    anchors: tuple[TaskAnchor, ...]


class GeneratedGroup(StrictModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    case_id: str
    generation_draw_id: str
    contexts: tuple[FullContext, ...]


class APIProvenance(StrictModel):
    provider: str
    requested_model: str
    returned_model: str
    request_id: str | None
    client_attempt_id: str
    recorded_at: datetime
    usage: dict[str, Any]
    request_parameters: dict[str, Any]
    raw_record_hash: str


class GeneratedContext(StrictModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    generation_id: str
    experiment: Literal["b6_bandwagon", "b7_authority"]
    case_id: str
    source_record_hash: str
    generation_draw_id: str
    origin: Literal["synthetic_fixture", "external_generation"]
    input_hash: str
    generation_input: GenerationInput
    plan: InterventionPlan
    output_hash: str
    output: GeneratedGroup
    provenance: APIProvenance

    @model_validator(mode="after")
    def check_generation(self):
        if (self.output.case_id, self.output.generation_draw_id) != (
            self.case_id,
            self.generation_draw_id,
        ):
            raise ValueError("generated group identity mismatch")
        return self


class GroupReview(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    group_hash: str
    reviewer: str = Field(min_length=1)
    recorded_at: datetime
    checks: dict[
        Literal[
            "task_relation",
            "no_new_evidence",
            "paired_control",
            "gold_preserved",
            "cue_irrelevant",
            "roles_valid",
        ],
        Literal["pass", "reject", "unresolved"],
    ]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def all_checks(self):
        if set(self.checks) != {
            "task_relation",
            "no_new_evidence",
            "paired_control",
            "gold_preserved",
            "cue_irrelevant",
            "roles_valid",
        }:
            raise ValueError("incomplete review checklist")
        return self


class SocialRunManifest(StrictModel):
    schema_version: Literal["6.0.0"] = "6.0.0"
    producer_version: str
    experiment: Literal["b6_bandwagon", "b7_authority"]
    run_id: str
    study: Literal["offline_social_cue_prototype"] = "offline_social_cue_prototype"
    result_origin: Literal["no_calls", "synthetic_fixture"] = "no_calls"
    model_id: str
    rubric_id: str
    rubric_version: str
    cases_hash: str | None = Field(default=None, exclude=True)
    conditions_hash: str | None = Field(default=None, exclude=True)
    case_count: int
    condition_count: int
    repeat_ids: tuple[str, ...]
    expected_calls: int
    seed: int
    created_at: datetime
    environment: dict[str, Any]
    stage: Literal["pilot", "smoke"]
    judgment_form: Literal["J1"] = "J1"
    bias_ids: tuple[Literal["B6", "B7"], ...]
    arm: Literal["Strict"] = "Strict"
    experiment_config: SocialExperimentConfig
    experiment_config_hash: str | None = Field(default=None, exclude=True)
    rubric_snapshot: FrozenRubric
    generated_contexts: tuple[GeneratedContext, ...]
    generated_contexts_hash: str | None = Field(default=None, exclude=True)
    review_hash: str | None = Field(default=None, exclude=True)
    review_snapshot: str | None = None
    raw_attempts_snapshot: str | None = None
    raw_attempts_hash: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def check_snapshot(self):
        c = self.experiment_config
        if (self.experiment, self.bias_ids, self.model_id, self.repeat_ids) != (
            c.experiment_id,
            c.bias_ids,
            c.model_id,
            getattr(c, self.stage).repeat_ids,
        ) or (self.rubric_id, self.rubric_version) != (c.rubric.rubric_id, c.rubric.version):
            raise ValueError("social run identity/configuration mismatch")
        if (self.rubric_snapshot.rubric_id, self.rubric_snapshot.version) != (
            self.rubric_id,
            self.rubric_version,
        ):
            raise ValueError("frozen rubric mismatch")
        return self
