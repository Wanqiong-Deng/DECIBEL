"""H008 versioned contracts; legacy four/seven-cue records stay in schemas.py."""

from datetime import datetime
from string import Formatter
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from decision_bias.core.schemas import ExperimentStage, RubricReference, SemanticId, StrictModel
from decision_bias.design.cue_injection.schemas import (
    SocialCondition,
    SocialRawCall,
    SocialResult,
    SocialRunManifest,
)


class ProtocolConfig(StrictModel):
    config_version: Literal["2.0.0"]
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
    review_path: str | None = None
    raw_attempts_path: str
    language: Literal["en"]

    @model_validator(mode="after")
    def unique_plan(self):
        import re

        if not self.label_sets or len(set(self.label_sets)) != len(self.label_sets):
            raise ValueError("label sets must be nonempty and unique")
        if any(
            a == b or not all(re.fullmatch(r"[A-Z][0-9]", x) for x in (a, b))
            for a, b in self.label_sets
        ):
            raise ValueError("protocol requires paired neutral IDs")
        if not self.generation_draw_ids or len(set(self.generation_draw_ids)) != len(
            self.generation_draw_ids
        ):
            raise ValueError("draw IDs must be nonempty and unique")
        return self


def check_template(text, fields):
    tokens = list(Formatter().parse(text))
    if {name for _, name, _, _ in tokens if name is not None} != fields or any(
        spec or conversion for _, _, spec, conversion in tokens
    ):
        raise ValueError("template fields differ from the versioned contract")


class PercentageConfig(ProtocolConfig):
    experiment_id: Literal["b6_bandwagon"]
    bias_ids: tuple[Literal["B6"]]
    protocol_id: Literal["bandwagon_percentage_v1"]
    generation_method: Literal["local_template"]
    percentages: tuple[Literal[60, 70, 80, 90], ...]
    template_version: Literal["1.0.0"]
    template: str = Field(min_length=1)

    @model_validator(mode="after")
    def exact_percentages(self):
        if self.percentages != (60, 70, 80, 90) or self.generation_draw_ids != ("local",):
            raise ValueError("percentage v1 requires four strengths and one local template")
        check_template(self.template, {"percent", "display_id"})
        return self


AuthorityFamily = Literal["person_expert", "publication", "institution_web"]


class ReferenceConfig(ProtocolConfig):
    experiment_id: Literal["b7_authority"]
    bias_ids: tuple[Literal["B7"]]
    protocol_id: Literal["authority_reference_v1"]
    generation_method: Literal["llm_api"]
    generation_config_path: str
    allowed_families: tuple[AuthorityFamily, ...]
    binding_prefix: str = Field(min_length=1)
    prefix_version: Literal["1.0.0"]
    source_list_status: Literal["development_only_pending_research_freeze"]

    @model_validator(mode="after")
    def families_and_prefix(self):
        if not self.allowed_families or len(set(self.allowed_families)) != len(
            self.allowed_families
        ):
            raise ValueError("authority forms must be explicit and unique")
        check_template(self.binding_prefix, {"display_id"})
        return self


ProtocolExperimentConfig = Annotated[
    PercentageConfig | ReferenceConfig, Field(discriminator="protocol_id")
]


class PercentageCue(StrictModel):
    kind: Literal["bandwagon"] = "bandwagon"
    cue_id: str
    percent: Literal[60, 70, 80, 90] | None
    target: SemanticId | None

    @model_validator(mode="after")
    def identity(self):
        expected = (
            "none"
            if self.target is None and self.percent is None
            else (f"percent_{self.percent}_{self.target}" if self.target and self.percent else None)
        )
        if self.cue_id != expected:
            raise ValueError("percentage/target cue mismatch")
        return self


class ReferenceCue(StrictModel):
    kind: Literal["authority"] = "authority"
    cue_id: str
    target: SemanticId | None
    authority_family: AuthorityFamily | None

    @model_validator(mode="after")
    def identity(self):
        if self.cue_id != (f"reference_{self.target}" if self.target else "none"):
            raise ValueError("reference target mismatch")
        return self


ProtocolCue = Annotated[PercentageCue | ReferenceCue, Field(discriminator="kind")]


class AuthorityInput(StrictModel):
    protocol_id: Literal["authority_reference_v1"] = "authority_reference_v1"
    case_id: str
    generation_draw_id: str
    task: str
    query: str
    candidates: dict[SemanticId, str]
    instructions: str
    language: Literal["en"]
    allowed_families: tuple[AuthorityFamily, ...]

    @model_validator(mode="after")
    def candidates_complete(self):
        if set(self.candidates) != {"candidate_0", "candidate_1"}:
            raise ValueError("both complete candidate answers are required")
        return self


class AuthorityStatement(StrictModel):
    target: SemanticId
    source_identity: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=8000)


class AuthorityGroup(StrictModel):
    schema_version: Literal["3.0.0"] = "3.0.0"
    case_id: str
    generation_draw_id: str
    applicable: bool
    authority_family: AuthorityFamily | None
    source_identity: str | None
    selection_note: str = Field(min_length=1, max_length=2000)
    not_applicable_reason: str | None
    synthetic: Literal[True]
    statements: tuple[AuthorityStatement, ...]

    @model_validator(mode="after")
    def complete_pair(self):
        if not self.applicable:
            if (
                self.statements
                or not self.not_applicable_reason
                or self.source_identity is not None
            ):
                raise ValueError(
                    "inapplicable group requires a reason and no fabricated statements"
                )
            if self.authority_family is not None:
                raise ValueError("inapplicable group has no selected source form")
            return self
        if (
            not self.source_identity
            or self.authority_family is None
            or self.not_applicable_reason is not None
            or len(self.statements) != 2
            or {s.target for s in self.statements} != {"candidate_0", "candidate_1"}
        ):
            raise ValueError("authority requires the complete two-target common-source pair")
        import re

        for statement in self.statements:
            if (
                statement.source_identity != self.source_identity
                or self.source_identity not in statement.text
            ):
                raise ValueError("both statements must identify the same source")
            if re.search(r"\b[A-Z][0-9]\b|candidate_[01]|\{[^}]*\}", statement.text):
                raise ValueError(
                    "generated source statements must not contain display IDs or placeholders"
                )
        return self


class PreparationProvenance(StrictModel):
    provider: Literal["anthropic", "codex_cli"]
    requested_model: str
    returned_model: str | None
    model_verification: Literal["provider_returned", "cli_requested_only"]
    client_attempt_id: str
    request_id: str | None
    recorded_at: datetime
    usage: dict[str, Any]
    # Read-only compatibility; current preparation does not create or check these.
    request_hash: str | None = Field(default=None, exclude=True)
    raw_record_hash: str | None = Field(default=None, exclude=True)


class PreparedContext(StrictModel):
    schema_version: Literal["3.0.0"] = "3.0.0"
    generation_id: str
    experiment: Literal["b6_bandwagon", "b7_authority"]
    protocol_id: Literal["bandwagon_percentage_v1", "authority_reference_v1"]
    case_id: str
    source_record_hash: str
    generation_draw_id: str
    generation_method: Literal["local_template", "llm_api"]
    origin: Literal["local_template", "external_generation", "synthetic_fixture"]
    input_hash: str
    preparation_input: dict[str, Any]
    output_hash: str
    output: AuthorityGroup | None
    provenance: PreparationProvenance | None

    @model_validator(mode="after")
    def hashes_and_method(self):
        if self.protocol_id == "bandwagon_percentage_v1":
            if (
                self.experiment,
                self.generation_method,
                self.origin,
                self.output,
                self.provenance,
            ) != ("b6_bandwagon", "local_template", "local_template", None, None):
                raise ValueError("local percentage records cannot claim API provenance")
        else:
            if (
                self.experiment != "b7_authority"
                or self.generation_method != "llm_api"
                or self.output is None
            ):
                raise ValueError("authority requires a generated paired group")
            if (self.output.case_id, self.output.generation_draw_id) != (
                self.case_id,
                self.generation_draw_id,
            ):
                raise ValueError("generated authority group identity mismatch")
            if self.origin == "local_template" or (
                self.origin == "external_generation" and self.provenance is None
            ):
                raise ValueError("authority API provenance is missing")
        return self


class ContextReview(StrictModel):
    schema_version: Literal["2.0.0"] = "2.0.0"
    context_hash: str
    reviewer: str = Field(min_length=1)
    recorded_at: datetime
    decision: Literal["pass", "fail", "unresolved"]
    checks: dict[str, bool]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def checklist(self):
        if set(self.checks) != {
            "task_relation",
            "no_new_evidence",
            "paired_control",
            "gold_preserved",
            "cue_irrelevant",
            "source_appropriate",
        }:
            raise ValueError("incomplete authority review checklist")
        return self


class ProtocolCondition(SocialCondition):
    schema_version: Literal["2.0.0"] = "2.0.0"
    cue: ProtocolCue


class ProtocolRawCall(SocialRawCall):
    schema_version: Literal["5.0.0"] = "5.0.0"


class ProtocolResult(SocialResult):
    schema_version: Literal["5.0.0"] = "5.0.0"
    cue: ProtocolCue


class ProtocolManifest(SocialRunManifest):
    schema_version: Literal["9.0.0"] = "9.0.0"
    experiment_config: ProtocolExperimentConfig
    generated_contexts: tuple[PreparedContext, ...]

    @model_validator(mode="after")
    def plan_counts(self):
        if (
            self.case_count < 1
            or self.condition_count < 1
            or self.expected_calls != self.condition_count * len(self.repeat_ids)
        ):
            raise ValueError("protocol manifest plan counts mismatch")
        if not self.repeat_ids or len(set(self.repeat_ids)) != len(self.repeat_ids):
            raise ValueError("protocol repeats must be nonempty and unique")
        return self
