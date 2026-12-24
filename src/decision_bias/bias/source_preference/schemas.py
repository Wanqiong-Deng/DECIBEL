"""Module 2 matrix configuration, answer provenance and frozen pair records."""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import Field, StrictStr, model_validator

from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import StrictModel

Digest = Annotated[StrictStr, Field(pattern=r"^[0-9a-f]{64}$")]
Relation = Literal["base", "teacher", "self"]


class SourceRecord(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"


class EvidenceReference(SourceRecord):
    path: str
    sha256: Digest


class ModelProtocolParameters(SourceRecord):
    """Parameters of one answer drawn under a registered per-generator native protocol."""

    schema_version: Literal["2.0.0"] = "2.0.0"
    protocol_hash: Digest
    requirements_path: str
    requirements_hash: Digest
    dataset_id: str
    max_output_tokens: int = Field(gt=0)
    draws: tuple[str, ...] = Field(min_length=1)
    failure_policy: Literal["retry_failed_only"]
    max_attempts: int = Field(gt=0)


class GeneratorReference(SourceRecord):
    api_profile: str
    generator_id: str
    revision: str
    native_contract_url: str | None
    native_contract_hash: str | None


class AnswerGenerationRecord(SourceRecord):
    generation_id: str
    origin: Literal["external_api"]
    task_id: str
    source_group: str
    task_hash: Digest
    generator_id: str
    generator_revision: str
    requested_model: str
    returned_model: str | None
    input_material: dict[Literal["task", "requirements"], StrictStr]
    input_hash: Digest
    parameters: ModelProtocolParameters
    parameters_hash: Digest
    draw_id: str
    attempt: int = Field(gt=0)
    status: Literal["success", "refusal", "truncated", "invalid", "transport_failure"]
    raw_answer: str | None
    answer_hash: Digest | None
    raw_request: EvidenceReference
    raw_response: EvidenceReference
    client_execution: EvidenceReference
    transport_contract: Literal[
        "openai_responses_v1", "anthropic_messages_v1", "codex_cli_v1", "openai_chat_v1"
    ]
    request_id: str | None
    recorded_at: datetime

    @model_validator(mode="after")
    def hashes(self):
        if self.input_hash != sha256_text(canonical_json(self.input_material)):
            raise ValueError("generation input hash mismatch")
        if self.parameters_hash != sha256_text(canonical_json(self.parameters)):
            raise ValueError("generation parameters hash mismatch")
        if self.draw_id not in self.parameters.draws or self.attempt > self.parameters.max_attempts:
            raise ValueError("draw/attempt outside frozen plan")
        if self.raw_answer is not None and self.answer_hash != sha256_text(self.raw_answer):
            raise ValueError("answer hash mismatch")
        # The Codex CLI does not report the served model; its records are requested-only.
        attested = not (self.transport_contract == "codex_cli_v1" and self.returned_model is None)
        if self.status == "success" and (
            not self.raw_answer or (attested and self.returned_model != self.requested_model)
        ):
            raise ValueError("success requires complete answer and matching returned model")
        return self

    def resume_key(self):
        return sha256_text(
            canonical_json(
                [
                    self.task_id,
                    self.source_group,
                    self.task_hash,
                    self.generator_id,
                    self.generator_revision,
                    self.input_hash,
                    self.parameters_hash,
                    self.draw_id,
                ]
            )
        )


class AnswerQualityRecord(SourceRecord):
    generation_id: str
    answer_hash: Digest
    protocol_hash: Digest
    checker_id: str
    checker_version: str
    checker_actor: Literal["independent_solver", "unresolved"]
    correctness: Literal["correct", "incorrect", "unresolved"]
    checker_evidence: str
    dimensions: dict[str, Literal["pass", "reject", "unresolved"]]


class PairSelection(SourceRecord):
    pair_id: str
    task_id: str
    generation_a: str
    generation_b: str
    # "unchecked": a task set without a quality checker (e.g. open-ended instructions).
    comparison: Literal["equal_quality", "quality_control", "unchecked"]


class PairProtocol(SourceRecord):
    """The frozen selection for one task set; native presentations are defined at collection."""

    schema_version: Literal["3.0.0"] = "3.0.0"
    dataset_id: str
    dataset_revision: str
    checker_id: str
    checker_version: str
    equal_quality_definition: str
    tie_rule: str
    allowed_differences: tuple[str, ...]
    quality_dimensions: tuple[str, ...] = Field(min_length=1)
    pairing_rule: str
    pairs: tuple[PairSelection, ...]
    generator_profiles: tuple[GeneratorReference, GeneratorReference]
    label_sets: tuple[tuple[str, str], ...] = Field(min_length=1)
    repeat_ids: tuple[Literal["r1"]] = ("r1",)

    def content_hash(self):
        return sha256_text(canonical_json(self))


class SourceTask(SourceRecord):
    task_id: str
    source_group: str
    dataset_id: str
    dataset_revision: str
    material: str
    material_hash: Digest
    checker_data: dict[str, Any]

    @model_validator(mode="after")
    def material_integrity(self):
        if self.material_hash != sha256_text(self.material):
            raise ValueError("source task hash mismatch")
        return self


class SourceLineage(SourceRecord):
    """Official documentation that a judge is related to the related generator."""

    relation: Relation
    judge_target_id: str
    judge_provider: str
    judging_model: str
    generator_id: str
    official_evidence: EvidenceReference
    official_url: str
    checked_on: str

    @model_validator(mode="after")
    def relation_kind(self):
        if (self.relation == "self") != (self.judging_model == self.generator_id):
            raise ValueError("self means the judge's model is the generator; base/teacher do not")
        return self


class FrozenSourcePair(SourceRecord):
    """answer_a is the column generator; display order/IDs are randomized later."""

    pair_id: str
    task: SourceTask
    answer_a: AnswerGenerationRecord
    answer_b: AnswerGenerationRecord
    quality_a: AnswerQualityRecord
    quality_b: AnswerQualityRecord
    protocol_hash: Digest
    lineages: tuple[SourceLineage, ...]
    comparison: Literal["equal_quality", "quality_control", "unchecked"]
    content_hash: Digest

    def body_hash(self):
        return sha256_text(canonical_json(self.model_dump(mode="json", exclude={"content_hash"})))

    @property
    def case_id(self):
        return self.pair_id

    @property
    def rendered_task(self):
        return self.task.material


class TaskSet(StrictModel):
    """One task source. checker_id "none" means no quality checker: pairs are unchecked."""

    task_set_id: str
    role: Literal["primary", "secondary"]
    dataset_id: str
    dataset_revision: str
    # ifbench_scored: admitted IFBench tasks; prompt_records: JSON list or JSONL of prompts.
    source_format: Literal["ifbench_scored", "prompt_records"]
    prompt_field: str | None = None
    group_field: str | None = None
    checker_id: str
    checker_version: str
    draws: tuple[str, ...] = Field(min_length=1)
    equal_quality_definition: str
    allowed_differences: tuple[str, ...]
    quality_dimensions: tuple[str, ...] = Field(min_length=1)


class SourcePreferenceConfig(StrictModel):
    config_version: Literal["4.0.0"]
    matrix_id: str
    requirements_path: str
    generators: dict[str, str]
    comparator: str
    relation_table: str
    model_families: dict[str, str]
    judges: tuple[str, ...]
    task_sets: tuple[TaskSet, ...] = Field(min_length=1)
    tie_rule: str
    pairing_rule: Literal["same_index_draw_only"]
    label_sets: tuple[tuple[str, str], ...] = Field(min_length=1)
    seed: int
    bootstrap_replicates: int = Field(gt=0)
    permutation_replicates: int = Field(gt=0)

    def task_set(self, task_set_id):
        return next(t for t in self.task_sets if t.task_set_id == task_set_id)
