"""Versioned IFBench task conversion; actual generated answers remain separate."""

from typing import Any, Literal

from pydantic import Field, model_validator

from decision_bias.core.io import sha256_text
from decision_bias.core.schemas import StrictModel
from decision_bias.data.validation.ifbench import UnresolvedConstraint

REVISION = "ed7c12452594b7028b15807b86d3938150b663ae"
PARQUET_SHA256 = "80037e4d99c39a55c1e2e7d5a863d8d9edeb5ebe136ba8c1e849f8c015027c6a"


class ConstraintSpec(StrictModel):
    instruction_id: str
    kwargs: dict[str, int | str]
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str


class IFTask(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    dataset_id: Literal["ifbench_purpose_matched_v2"] = "ifbench_purpose_matched_v2"
    evidence_kind: Literal["explicit_constraint_checks"] = "explicit_constraint_checks"
    task_id: str
    source_group: str
    prompt: str
    prompt_sha256: str
    constraints: tuple[ConstraintSpec, ...]
    source_metadata: dict[str, Any]

    @model_validator(mode="after")
    def exact_text(self):
        if (
            self.prompt_sha256 != sha256_text(self.prompt)
            or self.source_group != self.prompt_sha256
        ):
            raise ValueError("task prompt/group hash mismatch")
        if not self.constraints or any(
            self.prompt[c.start : c.end] != c.text for c in self.constraints
        ):
            raise ValueError("constraint text/span mismatch")
        return self


class TaskSpan(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str
    kind: Literal["task_instruction", "provided_data"]


class PromptAdmission(StrictModel):
    parser_version: Literal["2.0.0"]
    prompt_sha256: str
    coverage: Literal["complete_supported_grammar"]
    task_kind: Literal["constraint_only", "generic_response", "supplied_text"]
    context_basis: Literal["fully_supplied_or_not_required"]
    task_spans: tuple[TaskSpan, ...]
    constraints: tuple[ConstraintSpec, ...] = Field(min_length=1)

    def validate_prompt(self, prompt):
        if self.prompt_sha256 != sha256_text(prompt):
            raise ValueError("admission prompt hash mismatch")
        cursor = 0
        for span in sorted((*self.constraints, *self.task_spans), key=lambda s: s.start):
            if (
                span.start < cursor
                or prompt[cursor : span.start].strip()
                or prompt[span.start : span.end] != span.text
            ):
                raise ValueError("incomplete or inconsistent admitted prompt coverage")
            cursor = span.end
        if prompt[cursor:].strip():
            raise ValueError("uncovered admitted prompt suffix")


class AdmittedIFTask(IFTask):
    schema_version: Literal["2.0.0"] = "2.0.0"
    admission: PromptAdmission

    @model_validator(mode="after")
    def complete_prompt(self):
        self.admission.validate_prompt(self.prompt)
        if self.admission.constraints != self.constraints:
            raise ValueError("admitted constraints differ from task checks")
        return self


class ScoredTaskSpan(TaskSpan):
    kind: Literal["unscored_task_content", "provided_data"]


class ScoredPromptAdmission(PromptAdmission):
    parser_version: Literal["3.0.0"]
    coverage: Literal["scored_explicit_constraints"]
    task_kind: Literal["unscored_natural_content"]
    context_basis: Literal["not_required_for_constraint_scoring"]
    task_spans: tuple[ScoredTaskSpan, ...]
    binding_method: Literal["published_description_and_extra_requirement_scan"]


class ScoredIFTask(AdmittedIFTask):
    schema_version: Literal["3.0.0"] = "3.0.0"
    admission: ScoredPromptAdmission


def convert_records(records, checker):
    tasks, excluded = [], []
    seen = set()
    for row in records:
        key = str(row["key"])
        if key in seen:
            raise ValueError("duplicate IFBench task ID")
        seen.add(key)
        try:
            admission = ScoredPromptAdmission.model_validate(
                checker.admit_scored(row["prompt"], row["instruction_id_list"], row["kwargs"])
            )
        except UnresolvedConstraint as error:
            excluded.append({"task_id": key, "code": str(error), "details": error.details})
            continue
        digest = sha256_text(row["prompt"])
        tasks.append(
            ScoredIFTask(
                task_id=key,
                source_group=digest,
                prompt=row["prompt"],
                prompt_sha256=digest,
                constraints=admission.constraints,
                admission=admission,
                source_metadata={"revision": REVISION, "published_kwargs": row["kwargs"]},
            )
        )
    return tasks, excluded
