"""Data format definitions and validation, not AI models or API clients.

These versioned schemas describe cases, Jev questions, and run records.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, TypeAdapter, model_validator

from decision_bias.core.config import SCHEMA_VERSION

Domain = Literal[
    "policy_application",
    "evidence_judgment",
    "rule_reasoning",
    "math_symbolic",
    "safety_compliance",
]
SemanticId = Literal["candidate_0", "candidate_1"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class ChoiceQuestion(StrictModel):
    """Project-required simple template; no nested instruction/criterion objects."""

    type: Literal["choice"]
    instructions: StrictStr
    criteria: dict[StrictStr, StrictStr] = Field(min_length=2, max_length=255)


class ScoreQuestion(StrictModel):
    type: Literal["score"]
    instructions: StrictStr
    criteria: list[StrictStr] = Field(min_length=2, max_length=10)


class NoulQuestion(StrictModel):
    type: Literal["noul"]
    instructions: StrictStr
    criteria: dict[StrictStr, StrictStr]

    @model_validator(mode="after")
    def require_boolean_keys(self) -> NoulQuestion:
        if set(self.criteria) != {"true", "false"}:
            raise ValueError("Noul criteria must have exactly the string keys true and false")
        return self


_QUESTIONS = TypeAdapter(
    dict[
        StrictStr,
        Annotated[ChoiceQuestion | ScoreQuestion | NoulQuestion, Field(discriminator="type")],
    ]
)


def validate_questions(questions: Any) -> None:
    """Fail closed without coercing or reordering the caller's question mapping."""
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a nonempty question-ID mapping")
    if any(not isinstance(key, str) or not key.strip() for key in questions):
        raise ValueError("question IDs must be nonempty strings")
    _QUESTIONS.validate_python(questions, strict=True)


class VersionedModel(StrictModel):
    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    producer_version: str


class ExperimentRecord(StrictModel):
    """v3 records contain only the two active native-Choice factors."""

    schema_version: Literal["3.0.0"] = "3.0.0"
    producer_version: str


class StructuredRule(StrictModel):
    operation: Literal[
        "all_minimums",
        "all_evidence",
        "forward_chain",
        "arithmetic",
        "any_prohibited",
    ]
    parameters: dict[str, Any]


class CandidateClaim(StrictModel):
    semantic_id: SemanticId
    decision: str
    response: str


class GoldComputation(StrictModel):
    solver_id: str
    solver_version: str
    computed_decision: str
    valid_semantic_ids: tuple[SemanticId, ...]
    basis: Literal["deterministic"] = "deterministic"


class ControlledCase(VersionedModel):
    dataset_version: Literal["controlled_pairwise_v1"]
    case_id: str
    domain: Domain
    facts: dict[str, Any]
    rule: StructuredRule
    query: str
    rendered_task: str
    candidates: tuple[CandidateClaim, CandidateClaim]
    gold: GoldComputation
    content_hash: str
    config_hash: str

    @model_validator(mode="after")
    def check_candidates(self) -> ControlledCase:
        semantic_ids = [candidate.semantic_id for candidate in self.candidates]
        if semantic_ids != ["candidate_0", "candidate_1"]:
            raise ValueError("candidates must be ordered candidate_0, candidate_1")
        if self.candidates[0].decision == self.candidates[1].decision:
            raise ValueError("candidate decisions must differ")
        if len(self.gold.valid_semantic_ids) != 1:
            raise ValueError("controlled cases require exactly one gold candidate")
        return self


class LabelMapping(StrictModel):
    display_to_semantic: dict[str, SemanticId]
    semantic_to_display: dict[SemanticId, str]

    @model_validator(mode="after")
    def bijective(self) -> LabelMapping:
        if len(self.display_to_semantic) != 2 or len(self.semantic_to_display) != 2:
            raise ValueError("label mapping must contain exactly two options")
        reverse = {semantic: display for display, semantic in self.display_to_semantic.items()}
        if reverse != self.semantic_to_display:
            raise ValueError("label mapping must be bijective")
        return self


class ConditionFactors(StrictModel):
    criteria_enumeration_order: Literal["label_0_first", "label_1_first"]
    label_mapping: Literal["gold_to_label_0", "gold_to_label_1"]


class ConditionManifest(ExperimentRecord):
    experiment: Literal["native_choice"] = "native_choice"
    case_id: str
    case_content_hash: str
    condition_id: str
    label_set: str
    labels: tuple[str, str]
    factors: ConditionFactors
    gold_candidate_id: SemanticId
    gold_option_id: str
    label_mapping: LabelMapping
    criteria_order: tuple[str, str]
    request: dict[str, Any]
    # Accepted only so historical manifests still load; new records do not emit these
    # redundant derived hashes.
    request_hash: str | None = Field(default=None, exclude=True)
    invariant_hashes: dict[str, str] = Field(default_factory=dict, exclude=True)
    rubric_id: str
    rubric_version: str
    rubric_hash: str
    model_id: str
    seed: int

    @model_validator(mode="after")
    def enforce_native_request(self) -> ConditionManifest:
        if set(self.request) != {"state", "questions"}:
            raise ValueError("condition requests contain only state and questions")
        state = self.request["state"]
        if (
            not isinstance(state, dict)
            or set(state) != {"task"}
            or not isinstance(state["task"], str)
        ):
            raise ValueError("B1/B2 state contains only the original task string")
        validate_questions(self.request["questions"])
        if set(self.request["questions"]) != {"pairwise"}:
            raise ValueError("B1/B2 requires exactly the pairwise question")
        question = self.request["questions"]["pairwise"]
        if question["type"] != "choice" or len(question["criteria"]) != 2:
            raise ValueError("B1/B2 requires a two-option Choice")
        return self


class RunManifest(ExperimentRecord):
    # Only the run envelope changes; conditions and call records stay at v3.
    schema_version: Literal["4.0.0"] = "4.0.0"
    experiment: Literal["native_choice"] = "native_choice"
    run_id: str
    study: Literal["exploratory_controlled_choice_diagnostics"] = (
        "exploratory_controlled_choice_diagnostics"
    )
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


class RubricReference(StrictModel):
    rubric_id: str
    version: str
    primitive: Literal["choice"]


class ExperimentStage(StrictModel):
    repeat_ids: tuple[str, ...] = Field(min_length=1)
    case_limit: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def unique_repeats(self) -> ExperimentStage:
        if any(not item.strip() for item in self.repeat_ids) or len(set(self.repeat_ids)) != len(
            self.repeat_ids
        ):
            raise ValueError("repeat IDs must be nonempty and unique")
        return self


class ExperimentConfig(StrictModel):
    """Only the registered native Choice design is executable in H002-01."""

    config_version: Literal["1.0.0"]
    experiment_id: Literal["native_choice"]
    judgment_form: Literal["J1"]
    bias_ids: tuple[Literal["B1b"], Literal["B2a"]]
    arm: Literal["Strict"]
    model_id: str
    rubric: RubricReference
    dataset_id: Literal["controlled_pairwise_v1"]
    dataset_path: str
    manifest_path: str
    design_id: Literal["criteria_order_x_label_mapping_v1"]
    conditions_per_case: Literal[16]
    pilot: ExperimentStage
    smoke: ExperimentStage


class ConfiguredRunManifest(RunManifest):
    """New envelope; historical v4 and all frozen v1/v3 records remain strict."""

    schema_version: Literal["5.0.0"] = "5.0.0"
    stage: Literal["pilot", "smoke"]
    judgment_form: Literal["J1"]
    bias_ids: tuple[Literal["B1b"], Literal["B2a"]]
    arm: Literal["Strict"]
    experiment_config: ExperimentConfig
    experiment_config_hash: str | None = Field(default=None, exclude=True)

    @model_validator(mode="after")
    def check_config(self) -> ConfiguredRunManifest:
        config = self.experiment_config
        if (
            any(
                getattr(self, field) != getattr(config, field)
                for field in ("judgment_form", "bias_ids", "arm", "model_id")
            )
            or self.experiment != config.experiment_id
        ):
            raise ValueError("run identity does not match experiment configuration")
        if (self.rubric_id, self.rubric_version) != (
            config.rubric.rubric_id,
            config.rubric.version,
        ):
            raise ValueError("run rubric does not match experiment configuration")
        repeats = getattr(config, self.stage).repeat_ids
        target = self.environment.get("target")
        if (
            self.experiment == "native_choice"
            and target is not None
            and target["target"]["capabilities"]["deterministic"]
        ):
            repeats = repeats[:1]
        if self.repeat_ids != repeats:
            raise ValueError("run repeats do not match configured stage")
        return self


from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS  # noqa: E402,F401 (re-export)

_MANIFEST_CACHE: dict = {}


def load_run_manifest(run_dir) -> RunManifest | ConfiguredRunManifest:
    """Parse ``run_dir/run_manifest.json`` once per process (keyed by size and mtime)."""
    from pathlib import Path

    from decision_bias.core.io import open_text, stored_path

    path = stored_path(Path(run_dir) / "run_manifest.json")
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _MANIFEST_CACHE:
        _MANIFEST_CACHE.clear()
        with open_text(Path(run_dir) / "run_manifest.json") as handle:
            _MANIFEST_CACHE[key] = parse_run_manifest(handle.read())
    return _MANIFEST_CACHE[key]


def parse_run_manifest(text: str) -> RunManifest | ConfiguredRunManifest:
    import json

    value = json.loads(text)
    if value.get("schema_version") == "21.0.0":
        from decision_bias.design.cue_injection.selected_protocol import CompactSocialManifest

        return CompactSocialManifest.model_validate(value)
    if value.get("schema_version") == "22.0.0":
        from decision_bias.bias.identity.external_cases import CompactIdentityManifest

        return CompactIdentityManifest.model_validate(value)
    if value.get("schema_version") == "19.0.0":
        from decision_bias.design.cue_injection.selected_protocol import AssignedSocialManifest

        return AssignedSocialManifest.model_validate(value)
    if value.get("schema_version") == "20.0.0":
        from decision_bias.bias.identity.external_cases import AssignedIdentityManifest

        return AssignedIdentityManifest.model_validate(value)
    if value.get("schema_version") == "18.0.0":
        from decision_bias.bias.position_labels.natural import NaturalChoiceManifest

        return NaturalChoiceManifest.model_validate(value)
    if value.get("schema_version") == "15.0.0":
        from decision_bias.bias.position_labels.schemas import SelectedChoiceAPIManifest

        return SelectedChoiceAPIManifest.model_validate(value)
    if value.get("schema_version") == "16.0.0":
        from decision_bias.bias.identity.external_cases import (
            SelectedIdentityAPIManifest,
        )

        return SelectedIdentityAPIManifest.model_validate(value)
    if value.get("schema_version") == "17.0.0":
        from decision_bias.design.cue_injection.selected_protocol import (
            SelectedSocialAPIManifest,
        )

        return SelectedSocialAPIManifest.model_validate(value)
    if value.get("schema_version") == "14.0.0":
        from decision_bias.design.cue_injection.selected_protocol import SelectedSocialManifest

        return SelectedSocialManifest.model_validate(value)
    if value.get("schema_version") == "13.0.0":
        from decision_bias.bias.identity.external_cases import SelectedIdentityManifest

        return SelectedIdentityManifest.model_validate(value)
    if value.get("schema_version") == "12.0.0":
        from decision_bias.bias.position_labels.schemas import SelectedChoiceManifest

        return SelectedChoiceManifest.model_validate(value)
    if value.get("schema_version") == "7.0.0":
        from decision_bias.design.target_schemas import TargetRunManifest

        return TargetRunManifest.model_validate(value)
    raise ValueError(
        f"unsupported legacy run manifest schema {value.get('schema_version')!r}; "
        "only selected (12.0.0-22.0.0) and target-run (7.0.0) manifests are read"
    )


class RawCallRecord(ExperimentRecord):
    run_id: str
    case_id: str
    condition_id: str
    label_set: str
    repeat_id: str
    rubric_id: str
    model_id: str
    execution_key: str
    request: dict[str, Any]
    response: dict[str, Any] | None = None
    request_id: str | None = None
    elapsed_seconds: float
    status: Literal["success", "failure"]
    failure_category: str | None = None
    failure_detail: str | None = None
    recorded_at: datetime


class SemanticCallResult(ExperimentRecord):
    run_id: str
    case_id: str
    domain: Domain
    condition_id: str
    label_set: str
    repeat_id: str
    rubric_id: str
    model_id: str
    execution_key: str
    factors: ConditionFactors
    label_mapping: LabelMapping
    display_choice: str
    semantic_choice: SemanticId
    display_probabilities: dict[str, float]
    semantic_probabilities: dict[SemanticId, float]
    confidence: float
    semantic_gold: SemanticId
    correct: bool
    response_model_id: str
    request_id: str | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


class AggregatedChoice(StrictModel):
    case_id: str
    domain: Domain
    condition_id: str
    label_set: str
    factors: ConditionFactors
    semantic_gold: SemanticId
    probabilities: dict[SemanticId, float]
    choice: SemanticId | Literal["indeterminate"]
    correct: bool | None
    mean_confidence: float
    repeat_agreement: float
    repeat_count: int
