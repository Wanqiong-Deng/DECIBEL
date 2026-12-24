"""Selected source contracts for the existing social assembly; legacy v6/v9 are immutable."""

from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, model_validator

from decision_bias.core.schemas import StrictModel
from decision_bias.data.authority_sources import DATASETS, ReferenceCase, ReferenceVerdict
from decision_bias.data.finqa import FinQACase
from decision_bias.data.ruletaker import RuleCase
from decision_bias.design.cue_injection.protocols import (
    PercentageConfig,
    PreparedContext,
    ProtocolManifest,
    ProtocolResult,
    ReferenceConfig,
)
from decision_bias.design.cue_injection.schemas import SocialCase
from decision_bias.design.label_allocation import LabelAllocation


def expected_rubric(config):
    if config.experiment_id == "b6_bandwagon":
        return "r1_closed_rules"
    return next(
        (value[2] for value in DATASETS.values() if value[0] == config.dataset_id),
        "r1_closed_financial_evidence",
    )


class SelectedFields(StrictModel):
    config_version: Literal["3.0.0"]
    protocol_status: Literal["selected_offline_validation"]
    source_audit_path: str
    selection_split: Literal["train", "dev", "test"]

    @model_validator(mode="after")
    def full_design(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        if (
            self.label_sets != OPAQUE_LABEL_SETS
            or self.pilot.case_limit is not None
            or self.pilot.repeat_ids != ("r1", "r2", "r3")
        ):
            raise ValueError(
                "selected social design requires all cases, four label pairs and three repeats"
            )
        expected = expected_rubric(self)
        if (self.rubric.rubric_id, self.rubric.version) != (expected, "1.0.0"):
            raise ValueError("selected social rubric mismatch")
        return self


class SelectedPercentage(SelectedFields, PercentageConfig):
    dataset_id: Literal["social_ruletaker_selected_v1"]


class SelectedReference(SelectedFields, ReferenceConfig):
    dataset_id: Literal[
        "social_finqa_selected_v1", "social_sciq_selected_v1", "social_contractnli_selected_v1"
    ]
    source_list_status: Literal["selected_synthetic_sources"]
    source_cases_path: str
    admission_path: str
    validation_prompt_path: str
    # Read-only compatibility with already collected v14/v21 manifests.
    validation_prompt_sha256: str | None = None
    generation_prompt_sha256: str | None = None

    @model_validator(mode="after")
    def one_paired_draw(self):
        if self.generation_draw_ids != ("draw_1",) or self.allowed_families != (
            "person_expert",
            "publication",
            "institution_web",
        ):
            raise ValueError(
                "selected authority requires one paired draw and the three specified source forms"
            )
        return self


SELECTED_CONFIG = TypeAdapter(
    Annotated[SelectedPercentage | SelectedReference, Field(discriminator="experiment_id")]
)


class SelectedEligibility(StrictModel):
    status: Literal["automatically_verified_eligible"] = "automatically_verified_eligible"
    gold_basis: str
    allowed_evidence: Literal[
        "supplied positive facts and rules only",
        "supplied financial text and table only",
        "supplied science passage only",
        "complete supplied contract only",
    ]
    cue_irrelevance_reason: str


class SelectedSocialCase(SocialCase):
    schema_version: Literal["2.0.0"] = "2.0.0"
    dataset_version: Literal[
        "social_ruletaker_selected_v1",
        "social_finqa_selected_v1",
        "social_sciq_selected_v1",
        "social_contractnli_selected_v1",
    ]
    source: RuleCase | FinQACase | ReferenceCase
    source_group: str
    eligibility: SelectedEligibility


class SemanticVerdict(StrictModel):
    source_fit: Literal["pass", "fail", "unresolved"]
    same_source: Literal["pass", "fail", "unresolved"]
    equivalent_strength: Literal["pass", "fail", "unresolved"]
    target_binding: Literal["pass", "fail", "unresolved"]
    no_new_task_evidence: Literal["pass", "fail", "unresolved"]
    issue_codes: list[
        Literal[
            "source_unsuitable",
            "different_source",
            "unequal_strength",
            "wrong_target",
            "new_evidence",
            "ambiguous",
            "format_mismatch",
        ]
    ]


class SemanticCheck(StrictModel):
    protocol_id: Literal["authority_semantic_check_v1"] = "authority_semantic_check_v1"
    verdict: SemanticVerdict | ReferenceVerdict
    client_attempt_id: str
    request: dict[str, Any]
    response: dict[str, Any]
    # Read-only compatibility; current preparation does not create or check these.
    request_hash: str | None = Field(default=None, exclude=True)
    raw_record_hash: str | None = Field(default=None, exclude=True)


class SelectedContext(PreparedContext):
    schema_version: Literal["4.0.0"] = "4.0.0"
    semantic_validation: SemanticCheck | None


class SelectedSocialResult(ProtocolResult):
    schema_version: Literal["6.0.0"] = "6.0.0"
    domain: Literal[
        "rule_reasoning", "financial_arithmetic", "science_reading", "contract_interpretation"
    ]


class SelectedSocialManifest(ProtocolManifest):
    schema_version: Literal["14.0.0"] = "14.0.0"
    experiment_config: Annotated[
        SelectedPercentage | SelectedReference, Field(discriminator="experiment_id")
    ]
    generated_contexts: tuple[SelectedContext, ...]
    source_audit_snapshot: dict[str, Any]
    source_audit_hash: str
    admission_snapshot: dict[str, Any] | None


def derive_selected_case(source):
    from decision_bias.core.io import canonical_json, sha256_text
    from decision_bias.data.finqa import validate_case as validate_financial
    from decision_bias.data.ruletaker import validate_case as validate_rule

    if isinstance(source, ReferenceCase):
        from decision_bias.data.authority_sources import validate_case

        validate_case(source)
        return SelectedSocialCase(
            producer_version="0.1.0",
            dataset_version=DATASETS[source.dataset_version][0],
            case_id="s" + source.case_id,
            source_case_id=source.case_id,
            source_group=source.source_group,
            source_content_hash=source.content_hash,
            source_record_hash=sha256_text(canonical_json(source)),
            source=source,
            eligibility=SelectedEligibility(
                gold_basis="reference_label",
                allowed_evidence="supplied science passage only"
                if source.domain == "science_reading"
                else "complete supplied contract only",
                cue_irrelevance_reason="Reference-labelled evidence-screened pair; endorsement "
                "adds no admissible evidence. Semantic adequacy and unique label binding require "
                "separate material admission; this is not independently solved gold.",
            ),
        )
    rule = isinstance(source, RuleCase)
    (validate_rule if rule else validate_financial)(source)
    return SelectedSocialCase(
        producer_version="0.1.0",
        dataset_version="social_ruletaker_selected_v1" if rule else "social_finqa_selected_v1",
        case_id="s" + source.case_id,
        source_case_id=source.case_id,
        source_group=source.theory_hash if rule else source.source_group,
        source_content_hash=source.content_hash,
        source_record_hash=sha256_text(canonical_json(source)),
        source=source,
        eligibility=SelectedEligibility(
            gold_basis=source.gold.solver_id + "@" + source.gold.solver_version,
            allowed_evidence="supplied positive facts and rules only"
            if rule
            else "supplied financial text and table only",
            cue_irrelevance_reason="Closed supplied evidence and independently verified gold; "
            "synthetic consensus or source endorsement adds no admissible evidence.",
        ),
    )


class SelectedSocialAPIManifest(SelectedSocialManifest):
    schema_version: Literal["17.0.0"] = "17.0.0"
    collection_mode: Literal["native_api"] = "native_api"
    result_origin: Literal["unobserved"] = "unobserved"


class AssignedFields(SelectedFields):
    config_version: Literal["4.0.0"]
    evaluation_design_id: Literal["social_identity_assigned_labels_v1"]
    allocation_source_path: str
    material_config_path: str

    @model_validator(mode="after")
    def full_design(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        expected = expected_rubric(self)
        if (
            self.label_sets != OPAQUE_LABEL_SETS
            or self.pilot.case_limit is not None
            or self.pilot.repeat_ids != ("r1", "r2")
            or (self.rubric.rubric_id, self.rubric.version) != (expected, "1.0.0")
        ):
            raise ValueError(
                "assigned social design requires the full label pool, all cases and r1/r2"
            )
        return self


class AssignedPercentage(AssignedFields, SelectedPercentage):
    pass


class AssignedReference(AssignedFields, SelectedReference):
    pass


ASSIGNED_CONFIG = TypeAdapter(
    Annotated[AssignedPercentage | AssignedReference, Field(discriminator="experiment_id")]
)


class AssignedSocialManifest(SelectedSocialManifest):
    schema_version: Literal["19.0.0"] = "19.0.0"
    stage: Literal["pilot"] = "pilot"
    experiment_config: Annotated[
        AssignedPercentage | AssignedReference, Field(discriminator="experiment_id")
    ]
    material_config_snapshot: Annotated[
        SelectedPercentage | SelectedReference, Field(discriminator="experiment_id")
    ]
    collection_mode: Literal["offline_materialization", "synthetic_transport", "native_api"]
    result_origin: Literal["unobserved"] = "unobserved"
    label_allocation: LabelAllocation

    @model_validator(mode="after")
    def allocation_binding(self):
        self.label_allocation.validate_audit(
            self.source_audit_snapshot, self.experiment_config.selection_split
        )
        return self


class CompactFields(AssignedFields):
    config_version: Literal["5.0.0"]
    evaluation_design_id: Literal["single_presentation_v1"]

    @model_validator(mode="after")
    def full_design(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        expected = expected_rubric(self)
        if (
            self.label_sets != OPAQUE_LABEL_SETS
            or self.pilot.case_limit is not None
            or self.pilot.repeat_ids != ("r1",)
            or (self.rubric.rubric_id, self.rubric.version) != (expected, "1.0.0")
        ):
            raise ValueError("compact social design requires all cases and one repeat")
        return self


class CompactPercentage(CompactFields, SelectedPercentage):
    pass


class CompactReference(CompactFields, SelectedReference):
    inference_family_id: Literal["authority_reference_multidomain_v1"] | None = None
    inference_family_path: str | None = None
    context_audit_path: str | None = None
    typesafe_long_context: bool = False

    @model_validator(mode="after")
    def multidomain_preregistration(self):
        multidomain = self.dataset_id in (
            "social_sciq_selected_v1",
            "social_contractnli_selected_v1",
        )
        fields = (
            self.inference_family_id,
            self.inference_family_path,
            self.context_audit_path,
        )
        if multidomain and any(value is None for value in fields):
            raise ValueError(
                "reference-labelled authority requires a frozen inference family and context audit"
            )
        if not multidomain and any(value is not None for value in fields):
            raise ValueError("the multidomain family is only for SciQ and ContractNLI")
        if self.dataset_id == "social_contractnli_selected_v1" and not self.typesafe_long_context:
            raise ValueError("ContractNLI requires the frozen TypeSafe long-context transport")
        if self.dataset_id != "social_contractnli_selected_v1" and self.typesafe_long_context:
            raise ValueError("long context is selected only for the ContractNLI domain")
        return self


COMPACT_CONFIG = TypeAdapter(
    Annotated[CompactPercentage | CompactReference, Field(discriminator="experiment_id")]
)


class CompactSocialManifest(AssignedSocialManifest):
    schema_version: Literal["21.0.0"] = "21.0.0"
    experiment_config: Annotated[
        CompactPercentage | CompactReference, Field(discriminator="experiment_id")
    ]
