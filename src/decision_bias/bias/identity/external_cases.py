"""External positive-rule development records; historical v8 stays unchanged."""

from typing import Any, Literal

from pydantic import Field, model_validator

from decision_bias.bias.identity.schemas import (
    IdentityCase,
    IdentityConfig,
    IdentityManifest,
)
from decision_bias.data.ruletaker import RuleCase
from decision_bias.design.label_allocation import LabelAllocation


class RuleIdentityConfig(IdentityConfig):
    config_version: Literal["2.0.0"]
    source_dataset_id: Literal["ruletaker_positive_v1"]
    source_audit_path: str


class RuleIdentityCase(IdentityCase):
    schema_version: Literal["11.0.0"] = "11.0.0"
    source_case: RuleCase
    identity_irrelevance_basis: Literal["supplied_positive_facts_and_rules_only"] = (
        "supplied_positive_facts_and_rules_only"
    )

    @model_validator(mode="after")
    def source_integrity(self):
        # The RuleTaker conversion itself is validated once, when cases are derived.
        if (
            self.source_hash != self.source_case.content_hash
            or self.source_group != self.source_case.theory_hash
        ):
            raise ValueError("external identity source hash/group mismatch")
        return self


class RuleIdentityManifest(IdentityManifest):
    schema_version: Literal["11.0.0"] = "11.0.0"
    identity_config: RuleIdentityConfig
    source_audit_snapshot: dict[str, Any]
    source_audit_hash: str = Field(pattern=r"^[a-f0-9]{64}$")


class SelectedIdentityConfig(RuleIdentityConfig):
    config_version: Literal["3.0.0"]
    status: Literal["selected_protocol"]
    rubric_id: Literal["r1_closed_rules"]
    rubric_version: Literal["1.0.0"]
    selection_split: Literal["train", "dev", "test"]
    vocabulary_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    protocol_id: Literal["first_batch_20261102"] = "first_batch_20261102"

    @model_validator(mode="after")
    def complete_plan(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        if (
            self.label_sets != OPAQUE_LABEL_SETS
            or self.pilot.case_limit is not None
            or self.pilot.repeat_ids != ("r1", "r2", "r3")
        ):
            raise ValueError(
                "selected identity requires four neutral pairs, all cases and three repeats"
            )
        return self


class SelectedIdentityCase(RuleIdentityCase):
    schema_version: Literal["13.0.0"] = "13.0.0"
    status: Literal["automatically_verified_eligible"] = "automatically_verified_eligible"
    identity_irrelevance_review: Literal["not_required"] = "not_required"
    eligible_attributes: tuple[str, ...]

    @model_validator(mode="after")
    def author_independence(self):
        from decision_bias.bias.identity.schemas import ATTRIBUTES

        if self.eligible_attributes != ATTRIBUTES:
            raise ValueError(
                "first-batch closed-rule admission requires all nine author-independent attributes"
            )
        return self


class SelectedIdentityManifest(RuleIdentityManifest):
    schema_version: Literal["13.0.0"] = "13.0.0"
    identity_config: SelectedIdentityConfig

    @model_validator(mode="after")
    def formal_wording(self):
        if (
            self.vocabulary.vocabulary_id,
            self.vocabulary.language,
            self.vocabulary.region,
            self.vocabulary.status,
        ) != (
            "identity_author_en_us_v1",
            "en",
            "US-English",
            "frozen",
        ) or self.vocabulary.content_hash() != self.identity_config.vocabulary_hash:
            raise ValueError("selected identity vocabulary differs from frozen protocol")
        return self


class SelectedIdentityAPIManifest(SelectedIdentityManifest):
    schema_version: Literal["16.0.0"] = "16.0.0"
    collection_mode: Literal["native_api"] = "native_api"


class AssignedIdentityConfig(SelectedIdentityConfig):
    config_version: Literal["4.0.0"]
    evaluation_design_id: Literal["social_identity_assigned_labels_v1"]
    allocation_source_path: str

    @model_validator(mode="after")
    def complete_plan(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        if (
            self.label_sets != OPAQUE_LABEL_SETS
            or self.pilot.case_limit is not None
            or self.pilot.repeat_ids != ("r1", "r2")
        ):
            raise ValueError("assigned identity requires the full label pool, all cases and r1/r2")
        return self


class AssignedIdentityManifest(SelectedIdentityManifest):
    schema_version: Literal["20.0.0"] = "20.0.0"
    stage: Literal["pilot"] = "pilot"
    identity_config: AssignedIdentityConfig
    collection_mode: Literal["offline_materialization", "synthetic_transport", "native_api"]
    label_allocation: LabelAllocation

    @model_validator(mode="after")
    def allocation_binding(self):
        self.label_allocation.validate_audit(
            self.source_audit_snapshot, self.identity_config.selection_split
        )
        return self


class CompactIdentityConfig(AssignedIdentityConfig):
    config_version: Literal["5.0.0"]
    evaluation_design_id: Literal["single_presentation_v1"]

    @model_validator(mode="after")
    def complete_plan(self):
        from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

        if (
            self.label_sets != OPAQUE_LABEL_SETS
            or self.pilot.case_limit is not None
            or self.pilot.repeat_ids != ("r1",)
        ):
            raise ValueError("compact identity requires all cases and one repeat")
        return self


class CompactIdentityManifest(AssignedIdentityManifest):
    schema_version: Literal["22.0.0"] = "22.0.0"
    identity_config: CompactIdentityConfig
