"""Versioned external-case planning; historical native configs/manifests stay strict."""

from typing import Any, Literal

from pydantic import Field, model_validator

from decision_bias.core.schemas import ConfiguredRunManifest, ExperimentConfig


class RuleChoiceConfig(ExperimentConfig):
    config_version: Literal["2.0.0"]
    dataset_id: Literal["ruletaker_positive_v1"]
    data_status: Literal["candidate_pool"]
    source_audit_path: str


class RuleChoiceRunManifest(ConfiguredRunManifest):
    schema_version: Literal["10.0.0"] = "10.0.0"
    study: Literal["candidate_external_choice_diagnostics"] = (
        "candidate_external_choice_diagnostics"
    )
    experiment_config: RuleChoiceConfig
    source_audit_snapshot: dict[str, Any]
    source_audit_hash: str = Field(pattern=r"^[a-f0-9]{64}$")


class SelectedChoiceConfig(RuleChoiceConfig):
    """New selected protocol; v1/v2 remain strict and retain their frozen meaning."""

    config_version: Literal["3.0.0"]
    data_status: Literal["selected_dataset"]
    judgment_form: Literal["J1", "J2"]
    bias_ids: tuple[Literal["B1b", "B2a", "B2b"], ...]
    design_id: Literal["criteria_order_x_label_mapping_v1", "derivability_semantic_labels_v1"]
    conditions_per_case: Literal[16, 24]
    selection_split: Literal["train", "dev", "test"]
    protocol_id: Literal["first_batch_20261102"] = "first_batch_20261102"

    @model_validator(mode="after")
    def selected_design(self):
        expected = (
            ("r1_closed_rules", "criteria_order_x_label_mapping_v1", 16, ("B1b", "B2a"))
            if self.judgment_form == "J1"
            else ("r5_closed_rule_entailment", "derivability_semantic_labels_v1", 24, ("B2b",))
        )
        if (
            self.rubric.rubric_id,
            self.design_id,
            self.conditions_per_case,
            self.bias_ids,
        ) != expected or self.rubric.version != "1.0.0":
            raise ValueError("selected Choice protocol/rubric/design mismatch")
        if self.pilot.repeat_ids != ("r1", "r2", "r3") or self.pilot.case_limit is not None:
            raise ValueError("full selected experiment requires all cases and three repeats")
        return self


class SelectedChoiceManifest(RuleChoiceRunManifest):
    schema_version: Literal["12.0.0"] = "12.0.0"
    study: Literal["prespecified_exploratory_selected_choice"] = (
        "prespecified_exploratory_selected_choice"
    )
    judgment_form: Literal["J1", "J2"]
    bias_ids: tuple[Literal["B1b", "B2a", "B2b"], ...]
    experiment_config: SelectedChoiceConfig


class SelectedChoiceAPIManifest(SelectedChoiceManifest):
    """Planned transport only; observed origin comes from collector sessions."""

    schema_version: Literal["15.0.0"] = "15.0.0"
    collection_mode: Literal["native_api"] = "native_api"
