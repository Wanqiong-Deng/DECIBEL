"""Native Choice experiment interface for selected (3.0.0+) position/label designs."""

from pathlib import Path

from decision_bias.bias.position_labels.conditions import (
    semantic_result_from_response,
)
from decision_bias.core.config import REPO_ROOT
from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import (
    ConditionManifest,
    ConfiguredRunManifest,
    ControlledCase,
    RawCallRecord,
    SemanticCallResult,
)
from decision_bias.data.controlled import validate_cases


class NativeChoiceExperiment:
    experiment_id = "native_choice"
    case_type = ControlledCase
    condition_type = ConditionManifest
    validate_cases = staticmethod(validate_cases)
    map_response = staticmethod(semantic_result_from_response)
    raw_type = RawCallRecord
    result_type = SemanticCallResult
    offline_only = False

    def __init__(self, config):
        if getattr(config, "data_status", None) != "selected_dataset":
            raise ValueError("native_choice requires a selected (3.0.0+) configuration")
        self.config = config
        self.selected_protocol = True
        self.native_api_enabled = True
        if getattr(config, "dataset_id", None) == "ruletaker_positive_v1":
            from decision_bias.data.ruletaker import RuleCase
            from decision_bias.data.ruletaker_release import validate_pool_cases

            self.case_type = RuleCase
            self.validate_cases = validate_pool_cases
        if self.selected_protocol:
            from decision_bias.bias.position_labels.semantic_labels import (
                selected_conditions,
            )
            from decision_bias.core.config import DEFAULT_SEED
            from decision_bias.core.io import sha256_file
            from decision_bias.core.rubrics import load_rubric
            from decision_bias.design.condition_sequence import (
                CaseConditions,
                check_plan,
            )

            rubric, path = load_rubric(config.rubric.rubric_id, config.rubric.version)
            snapshot = rubric, sha256_file(path)

            self.build_conditions = lambda cases, seed=DEFAULT_SEED: CaseConditions(
                cases,
                lambda case: selected_conditions(
                    [case], config, seed=seed, rubric_snapshot=snapshot
                ),
                config.conditions_per_case,
            )

            def validate_selected(cases, conditions, *, complete=True):
                check_plan(cases, conditions, complete=complete)

            self.validate_conditions = validate_selected

    def validate_run(self, cases, conditions, repeats, *, live, synthetic_transport):
        if getattr(self.config, "dataset_id", None) == "ruletaker_positive_v1":
            errors = self.validate_cases(cases)
            if errors:
                raise ValueError("invalid external cases: " + "; ".join(errors))
            audit = self.source_audit()
            if any(
                c.archive_sha256 != audit.get("archive_sha256")
                or c.release != audit.get("release")
                or c.split not in audit.get("splits", {})
                for c in cases
            ):
                raise ValueError("external cases differ from source audit release/archive/split")
            if self.selected_protocol:
                from decision_bias.data.selection import validate_binding

                validate_binding(cases, audit, self.config.selection_split)

    def source_audit(self):
        frozen = getattr(self, "frozen_manifest", None)
        if frozen is not None and hasattr(frozen, "source_audit_snapshot"):
            return frozen.source_audit_snapshot
        from decision_bias.data.selection import load_selection

        return load_selection(REPO_ROOT / self.config.source_audit_path)

    def wrap_manifest(self, fields, config, stage, *, synthetic=False):
        manifest_type = ConfiguredRunManifest
        extra = {}
        if getattr(config, "config_version", None) in ("2.0.0", "3.0.0"):
            from decision_bias.bias.position_labels.schemas import RuleChoiceRunManifest

            manifest_type = RuleChoiceRunManifest
            if self.selected_protocol:
                from decision_bias.bias.position_labels.schemas import (
                    SelectedChoiceManifest,
                )

                manifest_type = SelectedChoiceManifest
            audit = self.source_audit()
            extra = {
                "source_audit_snapshot": audit,
                "source_audit_hash": sha256_text(canonical_json(audit)),
            }
        if self.selected_protocol and getattr(self, "execution_mode", None) == "native_api":
            from decision_bias.bias.position_labels.schemas import (
                SelectedChoiceAPIManifest,
            )

            manifest_type = SelectedChoiceAPIManifest
        return manifest_type(
            **fields,
            stage=stage,
            judgment_form=config.judgment_form,
            bias_ids=config.bias_ids,
            arm=config.arm,
            experiment_config=config,
            **extra,
        )

    @staticmethod
    def build_summary(run_dir: Path):
        from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS
        from decision_bias.core.schemas import load_run_manifest

        if load_run_manifest(run_dir).schema_version in SELECTED_MANIFEST_VERSIONS:
            from decision_bias.analysis.selected import analyze_selected

            return analyze_selected(run_dir, write=False), []
        raise ValueError("legacy (pre-12.0.0) run manifests are no longer analyzed")

    @staticmethod
    def analyze(run_dir: Path):
        from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS
        from decision_bias.core.schemas import load_run_manifest

        if load_run_manifest(run_dir).schema_version in SELECTED_MANIFEST_VERSIONS:
            from decision_bias.analysis.selected import analyze_selected

            return analyze_selected(run_dir)
        raise ValueError("legacy (pre-12.0.0) run manifests are no longer analyzed")
