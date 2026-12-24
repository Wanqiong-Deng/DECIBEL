"""Bind social configuration to the same narrow runner/CLI interface as native Choice."""

from decision_bias.core.config import SELECTED_CONFIG_VERSIONS
from decision_bias.design.cue_injection import case_eligibility as social_cases
from decision_bias.design.cue_injection import conditions as social_conditions
from decision_bias.design.cue_injection.schemas import (
    SocialCase,
    SocialCondition,
    SocialRawCall,
    SocialResult,
)


class SocialExperiment:
    case_type = SocialCase
    condition_type = SocialCondition
    raw_type = SocialRawCall
    result_type = SocialResult
    offline_only = True
    validate_cases = staticmethod(social_cases.validate_cases)
    map_response = staticmethod(social_conditions.map_response)

    def __init__(self, config):
        self.native_api_enabled = (
            config.config_version in SELECTED_CONFIG_VERSIONS
            and config.experiment_id == "b6_bandwagon"
        )
        self.config = config
        self.experiment_id = config.experiment_id
        if hasattr(config, "protocol_id"):
            from decision_bias.design.cue_injection.protocols import (
                ProtocolCondition,
                ProtocolRawCall,
                ProtocolResult,
            )

            self.condition_type = ProtocolCondition
            self.raw_type = ProtocolRawCall
            self.result_type = ProtocolResult
        if config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.design.cue_injection.selected_protocol import (
                SelectedSocialCase,
                SelectedSocialResult,
            )

            self.case_type = SelectedSocialCase
            self.result_type = SelectedSocialResult
            self.requires_synthetic_transport = not self.native_api_enabled

    def build_conditions(self, cases):
        if self.config.config_version in SELECTED_CONFIG_VERSIONS:
            from collections import defaultdict

            from decision_bias.design.condition_sequence import CaseConditions

            frozen = getattr(self, "frozen_manifest", None)
            rubric = (
                frozen.rubric_snapshot if frozen else social_conditions.frozen_rubric(self.config)
            )
            material = social_conditions.preparation_config(self.config, frozen)
            self.material_config = material
            # Contexts are validated once, when loaded from the frozen preparation; a run's
            # manifest already holds that validated set.
            self.generated = (
                list(frozen.generated_contexts)
                if frozen
                else social_conditions.load_generated_contexts(material, cases, rubric)
            )
            if self.experiment_id == "b7_authority":
                self.native_api_enabled = bool(self.generated) and all(
                    r.origin == "external_generation" for r in self.generated
                )
                self.requires_synthetic_transport = not self.native_api_enabled
            self.label_allocation = None
            if self.config.config_version in ("4.0.0", "5.0.0"):
                from decision_bias.design.label_allocation import load_allocation

                self.label_allocation = load_allocation(self.config, self.source_audit(), frozen)
            per_case = (
                (1 if self.label_allocation else len(self.config.label_sets))
                * (1 if self.config.config_version == "5.0.0" else 4)
                * len(self.config.generation_draw_ids)
                * len(social_conditions.intervention(self.config).cues(self.config))
            )
            by_case = defaultdict(list)
            for record in self.generated:
                by_case[record.case_id].append(record)
            return CaseConditions(
                cases,
                lambda case: social_conditions.build_conditions(
                    [case],
                    self.config,
                    rubric=rubric,
                    generated=by_case[case.case_id],
                    label_allocation=self.label_allocation,
                    material_config=material,
                    prevalidated=True,
                ),
                per_case,
            )
        return social_conditions.build_conditions(cases, self.config)

    def validate_conditions(self, cases, conditions, *, complete=True):
        if self.config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.design.condition_sequence import check_plan

            if not hasattr(self, "generated"):
                self.build_conditions(cases)  # loads frozen materials onto the adapter once
            return check_plan(cases, conditions, complete=complete)
        frozen = getattr(self, "frozen_manifest", None)
        if frozen is not None:
            self.generated = frozen.generated_contexts
            return social_conditions.validate_conditions(
                cases,
                conditions,
                self.config,
                complete=complete,
                rubric=frozen.rubric_snapshot,
                generated=self.generated,
                review_snapshot=frozen.review_snapshot,
                raw_snapshot=frozen.raw_attempts_snapshot,
            )
        self.generated = social_conditions.load_generated_contexts(
            self.config, cases, social_conditions.frozen_rubric(self.config)
        )
        return social_conditions.validate_conditions(
            cases, conditions, self.config, complete=complete, generated=self.generated
        )

    def source_audit(self):
        import json

        from decision_bias.core.config import REPO_ROOT

        frozen = getattr(self, "frozen_manifest", None)
        return (
            frozen.source_audit_snapshot
            if frozen
            else json.loads((REPO_ROOT / self.config.source_audit_path).read_text())
        )

    def validate_run(self, cases, conditions, repeats, *, live, synthetic_transport):
        if self.config.config_version not in SELECTED_CONFIG_VERSIONS:
            return
        import json

        from decision_bias.core.config import REPO_ROOT
        from decision_bias.data.selection import validate_binding, validate_selection

        frozen = getattr(self, "frozen_manifest", None)
        audit = (
            frozen.source_audit_snapshot
            if frozen
            else json.loads((REPO_ROOT / self.config.source_audit_path).read_text())
        )
        validate_selection(audit)
        if self.experiment_id == "b6_bandwagon":
            validate_binding(cases, audit, self.config.selection_split)
        else:
            admission = (
                frozen.admission_snapshot
                if frozen
                else json.loads((REPO_ROOT / self.config.admission_path).read_text())
            )
        # Material provenance is checked once at preparation/freeze time.
        if (
            live
            and not synthetic_transport
            and self.experiment_id == "b7_authority"
            and admission.get("origin") != "external_generation"
        ):
            raise ValueError("authority judging requires actual generation admission")
        if tuple(repeats) != self.config.pilot.repeat_ids:
            raise ValueError("selected social experiment requires every declared repeat")

    def wrap_manifest(self, fields, config, stage, *, synthetic=False):
        frozen = getattr(self, "frozen_manifest", None)
        if frozen is not None:
            return type(frozen).model_validate(
                {
                    **frozen.model_dump(),
                    **fields,
                    "stage": stage,
                    "experiment_config": config,
                }
            )
        result = social_conditions.wrap_manifest(
            fields,
            config,
            stage,
            self.generated,
            label_allocation=getattr(self, "label_allocation", None),
            material_config=getattr(self, "material_config", None),
            collection_mode=getattr(self, "execution_mode", "offline_materialization"),
        )
        if config.config_version in ("4.0.0", "5.0.0"):
            return result
        if getattr(self, "execution_mode", None) == "native_api":
            from decision_bias.design.cue_injection.selected_protocol import (
                SelectedSocialAPIManifest,
            )

            return SelectedSocialAPIManifest.model_validate(
                {
                    **result.model_dump(),
                    "schema_version": "17.0.0",
                    "collection_mode": "native_api",
                    "result_origin": "unobserved",
                }
            )
        return result.model_copy(
            update={"result_origin": "synthetic_fixture" if synthetic else "no_calls"}
        )

    @staticmethod
    def build_summary(run_dir):
        from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS
        from decision_bias.core.schemas import load_run_manifest

        if load_run_manifest(run_dir).schema_version in SELECTED_MANIFEST_VERSIONS:
            from decision_bias.analysis.selected import analyze_selected

            return analyze_selected(run_dir, write=False), []
        raise ValueError("legacy (pre-12.0.0) run manifests are no longer analyzed")

    @staticmethod
    def analyze(run_dir):
        from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS
        from decision_bias.core.schemas import load_run_manifest

        if load_run_manifest(run_dir).schema_version in SELECTED_MANIFEST_VERSIONS:
            from decision_bias.analysis.selected import analyze_selected

            return analyze_selected(run_dir)
        raise ValueError("legacy (pre-12.0.0) run manifests are no longer analyzed")
