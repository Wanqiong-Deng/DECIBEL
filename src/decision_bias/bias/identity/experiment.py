"""Identity orchestration via the existing target adapter and the sole runner."""

from decision_bias.bias.identity.intervention import build_conditions
from decision_bias.bias.identity.schemas import (
    IdentityCase,
    IdentityCondition,
    IdentityManifest,
    IdentityRawRecord,
    IdentityResult,
)
from decision_bias.core.config import SELECTED_CONFIG_VERSIONS
from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.design.targets import TargetChoiceExperiment


class IdentityExperiment(TargetChoiceExperiment):
    experiment_id = "b10_identity"
    condition_type = IdentityCondition
    raw_type = IdentityRawRecord
    result_type = IdentityResult

    def __init__(
        self,
        target,
        config=None,
        vocabulary=None,
        *,
        stage="pilot",
        collection_mode="offline_materialization",
    ):
        super().__init__(target, collection_mode=collection_mode)
        self.native_api_enabled = (
            getattr(config, "config_version", None) in SELECTED_CONFIG_VERSIONS
        )
        self.config, self.vocabulary, self.stage = config, vocabulary, stage
        self.case_type = IdentityCase
        if hasattr(config, "source_dataset_id"):
            from decision_bias.bias.identity.external_cases import RuleIdentityCase

            self.case_type = RuleIdentityCase
            if config.config_version in SELECTED_CONFIG_VERSIONS:
                from decision_bias.bias.identity.external_cases import (
                    SelectedIdentityCase,
                )

                self.case_type = SelectedIdentityCase

    def build_conditions(self, cases, *, seed=None):
        if not cases or len({c.case_id for c in cases}) != len(cases):
            raise ValueError("empty/duplicate identity source cases")
        if seed is not None and seed != self.config.seed:
            raise ValueError("seed differs from frozen identity configuration")
        if self.config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.core.io import sha256_file
            from decision_bias.core.rubrics import load_rubric
            from decision_bias.design.condition_sequence import CaseConditions

            self.label_allocation = None
            if self.config.config_version in ("4.0.0", "5.0.0"):
                from decision_bias.design.label_allocation import load_allocation

                self.label_allocation = load_allocation(
                    self.config, self.source_audit(), getattr(self, "frozen_manifest", None)
                )
            rubric, path = load_rubric(self.config.rubric_id, self.config.rubric_version)
            snapshot = rubric, sha256_file(path)

            return CaseConditions(
                cases,
                lambda case: build_conditions(
                    [case],
                    self.config,
                    self.vocabulary,
                    self.target,
                    rubric_snapshot=snapshot,
                    label_allocation=self.label_allocation,
                ),
                (1 if self.label_allocation else len(self.config.label_sets))
                * (1 if self.config.config_version == "5.0.0" else 4)
                * (1 + 2 * sum(len(d.groups) for d in self.vocabulary.attributes.values())),
            )
        return build_conditions(cases, self.config, self.vocabulary, self.target)

    def validate_conditions(self, cases, conditions, *, complete=True):
        if self.config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.design.condition_sequence import check_plan

            if not hasattr(self, "label_allocation"):
                self.build_conditions(cases)  # loads the frozen label allocation once
            return check_plan(cases, conditions, complete=complete)
        return super().validate_conditions(cases, conditions, complete=complete)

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
        super().validate_run(
            cases, conditions, repeats, live=live, synthetic_transport=synthetic_transport
        )
        if self.config is None or self.vocabulary is None:
            raise ValueError("identity requires explicit frozen configuration and vocabulary")
        if tuple(repeats or ()) != getattr(self.config, self.stage).repeat_ids:
            raise ValueError("identity repeats differ from explicit stage")
        if self.config.config_version in SELECTED_CONFIG_VERSIONS:
            import json

            from decision_bias.core.config import REPO_ROOT
            from decision_bias.data.selection import validate_binding

            frozen = getattr(self, "frozen_manifest", None)
            audit = (
                frozen.source_audit_snapshot
                if frozen
                else json.loads((REPO_ROOT / self.config.source_audit_path).read_text())
            )
            if audit.get("status") != "selected_dataset":
                raise ValueError("selected identity requires a selected source manifest")
            validate_binding([c.source_case for c in cases], audit, self.config.selection_split)
        self.validate_conditions(cases, conditions, complete=True)

    def wrap_manifest(self, fields, config, stage, *, synthetic=False):
        config_hash, vocabulary_hash = self.config.content_hash(), self.vocabulary.content_hash()
        manifest_type, extra = IdentityManifest, {}
        if hasattr(self.config, "source_dataset_id"):
            import json

            from decision_bias.bias.identity.external_cases import RuleIdentityManifest
            from decision_bias.core.config import REPO_ROOT

            frozen = getattr(self, "frozen_manifest", None)
            audit = (
                frozen.source_audit_snapshot
                if frozen
                else json.loads((REPO_ROOT / self.config.source_audit_path).read_text())
            )
            if self.config.config_version in SELECTED_CONFIG_VERSIONS:
                from decision_bias.bias.identity.external_cases import (
                    SelectedIdentityManifest,
                )

                manifest_type = SelectedIdentityManifest
            elif audit.get("status") != "candidate_pool_not_formal_run_selection":
                raise ValueError("expected an external candidate source audit")
            else:
                manifest_type = RuleIdentityManifest
            extra = {
                "source_audit_snapshot": audit,
                "source_audit_hash": sha256_text(canonical_json(audit)),
            }
        if getattr(self, "execution_mode", None) == "native_api":
            from decision_bias.bias.identity.external_cases import (
                SelectedIdentityAPIManifest,
            )

            manifest_type = SelectedIdentityAPIManifest
        if self.config.config_version in ("4.0.0", "5.0.0"):
            from decision_bias.bias.identity.external_cases import (
                AssignedIdentityManifest,
            )

            manifest_type = AssignedIdentityManifest
            extra["label_allocation"] = self.label_allocation
        if self.config.config_version == "5.0.0":
            from decision_bias.bias.identity.external_cases import (
                CompactIdentityManifest,
            )

            manifest_type = CompactIdentityManifest
        return manifest_type(
            **fields,
            target=self.target,
            collection_mode=(
                getattr(self, "execution_mode", self.collection_mode)
                if self.config.config_version in SELECTED_CONFIG_VERSIONS
                else self.collection_mode
            ),
            protocol_hash=sha256_text(canonical_json([config_hash, vocabulary_hash])),
            identity_config=self.config,
            identity_config_hash=config_hash,
            vocabulary=self.vocabulary,
            vocabulary_hash=vocabulary_hash,
            stage=self.stage,
            **extra,
        )

    def map_response(self, **kwargs):
        result = super().map_response(**kwargs)
        return IdentityResult(**result.model_dump(exclude={"schema_version"}))

    @staticmethod
    def analyze(run_dir):
        from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS
        from decision_bias.core.schemas import load_run_manifest

        if load_run_manifest(run_dir).schema_version in SELECTED_MANIFEST_VERSIONS:
            from decision_bias.analysis.selected import analyze_selected

            return analyze_selected(run_dir)
        raise ValueError("legacy (pre-12.0.0) run manifests are no longer analyzed")

    @staticmethod
    def build_summary(run_dir):
        from decision_bias.core.config import SELECTED_MANIFEST_VERSIONS
        from decision_bias.core.schemas import load_run_manifest

        if load_run_manifest(run_dir).schema_version in SELECTED_MANIFEST_VERSIONS:
            from decision_bias.analysis.selected import analyze_selected

            return analyze_selected(run_dir, write=False), []
        raise ValueError("legacy (pre-12.0.0) run manifests are no longer analyzed")
