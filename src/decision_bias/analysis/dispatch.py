"""Load a frozen run and dispatch to its explicitly registered experiment."""

from pathlib import Path

from decision_bias.core.schemas import load_run_manifest
from decision_bias.design.registry import get_experiment


def _experiment(run_dir: Path):
    manifest = load_run_manifest(run_dir)
    return get_experiment(manifest.experiment, getattr(manifest, "experiment_config", None))


def frozen_adapter(manifest):
    """The experiment adapter and case type for a run, built only from its manifest."""
    if manifest.experiment == "b8_source_preference":
        from decision_bias.bias.source_preference.experiment import (
            SourcePreferenceExperiment,
        )
        from decision_bias.bias.source_preference.schemas import FrozenSourcePair

        return SourcePreferenceExperiment(manifest.target), FrozenSourcePair
    if manifest.experiment == "b10_identity":
        from decision_bias.bias.identity.experiment import IdentityExperiment

        adapter = IdentityExperiment(
            manifest.target,
            manifest.identity_config,
            manifest.vocabulary,
            stage=manifest.stage,
            collection_mode=manifest.collection_mode,
        )
        adapter.frozen_manifest = manifest
        return adapter, adapter.case_type
    if manifest.experiment == "native_choice_targets":
        from decision_bias.core.schemas import ControlledCase
        from decision_bias.design.targets import TargetChoiceExperiment

        return TargetChoiceExperiment(manifest.target), ControlledCase
    adapter = get_experiment(manifest.experiment, getattr(manifest, "experiment_config", None))
    if adapter.offline_only:
        adapter.frozen_manifest = manifest
    return adapter, adapter.case_type


def build_summary(run_dir: Path):
    return _experiment(run_dir).build_summary(run_dir)


def analyze_run(run_dir: Path):
    return _experiment(run_dir).analyze(run_dir)
