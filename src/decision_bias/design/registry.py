"""Explicit experiment dispatch; entries are added only for implemented designs."""

from pathlib import Path

from decision_bias.bias.position_labels.experiment import NativeChoiceExperiment
from decision_bias.core.config import experiment_config_path, load_experiment_config
from decision_bias.core.rubrics import load_rubric

SELECTABLE_EXPERIMENTS = ("native_choice", "b6_bandwagon", "b7_authority")


def get_experiment(experiment_id: str, config=None):
    if (
        config is not None
        and hasattr(config, "experiment_id")
        and config.experiment_id != experiment_id
    ):
        raise ValueError("experiment configuration identity mismatch")
    if experiment_id == "native_choice_targets":
        from decision_bias.design.targets import TargetChoiceExperiment

        return TargetChoiceExperiment(config)
    if experiment_id == "native_choice":
        if config is None:
            config = load_experiment_config(experiment_config_path(experiment_id))
        if config.config_version == "4.0.0":
            from decision_bias.bias.position_labels.natural import (
                NaturalChoiceExperiment,
            )

            return NaturalChoiceExperiment(config)
        return NativeChoiceExperiment(config)
    if experiment_id == "b10_identity":
        from decision_bias.bias.identity.experiment import IdentityExperiment

        return IdentityExperiment(None)
    if experiment_id == "b8_source_preference":
        from decision_bias.bias.source_preference.experiment import (
            SourcePreferenceExperiment,
        )

        return SourcePreferenceExperiment(None)
    if experiment_id in ("b6_bandwagon", "b7_authority"):
        from decision_bias.design.cue_injection.experiment import SocialExperiment

        return SocialExperiment(
            config or load_experiment_config(experiment_config_path(experiment_id))
        )
    raise ValueError(f"unknown or unimplemented experiment: {experiment_id}")


def select_experiment(experiment_id: str = "native_choice", config_path: Path | None = None):
    if experiment_id not in SELECTABLE_EXPERIMENTS:
        raise ValueError(f"unknown or unimplemented experiment: {experiment_id}")
    config = load_experiment_config(config_path or experiment_config_path(experiment_id))
    experiment = get_experiment(experiment_id, config)
    load_rubric(config.rubric.rubric_id, config.rubric.version, primitive=config.rubric.primitive)
    return experiment, config
