from typing import Literal

from decision_bias.core.schemas import ExperimentStage, StrictModel


class TargetPlan(StrictModel):
    config_version: Literal["1.0.0"]
    experiment_id: Literal["native_choice_targets"]
    target: str
    dataset_path: str
    rubric: Literal["r1_neutral_pairwise@3.0.0"]
    seed: int
    pilot: ExperimentStage
    smoke: ExperimentStage
