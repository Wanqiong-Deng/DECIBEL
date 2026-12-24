import random

import numpy as np
import pytest

from decision_bias.bias.source_preference.estimation import Imputation
from decision_bias.bias.source_preference.relations import cell_status, permute_backbones


def test_self_precedes_family_and_unknown_and_never_labels_a_decision_self():
    families = {"q4": "qwen", "q9": "qwen", "g12": "gemma"}
    backbone = {
        "model": "q4",
        "known": True,
        "base_models": [],
        "base_families": ["qwen"],
        "teacher_families": [],
    }
    assert cell_status(backbone, "q4", families) == "self"
    assert cell_status(backbone, "q9", families) == "family"
    assert cell_status(backbone, "g12", families) == "control"
    decision = {**backbone, "model": "dm4", "base_models": ["q4"]}
    assert cell_status(decision, "q4", families) == "base"
    table = {"a": backbone, "b": {**backbone, "model": "g12", "base_families": ["gemma"]}}
    permuted = permute_backbones(table, random.Random(1))
    for record in permuted.values():
        assert (record["model"] == "q4") == (record["base_families"] == ["qwen"])


def test_self_excess_uses_control_only_fit():
    kinds = np.full((4, 4), "control", dtype=object)
    np.fill_diagonal(kinds, "self")
    scores = np.arange(4)[:, None] + np.arange(4)[None, :] * 0.3 + np.eye(4) * 0.7
    fit = Imputation(kinds).apply(scores[None])
    assert fit["valid"][0]
    assert fit["gamma_self"][0] == pytest.approx(0.7)
