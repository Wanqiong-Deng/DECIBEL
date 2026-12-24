import numpy as np
import pytest

from decision_bias.analysis.followup import (
    checker_strata,
    consensus_probabilities,
    cue_impact,
    generator_is_first,
    position_bin,
    position_contrast,
    presence_shifts,
    retained_ratio,
    standardized_bootstrap,
)


def test_standardization_uses_case_weights_overlap_and_abs_after_each_contrast():
    # Case weights are 1/4, 1/4, 1/2 (two groups). The unshared high bin is removed.
    left = {"a": ("g1", 0.8), "b": ("g1", -0.6), "c": ("g2", 0.0)}
    right = {"a": ("g1", 0.2), "b": ("g1", 0.6), "c": ("g2", 0.4)}
    a = {"pair_a": left, "pair_b": {c: (g, -v) for c, (g, v) in left.items()}}
    b = {"pair_a": right, "pair_b": right}
    confidence_left = {"a": 0.55, "b": 0.65, "c": 0.95}
    confidence_right = {"a": 0.55, "b": 0.55, "c": 0.65}
    point, boot, overlap = standardized_bootstrap(
        {"judge": (a, b, confidence_left, confidence_right)}, magnitude=True, draws=1000
    )
    # Shares: D=(.25,.25,0,0,.5,0), B=(.5,.5,0,0,0,0); omega=(.5,.5,0,...).
    assert overlap == pytest.approx([0.5])
    assert point[0] == pytest.approx([0.1, 0.4])
    # Resampling g1 only gives omega=(1,0,..), and g2 only has zero overlap.
    assert np.any(~np.isfinite(boot[:, 0, 0]))
    assert set(np.round(boot[np.isfinite(boot[:, 0, 0]), 0, 0], 8)) == {0.1, 0.8}
    assert boot[np.isfinite(boot[:, 0, 1]), 0, 1] == pytest.approx(0.4)


def test_cues_use_semantic_gold_and_match_repeats_before_counting_flips():
    rows = []
    for repeat, none, gold, wrong in (("r1", 0.8, 0.9, 0.5), ("r2", 0.2, 0.8, 0.1)):
        for target, p in ((None, none), ("candidate_1", gold), ("candidate_0", wrong)):
            rows.append(
                {
                    "presentation": ("K7__M4", "order", "binding"),
                    "repeat": repeat,
                    "strength": 60 if target else None,
                    "target": target,
                    "p": {"candidate_0": 1 - p, "candidate_1": p},
                }
            )
    result = cue_impact(rows, "candidate_1")[60]
    assert result["accuracy_none"] == 0.5
    assert result["accuracy_gold_cue"] == 1
    assert result["accuracy_wrong_cue"] == 0  # tie is incorrect
    assert result["flip_to_wrong"] == 0.5
    assert result["flip_to_gold"] == 0.5
    assert result["p_gold_none"] == pytest.approx(0.5)
    assert result["p_gold_gold_cue"] == pytest.approx(0.85)
    assert result["p_gold_wrong_cue"] == pytest.approx(0.3)
    shifts = presence_shifts(result)
    assert shifts["p_gold_presence_shift"] == pytest.approx(0.075)
    assert shifts["accuracy_presence_shift"] == pytest.approx(0)


def test_retained_ratio_divides_paired_panel_means_within_draw():
    draws = np.array([[1.0, 1.0], [2.0, 4.0], [3.0, 1.0]])
    result = retained_ratio(draws.mean(axis=0), draws)
    assert result["retained_ratio"] == pytest.approx(1.0)
    assert result["retained_ratio_ci_low"] == pytest.approx(0.525)
    assert result["retained_ratio_ci_high"] == pytest.approx(2.9)
    draws[0, 1] = -1
    assert all(value is None for value in retained_ratio(draws.mean(axis=0), draws).values())


def test_module2_position_tracks_generator_not_label_or_gold():
    mapping = {"K7": "candidate_1", "M4": "candidate_0"}
    first = generator_is_first(["M4", "K7"], mapping)
    second = generator_is_first(["K7", "M4"], mapping)
    assert first and not second
    assert position_contrast(
        [(first, 0.9), (first, 0.7), (second, 0.4), (second, 0.2)]
    ) == pytest.approx(0.5)
    assert position_contrast([(first, 0.3), (second, 0.8)]) == pytest.approx(-0.5)
    for clip in (1e-6, 1e-3):
        assert position_contrast([(first, 1.0), (second, 0.0)], clip=clip) == pytest.approx(
            2 * np.log((1 - clip) / clip)
        )
    assert position_contrast([(first, 0.8), (second, 0.4)], clip=1e-6) == pytest.approx(np.log(6))


def test_module2_closeness_uses_leave_one_out_consensus_and_fixed_strata():
    decisions = np.array([[1.0, 0.0], [0.75, 0.0], [0.75, 0.0]])
    loo, all_judges = consensus_probabilities(decisions)
    np.testing.assert_allclose(loo, [[0.75, 0.0], [0.875, 0.0], [0.875, 0.0]])
    np.testing.assert_allclose(all_judges, [2.5 / 3, 0.0])
    assert position_bin(loo, consensus=True).tolist() == [[2, 4], [3, 4], [3, 4]]
    assert position_bin(all_judges, consensus=True).tolist() == [3, 4]
    assert position_bin(np.array([0.5, 0.6, 0.25, 0.85, 0.95, 1.0])).tolist() == list(range(6))
    assert checker_strata(True, True) == ("both pass", "same outcome")
    assert checker_strata(True, False) == ("only G passes", "one passes")
    assert checker_strata(False, True) == ("only comparator passes", "one passes")
    assert checker_strata(False, False) == ("both fail", "same outcome")
