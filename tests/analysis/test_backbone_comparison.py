import pytest

from decision_bias.analysis.backbone_comparison import paired_bootstrap


def test_pair_and_model_votes_share_source_resamples():
    # Huge, source-dependent levels cancel only if the two models share draws.
    pairs = {
        "dm1": [("g1", "c1", 100.2, 100.0), ("g2", "c2", -99.8, -100.0)],
        "dm2": [("g1", "c1", -100.2, -100.0), ("g2", "c2", 99.8, 100.0)],
    }
    result = paired_bootstrap(pairs, draws=10000)
    assert result["models"]["dm1"]["bootstrap_95"] == pytest.approx([0.2, 0.2])
    assert result["bootstrap_95"] == pytest.approx([0, 0], abs=1e-12)
    # Opposite source effects cancel in the across-model mean only with shared draws.
    result = paired_bootstrap(
        {
            "dm1": [("g1", "a", 0.9, 0.1), ("g2", "b", 0.1, 0.9)],
            "dm2": [("g1", "a", 0.1, 0.9), ("g2", "b", 0.9, 0.1)],
        }
    )
    assert result["bootstrap_95"] == pytest.approx([0, 0], abs=1e-12)
    assert result["models"]["dm1"]["bootstrap_95"] == pytest.approx([-0.8, 0.8])


def test_equal_group_weights_and_equal_model_votes():
    pairs = {
        "a": [("g1", "c1", 0.8, 0.1), ("g1", "c2", 0.6, 0.1), ("g2", "c3", 0.2, 0.1)],
        "b": [("g1", "c1", 0.4, 0.1), ("g2", "c3", 0.4, 0.1)],
    }
    result = paired_bootstrap(pairs, draws=100)
    assert result["models"]["a"]["delta"] == pytest.approx(0.35)
    assert result["mean_delta"] == pytest.approx(0.325)


def test_magnitude_aggregates_each_member_before_abs_in_shared_replicates():
    decision = [("g1", "c1", 0.9, -0.4), ("g1", "c2", 0.7, -0.2), ("g2", "c3", -0.4, 0.1)]
    result = paired_bootstrap(
        {
            "a": decision,
            "b": [(g, c, backbone, dm) for g, c, dm, backbone in decision],
        },
        delta_type="magnitude",
    )
    # Equal groups give signed effects +.2 and -.1, rather than the case-absolute means.
    assert result["delta_type"] == "magnitude"
    assert result["models"]["a"]["decision_effect"] == pytest.approx(0.2)
    assert result["models"]["a"]["backbone_effect"] == pytest.approx(-0.1)
    assert result["models"]["a"]["delta"] == pytest.approx(0.1)
    # Shared draws yield A's deltas .5, .1, .3 for g1/g1, g1/g2, g2/g2.
    assert result["models"]["a"]["bootstrap_95"] == pytest.approx([0.1, 0.5])
    assert result["models"]["b"]["bootstrap_95"] == pytest.approx([-0.5, -0.1])
    # Swapped members cancel per replicate only when the pair and model votes share draws.
    assert result["mean_delta"] == pytest.approx(0)
    assert result["bootstrap_95"] == pytest.approx([0, 0], abs=1e-12)
