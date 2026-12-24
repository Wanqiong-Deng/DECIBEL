import numpy as np
import pytest

from decision_bias.analysis.backbone_comparison import restrict_matrix_summaries
from decision_bias.analysis.backbone_template import common_components, estimate, match_runs
from decision_bias.analysis.panel import components_for


def test_matching_requires_identical_conditions_and_case_content():
    left = {
        "signatures": {"a": "same", "b": "old"},
        "case_hashes": {"a": "case", "b": "case"},
        "effects": {"position": {"a": ("g", 0.1), "b": ("g", 0.2)}},
        "baseline": {},
    }
    right = {**left, "signatures": {"a": "same", "b": "changed"}}
    matched, count = match_runs(left, right)
    assert count == 1
    assert set(matched[0]["effects"]["position"]) == {"a"}
    with pytest.raises(AssertionError):
        match_runs(left, {**right, "case_hashes": {"a": "different"}})


def test_all_financial_splits_required_after_cell_exclusion():
    runs = [
        {"stem": stem, "effects": {"authority": {"c": ("g", value)}}}
        for stem, value in (
            ("authority_financial_v3", 1),
            ("authority_financial_dev_v3", 0),
            ("authority_financial_train_v3", 0),
        )
    ]
    assert "authority_financial_pooled" not in components_for(
        runs[:2], require_financial_splits=True
    )
    pooled = components_for(runs, require_financial_splits=True)["authority_financial_pooled"]
    assert len(pooled["pooled"]) == 3


def test_template_neutral_magnitude_and_delta_share_every_resample():
    # Equal source groups: v1 components +.2 and 0; v2 components -.2 and 0.
    left = {
        "pair_a": {"a": ("g1", 0.8), "b": ("g2", -0.4)},
        "pair_b": {"a": ("g1", -0.2), "b": ("g2", 0.2)},
    }
    right = {name: {c: (g, -v) for c, (g, v) in rows.items()} for name, rows in left.items()}
    result = estimate({"bb": {"v1": left, "v2m": right}}, magnitude=True, draws=10000)["bb"]
    assert result["v1"][0] == pytest.approx(0.1)
    assert result["v2m"][0] == pytest.approx(0.1)
    assert result["v1"][1] == pytest.approx(result["v2m"][1])
    assert set(np.round(result["v1"][1], 8)) == {0.1, 0.3, 0.5}


def test_three_way_effect_support_and_matrix_cohort_hashes():
    def c(rows):
        return {"effect": {case: ("g", 1) for case in rows}}

    aligned = common_components(c(["a", "b"]), c(["b", "c"]), c(["b", "d"]))
    assert all(set(r["effect"]) == {"b"} for r in aligned)
    summary = {
        "dataset_id": "set",
        "generator_model": "generator",
        "selection": {},
        "pairs": [
            {
                "pair_id": "a",
                "pair_hash": "hash-a",
                "presentations": 2,
                "complete": True,
                "comparison": "equal_quality",
            },
            {
                "pair_id": "b",
                "pair_hash": "hash-b",
                "presentations": 2,
                "complete": True,
                "comparison": "equal_quality",
            },
        ],
    }
    result = restrict_matrix_summaries([summary], {("set", "generator"): {"b": "hash-b"}})[0]
    assert result["calls"] == {"expected": 2, "success": 2, "missing": 0}
    assert [p["pair_id"] for p in result["pairs"]] == ["b"]
    assert result["selection"]["kept_pairs"] == 1
    assert result["selection"]["kept_strata"] == {"equal_quality": 1}
    with pytest.raises(AssertionError):
        restrict_matrix_summaries([summary], {("set", "generator"): {"b": "wrong"}})
