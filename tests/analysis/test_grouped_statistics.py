import pytest

from decision_bias.analysis.grouped_statistics import holm, infer
from decision_bias.analysis.inference_family import combine


def test_exact_sign_flip_roundoff_ties_match_rational_enumeration_across_scales():
    from fractions import Fraction
    from itertools import product

    positive = [
        0.8108382274605097,
        0.10307546109702871,
        0.5962520000577015,
        0.07030404814209187,
        0.8263410931994386,
        0.8401787723278276,
        0.4184471316668618,
        0.12289055583364379,
    ]
    for scale in (1e-12, 1.0, 1e12):
        effects = {
            "positive": [v * scale for v in positive],
            "negative": [-v * scale for v in positive],
            "zero": [0.0] * 8,
            "tied": [0.25 * scale, -0.25 * scale, 0, 0, 0, 0, 0, 0],
            "missing": [None, 0.125 * scale, None, -0.25 * scale, None, 0, None, None],
        }
        actual = infer(
            {
                name: [(f"g{i}", f"q{i}", v) for i, v in enumerate(values)]
                for name, values in effects.items()
            }
        )
        exact = {}
        for name, values in effects.items():
            values = [Fraction(v) for v in values if v is not None]
            observed = abs(sum(values))
            exceed = sum(
                abs(sum(s * v for s, v in zip(signs, values, strict=True))) >= observed
                for signs in product((-1, 1), repeat=len(values))
            )
            exact[name] = exceed / 2 ** len(values)
            assert actual["contrasts"][name]["sign_flip_p"] == exact[name]
        assert actual["contrasts"]["positive"]["sign_flip_p"] == 1 / 128
        assert actual["contrasts"]["zero"]["sign_flip_p"] == 1
        assert {n: v["holm_p"] for n, v in actual["contrasts"].items()} == holm(exact)


def test_monte_carlo_zero_effects_keep_plus_one_and_deterministic_common_signs():
    import numpy as np

    from decision_bias.analysis.grouped_statistics import REPLICATES, SEED

    rows = [(f"g{i}", f"q{i}", 0.0) for i in range(14)]
    result = infer({"zero": rows})
    assert result["contrasts"]["zero"]["sign_flip_p"] == 1
    assert result == infer({"zero": rows})
    positive = infer({"positive": [(f"g{i}", f"q{i}", (i + 1) / 32) for i in range(14)]})
    signs = np.random.default_rng(SEED).integers(0, 2, size=(REPLICATES, 14)) * 2 - 1
    extreme = np.sum(np.all(signs == 1, axis=1) | np.all(signs == -1, axis=1))
    assert positive["contrasts"]["positive"]["sign_flip_p"] == (extreme + 1) / (REPLICATES + 1)


def test_equal_group_weight_incomplete_cells_holm_and_determinism():
    rows = [
        ("report_a", "q1", 0.1),
        ("report_a", "q2", 0.1),
        ("report_b", "q3", 0.9),
        ("report_c", "q4", None),
    ]
    result = infer({"effect": rows})
    effect = result["contrasts"]["effect"]
    assert effect["mean"] == 0.5
    assert effect["included_case_count"] == 3 and effect["included_group_count"] == 2
    assert effect["excluded_group_count"] == 1
    assert result == infer({"effect": rows})
    assert holm({"a": 0.01, "b": None, "c": 0.02}) == {"a": 0.03, "b": None, "c": 0.04}
    assert (
        infer({"descriptive": rows}, sign_flip=False)["contrasts"]["descriptive"]["sign_flip_p"]
        is None
    )
    empty = infer({"missing": [("x", "q", None)]})
    assert empty["contrasts"]["missing"]["mean"] is None


def test_primary_family_requires_all_four_neutral_tests_and_same_scope():
    names = [
        "position",
        "neutral:K7__M4",
        "neutral:Q2__V8",
        "neutral:R6__T3",
        "neutral:H5__P9",
        "bandwagon",
    ]
    summaries = [
        {
            "protocol_id": "first_batch_20261102",
            "model_id": "jev-1.13.0",
            "source_audit_hash": "a",
            "rubric_id": "r1_closed_rules",
            "rubric_version": "1.0.0",
            "run_id": name,
            "primary_inference": {
                "precision_diagnostic_split": "test",
                "contrasts": {name: {"sign_flip_p": 0.01, "group_values": {"g1": 0.1, "g2": 0.2}}},
            },
        }
        for name in names
    ]
    result = combine(summaries)
    assert len(result["contrasts"]) == 6
    assert result["contrasts"]["position"]["holm_p"] == 1.0
    assert result["contrasts"]["position"]["sign_flip_p"] == 0.5
    with pytest.raises(ValueError, match="incomplete"):
        combine(summaries[:-1])
    summaries[-1]["rubric_id"] = "r1_closed_financial_evidence"
    with pytest.raises(ValueError, match="different"):
        combine(summaries)
