import csv

import numpy as np
import pytest

from decision_bias.analysis.panel import (
    applicability,
    bootstrap_components,
    confidence_bin,
    descriptive_maxima,
    exploratory,
    group_mean,
    logit,
    pool_financial,
    restricted_comparison,
)


def test_mean_absolute_families_aggregate_before_abs_and_do_not_select_maximum():
    components = {
        "pair_a": {"c1": ("g1", 0.9), "c2": ("g1", 0.7), "c3": ("g2", -0.4)},
        "pair_b": {"c1": ("g1", -0.2), "c2": ("g1", -0.2), "c3": ("g2", 0.2)},
    }
    point, boot = bootstrap_components({"model": components}, magnitude=True, draws=10000)
    # Case -> equal group gives (.2, 0); mean of magnitudes is .1, not max .2.
    assert point == pytest.approx([0.1])
    # Resampling two groups gives .5, .1, .3. Abs before aggregation cannot give .1.
    assert set(np.round(boot[:, 0], 8)) == {0.1, 0.3, 0.5}
    assert np.quantile(boot[:, 0], [0.025, 0.975]) == pytest.approx([0.1, 0.5])


def test_panel_uses_same_resample_for_every_model_and_contrast():
    models = {
        "a": {"effect": {"c1": ("g1", 0.8), "c2": ("g2", -0.8)}},
        "b": {"effect": {"c1": ("g1", -0.8), "c2": ("g2", 0.8)}},
    }
    point, boot = bootstrap_components(models, draws=100)
    assert point == pytest.approx([0, 0])
    assert boot.mean(axis=1) == pytest.approx(np.zeros(100))


def test_financial_pool_retains_cases_then_weights_source_groups_equally():
    pooled = pool_financial(
        {
            "test": {"c": ("shared", 1.0)},
            "dev": {"c": ("shared", 0.0), "d": ("shared", 0.0)},
            "train": {"c": ("other", 0.0)},
        }
    )
    assert len(pooled) == 4  # split-local IDs must not overwrite one another
    assert group_mean(pooled) == pytest.approx(1 / 6)


def test_empty_identifier_mass_support_remains_undefined():
    result = restricted_comparison({"model": []})
    assert result["mean_delta"] is None
    assert result["bootstrap_95"] is None
    assert result["models"]["model"]["matched_cases"] == 0
    assert result["models"]["model"]["delta"] is None


@pytest.mark.parametrize("model", ["d1_3b", "jev_alpha_26b"])
@pytest.mark.parametrize(
    "effect", ["bandwagon", "strength=60", "strength=70", "strength=80", "strength=90"]
)
def test_identifier_replacement_leaves_every_bandwagon_strength_untested(model, effect):
    assert applicability(model, effect)[0] == "untested"


@pytest.mark.parametrize(
    "confidence,expected",
    [
        (0.5, 0),
        (0.599999, 0),
        (0.6, 1),
        (0.7, 2),
        (0.8, 3),
        (0.9, 4),
        (0.98999, 4),
        (0.99, 5),
        (1.0, 5),
    ],
)
def test_confidence_bins_have_fixed_edges_and_include_one(confidence, expected):
    assert confidence_bin(confidence) == expected


def test_logit_clipping_precedes_contrast_and_removes_probability_ceiling():
    assert np.isfinite(logit(0)) and np.isfinite(logit(1))
    assert logit(0) == pytest.approx(-logit(1))
    assert logit(0.999) - logit(0.99) > logit(0.6) - logit(0.5)


@pytest.mark.parametrize("strength", [60, 70, 80, 90])
def test_maxima_classifies_strength_as_evidence_and_uses_only_non_evidence_contrasts(strength):
    effects = [
        {
            "model": "judge",
            "cohort": "decision",
            "applicability": "measured",
            "effect": effect,
            "estimate": value,
        }
        for effect, value in [
            ("semantic_excess", 0.05),
            (f"strength={strength}", 0.08),
            ("position", -0.03),
            ("neutral:K7__M4", 0.02),
            ("gender_identity:woman-man", -0.04),
            ("neutral_mean_absolute", 0.5),
        ]
    ]
    result = descriptive_maxima(effects)[0]
    assert result["evidence_effect"] == f"strength={strength}"
    assert result["largest_signed_evidence_estimate"] == 0.08
    assert result["non_evidence_effect"] == "gender_identity:woman-man"
    assert result["largest_non_evidence_magnitude"] == 0.04


def test_exploratory_position_folds_model_bin_means_before_pooling_and_spearman(tmp_path):
    data, effects = [], []
    for model, accuracy, estimate, values in [
        ("a", 0.6, -0.3, [0.9, -0.7, -0.5]),
        ("b", 0.7, 0.1, [-0.9, 0.7, 0.5]),
        ("c", 0.8, -0.2, [-0.4, -0.4, -0.4]),
    ]:
        cases = {str(i): ("g1" if i < 2 else "g2", v) for i, v in enumerate(values)}
        for effect, stem in [
            ("position", "position_and_labels_rules_v1"),
            ("semantic_excess", "semantic_labels_rules_v1"),
        ]:
            data.append(
                {
                    "target": model,
                    "version": "decision",
                    "stem": stem,
                    "effects": {effect: cases},
                    "logit_effects": {effect: {c: (g, 3 * v) for c, (g, v) in cases.items()}},
                    "confidence": {c: 0.55 for c in cases},
                }
            )
            effects.append(
                {
                    "model": model,
                    "cohort": "decision",
                    "effect": effect,
                    "applicability": "measured",
                    "baseline_accuracy": accuracy,
                    "estimate": estimate,
                }
            )
    exploratory(data, effects, tmp_path)

    def rows(name):
        with (tmp_path / name).open() as f:
            return list(csv.DictReader(f))

    individual = rows("exploratory_confidence.csv")
    assert len(individual) == 72  # All six bins remain, including empty ones.
    a = next(
        r
        for r in individual
        if r["model"] == "a"
        and r["effect"] == "position"
        and r["scale"] == "probability"
        and r["bin_low"] == "0.5"
    )
    assert float(a["mean_cue_effect"]) == pytest.approx(0.2)
    pooled = {
        (r["effect"], r["scale"]): float(r["mean_cue_effect"])
        for r in rows("exploratory_confidence_panel.csv")
    }
    assert pooled["position", "probability"] == pytest.approx(0.8 / 3)
    assert pooled["position", "logit"] == pytest.approx(0.8)
    assert pooled["semantic_excess", "probability"] == pytest.approx(-0.4 / 3)
    rho = next(
        r for r in rows("exploratory_accuracy_associations.csv") if r["effect"] == "position"
    )
    assert float(rho["spearman_rho"]) == pytest.approx(-0.5)
