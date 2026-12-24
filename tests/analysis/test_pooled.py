import numpy as np
import pytest

from decision_bias.analysis.panel import bootstrap_components
from decision_bias.analysis.pooled import _strata, stratified_bootstrap


def cases(group_prefix, values, per_group=2):
    """{case: (group, value)} with `per_group` cases in each source group."""
    return {
        f"{group_prefix}-c{i}": (f"{group_prefix}-g{i // per_group}", v)
        for i, v in enumerate(values)
    }


def test_single_stratum_reproduces_panel_bootstrap_draw_for_draw():
    models = {
        "a": {"x": cases("s", [0.1, 0.3, 0.2, 0.6, 0.4, 0.0])},
        "b": {"x": cases("s", [0.5, 0.1, 0.2, 0.2, 0.9, 0.3])},
    }
    strata = {g: "only" for m in models.values() for v in m["x"].values() for g in [v[0]]}
    expected = bootstrap_components(models, draws=200)
    actual = stratified_bootstrap(models, strata, draws=200)
    np.testing.assert_allclose(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1])


def test_equal_weights_average_dataset_means_not_cases():
    # Dataset "big" has 10 groups at 0.0, dataset "small" has 1 group at 1.0.
    models = {"m": {"big": cases("big", [0.0] * 20), "small": cases("small", [1.0, 1.0])}}
    strata = _strata(models)
    point, _ = stratified_bootstrap(models, strata, draws=50)
    assert point[0] == pytest.approx(0.5)
    by_cases, _ = stratified_bootstrap(models, strata, weight=lambda _m, _k, v: len(v), draws=50)
    assert by_cases[0] == pytest.approx(2 / 22)


def test_stratified_draws_keep_each_dataset_present():
    # With one group per dataset an unstratified draw can drop a dataset; stratified cannot.
    models = {"m": {"d1": cases("d1", [0.2]), "d2": cases("d2", [0.8])}}
    _, boot = stratified_bootstrap(models, _strata(models), draws=500)
    assert np.isfinite(boot).all()
    np.testing.assert_allclose(boot, 0.5)


def test_magnitude_is_taken_per_dataset_before_averaging():
    models = {"m": {"d1": cases("d1", [0.3, 0.3]), "d2": cases("d2", [-0.1, -0.1])}}
    point, _ = stratified_bootstrap(models, _strata(models), magnitude=True, draws=20)
    assert point[0] == pytest.approx(0.2)


def test_shared_source_group_across_datasets_is_rejected():
    models = {"m": {"d1": {"c1": ("g", 0.1)}, "d2": {"c2": ("g", 0.2)}}}
    with pytest.raises(ValueError):
        _strata(models)


def test_single_stratum_standardized_reproduces_followup_draw_for_draw():
    from decision_bias.analysis import followup
    from decision_bias.analysis.pooled import standardized_bootstrap

    rng = np.random.default_rng(0)

    def side(prefix):
        values = {f"c{i}": (f"g{i // 2}", float(rng.normal())) for i in range(12)}
        confidence = {f"c{i}": float(rng.uniform(0.5, 1.0)) for i in range(12)}
        return {"x": values}, confidence

    pairs = {}
    for name in ("m1", "m2"):
        (a, ca), (b, cb) = side(name + "d"), side(name + "b")
        pairs[name] = (a, b, ca, cb)
    strata = {f"g{i}": "only" for i in range(6)}
    expected = followup.standardized_bootstrap(pairs, draws=128)
    actual = standardized_bootstrap(pairs, strata, draws=128)
    for e, a in zip(expected, actual, strict=True):
        np.testing.assert_allclose(a, e)


def test_retained_share_drops_datasets_without_a_backbone_effect():
    from decision_bias.analysis.pooled import _restricted_ratio

    # Two-draw toy: decision/backbone means of the eligible datasets only.
    means = np.array([0.5, 1.0])
    samples = np.array([[0.5, 1.0], [0.4, 0.9], [0.6, 1.1]])
    row = _restricted_ratio({}, ["financial", "contract"], means, samples)
    assert row["retained_ratio"] == pytest.approx(0.5)
    assert row["retained_datasets"] == "financial;contract"
    empty = _restricted_ratio({}, [], means, samples)
    assert empty["retained_ratio"] is None
