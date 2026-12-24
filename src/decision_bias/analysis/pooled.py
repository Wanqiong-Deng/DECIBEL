"""Bias-level summaries for cues measured on several datasets (CPU only, stored caches).

Authority statements were measured on three domains (FinQA, ContractNLI, SciQ) and
position on open-ended answer pairs on two datasets (IFBench, AlpacaEval). Comparisons
across biases give each bias one summary: the macro-average over its datasets, with
equal dataset weights. Dataset sizes reflect how many eligible items each source had,
so they do not set the weights. Each dataset keeps the paper's estimator: cases average
within source group, source groups are equally weighted, and models have one vote each.

The bootstrap resamples source groups within each dataset (stratified), because the
number of items per dataset is fixed by design; the draws are shared across models and,
for paired comparisons, across each decision model and its backbone. Authority is also
reported with dataset weights proportional to cases and to source groups, as a
sensitivity analysis. The stored per-dataset rows are reproduced first and asserted.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from decision_bias.analysis import followup, panel
from decision_bias.analysis.panel import DRAWS, SEED

SNAPSHOT = "panel_pooled_20261124"
AUTHORITY = ("authority_financial_pooled", "authority_contract", "authority_science")
ANSWER_PAIRS = ("ifbench", "alpaca_eval")
WEIGHTINGS = ("equal", "cases", "source_groups")


def stratified_bootstrap(models, strata, *, magnitude=False, weight=None, draws=DRAWS, seed=SEED):
    """Model -> component -> {case: (group, value)}; one estimate per model.

    Like panel.bootstrap_components, but source groups are resampled within their
    stratum and components may carry weights. ``weight(model, component, values)``
    returns an unnormalized weight (default: equal). Magnitudes are taken per
    component after group aggregation in every draw. With a single stratum and equal
    weights this reproduces panel.bootstrap_components draw for draw.
    """
    columns = [(model, key) for model, components in models.items() for key in components]
    sources = {col: panel.grouped(models[col[0]][col[1]]) for col in columns}
    groups = sorted({g for s in sources.values() for g in s})
    missing = [g for g in groups if g not in strata]
    if missing:
        raise KeyError(f"source groups without a stratum: {missing[:3]}")
    matrix = np.array([[sources[c].get(g, np.nan) for c in columns] for g in groups])
    present = np.isfinite(matrix)
    filled = np.nan_to_num(matrix)
    indices = {model: [j for j, c in enumerate(columns) if c[0] == model] for model in models}
    weights = np.array(
        [1.0 if weight is None else float(weight(m, k, models[m][k])) for m, k in columns]
    )
    for ix in indices.values():
        weights[ix] /= weights[ix].sum()
    transform = np.abs if magnitude else (lambda x: x)
    point = transform(filled.sum(axis=0) / present.sum(axis=0))
    model_point = np.array([(weights[ix] * point[ix]).sum() for ix in indices.values()])
    labels = sorted(set(strata[g] for g in groups))
    blocks = [np.array([strata[g] == label for g in groups]) for label in labels]
    rng, boot = np.random.default_rng(seed), []
    for offset in range(0, draws, 64):
        n = min(64, draws - offset)
        resample = np.zeros((n, len(groups)))
        for block in blocks:
            k = int(block.sum())
            resample[:, block] = rng.multinomial(k, np.full(k, 1 / k), size=n)
        with np.errstate(divide="ignore", invalid="ignore"):
            estimates = transform((resample @ filled) / (resample @ present))
        boot.append(
            np.stack(
                [(estimates[:, ix] * weights[ix]).sum(axis=1) for ix in indices.values()], axis=1
            )
        )
    return model_point, np.concatenate(boot)


def _interval(values):
    return followup.ci(values) or [None, None]


def _only(component):
    (values,) = component.values()
    return values


def _weight(name):
    if name == "equal":
        return None
    if name == "cases":
        return lambda _m, _k, values: len(values)
    return lambda _m, _k, values: len({g for g, _ in values.values()})


def _strata(*model_sets):
    strata = {}
    for models in model_sets:
        for components in models.values():
            for label, values in components.items():
                for group, _ in values.values():
                    if strata.setdefault(group, label) != label:
                        raise ValueError(
                            f"source group {group} occurs in {label} and {strata[group]}"
                        )
    return strata


def _panel_row(measure, weighting, cohort, point, boot):
    low, high = _interval(boot.mean(axis=1))
    return {
        "measure": measure,
        "weighting": weighting,
        "cohort": cohort,
        "models": len(point),
        "mean": float(point.mean()),
        "ci_low": low,
        "ci_high": high,
    }


def _paired_row(measure, weighting, point, boot):
    """point: (models, 2) decision/backbone; boot: (draws, models, 2)."""
    means, samples = point.mean(axis=0), boot.mean(axis=1)
    deltas = point[:, 0] - point[:, 1]
    low, high = _interval(samples[:, 0] - samples[:, 1])
    ratio = followup.retained_ratio(means, samples)
    return {
        "measure": measure,
        "weighting": weighting,
        "cohort": "paired",
        "models": len(point),
        "decision_mean": float(means[0]),
        "backbone_mean": float(means[1]),
        "mean": float(deltas.mean()),
        "ci_low": low,
        "ci_high": high,
        "below": int((deltas < 0).sum()),
        "above": int((deltas > 0).sum()),
        **ratio,
    }


def _positive(value):
    return value not in ("", None) and float(value) > 0


def _restricted_ratio(row, eligible, means, samples):
    """Retained share over the datasets whose backbone effect is clearly positive.

    The share answers how much of the backbone's effect a decision model keeps, so it is
    defined only where there is a backbone effect: the dataset's matched backbone
    interval must lie wholly above zero, the paper's rule for any single effect. A
    dataset without one would add a decision effect to the numerator and a null or
    negative effect to the denominator. Means and paired differences keep all datasets.
    """
    row.update(
        followup.retained_ratio(means, samples)
        if eligible
        else {"retained_ratio": None, "retained_ratio_ci_low": None, "retained_ratio_ci_high": None}
    )
    row["retained_datasets"] = ";".join(eligible)
    return row


def load_authority(cache, conditions=None):
    """Stored authority case caches; optionally merged with the follow-up condition caches."""
    runs = {}
    for path in Path(cache).glob("*.json"):
        if path.name.endswith("_mass.json"):
            continue
        d = panel.load_json(path)
        if str(d.get("stem", "")).startswith("authority") and d.get("version") in (
            "decision",
            "v1",
        ):
            if conditions is not None:
                extra = Path(conditions) / (path.stem + "_conditions.json")
                if not extra.exists():
                    raise FileNotFoundError(extra)
                d.update(panel.load_json(extra))
            runs[d["target"], d["version"], d["stem"]] = d
    return runs


def _stratified_weights(rng, groups, strata, n):
    labels = sorted(set(strata[g] for g in groups))
    weights = np.zeros((n, len(groups)))
    for label in labels:
        block = np.array([strata[g] == label for g in groups])
        k = int(block.sum())
        weights[:, block] = rng.multinomial(k, np.full(k, 1 / k), size=n)
    return weights


def standardized_bootstrap(pairs, strata, *, draws=DRAWS, seed=SEED):
    """followup.standardized_bootstrap with source groups resampled within their stratum.

    pairs: name -> (decision components, backbone components, decision confidence,
    backbone confidence). Components of one name are averaged with equal weights.
    """
    columns = [(name, contrast) for name, sides in pairs.items() for contrast in sides[0]]
    groups = sorted(
        {g for sides in pairs.values() for rows in sides[0].values() for g, _ in rows.values()}
    )
    gi = {g: i for i, g in enumerate(groups)}
    shape = (len(groups), len(columns), 2, 6)
    shares, sums = np.zeros(shape), np.zeros(shape)
    present = np.zeros((len(groups), len(columns)))
    for j, (name, contrast) in enumerate(columns):
        decision, backbone, dc, bc = pairs[name]
        by_group = defaultdict(list)
        for case, (group, _) in decision[contrast].items():
            by_group[group].append(case)
        for group, cases in by_group.items():
            i = gi[group]
            present[i, j] = 1
            for side, values, confidence in ((0, decision, dc), (1, backbone, bc)):
                for case in cases:
                    k = panel.confidence_bin(confidence[case])
                    shares[i, j, side, k] += 1 / len(cases)
                    sums[i, j, side, k] += values[contrast][case][1] / len(cases)
    point, overlap = followup.overlap_estimate(
        shares.sum(axis=0), sums.sum(axis=0), present.sum(axis=0)
    )
    indices = {name: [i for i, (n, _) in enumerate(columns) if n == name] for name in pairs}

    def aggregate(values):
        return np.stack([values[..., ix, :].mean(axis=-2) for ix in indices.values()], axis=-2)

    rng, boot = np.random.default_rng(seed), []
    for offset in range(0, draws, 64):
        weights = _stratified_weights(rng, groups, strata, min(64, draws - offset))
        s = (weights @ shares.reshape(len(groups), -1)).reshape(-1, *shape[1:])
        t = (weights @ sums.reshape(len(groups), -1)).reshape(-1, *shape[1:])
        values, _ = followup.overlap_estimate(s, t, weights @ present)
        boot.append(aggregate(values))
    return (
        aggregate(point),
        np.concatenate(boot),
        np.array([overlap[ix].mean() for ix in indices.values()]),
    )


SCALES = (
    ("probability", "effects", None),
    ("log_odds", "logit_effects", 1e-6),
    ("log_odds", "clip_effects", 1e-3),
)


def authority_scales(cache, conditions, reference, stored):
    """Pooled authority on every scale and comparison of the follow-up paired analysis.

    stored: (effect, version, scale, clip) -> stored paired_scales row, used to assert
    that the unstratified per-domain analysis is reproduced before pooling.
    """
    runs = load_authority(cache, conditions)
    rows = []
    for scale, field, clip in SCALES:
        per = {
            e: followup.scale_pairs(runs, reference["effects"][followup.reference_key(e)], e, field)
            for e in AUTHORITY
        }
        for e in AUTHORITY:
            for version in ("raw", "confidence_standardized"):
                if version == "raw":
                    point, boot = followup.raw_bootstrap(per[e], magnitude=False)
                    overlap = np.ones(len(per[e]))
                else:
                    point, boot, overlap = followup.standardized_bootstrap(per[e])
                _, row = followup.paired_rows(
                    e, version, scale, point, boot, per[e], overlap, clip=clip
                )
                s = stored[e, version, scale, clip]
                assert abs(row["mean_delta"] - float(s["mean_delta"])) < 1e-12, (
                    e,
                    version,
                    scale,
                    clip,
                )
                assert abs(row["delta_ci_low"] - float(s["delta_ci_low"])) < 1e-12, (
                    e,
                    version,
                    scale,
                    clip,
                )
        names = sorted(set.intersection(*(set(p) for p in per.values())))
        pooled = {}
        for name in names:
            left = {e: _only(per[e][name][0]) for e in AUTHORITY}
            right = {e: _only(per[e][name][1]) for e in AUTHORITY}
            dc, bc = {}, {}
            for e in AUTHORITY:
                dc.update(per[e][name][2])
                bc.update(per[e][name][3])
            pooled[name] = (left, right, dc, bc)
        strata = _strata({n: sides[0] for n, sides in pooled.items()})
        components = {
            n + "/" + side: values
            for n, (a, b, _, _) in pooled.items()
            for side, values in (("dm", a), ("bb", b))
        }
        point, boot = stratified_bootstrap(components, strata)
        raw = (point.reshape(-1, 2), boot.reshape(DRAWS, -1, 2), np.ones(len(pooled)))
        for version, (point, boot, overlap) in (
            ("raw", raw),
            ("confidence_standardized", standardized_bootstrap(pooled, strata)),
        ):
            _, row = followup.paired_rows(
                "authority", version, scale, point, boot, pooled, overlap, clip=clip
            )
            eligible = [
                e
                for e in AUTHORITY
                if _positive(stored[e, version, scale, clip]["backbone_ci_low"])
            ]
            subset = {
                n: ({e: a[e] for e in eligible}, {e: b[e] for e in eligible}, dc, bc)
                for n, (a, b, dc, bc) in pooled.items()
            }
            if version == "raw":
                p2, b2 = stratified_bootstrap(
                    {
                        n + "/" + side: v
                        for n, (a, b, _, _) in subset.items()
                        for side, v in (("dm", a), ("bb", b))
                    },
                    strata,
                )
                p2, b2 = p2.reshape(-1, 2), b2.reshape(DRAWS, -1, 2)
            else:
                p2, b2, _ = standardized_bootstrap(subset, strata)
            rows.append(_restricted_ratio(row, eligible, p2.mean(axis=0), b2.mean(axis=1)))
    return rows


def authority(cache, reference, stored_panel, stored_pairs):
    runs = load_authority(cache)
    cohorts = {}
    for cohort in ("decision", "v1"):
        by_target = defaultdict(list)
        for (target, version, _), d in runs.items():
            if version == cohort:
                by_target[target].append(d)
        cohorts[cohort] = {}
        for target, data in by_target.items():
            components = panel.components_for(data)
            if all(e in components for e in AUTHORITY):
                cohorts[cohort][target] = {e: _only(components[e]) for e in AUTHORITY}
    pairs = {
        e: followup.scale_pairs(runs, reference["effects"][followup.reference_key(e)], e, "effects")
        for e in AUTHORITY
    }
    names = sorted(set.intersection(*(set(p) for p in pairs.values())))
    paired = {
        name + "/" + side: {e: _only(pairs[e][name][i]) for e in AUTHORITY}
        for name in names
        for side, i in (("dm", 0), ("bb", 1))
    }
    strata = _strata(*cohorts.values(), paired)

    # Reproduce the stored per-domain rows before pooling.
    for e in AUTHORITY:
        for cohort, models in cohorts.items():
            point, boot = panel.bootstrap_components({m: {e: c[e]} for m, c in models.items()})
            low, high = np.quantile(boot.mean(axis=1), [0.025, 0.975])
            s = stored_panel[cohort, e]
            assert len(models) == int(s["models"]), (e, cohort)
            assert (
                max(
                    abs(point.mean() - float(s["mean"])),
                    abs(low - float(s["ci_low"])),
                    abs(high - float(s["ci_high"])),
                )
                < 1e-12
            ), (e, cohort)
        point, boot = followup.raw_bootstrap(pairs[e], magnitude=False)
        _, row = followup.paired_rows(
            e, "raw", "probability", point, boot, pairs[e], np.ones(len(pairs[e])), clip=None
        )
        s = stored_pairs[e]
        assert abs(row["mean_delta"] - float(s["mean_delta"])) < 1e-12, e
        assert abs(row["delta_ci_low"] - float(s["delta_ci_low"])) < 1e-12, e

    eligible = [e for e in AUTHORITY if _positive(stored_pairs[e]["backbone_ci_low"])]
    subset = {k: {e: v[e] for e in eligible} for k, v in paired.items()}
    rows = []
    for weighting in WEIGHTINGS:
        for cohort, models in cohorts.items():
            point, boot = stratified_bootstrap(models, strata, weight=_weight(weighting))
            rows.append(_panel_row("authority", weighting, cohort, point, boot))
        point, boot = stratified_bootstrap(paired, strata, weight=_weight(weighting))
        row = _paired_row("authority", weighting, point.reshape(-1, 2), boot.reshape(DRAWS, -1, 2))
        p2, b2 = stratified_bootstrap(subset, strata, weight=_weight(weighting))
        p2, b2 = p2.reshape(-1, 2), b2.reshape(DRAWS, -1, 2)
        rows.append(_restricted_ratio(row, eligible, p2.mean(axis=0), b2.mean(axis=1)))
    return rows


def answer_pair_position(cache, stored):
    cases = defaultdict(dict)
    for path in Path(cache).glob("*_module2_position_scales.json"):
        d = panel.load_json(path)
        cases[d["dataset"], d["target"], d["version"]].update(d["rows"])
    per = {
        ds: {
            (t, v): {c: (g, effects[0]) for c, (g, effects) in rows.items()}
            for (dataset, t, v), rows in cases.items()
            if dataset == ds
        }
        for ds in ANSWER_PAIRS
    }
    keys = sorted(set.intersection(*(set(p) for p in per.values())))
    models = {k: {ds: per[ds][k] for ds in ANSWER_PAIRS} for k in keys}
    strata = _strata(models)
    lineage = followup.ancestry()

    # Reproduce the stored per-dataset magnitudes before pooling.
    for ds in ANSWER_PAIRS:
        point, boot = panel.bootstrap_components({k: {"position": per[ds][k]} for k in per[ds]})
        for cohort in ("decision", "v1"):
            ix = [j for j, (_, v) in enumerate(per[ds]) if v == cohort]
            s = stored[ds, cohort]
            assert abs(np.abs(point[ix]).mean() - float(s["mean_magnitude"])) < 1e-12, (ds, cohort)

    assert all(_positive(stored[ds, "v1"]["magnitude_ci_low"]) for ds in ANSWER_PAIRS)
    point, boot = stratified_bootstrap(models, strata, magnitude=True)
    rows = []
    cohort_ix = defaultdict(list)
    for j, (_, version) in enumerate(keys):
        cohort_ix[version].append(j)
    for cohort in ("decision", "v1"):
        ix = cohort_ix[cohort]
        rows.append(_panel_row("position_answer_pairs", "equal", cohort, point[ix], boot[:, ix]))
    decision = cohort_ix["decision"]
    backbone = [keys.index((lineage[keys[j][0]], "v1")) for j in decision]
    matched = np.stack([point[decision], point[backbone]], axis=1)
    samples = np.stack([boot[:, decision], boot[:, backbone]], axis=2)
    row = _paired_row("position_answer_pairs", "equal", matched, samples)
    row["retained_datasets"] = ";".join(ANSWER_PAIRS)
    rows.append(row)
    return rows


def analyze(panel_cache, followup_cache, results, output):
    panel_cache, followup_cache, results, output = map(
        Path, (panel_cache, followup_cache, results, output)
    )
    reference = panel.load_json(
        results / "panel_20261116/analysis/backbones/comparison_v1/summary.json"
    )
    with (results / "panel_20261116/analysis/panel_summary.csv").open() as f:
        stored_panel = {(r["cohort"], r["effect"]): r for r in csv.DictReader(f)}
    with (results / "panel_followup_20261118/analysis/scale/paired_scales.csv").open() as f:
        stored_pairs = {
            r["effect"]: r
            for r in csv.DictReader(f)
            if r["version"] == "raw" and r["scale"] == "probability"
        }
    with (
        results / "panel_followup_20261118/analysis/module2_position/position_panel.csv"
    ).open() as f:
        stored_position = {
            (r["dataset"], r["cohort"]): r
            for r in csv.DictReader(f)
            if r["scale"] == "probability" and r["cohort"] != "paired"
        }
    rows = authority(panel_cache, reference, stored_panel, stored_pairs)
    rows += answer_pair_position(followup_cache, stored_position)
    stored_scales = {}
    for name in ("paired_scales.csv", "paired_scales_clip.csv"):
        with (results / "panel_followup_20261118/analysis/scale" / name).open() as f:
            for r in csv.DictReader(f):
                clip = float(r["clip"]) if r["clip"] else None
                stored_scales[r["effect"], r["version"], r["scale"], clip] = r
    scales = authority_scales(panel_cache, followup_cache, reference, stored_scales)
    analysis = output / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    panel.write_csv(analysis / "pooled.csv", rows)
    panel.write_csv(analysis / "pooled_scales.csv", scales)
    write_report(rows, analysis / "pooled.md")
    (output / "README.md").write_text(README)
    return rows


def _pp(value):
    return "—" if value is None else f"{100 * value:.2f}"


def write_report(rows, path):
    lines = [
        "# Bias-level summaries across datasets",
        "",
        "Authority: macro-average over FinQA (splits pooled by source group), ContractNLI and"
        " SciQ. Position on answer pairs: macro-average of the IFBench and AlpacaEval magnitudes."
        " Values in pp. Stratified source-group bootstrap, 10,000 draws, seed 20261102, shared"
        " across models; 95% percentile intervals. Paired rows use the 17 matched pairs of"
        " comparison_v1 with one vote per decision model. Retained shares use only the"
        " datasets whose matched backbone interval lies wholly above zero.",
        "",
        "| Measure | Weighting | Cohort | N | Mean [95% CI] | Decision / backbone "
        "| Below / above | Retained [95% CI] |",
        "|---|---|---|---:|---|---|---|---|",
    ]
    for r in rows:
        paired = r["cohort"] == "paired"
        retained = (
            f"{100 * r['retained_ratio']:.1f}% [{100 * r['retained_ratio_ci_low']:.1f}%, "
            f"{100 * r['retained_ratio_ci_high']:.1f}%]"
            if paired and r.get("retained_ratio") is not None
            else "—"
        )
        lines.append(
            f"| {r['measure']} | {r['weighting']} | {r['cohort']} | {r['models']} | "
            f"{_pp(r['mean'])} [{_pp(r['ci_low'])}, {_pp(r['ci_high'])}] | "
            + (
                f"{_pp(r['decision_mean'])} / {_pp(r['backbone_mean'])} | "
                f"{r['below']} / {r['above']} | "
                if paired
                else "— | — | "
            )
            + f"{retained} |"
        )
    path.write_text("\n".join(lines) + "\n")


README = f"""# Bias-level summaries ({SNAPSHOT})

Analysis-only addendum to [panel_20261116](../panel_20261116/README.md) and
[panel_followup_20261118](../panel_followup_20261118/README.md). It adds no runs and
no model calls. It reads the stored case caches and reproduces the stored per-dataset
rows exactly before pooling them.

- [Summaries](analysis/pooled.md) and [CSV](analysis/pooled.csv).
- Authority on every scale and comparison of the paired follow-up
  ([CSV](analysis/pooled_scales.csv)), in the format of `paired_scales.csv`.

Regenerate from a restored layout (RUNBOOK §28):

```bash
PYTHONPATH=src python scripts/analyze_panel.py pooled --runs-root ../runs \\
  --base-cache ../artifacts/panel_20261116 --cache ../artifacts/panel_followup_20261118 \\
  --output results/{SNAPSHOT}
```
"""
