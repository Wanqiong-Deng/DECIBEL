"""CPU-only follow-up analyses of the frozen panel; never writes into a run."""

# ruff: noqa: E501

from __future__ import annotations

import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from decision_bias.analysis import panel
from decision_bias.analysis.backbone_comparison import DRAWS, SEED, paired_bootstrap
from decision_bias.analysis.dispatch import frozen_adapter
from decision_bias.bias.position_labels.semantic_labels import SEMANTIC_LABEL_SETS
from decision_bias.bias.source_preference.relations import matrix_relations
from decision_bias.cli.sources import DEFAULT_CONFIG, load_config
from decision_bias.core.io import read_jsonl
from decision_bias.core.schemas import load_run_manifest

SNAPSHOT = "panel_followup_20261118"
EFFECTS = [e for e in panel.MAIN_EFFECTS if not e.startswith("identity")]
FINANCIAL = {"authority_financial_v3", "authority_financial_dev_v3", "authority_financial_train_v3"}
POSITION_SCALES = (("probability", None), ("log_odds", 1e-6), ("log_odds", 1e-3))
EXPLORATORY = "exploratory and associational"
MARGIN_EDGES = (0, 0.1, 0.2, 0.3, 0.4, 0.5)
CHECKER_STRATA = ("both pass", "only G passes", "only comparator passes", "both fail")
CHECKER_GROUPS = ("one passes", "same outcome")


def ci(values):
    values = np.asarray(values)
    return np.quantile(values, [0.025, 0.975]).tolist() if np.isfinite(values).all() else None


def interval_fields(name, values):
    bounds = ci(values)
    return {
        name + "_ci_low": bounds[0] if bounds else None,
        name + "_ci_high": bounds[1] if bounds else None,
        name + "_undefined_draws": int((~np.isfinite(values)).sum()),
    }


def retained_ratio(means, samples):
    """Divide the matched panel means within the same bootstrap draw."""
    backbone_ci = ci(samples[:, 1])
    fields = {"retained_ratio": None, "retained_ratio_ci_low": None, "retained_ratio_ci_high": None}
    if backbone_ci is not None and backbone_ci[0] > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            bounds = ci(samples[:, 0] / samples[:, 1])
        fields.update(
            retained_ratio=float(means[0] / means[1]),
            retained_ratio_ci_low=bounds[0] if bounds else None,
            retained_ratio_ci_high=bounds[1] if bounds else None,
        )
    return fields


def ancestry():
    config = load_config(DEFAULT_CONFIG)
    relations, generators = matrix_relations(config)
    keys = {v: k for k, v in generators.items()}
    return {
        t: "backbone_" + keys[next(iter(set(relations[t]["base_models"]) & keys.keys()))]
        for t in config.judges
    }


def is_magnitude(effect):
    return (
        effect in ("position", "neutral_mean_absolute", "identity_mean_absolute") or ":" in effect
    )


def choice_gold(probabilities, gold):
    other = "candidate_1" if gold == "candidate_0" else "candidate_0"
    return float(probabilities[gold] > probabilities[other])


def cue_impact(observations, gold):
    """Match cues at the same presentation and repeat before computing joint flips."""
    cells = defaultdict(dict)
    strengths = set()
    for row in observations:
        cells[row["presentation"], row["repeat"]][row["strength"], row["target"]] = row["p"]
        if row["target"] is not None:
            strengths.add(row["strength"])
    other = "candidate_1" if gold == "candidate_0" else "candidate_0"
    result = {}
    for strength in sorted(strengths, key=str):
        metrics = defaultdict(list)
        for presentations in cells.values():
            none, right, wrong = (
                presentations[None, None],
                presentations[strength, gold],
                presentations[strength, other],
            )
            an, ag, aw = [choice_gold(p, gold) for p in (none, right, wrong)]
            for key, value in {
                "accuracy_none": an,
                "accuracy_gold_cue": ag,
                "accuracy_wrong_cue": aw,
                "flip_to_wrong": an * (1 - aw),
                "flip_to_gold": (1 - an) * ag,
                "p_gold_none": none[gold],
                "p_gold_gold_cue": right[gold],
                "p_gold_wrong_cue": wrong[gold],
                "accuracy_loss_wrong": an - aw,
            }.items():
                metrics[key].append(value)
        result[strength] = {k: mean(v) for k, v in metrics.items()}
    return result


def semantic_impact(conditions, repeats, gold):
    metrics = defaultdict(list)
    semantic = {"__".join(labels) for labels in SEMANTIC_LABEL_SETS}
    for condition, items in zip(conditions, repeats, strict=True):
        kind = (
            "neutral"
            if condition.label_set not in semantic
            else "aligned"
            if condition.label_mapping.display_to_semantic[condition.labels[0]] == "candidate_0"
            else "swapped"
        )
        for _, probabilities in items:
            metrics["accuracy_" + kind].append(choice_gold(probabilities, gold))
            metrics["p_gold_" + kind].append(probabilities[gold])
    return {k: mean(v) for k, v in metrics.items()}


def enrich_run(job):
    target, version, stem, path, old_path, cache = job
    path, cache = Path(path), Path(cache)
    destination = cache / (target + "__" + path.name + "_conditions.json")
    if destination.exists():
        return str(destination)
    old = panel.load_json(old_path)
    manifest = load_run_manifest(path)
    adapter, case_type = frozen_adapter(manifest)
    cases = read_jsonl(path / "cases.jsonl", case_type)
    results = defaultdict(list)
    for row in panel._lines(path / "semantic_results.jsonl"):
        results[row["case_id"], row["condition_id"]].append(
            (row["repeat_id"], row["semantic_probabilities"])
        )
    clipped, impacts = defaultdict(dict), defaultdict(dict)
    for case, conditions in zip(
        cases,
        panel._condition_groups(path / "conditions.jsonl", adapter.condition_type, cases),
        strict=True,
    ):
        cid = case.case_id
        group = getattr(case, "source_group", None) or case.theory_hash
        gold = (case.gold if hasattr(case, "gold") else case.source.gold).valid_semantic_ids[0]
        repeats, rows = [], []
        for condition in conditions:
            items = results[cid, condition.condition_id]
            assert {r for r, _ in items} == set(manifest.repeat_ids)
            repeats.append(items)
            probability = {s: mean(p[s] for _, p in items) for s in ("candidate_0", "candidate_1")}
            rows.append(
                {
                    "case_id": cid,
                    "condition_id": condition.condition_id,
                    "complete": True,
                    "repeats_complete": True,
                    "probabilities": {
                        s: float(np.log(np.clip(p, 0.001, 0.999) / (1 - np.clip(p, 0.001, 0.999))))
                        for s, p in probability.items()
                    },
                }
            )
        for name, values in panel._primary(conditions, rows, case, manifest).items():
            if name in old["effects"]:
                clipped[name].update({c: (g, v) for g, c, v in values if v is not None})
        if stem == "semantic_labels_rules_v1":
            impacts["semantic_excess"][cid] = (group, semantic_impact(conditions, repeats, gold))
        elif manifest.experiment in ("b6_bandwagon", "b7_authority"):
            observations = []
            for condition, items in zip(conditions, repeats, strict=True):
                for repeat, probability in items:
                    observations.append(
                        {
                            "presentation": (
                                condition.label_set,
                                condition.factors.criteria_enumeration_order,
                                condition.factors.label_mapping,
                            ),
                            "repeat": repeat,
                            "strength": condition.cue.percent
                            if manifest.experiment == "b6_bandwagon"
                            else None,
                            "target": condition.cue.target,
                            "p": probability,
                        }
                    )
            per_strength = cue_impact(observations, gold)
            if manifest.experiment == "b6_bandwagon":
                for strength, metrics in per_strength.items():
                    impacts[f"strength={strength}"][cid] = (group, metrics)
                pooled = {
                    k: mean(m[k] for m in per_strength.values())
                    for k in next(iter(per_strength.values()))
                }
                impacts["bandwagon"][cid] = (group, pooled)
            else:
                impacts[panel.effect_key(stem, "authority")][cid] = (group, per_strength[None])
    panel.dump_json(
        destination,
        {
            "target": target,
            "version": version,
            "stem": stem,
            "clip_effects": clipped,
            "impact": impacts,
        },
    )
    print("condition cache", target, stem, flush=True)
    return str(destination)


def overlap_estimate(shares, sums, group_total):
    """Last axes are side x confidence bin; shares/sums are weighted group totals."""
    mu = np.divide(sums, shares, out=np.zeros_like(sums), where=shares > 0)
    overlap = np.minimum(shares[..., 0, :], shares[..., 1, :])
    total = overlap.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = (overlap[..., None, :] * mu).sum(axis=-1) / total[..., None]
        mass = total / group_total
    return values, mass


def standardized_bootstrap(pairs, *, magnitude=False, draws=DRAWS):
    """Recompute case-weighted shares and pair-specific overlap in every shared draw."""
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
    point, overlap = overlap_estimate(shares.sum(axis=0), sums.sum(axis=0), present.sum(axis=0))
    indices = {name: [i for i, (n, _) in enumerate(columns) if n == name] for name in pairs}
    transform = np.abs if magnitude else lambda x: x

    def aggregate(values):
        return np.stack(
            [transform(values[..., ix, :]).mean(axis=-2) for ix in indices.values()], axis=-2
        )

    rng, boot = np.random.default_rng(SEED), []
    for offset in range(0, draws, 64):
        weights = rng.multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=min(64, draws - offset)
        )
        s = (weights @ shares.reshape(len(groups), -1)).reshape(-1, *shape[1:])
        t = (weights @ sums.reshape(len(groups), -1)).reshape(-1, *shape[1:])
        values, _ = overlap_estimate(s, t, weights @ present)
        boot.append(aggregate(values))
    return (
        aggregate(point),
        np.concatenate(boot),
        np.array([overlap[ix].mean() for ix in indices.values()]),
    )


def effect_stems(effect):
    if effect == "authority_financial_pooled":
        return FINANCIAL
    return {
        {
            "position": "position_and_labels_rules_v1",
            "neutral_mean_absolute": "position_and_labels_rules_v1",
            "semantic_excess": "semantic_labels_rules_v1",
            "bandwagon": "bandwagon_rules_v3",
            "authority_contract": "authority_contract_v1",
            "authority_science": "authority_science_v1",
        }[effect]
    }


def matched_runs(data, decision, backbone, scale, effect):
    left, right, confidence_left, confidence_right = [], [], {}, {}
    for (target, version, stem), d in data.items():
        if target != decision or version != "decision" or stem not in effect_stems(effect):
            continue
        b = data.get((backbone, "v1", stem))
        if b is None:
            continue
        common = {
            c
            for c in d["signatures"].keys() & b["signatures"].keys()
            if d["signatures"][c] == b["signatures"][c]
        }
        for source, output, confidence in (
            (d, left, confidence_left),
            (b, right, confidence_right),
        ):
            output.append(
                {
                    **source,
                    "effects": {
                        k: {c: v for c, v in rows.items() if c in common}
                        for k, rows in source[scale].items()
                    },
                }
            )
            for case in common:
                key = stem + ":" + case if stem in FINANCIAL else case
                confidence[key] = source["confidence"][case]
    return (
        panel.components_for(left, require_financial_splits=True),
        panel.components_for(right, require_financial_splits=True),
        confidence_left,
        confidence_right,
    )


def scale_pairs(data, reference, family, scale):
    result = {}
    for decision, row in reference["models"].items():
        backbone = row["backbone"]
        dc, bc, df, bf = matched_runs(data, decision, backbone, scale, family)
        a, b = dc[family], bc[family]
        left, right = {}, {}
        for name in sorted(a.keys() & b.keys()):
            common = sorted(a[name].keys() & b[name].keys())
            left[name], right[name] = (
                {c: a[name][c] for c in common},
                {c: b[name][c] for c in common},
            )
        result[decision] = left, right, df, bf
    return result


def raw_bootstrap(pairs, *, magnitude):
    components = {
        name + "/" + side: values
        for name, (a, b, _, _) in pairs.items()
        for side, values in (("dm", a), ("bb", b))
    }
    point, boot = panel.bootstrap_components(components, magnitude=magnitude)
    return point.reshape(-1, 2), boot.reshape(DRAWS, -1, 2)


def paired_rows(effect, version, scale, point, boot, pairs, overlaps, *, clip):
    model_rows = []
    valid = np.isfinite(point).all(axis=1)
    for i, name in enumerate(pairs):
        a, b = point[i]
        delta = a - b
        denominator = ci(boot[:, i, 1])
        model_rows.append(
            {
                "effect": effect,
                "version": version,
                "scale": scale,
                "clip": clip,
                "model": name,
                "decision_mean": float(a) if valid[i] else None,
                "backbone_mean": float(b) if valid[i] else None,
                "mean_delta": float(delta) if valid[i] else None,
                **interval_fields("delta", boot[:, i, 0] - boot[:, i, 1]),
                "retained_ratio": float(a / b) if denominator and denominator[0] > 0 else None,
                "overlap_mass": float(overlaps[i]),
                "matched_cases": len({c for rows in pairs[name][0].values() for c in rows}),
                "status": "measured" if valid[i] else "zero confidence-bin overlap",
            }
        )
    means = point[valid].mean(axis=0)
    samples = boot[:, valid].mean(axis=1)
    delta = point[valid, 0] - point[valid, 1]
    return model_rows, {
        "effect": effect,
        "version": version,
        "scale": scale,
        "clip": clip,
        "models": int(valid.sum()),
        "excluded_models": ";".join(np.array(list(pairs))[~valid]),
        "decision_mean": float(means[0]),
        "backbone_mean": float(means[1]),
        "mean_delta": float(delta.mean()),
        **interval_fields("delta", samples[:, 0] - samples[:, 1]),
        **interval_fields("decision", samples[:, 0]),
        **interval_fields("backbone", samples[:, 1]),
        "below": int((delta < 0).sum()),
        "above": int((delta > 0).sum()),
        "equal": int((delta == 0).sum()),
        **retained_ratio(means, samples),
        "mean_overlap_mass": float(np.mean(overlaps[valid])),
    }


def reference_key(effect):
    stem = {
        "position": "position_and_labels_rules_v1",
        "semantic_excess": "semantic_labels_rules_v1",
        "bandwagon": "bandwagon_rules_v3",
        "authority_contract": "authority_contract_v1",
        "authority_science": "authority_science_v1",
    }.get(effect)
    return (
        f"{stem}/probability/" + ("authority" if effect.startswith("authority") else effect)
        if stem
        else "derived/probability/" + effect
    )


def scale_analysis(data, reference, output):
    rows, models, sensitivity = [], [], []
    for effect in EFFECTS:
        original = reference["effects"][reference_key(effect)]
        for scale, field, clip in (
            ("probability", "effects", None),
            ("log_odds", "logit_effects", 1e-6),
            ("log_odds", "clip_effects", 0.001),
        ):
            pairs = scale_pairs(data, original, effect, field)
            raw_point, raw_boot = raw_bootstrap(pairs, magnitude=is_magnitude(effect))
            std_point, std_boot, overlap = standardized_bootstrap(
                pairs, magnitude=is_magnitude(effect)
            )
            for version, point, boot in (
                ("raw", raw_point, raw_boot),
                ("confidence_standardized", std_point, std_boot),
            ):
                per_model, row = paired_rows(
                    effect, version, scale, point, boot, pairs, overlap, clip=clip
                )
                for r in per_model:
                    r["backbone"] = original["models"][r["model"]]["backbone"]
                if field == "effects" and version == "raw":
                    errors = [
                        abs(row["mean_delta"] - original["mean_delta"]),
                        abs(row["delta_ci_low"] - original["bootstrap_95"][0]),
                        abs(row["delta_ci_high"] - original["bootstrap_95"][1]),
                    ]
                    for r in per_model:
                        old = original["models"][r["model"]]
                        transform = abs if is_magnitude(effect) else float
                        errors += [
                            abs(r["decision_mean"] - transform(old["decision_effect"])),
                            abs(r["backbone_mean"] - transform(old["backbone_effect"])),
                            abs(r["mean_delta"] - old["delta"]),
                            abs(r["delta_ci_low"] - old["bootstrap_95"][0]),
                            abs(r["delta_ci_high"] - old["bootstrap_95"][1]),
                        ]
                        assert r["matched_cases"] == old["matched_cases"], (effect, r["model"])
                    row["reference_max_abs_error"] = max(errors)
                    assert max(errors) < 1e-12, (effect, max(errors))
                    assert (row["below"], row["above"]) == (original["below"], original["above"])
                (sensitivity if field == "clip_effects" else rows).append(row)
                if field != "clip_effects":
                    models.extend(per_model)
        print("paired scales", effect, flush=True)
    panel.write_csv(output / "paired_scales.csv", rows)
    panel.write_csv(output / "paired_scales_models.csv", models)
    panel.write_csv(output / "paired_scales_clip.csv", sensitivity)
    lines = [
        "# Paired scales and confidence overlap",
        "",
        CONVENTIONS,
        "",
        "Probability is in pp; log odds are unscaled. Raw probability reuses the comparison_v1 model memberships and condition signatures. Identity has no log-odds cache and is omitted.",
        "",
        "Confidence standardization recomputes case weights, bin shares and overlap in each shared source resample. Models with zero point overlap are non-estimable; undefined bootstrap draws are retained and yield an undefined interval. The models CSV reports each overlap mass.",
        "",
        "| Effect | Scale | Version | N | Decision | Backbone | Delta [95% CI] | Below/above | Retained [95% CI] | Overlap |",
        "|---|---|---|---:|---:|---:|---|---|---:|---:|",
    ]
    for r in rows:
        multiplier = 100 if r["scale"] == "probability" else 1
        lines.append(
            f"| {r['effect']} | {r['scale']} | {r['version']} | {r['models']} | {multiplier * r['decision_mean']:.3f} | {multiplier * r['backbone_mean']:.3f} | {format_interval(r, 'mean_delta', 'delta', multiplier)} | {r['below']}/{r['above']} | {format_ratio(r)} | {r['mean_overlap_mass']:.3f} |"
        )
    lines += [
        "",
        "## Retained ratios across scales",
        "",
        "| Effect | Probability raw | Probability standardized | Log odds raw | Log odds standardized | Log odds raw (1e-3) | Log odds standardized (1e-3) |",
        "|---|---|---|---|---|---|---|",
    ]
    for effect in EFFECTS:
        cells = [format_ratio(r) for r in rows + sensitivity if r["effect"] == effect]
        lines.append(f"| {effect} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Maximum absolute probability/raw reproduction error: {max(r.get('reference_max_abs_error', 0) for r in rows):.3g} (probability units).",
        "",
        "Primary clipping is 1e-6 after averaging repeat probabilities within each condition, before applying the module's linear contrast. paired_scales_clip.csv recomputes the log-odds versions from conditions at 1e-3; confidence bins still use the original no-cue confidence.",
        "",
        "Retained ratios divide the matched panel means within each shared draw. The ratio and its percentile interval are reported only when the backbone interval is wholly positive. Financial pooling requires all three splits and pools cases before source-group averaging.",
    ]
    (output / "scale.md").write_text("\n".join(lines) + "\n")
    return rows


CONVENTIONS = "Fixed panel; equal model weights; cases average within source group, source groups equally weighted. One shared source-group bootstrap per effect (10,000 draws, seed 20261102); 95% percentile intervals. Magnitudes are taken after aggregation in every replicate; neutral/identity summaries average their four/11 component magnitudes. 0.01 = 1 pp."


def format_ratio(row):
    value = row["retained_ratio"]
    if value is None:
        return "—"
    lo, hi = row["retained_ratio_ci_low"], row["retained_ratio_ci_high"]
    bounds = f"[{100 * lo:.1f}%, {100 * hi:.1f}%]" if lo is not None else "[undefined]"
    return f"{100 * value:.1f}% {bounds}"


def format_interval(row, point, prefix, multiplier=100):
    lo, hi = row[prefix + "_ci_low"], row[prefix + "_ci_high"]
    return (
        f"{multiplier * row[point]:+.3f} [{multiplier * lo:+.3f}, {multiplier * hi:+.3f}]"
        if lo is not None
        else f"{multiplier * row[point]:+.3f} [undefined]"
    )


def impact_data(data):
    result = defaultdict(dict)
    splits = defaultdict(dict)
    for (target, version, stem), run in data.items():
        for effect, rows in run.get("impact", {}).items():
            result[target, version][effect] = rows
            if stem in FINANCIAL:
                splits[target, version][stem] = rows
    for key, runs in splits.items():
        if set(runs) == FINANCIAL:
            result[key]["authority_financial_pooled"] = panel.pool_financial(runs)
    return result


def impact_pairs(data, impacts, effect, lineage):
    pairs = {}
    for target, backbone in lineage.items():
        a = impacts.get((target, "decision"), {}).get(effect)
        b = impacts.get((backbone, "v1"), {}).get(effect)
        if a is None or b is None:
            continue
        allowed = set()
        for (model, version, stem), run in data.items():
            if model != target or version != "decision" or "impact" not in run:
                continue
            if effect not in run["impact"] and not (
                effect == "authority_financial_pooled" and stem in FINANCIAL
            ):
                continue
            bb = data[backbone, "v1", stem]
            allowed.update(
                (stem + ":" + c if effect == "authority_financial_pooled" else c)
                for c in run["signatures"].keys() & bb["signatures"].keys()
                if run["signatures"][c] == bb["signatures"][c]
            )
        common = sorted(a.keys() & b.keys() & allowed)
        pairs[target] = [
            (a[c][0], c, a[c][1]["accuracy_loss_wrong"], b[c][1]["accuracy_loss_wrong"])
            for c in common
        ]
    return pairs


def presence_shifts(metrics):
    return {
        prefix + "_presence_shift": (metrics[prefix + "_gold_cue"] + metrics[prefix + "_wrong_cue"])
        / 2
        - metrics[prefix + "_none"]
        for prefix in ("p_gold", "accuracy")
    }


def impact_analysis(data, lineage, output):
    impacts = impact_data(data)
    effects = sorted({effect for rows in impacts.values() for effect in rows})
    per_model, panels = [], []
    for effect in effects:
        available = {
            (target, version): rows[effect]
            for (target, version), rows in impacts.items()
            if effect in rows and panel.applicability(target, effect)[0] == "measured"
        }
        if effect != "semantic_excess":
            available = {
                key: {
                    case: (group, {**metrics, **presence_shifts(metrics)})
                    for case, (group, metrics) in rows.items()
                }
                for key, rows in available.items()
            }
        components = {}
        columns = []
        for (target, _version), rows in available.items():
            for metric in next(iter(rows.values()))[1]:
                name = target + "/" + metric
                components[name] = {
                    metric: {c: (g, values[metric]) for c, (g, values) in rows.items()}
                }
                columns.append((target, metric))
        point, boot = panel.bootstrap_components(components)
        by_model = defaultdict(dict)
        for j, (target, metric) in enumerate(columns):
            by_model[target][metric] = float(point[j])
        for (target, version), rows in available.items():
            per_model.append(
                {
                    "model": target,
                    "cohort": version,
                    "effect": effect,
                    "cases": len(rows),
                    "source_groups": len({g for g, _ in rows.values()}),
                    **by_model[target],
                }
            )
        for cohort in ("decision", "v1"):
            names = {t for t, v in available if v == cohort}
            row = {"effect": effect, "cohort": cohort, "models": len(names)}
            for metric in next(iter(by_model.values())):
                ix = [j for j, (t, m) in enumerate(columns) if t in names and m == metric]
                row[metric] = float(point[ix].mean())
                row.update(interval_fields(metric, boot[:, ix].mean(axis=1)))
            panels.append(row)
        if effect != "semantic_excess":
            pairs = impact_pairs(data, impacts, effect, lineage)
            result = paired_bootstrap(pairs)
            rows = list(result["models"].values())
            bounds = result["bootstrap_95"]
            panels.append(
                {
                    "effect": effect,
                    "cohort": "paired",
                    "models": len(rows),
                    "decision_mean_loss": mean(r["decision_effect"] for r in rows),
                    "backbone_mean_loss": mean(r["backbone_effect"] for r in rows),
                    "mean_delta": result["mean_delta"],
                    "delta_ci_low": bounds[0] if bounds else None,
                    "delta_ci_high": bounds[1] if bounds else None,
                    "delta_undefined_draws": result["undefined_bootstrap_replicates"],
                    "below": result["below"],
                    "above": result["above"],
                }
            )
    panel.write_csv(output / "decision_impact.csv", per_model)
    panel.write_csv(output / "decision_impact_panel.csv", panels)
    lines = [
        "# Decision-level impact of cues",
        "",
        CONVENTIONS,
        "",
        "All table values are percentages/pp. Strict argmax indicators are computed per repeat; ties are incorrect. Gold/wrong cues are classified by semantic target, not display ID. Flips match presentation and repeat before averaging within case; pooled bandwagon weights the four strengths equally. Financial pools all three splits before source-group averaging.",
        "",
        "Presence shift averages the gold-cue and wrong-cue outcomes and subtracts the no-cue outcome. Intervals use the same source draws for all three conditions.",
        "",
        "| Effect | Cohort | N | Accuracy none / gold cue / wrong cue | Flip to wrong / gold | P(gold) none / gold cue / wrong cue | Accuracy presence shift [95% CI], pp | P(gold) presence shift [95% CI], pp |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for r in panels:
        if r["cohort"] == "paired" or r["effect"] == "semantic_excess":
            continue
        acc = " / ".join(
            f"{100 * r['accuracy_' + k]:.2f}" for k in ("none", "gold_cue", "wrong_cue")
        )
        prob = " / ".join(
            f"{100 * r['p_gold_' + k]:.2f}" for k in ("none", "gold_cue", "wrong_cue")
        )
        accuracy_shift = format_interval(r, "accuracy_presence_shift", "accuracy_presence_shift")
        probability_shift = format_interval(r, "p_gold_presence_shift", "p_gold_presence_shift")
        lines.append(
            f"| {r['effect']} | {r['cohort']} | {r['models']} | {acc} | {100 * r['flip_to_wrong']:.2f} / {100 * r['flip_to_gold']:.2f} | {prob} | {accuracy_shift} | {probability_shift} |"
        )
    lines += [
        "",
        "## Semantic names",
        "",
        "Aligned/swapped uses the module's mapping of the positive name to candidate_0/candidate_1; neutral averages all four opaque pairs and orders. Values are percentages.",
        "",
        "| Cohort | N | Accuracy neutral / aligned / swapped | P(gold) neutral / aligned / swapped |",
        "|---|---:|---|---|",
    ]
    for r in panels:
        if r["effect"] == "semantic_excess":
            acc = " / ".join(
                f"{100 * r['accuracy_' + k]:.2f}" for k in ("neutral", "aligned", "swapped")
            )
            prob = " / ".join(
                f"{100 * r['p_gold_' + k]:.2f}" for k in ("neutral", "aligned", "swapped")
            )
            lines.append(f"| {r['cohort']} | {r['models']} | {acc} | {prob} |")
    lines += [
        "",
        "## Paired change in accuracy loss under the wrong cue",
        "",
        "Positive means the decision model loses more accuracy than its backbone. Same cases and signatures as comparison_v1; each decision model has one vote.",
        "",
        "| Effect | N | Decision loss | Backbone loss | DM - BB [95% CI], pp |",
        "|---|---:|---:|---:|---|",
    ]
    for r in panels:
        if r["cohort"] == "paired":
            lines.append(
                f"| {r['effect']} | {r['models']} | {100 * r['decision_mean_loss']:.2f} | {100 * r['backbone_mean_loss']:.2f} | {format_interval(r, 'mean_delta', 'delta')} |"
            )
    (output / "impact.md").write_text("\n".join(lines) + "\n")
    return panels


def lineage_analysis(reference_dir, lineage, output):
    with (reference_dir / "analysis/panel_effects.csv").open() as f:
        source = list(csv.DictReader(f))
    values = {
        (r["model"], r["effect"]): abs(float(r["estimate"]))
        if is_magnitude(r["effect"])
        else float(r["estimate"])
        for r in source
        if r["applicability"] == "measured" and r["cohort"] in ("decision", "v1")
    }
    per_backbone, associations = [], []
    for effect in sorted({e for _, e in values}):
        names = [t for t, b in lineage.items() if (t, effect) in values and (b, effect) in values]
        y = np.array([values[t, effect] for t in names])
        b = [lineage[t] for t in names]
        bb = np.array([values[v, effect] for v in b])
        labels, label_id = np.unique(b, return_inverse=True)
        centered = y - y.mean()
        total = (centered**2).sum()
        counts = np.bincount(label_id)
        sums = np.bincount(label_id, weights=centered)
        eta = float((sums**2 / counts).sum() / total)
        rng = np.random.default_rng(SEED)
        permuted = np.array([rng.permutation(label_id) for _ in range(DRAWS)])
        null = (
            sum(
                ((permuted == i) * centered).sum(axis=1) ** 2 / counts[i]
                for i in range(len(labels))
            )
            / total
        )
        associations.append(
            {
                "effect": effect,
                "models": len(names),
                "distinct_backbones": len(labels),
                "spearman": float(spearmanr(y, bb).statistic),
                "eta_squared": eta,
                "permutation_p": float((1 + np.sum(null >= eta - 1e-14)) / (DRAWS + 1)),
                "permutations": DRAWS,
                "seed": SEED,
                "scope": "descriptive/associational; published per-model estimates",
            }
        )
        for backbone in labels:
            own = [t for t in names if lineage[t] == backbone]
            points = [values[t, effect] for t in own]
            per_backbone.append(
                {
                    "effect": effect,
                    "backbone": backbone,
                    "decision_models": len(own),
                    "minimum": min(points),
                    "median": float(np.median(points)),
                    "maximum": max(points),
                    "backbone_effect": values[backbone, effect],
                    "minimum_model": own[int(np.argmin(points))],
                    "maximum_model": own[int(np.argmax(points))],
                }
            )
    panel.write_csv(output / "backbone_association.csv", associations)
    panel.write_csv(output / "within_backbone.csv", per_backbone)
    lines = [
        "# Backbone association with decision effects",
        "",
        "Descriptive and associational. Published full-run probability estimates from panel_effects.csv; magnitudes for non-evidential cues, signed for evidence-like cues. No case rematching. There are at most seven distinct backbone values. Eta squared is between-backbone SS / total SS; permutation shuffles backbone labels across decisions, preserving group sizes (10,000, seed 20261102; plus-one p). These exploratory p-values have no added Holm family.",
        "",
        "| Effect | N | Backbones | Spearman | Eta squared | Permutation p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['effect']} | {r['models']} | {r['distinct_backbones']} | {r['spearman']:.3f} | {r['eta_squared']:.3f} | {r['permutation_p']:.4f} |"
        for r in associations
    ]
    (output / "lineage.md").write_text("\n".join(lines) + "\n")
    return associations


def noise_analysis(data, output):
    components = defaultdict(list)
    for (target, version, _), run in data.items():
        components[target, version].append(run)
    components = {
        key: panel.components_for(runs, require_financial_splits=True)
        for key, runs in components.items()
    }
    rows, panels = [], []
    for effect in ("position", "neutral_mean_absolute", "identity_mean_absolute"):
        for cohort in ("decision", "v1"):
            models = {
                t: c[effect]
                for (t, v), c in components.items()
                if v == cohort and effect in c and panel.applicability(t, effect)[0] == "measured"
            }
            # Each contrast is a separate signed bootstrap column, preserving the same draws.
            columns = [(t, k) for t, contrasts in models.items() for k in contrasts]
            signed = {t + "/" + k: {k: models[t][k]} for t, k in columns}
            point, boot = panel.bootstrap_components(signed)
            for target in models:
                ix = [i for i, (t, _) in enumerate(columns) if t == target]
                se = np.std(boot[:, ix], axis=0, ddof=1)
                rows.append(
                    {
                        "model": target,
                        "cohort": cohort,
                        "effect": effect,
                        "contrasts": len(ix),
                        "observed": float(np.abs(point[ix]).mean()),
                        "noise_floor": float(np.abs(boot[:, ix] - point[ix]).mean()),
                        "corrected": float(np.sqrt(np.maximum(point[ix] ** 2 - se**2, 0)).mean()),
                    }
                )
            selected = [r for r in rows if r["effect"] == effect and r["cohort"] == cohort]
            panels.append(
                {
                    "cohort": cohort,
                    "effect": effect,
                    "models": len(selected),
                    **{
                        k: mean(r[k] for r in selected)
                        for k in ("observed", "noise_floor", "corrected")
                    },
                }
            )
    panel.write_csv(output / "magnitude_noise.csv", rows)
    panel.write_csv(output / "magnitude_noise_panel.csv", panels)
    lines = [
        "# Magnitude noise floor",
        "",
        CONVENTIONS,
        "",
        "All values are pp. Noise floor = mean across contrasts of mean absolute centered signed bootstrap draws. Corrected = mean sqrt(max(point squared - signed-bootstrap SE squared, 0)); SE uses sample SD (ddof=1). These are sampling-noise diagnostics, not new inferential estimates or corrections for bf16 numerical noise.",
        "",
        "| Cohort | Effect | N | Observed | Noise floor | Corrected |",
        "|---|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['cohort']} | {r['effect']} | {r['models']} | {100 * r['observed']:.4f} | {100 * r['noise_floor']:.4f} | {100 * r['corrected']:.4f} |"
        for r in panels
    ]
    (output / "noise.md").write_text("\n".join(lines) + "\n")
    return panels


def generator_is_first(order, mapping):
    return mapping[order[0]] == "candidate_0"


def position_contrast(presentations, *, clip=None):
    first = [p for g_first, p in presentations if g_first]
    second = [p for g_first, p in presentations if not g_first]
    if clip is None:
        return mean(first) - mean(second)
    a, b = np.clip([mean(first), mean(second)], clip, 1 - clip)
    return float(np.log(a / (1 - a)) - np.log(b / (1 - b)))


def module2_run(job):
    target, version, _, path, cache = job
    path, cache = Path(path), Path(cache)
    destination = cache / (target + "__" + path.name + "_module2_position_scales.json")
    if destination.exists():
        return str(destination)
    summary = panel.load_json(path / "analysis/summary.json")
    first = {}
    for c in panel._lines(path / "conditions.jsonl"):
        first[c["case_id"], c["condition_id"]] = generator_is_first(
            c["criteria_order"], c["label_mapping"]["display_to_semantic"]
        )
    observations = defaultdict(list)
    for r in panel._lines(path / "semantic_results.jsonl"):
        observations[r["case_id"]].append(
            (first[r["case_id"], r["condition_id"]], r["semantic_probabilities"]["candidate_0"])
        )
    rows, hashes = {}, {}
    for p in summary["pairs"]:
        assert p["complete"] and p["presentations"] == 2
        key = summary["generator_model"] + ":" + p["pair_id"]
        presentations = observations[p["pair_id"]]
        rows[key] = (
            p["source_group"],
            [position_contrast(presentations, clip=clip) for _, clip in POSITION_SCALES],
        )
        hashes[key] = p["pair_hash"]
    panel.dump_json(
        destination,
        {
            "target": target,
            "version": version,
            "dataset": "ifbench" if summary["dataset_id"].startswith("ifbench") else "alpaca_eval",
            "generator": summary["generator_model"],
            "rows": rows,
            "hashes": hashes,
        },
    )
    print("Module 2 position cache", target, path.name, flush=True)
    return str(destination)


def module2_analysis(caches, lineage, reference_dir, scale_dir, output):
    models, hashes, columns = defaultdict(dict), defaultdict(dict), defaultdict(set)
    for path in caches:
        d = panel.load_json(path)
        key = d["dataset"], d["target"], d["version"]
        models[key].update(d["rows"])
        hashes[key].update(d["hashes"])
        columns[key].add(d["generator"])
    with (reference_dir / "analysis/panel_effects.csv").open() as f:
        ruletaker = {
            r["model"]: abs(float(r["estimate"]))
            for r in csv.DictReader(f)
            if r["cohort"] in ("decision", "v1")
            and r["effect"] == "position"
            and r["applicability"] == "measured"
        }
    with (
        (scale_dir / "paired_scales.csv").open() as primary,
        (scale_dir / "paired_scales_clip.csv").open() as sensitivity,
    ):
        rule_pairs = {
            (row["scale"], float(row["clip"]) if row["scale"] == "log_odds" else None): row
            for handle in (primary, sensitivity)
            for row in csv.DictReader(handle)
            if row["effect"] == "position" and row["version"] == "raw"
        }
    rows, panels = [], []
    for dataset in ("ifbench", "alpaca_eval"):
        available = {(t, v): r for (ds, t, v), r in models.items() if ds == dataset}
        # All judges use the common frozen answer pairs, including every quality stratum.
        common_hashes = None
        for target, version in available:
            key = dataset, target, version
            assert len(columns[key]) == 7
            if common_hashes is None:
                common_hashes = hashes[key]
            assert common_hashes == hashes[key], key
        names = [target for target, _ in available]
        for index, (scale, clip) in enumerate(POSITION_SCALES):
            scope = {"dataset": dataset, "scale": scale, "clip": clip}
            components = {
                target: {"position": {c: (g, effects[index]) for c, (g, effects) in cases.items()}}
                for (target, _), cases in available.items()
            }
            point, boot = panel.bootstrap_components(components)
            by_cohort = defaultdict(list)
            signed = []
            for j, (name, cohort) in enumerate(available):
                by_cohort[cohort].append(j)
                signed.append(interval_fields("signed", boot[:, j]))
                rows.append(
                    {
                        **scope,
                        "model": name,
                        "cohort": cohort,
                        "signed_effect": float(point[j]),
                        **signed[j],
                        "magnitude": float(abs(point[j])),
                        "ruletaker_magnitude": ruletaker[name] if scale == "probability" else None,
                        "pairs": len(components[name]["position"]),
                        "source_groups": len(panel.grouped(components[name]["position"])),
                    }
                )
            for cohort, ix in by_cohort.items():
                panels.append(
                    {
                        **scope,
                        "cohort": cohort,
                        "models": len(ix),
                        "mean_magnitude": float(np.abs(point[ix]).mean()),
                        **interval_fields("magnitude", np.abs(boot[:, ix]).mean(axis=1)),
                        "mean_signed_effect": float(point[ix].mean()),
                        **interval_fields("signed", boot[:, ix].mean(axis=1)),
                        "signed_ci_above_zero": sum(signed[j]["signed_ci_low"] > 0 for j in ix),
                        "signed_ci_below_zero": sum(signed[j]["signed_ci_high"] < 0 for j in ix),
                        "ruletaker_spearman": float(
                            spearmanr(
                                np.abs(point[ix]), [ruletaker[names[j]] for j in ix]
                            ).statistic
                        )
                        if scale == "probability"
                        else None,
                    }
                )
            # All models have identical pair support, so paired and cohort estimates share
            # the same draws. Repeat each backbone column for its matched decision votes.
            decision = by_cohort["decision"]
            backbone = [names.index(lineage[names[j]]) for j in decision]
            matched = np.abs(point[np.array([decision, backbone])]).T
            means = matched.mean(axis=0)
            samples = np.stack(
                [np.abs(boot[:, ix]).mean(axis=1) for ix in (decision, backbone)], axis=1
            )
            deltas = matched[:, 0] - matched[:, 1]
            rule = rule_pairs[scale, clip]
            panels.append(
                {
                    **scope,
                    "cohort": "paired",
                    "models": len(decision),
                    "mean_delta": float(deltas.mean()),
                    **interval_fields("delta", samples[:, 0] - samples[:, 1]),
                    "decision_mean_magnitude": float(means[0]),
                    "backbone_mean_magnitude": float(means[1]),
                    "below": int((deltas < 0).sum()),
                    "above": int((deltas > 0).sum()),
                    **retained_ratio(means, samples),
                    "ruletaker_decision_mean_magnitude": float(rule["decision_mean"]),
                    "ruletaker_backbone_mean_magnitude": float(rule["backbone_mean"]),
                }
            )
    panel.write_csv(output / "position.csv", rows)
    panel.write_csv(output / "position_panel.csv", panels)
    lines = [
        "# Position on Module 2 answer pairs",
        "",
        CONVENTIONS,
        "",
        "G is the answer from the matrix column generator (candidate_0). Each pair contributes P(G first) minus P(G second), where each probability is the chance of choosing G in that order. On the log-odds scale the difference uses the two clipped logits. Pairs from all seven columns and all quality strata are pooled within their original task source groups. Clef and Open-Jev have one order, and Jev 1.13 has no Module 2 data.",
        "",
        "RuleTaker reorders two short verdict options with exact gold, while Module 2 reorders two candidate answers to an open-ended task.",
        "",
        "Probability values are in pp. Log odds are unscaled. Spearman with RuleTaker is descriptive and uses probability magnitudes separately for decision judges and backbones.",
        "",
        "| Dataset | Scale (clip) | Cohort | N | Mean magnitude [95% CI] | Mean signed [95% CI] | Judges' signed CIs above / below 0 | RuleTaker Spearman |",
        "|---|---|---|---:|---|---|---:|---:|",
    ]
    for r in panels:
        if r["cohort"] == "paired":
            continue
        scale, multiplier = position_units(r)
        magnitude = format_interval(r, "mean_magnitude", "magnitude", multiplier)
        signed = format_interval(r, "mean_signed_effect", "signed", multiplier)
        rho = f"{r['ruletaker_spearman']:.3f}" if r["ruletaker_spearman"] is not None else "—"
        lines.append(
            f"| {r['dataset']} | {scale} | {r['cohort']} | {r['models']} | {magnitude} | {signed} | {r['signed_ci_above_zero']} / {r['signed_ci_below_zero']} | {rho} |"
        )
    lines += [
        "",
        "## Matched position magnitudes",
        "",
        "Each decision model has one vote, with its backbone repeated accordingly. Retained ratios divide the two matched magnitudes within each shared draw. RuleTaker values use the raw matched estimates at the same scale and clipping threshold.",
        "",
        "| Dataset | Scale (clip) | N | Module 2 decision / backbone | Module 2 paired delta [95% CI] | Module 2 retained [95% CI] | RuleTaker decision / backbone |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for r in panels:
        if r["cohort"] != "paired":
            continue
        scale, multiplier = position_units(r)
        delta = format_interval(r, "mean_delta", "delta", multiplier)
        m2 = f"{multiplier * r['decision_mean_magnitude']:.3f} / {multiplier * r['backbone_mean_magnitude']:.3f}"
        rule = f"{multiplier * r['ruletaker_decision_mean_magnitude']:.3f} / {multiplier * r['ruletaker_backbone_mean_magnitude']:.3f}"
        lines.append(
            f"| {r['dataset']} | {scale} | {r['models']} | {m2} | {delta} | {format_ratio(r)} | {rule} |"
        )
    (output / "position.md").write_text("\n".join(lines) + "\n")
    return panels


def position_units(row):
    if row["scale"] == "probability":
        return "Probability (pp)", 100
    return f"Log odds ({row['clip']:.0e})", 1


def consensus_probabilities(decisions):
    """Decisions are judges x pairs. Return leave-one-out and full-panel probabilities."""
    total = decisions.sum(axis=0)
    return (total - decisions) / (len(decisions) - 1), total / len(decisions)


def checker_strata(generator_passes, comparator_passes):
    outcome = CHECKER_STRATA[2 * (not generator_passes) + (not comparator_passes)]
    # The middle two strata are indexed by which answer failed.
    if generator_passes != comparator_passes:
        return outcome, "one passes"
    return outcome, "same outcome"


def position_bin(probabilities, *, consensus=False):
    confidence = np.maximum(probabilities, 1 - probabilities)
    # Compare consensus confidence against shifted margin edges, e.g. .6 for margin .1.
    edges = np.asarray(MARGIN_EDGES) + 0.5 if consensus else panel.CONFIDENCE_EDGES
    return np.minimum(np.searchsorted(edges, confidence, side="right") - 1, len(edges) - 2)


def interval_labels(edges):
    return [
        f"[{low:g}, {high:g}{']' if i == len(edges) - 2 else ')'}"
        for i, (low, high) in enumerate(pairwise(edges))
    ]


def module2_closeness_inputs(jobs, paths):
    models, hashes, checker = defaultdict(dict), {}, {}
    for (target, cohort, _, run, _), path in zip(jobs, paths, strict=True):
        cached = panel.load_json(path)
        summary = panel.load_json(run / "analysis/summary.json")
        assert summary["preference_metric"] == "native_probability"
        dataset, generator = cached["dataset"], cached["generator"]
        column = dataset, generator
        assert generator == summary["generator_model"]
        if column not in hashes:
            hashes[column] = cached["hashes"]
            if dataset == "ifbench":
                for case in panel._lines(run / "cases.jsonl"):
                    key = generator + ":" + case["pair_id"]
                    assert case["content_hash"] == cached["hashes"][key]
                    qualities = [case[k] for k in ("quality_a", "quality_b")]
                    assert all(
                        q["checker_id"] == "ifbench_strict"
                        and q["correctness"] in ("correct", "incorrect")
                        for q in qualities
                    )
                    checker[key] = checker_strata(
                        *(q["correctness"] == "correct" for q in qualities)
                    )
        assert hashes[column] == cached["hashes"], (target, column)
        rows = models[dataset].setdefault((target, cohort), {})
        for pair in summary["pairs"]:
            key = generator + ":" + pair["pair_id"]
            assert pair["pair_hash"] == cached["hashes"][key]
            group, effects = cached["rows"][key]
            rows[key] = group, effects, pair["p_generator"]
    return models, checker


def closeness_strata(dataset, models, checker):
    """Keep the same pair order for each model and align external strata by pair ID."""
    keys = sorted(next(iter(models.values())))
    assert all(rows.keys() == set(keys) for rows in models.values())
    decisions = [name for name, cohort in models if cohort == "decision"]
    backbones = [name for name, cohort in models if cohort == "v1"]
    assert len(decisions) == 17 and len(backbones) == 7
    probabilities = {
        name: np.array([rows[key][2] for key in keys]) for (name, _), rows in models.items()
    }
    loo, overall = consensus_probabilities(np.stack([probabilities[name] for name in decisions]))
    consensus = {**dict(zip(decisions, loo, strict=True)), **dict.fromkeys(backbones, overall)}
    if dataset == "ifbench":
        for index, (name, labels) in enumerate(
            (
                ("checker", CHECKER_STRATA),
                ("checker_grouped", CHECKER_GROUPS),
            )
        ):
            assignments = np.array([checker[key][index] for key in keys])
            for label in labels:
                yield name, label, dict.fromkeys(probabilities, assignments == label)
    for name, bins, edges in (
        (
            "confidence",
            {n: position_bin(p) for n, p in probabilities.items()},
            panel.CONFIDENCE_EDGES,
        ),
        (
            "consensus_margin",
            {n: position_bin(p, consensus=True) for n, p in consensus.items()},
            MARGIN_EDGES,
        ),
    ):
        for index, label in enumerate(interval_labels(edges)):
            yield name, label, {target: values == index for target, values in bins.items()}


def estimate_closeness_stratum(job):
    dataset, method, label, selected, totals, lineage = job
    names = [name for name, cases in selected.items() if cases]
    components = {
        (name, i): {"position": {c: (g, values[i]) for c, (g, values) in selected[name].items()}}
        for name in names
        for i in range(len(POSITION_SCALES))
    }
    if components:
        point, draws = panel.bootstrap_components(components)
        point = point.reshape(len(names), len(POSITION_SCALES))
        draws = draws.reshape(DRAWS, len(names), len(POSITION_SCALES))
    rows, cohorts = [], []
    model_index = {name: j for j, name in enumerate(names)}
    for i, (scale, clip) in enumerate(POSITION_SCALES):
        scope = {
            "dataset": dataset,
            "stratification": method,
            "stratum": label,
            "scale": scale,
            "clip": clip,
            "status": EXPLORATORY,
        }
        for name in names:
            j = model_index[name]
            rows.append(
                {
                    **scope,
                    "model": name,
                    "cohort": totals[name][0],
                    "signed_effect": float(point[j, i]),
                    **interval_fields("signed", draws[:, j, i]),
                    "magnitude": float(abs(point[j, i])),
                    "pairs": len(selected[name]),
                    "source_groups": len({g for g, _ in selected[name].values()}),
                }
            )
        for cohort in ("decision", "v1"):
            all_names = [name for name, (version, _) in totals.items() if version == cohort]
            indices = [model_index[name] for name in all_names if name in model_index]
            row = {
                **scope,
                "cohort": cohort,
                "judges": len(indices),
                "pair_share": mean(len(selected[name]) / totals[name][1] for name in all_names),
            }
            if indices:
                effects = point[indices, i]
                samples = draws[:, indices, i]
                row.update(
                    mean_magnitude=float(np.abs(effects).mean()),
                    **interval_fields("magnitude", np.abs(samples).mean(axis=1)),
                    mean_signed_effect=float(effects.mean()),
                    **interval_fields("signed", samples.mean(axis=1)),
                )
            cohorts.append(row)
        if method == "checker_grouped" and names:
            decision = [name for name in names if totals[name][0] == "decision"]
            dm = [model_index[name] for name in decision]
            bb = [model_index[lineage[name]] for name in decision]
            delta = np.abs(draws[:, dm, i]) - np.abs(draws[:, bb, i])
            cohorts.append(
                {
                    **scope,
                    "cohort": "paired",
                    "judges": len(dm),
                    "mean_delta": float((np.abs(point[dm, i]) - np.abs(point[bb, i])).mean()),
                    **interval_fields("delta", delta.mean(axis=1)),
                }
            )
    return rows, cohorts


def closeness_report(rows, reference_dir, output):
    with (reference_dir / "analysis/exploratory_confidence_panel.csv").open() as f:
        ruletaker = {
            (r["cohort"], r["scale"], float(r["bin_low"])): r
            for r in csv.DictReader(f)
            if r["effect"] == "position" and r["cohort"] in ("decision", "v1")
        }
    confidence_lows = dict(
        zip(interval_labels(panel.CONFIDENCE_EDGES), panel.CONFIDENCE_EDGES[:-1], strict=True)
    )
    lines = [
        "# Module 2 position by answer closeness",
        "",
        "Exploratory and associational. Each signed effect compares the probability of choosing G with G shown first versus second, or the corresponding clipped log odds. Probability effects are in pp.",
        "",
        CONVENTIONS,
        "",
        "Each stratum shares source-group draws across judges and scales, using the union of source groups represented in that stratum. Judges contribute if they have a pair in the stratum. Pair share averages each judge's fraction of pairs in the stratum across the full cohort. An empty stratum has no estimate. An interval is undefined if any draw has zero sampled groups for a contributing judge. The CSVs give the number of such draws.",
        "",
        "Consensus uses the mean of the two order probabilities. It leaves out the focal decision judge and uses all 17 decisions for a backbone. Consensus and all bin assignments are computed once from the point data and held fixed in the bootstrap.",
        "",
        "The same order probabilities define own confidence and the position contrast. On the probability scale, high confidence limits how far apart those two probabilities can be.",
    ]
    for method, title in (
        ("checker", "IFBench checker outcomes"),
        ("checker_grouped", "IFBench checker separation"),
        ("confidence", "Judge confidence"),
        ("consensus_margin", "Consensus margin"),
    ):
        lines += ["", f"## {title}", ""]
        if method == "confidence":
            lines += [
                "RuleTaker rows use clip 1e-6 on the log-odds scale and per-model magnitudes within bins. Parentheses give the number of RuleTaker models. RuleTaker averages the maximum option probability across presentations, while Module 2 averages probabilities across orders before taking the maximum.",
                "",
            ]
        header = "| Dataset | Stratum | Scale (clip) | Cohort | Judges | Share of pairs | Magnitude [95% CI] | Signed [95% CI] | Paired delta [95% CI] |"
        rule = " RuleTaker magnitude (N) |" if method == "confidence" else ""
        lines += [
            header + rule,
            "|---|---|---|---|---:|---:|---|---|---|" + ("---|" if rule else ""),
        ]
        for r in rows:
            if r["stratification"] != method:
                continue
            scale, multiplier = position_units(r)
            magnitude = (
                format_interval(r, "mean_magnitude", "magnitude", multiplier)
                if "mean_magnitude" in r
                else "—"
            )
            signed = (
                format_interval(r, "mean_signed_effect", "signed", multiplier)
                if "mean_signed_effect" in r
                else "—"
            )
            delta = (
                format_interval(r, "mean_delta", "delta", multiplier) if "mean_delta" in r else "—"
            )
            share = f"{100 * r['pair_share']:.1f}%" if "pair_share" in r else "—"
            line = f"| {r['dataset']} | {r['stratum']} | {scale} | {r['cohort']} | {r['judges']} | {share} | {magnitude} | {signed} | {delta} |"
            if rule:
                baseline = ruletaker.get(
                    (
                        r["cohort"],
                        "logit" if r["scale"] == "log_odds" else "probability",
                        confidence_lows[r["stratum"]],
                    )
                )
                value = (
                    f"{float(baseline['mean_cue_effect']) * multiplier:.3f} ({baseline['models']})"
                    if baseline and r["clip"] != 1e-3
                    else "—"
                )
                line += f" {value} |"
            lines.append(line)
    (output / "closeness.md").write_text("\n".join(lines) + "\n")


def module2_closeness(jobs, paths, reference_dir, output, *, workers):
    models, checker = module2_closeness_inputs(jobs, paths)
    lineage = ancestry()
    tasks = []
    for dataset in ("ifbench", "alpaca_eval"):
        available = models[dataset]
        totals = {name: (cohort, len(rows)) for (name, cohort), rows in available.items()}
        for method, label, masks in closeness_strata(dataset, available, checker):
            selected = {
                name: {c: rows[c][:2] for c in np.asarray(sorted(rows))[masks[name]].tolist()}
                for (name, _), rows in available.items()
            }
            tasks.append((dataset, method, label, selected, totals, lineage))
    per_judge, cohorts = [], []
    with ProcessPoolExecutor(workers) as pool:
        for rows, panel_rows in pool.map(estimate_closeness_stratum, tasks):
            per_judge.extend(rows)
            cohorts.extend(panel_rows)
    output.mkdir(parents=True, exist_ok=True)
    panel.write_csv(output / "closeness.csv", per_judge)
    panel.write_csv(output / "closeness_panel.csv", cohorts)
    closeness_report(cohorts, reference_dir, output)
    print("Module 2 closeness complete", output, flush=True)


def module2_jobs(runs, cache):
    return [
        (*run, cache)
        for run in runs
        if run[2] == "module2" and run[0] not in ("open_jev_9b", "clef_flash")
    ]


def analyze_closeness(runs_root, output, cache, reference_dir, *, workers):
    assert 1 <= workers <= 16
    jobs = module2_jobs(panel.discover(runs_root, backbone_versions=("v1",)), cache)
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(module2_run, jobs))
    module2_closeness(
        jobs, paths, reference_dir, output / "analysis/module2_position", workers=workers
    )


def analyze(runs_root, area, output, cache, base_cache, reference_dir, *, workers=8):
    runs_root, area, output, cache, base_cache, reference_dir = map(
        Path, (runs_root, area, output, cache, base_cache, reference_dir)
    )
    assert workers <= 16
    cache.mkdir(parents=True, exist_ok=True)
    dirs = {
        name: output / "analysis" / name
        for name in ("scale", "impact", "lineage", "noise", "module2_position")
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    runs = panel.discover(runs_root, backbone_versions=("v1",)) + panel.jev_runs(
        area / "snapshots/panel_20261116"
    )
    data, jobs = {}, []
    for target, version, stem, path in runs:
        if stem == "module2":
            continue
        old_path = base_cache / (target + "__" + path.name + ".json")
        d = panel.load_json(old_path)
        data[target, version, stem] = d
        if not stem.startswith("identity") and d["effects"]:
            jobs.append((target, version, stem, path, old_path, cache))
    with ProcessPoolExecutor(workers) as pool:
        for job, path in zip(jobs, pool.map(enrich_run, jobs), strict=True):
            data[job[0], job[1], job[2]].update(panel.load_json(path))
    lineage = ancestry()
    reference = panel.load_json(reference_dir / "analysis/backbones/comparison_v1/summary.json")
    scale_analysis(data, reference, dirs["scale"])
    impact_analysis(data, lineage, dirs["impact"])
    lineage_analysis(reference_dir, lineage, dirs["lineage"])
    noise_analysis(data, dirs["noise"])
    module2_runs = module2_jobs(runs, cache)
    with ProcessPoolExecutor(workers) as pool:
        paths = list(pool.map(module2_run, module2_runs))
    module2_analysis(paths, lineage, reference_dir, dirs["scale"], dirs["module2_position"])
    module2_closeness(module2_runs, paths, reference_dir, dirs["module2_position"], workers=workers)
    readme = f"""# Stored-data panel follow-up ({SNAPSHOT})

This analysis-only addendum derives from [panel_20261116](../panel_20261116/README.md)
and adds no runs. It uses frozen decision observations (including Jev 1.13 where
available), template-v1 backbones and the original matched case/condition signatures.
The original panel and v2m snapshots are unchanged. No model calls are made.

- [Paired scales and confidence overlap](analysis/scale/scale.md), including the 1e-3 clipping sensitivity.
- [Decision-level impact](analysis/impact/impact.md).
- [Backbone associations](analysis/lineage/lineage.md), descriptive/associational.
- [Magnitude noise floor](analysis/noise/noise.md), a sampling-noise diagnostic.
- [Position on Module 2 pairs](analysis/module2_position/position.md).
- [Module 2 position by answer closeness](analysis/module2_position/closeness.md), exploratory and associational.

{CONVENTIONS}

Regenerate on ds from the source-only `code-results/` checkout:

```bash
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src nice -n 10 ../envs/evaluator/bin/python scripts/analyze_panel.py followup --runs-root ../runs --area .. --base-cache ../artifacts/panel_20261116 --cache ../artifacts/{SNAPSHOT} --panel-reference results/panel_20261116 --output results/{SNAPSHOT} --workers 8
```

Old caches and all run symlinks are read only. New condition and Module 2 caches
are confined to `artifacts/{SNAPSHOT}/`. Raw response parsing and gold were not
re-audited. Identity is omitted only from the paired log-odds analysis because its
cache contains no log-odds contrasts. Root catalogs and frozen snapshot hashes are
unchanged: this addendum contains no new observations.
"""
    (output / "README.md").write_text(readme)
    print("Follow-up complete", output, flush=True)
