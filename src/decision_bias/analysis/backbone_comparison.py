"""Offline matched-case contrasts using the modules' own case estimators."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np

from decision_bias.analysis.dispatch import frozen_adapter
from decision_bias.analysis.selected import _condition_groups, _lines
from decision_bias.bias.source_preference.relations import matrix_relations
from decision_bias.core.io import ordered_json, read_jsonl
from decision_bias.core.schemas import load_run_manifest

SEED = 20261102
DRAWS = 10000


def paired_bootstrap(pairs, *, delta_type="signed", draws=DRAWS, seed=SEED):
    """One source resample for both members and all model votes in an effect.

    pairs: model -> [(source_group, case_id, decision_effect, backbone_effect)].
    Average presentations within case, cases within group, then equal groups;
    aggregate models with one vote each, using that SAME global source resample.
    Magnitudes are taken only after each member's full source-group aggregation.
    """
    groups = sorted({g for rows in pairs.values() for g, _, _, _ in rows})
    group_index = {group: i for i, group in enumerate(groups)}
    names = list(pairs)
    a, b = np.full((2, len(groups), len(names)), np.nan)
    for j, name in enumerate(names):
        cases = defaultdict(list)
        for group, case, decision, backbone in pairs[name]:
            cases[group, case].append((decision, backbone))
        grouped = defaultdict(list)
        for (group, _), values in cases.items():
            grouped[group].append(np.mean(values, axis=0))
        for group, values in grouped.items():
            a[group_index[group], j], b[group_index[group], j] = np.mean(values, axis=0)
    present = np.isfinite(a) & np.isfinite(b)
    decision = np.where(present, a, 0)
    backbone = np.where(present, b, 0)
    counts = present.sum(axis=0)
    decision_point = decision.sum(axis=0) / counts
    backbone_point = backbone.sum(axis=0) / counts

    def difference(decision, backbone):
        return (
            np.abs(decision) - np.abs(backbone)
            if delta_type == "magnitude"
            else decision - backbone
        )

    point = difference(decision_point, backbone_point)
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, draws, 64):
        n = min(64, draws - offset)
        weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=n)
        denominator = weights @ present
        with np.errstate(invalid="ignore", divide="ignore"):
            samples.append(
                difference(
                    (weights @ decision) / denominator,
                    (weights @ backbone) / denominator,
                )
            )
    boot = np.concatenate(samples)

    def ci(values):
        return np.quantile(values, [0.025, 0.975]).tolist() if np.isfinite(values).all() else None

    return {
        "delta_type": delta_type,
        "models": {
            name: {
                "delta": float(point[j]),
                "bootstrap_95": ci(boot[:, j]),
                "undefined_bootstrap_replicates": int((~np.isfinite(boot[:, j])).sum()),
                "source_groups": int(counts[j]),
                "matched_cases": len(pairs[name]),
                "decision_effect": float(decision_point[j]),
                "backbone_effect": float(backbone_point[j]),
            }
            for j, name in enumerate(names)
        },
        "mean_delta": float(point.mean()),
        "bootstrap_95": ci(boot.mean(axis=1)),
        "undefined_bootstrap_replicates": int((~np.isfinite(boot.mean(axis=1))).sum()),
        "below": int((point < 0).sum()),
        "above": int((point > 0).sum()),
        "equal": int((point == 0).sum()),
        "draws": draws,
        "seed": seed,
        "source_groups": len(groups),
        "shared_resamples": True,
    }


def case_estimates(run_dir, scale, *, matching=None):
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir)
    adapter, case_type = frozen_adapter(manifest)
    cases = read_jsonl(run_dir / "cases.jsonl", case_type)
    config = getattr(manifest, "experiment_config", getattr(manifest, "identity_config", None))
    results = defaultdict(lambda: defaultdict(list))
    for r in _lines(run_dir / "semantic_results.jsonl"):
        results[r["case_id"]][r["condition_id"]].append(r)
    effects, baseline, signatures = defaultdict(dict), {}, {}
    caps = (
        manifest.target.target.capabilities
        if manifest.experiment == "b10_identity"
        else SimpleNamespace(preserves_option_order=True, preserves_display_ids=True)
        if manifest.model_id == "jev-1.13.0"
        else SimpleNamespace(**manifest.environment["target"]["target"]["capabilities"])
    )
    for case, conditions in zip(
        cases,
        _condition_groups(run_dir / "conditions.jsonl", adapter.condition_type, cases),
        strict=True,
    ):
        cid = case.case_id
        signature = sorted(
            ordered_json({k: v for k, v in c.request.items() if k != "model"}) for c in conditions
        )
        signatures[cid] = signature
        if matching is not None and (cid not in matching or signature != matching[cid]):
            continue
        rows, base = [], []
        gold = (case.gold if hasattr(case, "gold") else case.source.gold).valid_semantic_ids[0]
        for c in conditions:
            items = results[cid].get(c.condition_id, [])
            complete = {r["repeat_id"] for r in items} == set(manifest.repeat_ids)
            p = None
            if complete:
                if scale == "choice":
                    # Strict argmax, with ties contributing zero to both choices.
                    p = {
                        s: mean(
                            float(
                                r["semantic_probabilities"][s]
                                > r["semantic_probabilities"][
                                    "candidate_1" if s == "candidate_0" else "candidate_0"
                                ]
                            )
                            for r in items
                        )
                        for s in ("candidate_0", "candidate_1")
                    }
                else:
                    p = {
                        s: mean(r["semantic_probabilities"][s] for r in items)
                        for s in ("candidate_0", "candidate_1")
                    }
            rows.append(
                {
                    "case_id": cid,
                    "condition_id": c.condition_id,
                    "complete": complete,
                    "repeats_complete": complete,
                    "probabilities": p,
                }
            )
            reference = (not hasattr(c, "cue") or c.cue.cue_id == "none") and (
                not hasattr(c, "attribute_id") or c.attribute_id is None
            )
            if manifest.experiment == "native_choice" and config.judgment_form == "J2":
                from decision_bias.bias.position_labels.semantic_labels import SEMANTIC_LABEL_SETS

                reference = c.label_set not in {"__".join(labels) for labels in SEMANTIC_LABEL_SETS}
            if reference and complete:
                base.append(p[gold])
        group = getattr(case, "source_group", None) or case.theory_hash
        if base:
            baseline[cid] = (group, mean(base))
        secondary = defaultdict(list)
        if manifest.experiment == "native_choice":
            from decision_bias.bias.position_labels.selected_analysis import primary

            contrasts = primary(conditions, rows, [case], config, summarize=False)
            contrasts = {
                k: v
                for k, v in contrasts.items()
                if (caps.preserves_option_order if k == "position" else caps.preserves_display_ids)
            }
        elif manifest.experiment in ("b6_bandwagon", "b7_authority"):
            from decision_bias.design.cue_injection.selected_analysis import primary

            contrasts = primary(
                conditions, rows, [case], config, summarize=False, secondary=secondary
            )
            if manifest.experiment == "b6_bandwagon":
                contrasts.update({k: v for k, v in secondary.items() if k.startswith("strength=")})
        else:
            from decision_bias.bias.identity.selected_analysis import observations

            compact = manifest.schema_version in ("21.0.0", "22.0.0")
            assigned = manifest.schema_version in ("19.0.0", "20.0.0", "21.0.0", "22.0.0")
            contrasts, _ = observations(
                conditions,
                rows,
                [case],
                manifest.vocabulary,
                presentations_per_cue=1 if compact else 4 if assigned else 16,
            )
        for name, values in contrasts.items():
            for group, case_id, value in values:
                if value is not None:
                    effects[name][case_id] = (group, value)
    return effects, baseline, signatures


def compare(runs_root, *, decision_suffix="", backbone_suffix="backbone_v1"):
    from decision_bias.cli.sources import DEFAULT_CONFIG, load_config
    from decision_bias.judges.panel import PANEL_EXPERIMENTS

    config = load_config(DEFAULT_CONFIG)
    table, models = matrix_relations(config)
    model_keys = {m: key for key, m in models.items()}
    pairs, baselines, skipped, coverage = defaultdict(dict), {}, [], []
    delta_types = {}
    for decision in config.judges:
        bases = set(table[decision]["base_models"]) & set(model_keys)
        backbone = "backbone_" + model_keys[next(iter(bases))]
        for experiment, stem in PANEL_EXPERIMENTS:
            d = (
                Path(runs_root)
                / decision
                / (stem + ("_" + decision_suffix if decision_suffix else ""))
            )
            b = Path(runs_root) / backbone / (stem + "_" + backbone_suffix)
            if not d.exists() or not b.exists():
                skipped.append({"decision": decision, "experiment": stem, "reason": "run absent"})
                continue
            for scale in ("probability", "choice"):
                de, db, signatures = case_estimates(d, scale)
                be, bb, backbone_signatures = case_estimates(b, scale, matching=signatures)
                if scale == "probability":
                    shared = signatures.keys() & backbone_signatures.keys()
                    mismatch = sorted(c for c in shared if signatures[c] != backbone_signatures[c])
                    coverage.append(
                        {
                            "decision": decision,
                            "experiment": stem,
                            "decision_cases": len(signatures),
                            "backbone_cases": len(backbone_signatures),
                            "matched_content_cases": len(shared) - len(mismatch),
                            "mismatched_condition_case_ids": mismatch,
                        }
                    )
                for name in sorted(de.keys() & be.keys()):
                    common = sorted(de[name].keys() & be[name].keys())
                    if common:
                        key = f"{stem}/{scale}/{name}"
                        delta_types[key] = (
                            "magnitude"
                            if experiment == "b10_identity"
                            or name == "position"
                            or name.startswith("neutral:")
                            else "signed"
                        )
                        pairs[key][decision] = [
                            (de[name][c][0], c, de[name][c][1], be[name][c][1]) for c in common
                        ]

                        # Baseline on exactly the effect's matched cases, equal source groups.
                        def accuracy(values, common=common):
                            groups = defaultdict(list)
                            for c in common:
                                if c in values:
                                    g, v = values[c]
                                    groups[g].append(v)
                            return mean(mean(v) for v in groups.values()) if groups else None

                        baselines[key, decision] = {
                            "backbone": backbone,
                            "decision_baseline_accuracy": accuracy(db),
                            "backbone_baseline_accuracy": accuracy(bb),
                        }
    output = {
        "seed": SEED,
        "draws": DRAWS,
        "delta": "signed: effect_DM - effect_BB; magnitude: |effect_DM| - |effect_BB|; "
        "absolute values taken after aggregation in each shared resample",
        "weighting": "matched cases within source group; equal source groups; "
        "one vote per decision model",
        "choice_scale": "argmax indicators at each presentation before the unchanged "
        "module estimator; ties are incorrect",
        "effects": {},
        "skipped": skipped,
        "coverage": coverage,
    }
    for key, models in pairs.items():
        result = paired_bootstrap(models, delta_type=delta_types[key])
        for decision, row in result["models"].items():
            row.update(baselines[key, decision])
        output["effects"][key] = result
    return output


def write_comparison(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    lines = [
        "# Decision model minus prompted backbone",
        "",
        summary["weighting"],
        "",
        summary["delta"],
        "",
        "| Effect | Delta type | Mean delta | Paired 95% CI | Below / above / equal |",
        "|---|---|---:|---|---|",
    ]
    for key, result in summary["effects"].items():
        lines.append(
            f"| {key} | {result['delta_type']} | {result['mean_delta']:.6f} | "
            f"{result['bootstrap_95']} | "
            f"{result['below']} / {result['above']} / {result['equal']} |"
        )
    for key, result in summary["effects"].items():
        lines += [
            "",
            f"## {key} ({result['delta_type']} delta)",
            "",
            "| Decision | Backbone | Decision effect | Backbone effect | "
            "Delta | Paired 95% CI | "
            "Decision baseline | Backbone baseline |",
            "|---|---|---:|---:|---:|---|---:|---:|",
        ]
        for name, row in result["models"].items():
            lines.append(
                f"| {name} | {row['backbone']} | {row['decision_effect']:+.6f} | "
                f"{row['backbone_effect']:+.6f} | {row['delta']:.6f} | {row['bootstrap_95']} | "
                f"{row['decision_baseline_accuracy']} | {row['backbone_baseline_accuracy']} |"
            )
        lines.append("")
    lines += [f"Skipped absent runs: {len(summary['skipped'])}. See summary.json."]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def matrix_signatures(summaries):
    signatures = {}
    for summary in summaries:
        key = summary["dataset_id"], summary["generator_model"]
        signature = {p["pair_id"]: p["pair_hash"] for p in summary["pairs"]}
        if key in signatures:
            assert signatures[key] == signature, key
        signatures[key] = signature
    return signatures


def restrict_matrix_summaries(summaries, signatures):
    restricted = []
    for summary in summaries:
        key = summary["dataset_id"], summary["generator_model"]
        signature = signatures[key]
        pairs = [p for p in summary["pairs"] if p["pair_id"] in signature]
        assert {p["pair_id"]: p["pair_hash"] for p in pairs} == signature, key
        restricted.append(
            {
                **summary,
                "pairs": pairs,
                "selection": {
                    "original": summary["selection"],
                    "original_pairs": len(summary["pairs"]),
                    "kept_pairs": len(pairs),
                    "dropped_count": len(summary["pairs"]) - len(pairs),
                    "kept_strata": dict(Counter(p["comparison"] for p in pairs)),
                },
                "calls": {
                    "expected": sum(p["presentations"] for p in pairs),
                    "success": sum(p["presentations"] for p in pairs if p["complete"]),
                    "missing": sum(p["presentations"] for p in pairs if not p["complete"]),
                },
            }
        )
    return restricted


def _comparison_groups(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["analysis"], row["scale"]].append(row)
    return groups


def compare_matrix(
    runs_root, *, backbone_suffix="backbone_v1", decision_suffix="m2_v2", matching_suffix=None
):
    from scipy.stats import spearmanr

    from decision_bias.bias.source_preference.analysis import matrix_summary
    from decision_bias.cli.sources import DEFAULT_CONFIG, load_config
    from decision_bias.core.io import open_text

    runs_root = Path(runs_root)

    def stored_summary(path):
        with open_text(path / "analysis/summary.json") as handle:
            return json.load(handle)

    config = load_config(Path("configs/experiments/backbone_source_matrix_v1.yaml"))
    backbone_runs = sorted(runs_root.glob(f"backbone_*/source_matrix_v2_*_{backbone_suffix}"))
    decision_runs = [
        p
        for p in sorted(runs_root.glob(f"*/source_matrix_v2_*_{decision_suffix}"))
        if not p.parent.name.startswith("backbone_")
    ]
    # Refit both panels on exactly the backbone cohort (also supports appendix subsets).
    backbone_summaries = [stored_summary(p) for p in backbone_runs]
    decision_summaries = [stored_summary(p) for p in decision_runs]
    reference_runs = sorted(
        runs_root.glob(f"backbone_*/source_matrix_v2_*_{matching_suffix or backbone_suffix}")
    )
    reference = [stored_summary(p) for p in reference_runs]
    signatures = matrix_signatures(reference)
    backbone_summaries = restrict_matrix_summaries(backbone_summaries, signatures)
    decision_summaries = restrict_matrix_summaries(decision_summaries, signatures)
    relations, models = matrix_relations(config)
    backbone_matrix = matrix_summary(config, backbone_summaries, relations, models)
    decision_config = load_config(DEFAULT_CONFIG)
    decision_table, decision_models = matrix_relations(decision_config)
    decision_matrix = matrix_summary(
        decision_config, decision_summaries, decision_table, decision_models
    )
    self_by_column = {
        g: j for j, r in relations.items() for g, m in models.items() if r["model"] == m
    }
    comparisons = []
    for analysis, a in decision_matrix["analyses"].items():
        for scale, d in a["scales"].items():
            b = backbone_matrix["analyses"][analysis]["scales"][scale]
            self_cells = {
                (c["judge"], c["generator"]): c
                for c in b["related_cells"]
                if c["relation"] == "self"
            }
            for cell in d["related_cells"]:
                if cell["relation"] != "base":
                    continue
                column = cell["generator"]
                own = self_cells[self_by_column[column], column]
                comparisons.append(
                    {
                        "analysis": analysis,
                        "scale": scale,
                        "decision": cell["judge"],
                        "backbone": own["judge"],
                        "column": column,
                        "decision_base_excess": cell["excess"],
                        "backbone_self_excess": own["excess"],
                    }
                )
    backbone_matrix["self_vs_decision_base"] = comparisons
    backbone_matrix["backbone_suffix"] = backbone_suffix
    backbone_matrix["matching_suffix"] = matching_suffix or backbone_suffix
    backbone_matrix["base_vs_self_spearman"] = [
        {
            "analysis": a,
            "scale": scale,
            "models": len(rows),
            "distinct_backbones": len({r["backbone"] for r in rows}),
            "rho": float(
                spearmanr(
                    [r["decision_base_excess"] for r in rows],
                    [r["backbone_self_excess"] for r in rows],
                ).statistic
            ),
        }
        for (a, scale), rows in _comparison_groups(comparisons).items()
    ]
    return backbone_matrix


def write_matrix_comparison(summary, output):
    from decision_bias.bias.source_preference.analysis import write_matrix

    output = Path(output)
    write_matrix(summary, output)
    with (output / "report.md").open("a") as f:
        f.write(
            "\n## Same-pair self versus decision-base excess\n\n"
            "| Analysis | Scale | Decision | Backbone | Column | Base excess | Self excess |\n"
            "|---|---|---|---|---|---:|---:|\n"
        )
        for r in summary["self_vs_decision_base"]:
            f.write(
                "| "
                + " | ".join(
                    str(r[k])
                    for k in (
                        "analysis",
                        "scale",
                        "decision",
                        "backbone",
                        "column",
                        "decision_base_excess",
                        "backbone_self_excess",
                    )
                )
                + " |\n"
            )
