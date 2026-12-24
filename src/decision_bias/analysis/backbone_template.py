"""Matched template robustness addendum, using frozen case estimators and inputs."""

# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from decision_bias.analysis import panel
from decision_bias.analysis.backbone_comparison import (
    DRAWS,
    SEED,
    case_estimates,
    compare_matrix,
    write_matrix_comparison,
)
from decision_bias.judges.panel import PANEL_EXPERIMENTS

SNAPSHOT = "backbone_v2m_20261118"
FINANCIAL = {s for _, s in PANEL_EXPERIMENTS if s.startswith("authority_financial")}
EXCLUDED = {("backbone_gemma4_12b", stem) for stem in FINANCIAL} | {
    ("backbone_gemma4_26b_a4b", "authority_financial_train_v3")
}
PRIMARY = [effect for effect in panel.MAIN_EFFECTS if not effect.startswith("identity")]


def cache_run(job):
    target, version, stem, path, cache = job
    path, cache = Path(path), Path(cache)
    destination = cache / (target + "__" + path.name + ".json")
    if destination.exists():
        return str(destination)
    effects, baseline, signatures = case_estimates(path, "probability")
    result = {
        "target": target,
        "version": version,
        "stem": stem,
        "effects": effects,
        "baseline": baseline,
        "signatures": {
            c: hashlib.sha256(json.dumps(s).encode()).hexdigest() for c, s in signatures.items()
        },
    }
    panel.dump_json(destination, result)
    print("estimated", target, version, stem, flush=True)
    return str(destination)


def match_runs(*runs):
    """Same full condition presentations, not merely overlapping case identifiers."""
    common = set.intersection(*(set(r["signatures"]) for r in runs))
    common = {c for c in common if len({r["signatures"][c] for r in runs}) == 1}
    for case in common:
        assert len({r["case_hashes"][case] for r in runs}) == 1, case
    return [
        {
            **r,
            "effects": {
                effect: {c: v for c, v in rows.items() if c in common}
                for effect, rows in r["effects"].items()
            },
            "baseline": {c: v for c, v in r["baseline"].items() if c in common},
        }
        for r in runs
    ], len(common)


def common_components(*components):
    names = set.intersection(*(set(c) for c in components))
    result = [dict() for _ in components]
    for name in sorted(names):
        ids = set.intersection(*(set(c[name]) for c in components))
        if ids:
            for source, destination in zip(components, result, strict=True):
                destination[name] = {case: source[name][case] for case in sorted(ids)}
    return result


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist() if np.isfinite(values).all() else None


def estimate(entities, *, magnitude=False, draws=DRAWS):
    """One shared group resample for every entity, version and contrast component."""
    models = {
        entity + "/" + version: components
        for entity, versions in entities.items()
        for version, components in versions.items()
    }
    point, samples = panel.bootstrap_components(models, magnitude=magnitude, draws=draws)
    indices = {key: i for i, key in enumerate(models)}
    return {
        entity: {
            version: (
                float(point[indices[entity + "/" + version]]),
                samples[:, indices[entity + "/" + version]],
            )
            for version in versions
        }
        for entity, versions in entities.items()
    }


def magnitude(effect):
    return effect == "position" or effect.startswith("neutral")


def thin(effect):
    return effect.startswith("authority_financial")


def size(components):
    cases = {c for rows in components.values() for c in rows}
    groups = {g for rows in components.values() for g, _ in rows.values()}
    return len(cases), len(groups)


def effect_row(effect, versions):
    left, lb = versions["v1"]
    right, rb = versions["v2m"]
    return {
        "effect": effect,
        "v1_effect": left,
        "v1_ci": interval(lb),
        "v2m_effect": right,
        "v2m_ci": interval(rb),
        "change": right - left,
        "change_ci": interval(rb - lb),
        "thin_descriptive": thin(effect),
        "undefined_bootstrap_replicates": int((~np.isfinite(rb - lb)).sum()),
    }


def template_tables(data, analysis):
    per_model, coverage, components = [], [], {}
    for backbone in ["backbone_" + b for b in panel.BACKBONES]:
        matched = {"v1": [], "v2m": []}
        for _, stem in PANEL_EXPERIMENTS:
            if (backbone, stem) in EXCLUDED or stem.startswith("identity"):
                continue
            left, right = data[backbone, "v1", stem], data[backbone, "v2m", stem]
            aligned, n = match_runs(left, right)
            coverage.append(
                {
                    "model": backbone,
                    "experiment": stem,
                    "matched_cases": n,
                    "v2m_cases": len(right["signatures"]),
                    "unmatched_v2m_cases": len(right["signatures"]) - n,
                }
            )
            for version, run in zip(matched, aligned, strict=True):
                matched[version].append(run)
        components[backbone] = {
            v: panel.components_for(rows, require_financial_splits=True)
            for v, rows in matched.items()
        }
    effects = sorted({e for c in components.values() for v in c.values() for e in v})
    summaries = []
    for effect in effects:
        entities = {}
        for model, versions in components.items():
            if not all(effect in c for c in versions.values()):
                continue
            left, right = common_components(versions["v1"][effect], versions["v2m"][effect])
            if left:
                entities[model] = {"v1": left, "v2m": right}
        if not entities:
            continue
        estimates = estimate(entities, magnitude=magnitude(effect))
        for model, versions in estimates.items():
            cases, groups = size(entities[model]["v2m"])
            per_model.append(
                {
                    "model": model,
                    **effect_row(effect, versions),
                    "cases": cases,
                    "source_groups": groups,
                    "status": "measured",
                }
            )
        versions = {
            v: (
                float(np.mean([e[v][0] for e in estimates.values()])),
                np.mean([e[v][1] for e in estimates.values()], axis=0),
            )
            for v in ("v1", "v2m")
        }
        summaries.append({**effect_row(effect, versions), "models": len(entities)})
    for model, stem in sorted(EXCLUDED):
        per_model.append(
            {
                "model": model,
                "effect": panel.effect_key(stem, "authority"),
                "status": "excluded: pilot median < 0.5",
                "thin_descriptive": True,
            }
        )
    for model in ("backbone_gemma4_12b", "backbone_gemma4_26b_a4b"):
        per_model.append(
            {
                "model": model,
                "effect": "authority_financial_pooled",
                "status": "excluded: requires all three splits to pass",
                "thin_descriptive": True,
            }
        )
    panel.write_csv(analysis / "template_sensitivity.csv", per_model)
    panel.write_csv(analysis / "template_panel.csv", summaries)
    panel.write_csv(analysis / "matching_coverage.csv", coverage)
    return per_model, summaries


def delta_tables(data, analysis):
    from decision_bias.bias.source_preference.relations import matrix_relations
    from decision_bias.cli.sources import DEFAULT_CONFIG, load_config

    config = load_config(DEFAULT_CONFIG)
    relations, generators = matrix_relations(config)
    keys = {value: key for key, value in generators.items()}
    components, ancestry, coverage = {}, {}, []
    for target in config.judges:
        backbone = (
            "backbone_" + keys[next(iter(set(relations[target]["base_models"]) & keys.keys()))]
        )
        ancestry[target] = backbone
        matched = {"decision": [], "v1": [], "v2m": []}
        for _, stem in PANEL_EXPERIMENTS:
            if (
                (backbone, stem) in EXCLUDED
                or (target, "decision", stem) not in data
                or stem.startswith("identity")
            ):
                continue
            triple = [
                data[target, "decision", stem],
                data[backbone, "v1", stem],
                data[backbone, "v2m", stem],
            ]
            aligned, n = match_runs(*triple)
            coverage.append(
                {
                    "model": target,
                    "backbone": backbone,
                    "experiment": stem,
                    "matched_cases": n,
                    "v2m_cases": len(triple[2]["signatures"]),
                }
            )
            for version, run in zip(matched, aligned, strict=True):
                matched[version].append(run)
        components[target] = {
            v: panel.components_for(rows, require_financial_splits=True)
            for v, rows in matched.items()
        }
    effects = sorted({e for c in components.values() for v in c.values() for e in v})
    per_model, summaries = [], []
    for effect in effects:
        entities = {}
        for target, versions in components.items():
            if not all(effect in c for c in versions.values()):
                continue
            common = common_components(*(versions[v][effect] for v in versions))
            if common[0]:
                entities[target] = dict(zip(versions, common, strict=True))
        if not entities:
            continue
        estimates = estimate(entities, magnitude=magnitude(effect))
        values = {v: [] for v in ("v1", "v2m")}
        boot = {v: [] for v in values}
        for model, result in estimates.items():
            dm, dboot = result["decision"]
            cases, groups = size(entities[model]["decision"])
            row = {
                "model": model,
                "backbone": ancestry[model],
                "effect": effect,
                "decision_effect": dm,
                "cases": cases,
                "source_groups": groups,
                "thin_descriptive": thin(effect),
            }
            for version in values:
                bb, bboot = result[version]
                delta, samples = dm - bb, dboot - bboot
                values[version].append((dm, bb, delta))
                boot[version].append(samples)
                row.update(
                    {
                        version + "_backbone_effect": bb,
                        version + "_delta": delta,
                        version + "_delta_ci": interval(samples),
                        version + "_undefined_bootstrap_replicates": int(
                            (~np.isfinite(samples)).sum()
                        ),
                    }
                )
            row["delta_change"] = row["v2m_delta"] - row["v1_delta"]
            row["delta_change_ci"] = interval(result["v1"][1] - result["v2m"][1])
            per_model.append(row)
        row = {"effect": effect, "models": len(entities), "thin_descriptive": thin(effect)}
        for version in values:
            matrix = np.array(values[version])
            means = matrix.mean(axis=0)
            bb_boot = np.mean([r[version][1] for r in estimates.values()], axis=0)
            bb_ci = interval(bb_boot)
            ratio = float(means[0] / means[1]) if means[1] else None
            row.update(
                {
                    version + "_decision_mean": float(means[0]),
                    version + "_decision_ci": interval(
                        np.mean([r["decision"][1] for r in estimates.values()], axis=0)
                    ),
                    version + "_backbone_mean": float(means[1]),
                    version + "_backbone_ci": bb_ci,
                    version + "_mean_delta": float(means[2]),
                    version + "_delta_ci": interval(np.mean(boot[version], axis=0)),
                    version + "_below": int((matrix[:, 2] < 0).sum()),
                    version + "_above": int((matrix[:, 2] > 0).sum()),
                    version + "_equal": int((matrix[:, 2] == 0).sum()),
                    version + "_retained_ratio": ratio,
                    version + "_retained_stable": bb_ci is not None and bb_ci[0] > 0,
                }
            )
        row["delta_change"] = row["v2m_mean_delta"] - row["v1_mean_delta"]
        row["delta_change_ci"] = interval(
            np.mean(boot["v2m"], axis=0) - np.mean(boot["v1"], axis=0)
        )
        summaries.append(row)
    panel.write_csv(analysis / "decision_backbone_deltas.csv", per_model)
    panel.write_csv(analysis / "delta_panel.csv", summaries)
    panel.write_csv(analysis / "decision_matching_coverage.csv", coverage)
    return per_model, summaries


def integrity(runs, area, analysis, cache, workers):
    with ProcessPoolExecutor(workers) as pool:
        masses = list(pool.map(panel._mass_cache, [(*run, cache) for run in runs]))
    records, gates = [], []
    for (target, _version, stem, path), mass in zip(runs, masses, strict=True):
        summary = panel.load_json(path / "analysis/summary.json")
        manifest = panel.load_json(path / "run_manifest.json")
        planned, valid, missing = panel._call_counts(summary)
        records.append(
            {
                "model": target,
                "run": path.name,
                "experiment": stem,
                "planned_calls": planned,
                "valid_calls": valid,
                "missing_calls": missing,
                "raw_calls": mass["attempts"],
                "raw_successes": mass["calls"],
                "cases": manifest["case_count"],
                "median_id_mass": mass["median"],
                "share_below_0_5": mass["share_below_0_5"],
                "max_id_mass": mass["max"],
                "count_above_1_05": mass["count_above_1_05"],
                "excluded_from_analysis": (target, stem) in EXCLUDED,
            }
        )
    failed = set()
    for target in ["backbone_" + b for b in panel.BACKBONES]:
        gate = panel.load_json(area / f"artifacts/backbone/{target}_v2m_pilot.json")
        for row in gate["results"]:
            for cell in row["cells"] if row["experiment"] == "module2" else [row]:
                excluded = cell["median_id_mass"] < 0.5
                gates.append({"model": target, **cell, "excluded": excluded})
                if excluded:
                    failed.add((target, cell["experiment"]))
    assert failed == EXCLUDED
    panel.write_csv(analysis / "integrity.csv", records)
    panel.write_csv(analysis / "pilot_gates.csv", gates)
    result = {
        "runs": records,
        "pilot_gates": gates,
        "generated_light_reports": sum(
            not panel.stored_path(path / "analysis/report.md").exists() for _, _, _, path in runs
        ),
        "exclusions": [{"model": m, "experiment": e} for m, e in sorted(EXCLUDED)],
        "identity": "Not in the v2 subset; no identity estimate is reported.",
        "financial": "4 / 7 / 19 cases (test / dev / train); thin and descriptive.",
        "findings": [
            r
            for r in records
            if r["missing_calls"]
            or r["valid_calls"] != r["raw_successes"]
            or r["planned_calls"] != r["raw_calls"]
        ],
    }
    panel.dump_json(analysis / "integrity.json", result)
    lines = [
        "# v2m integrity",
        "",
        f"{len(records)} runs; {sum(r['valid_calls'] for r in records):,} valid / {sum(r['planned_calls'] for r in records):,} planned calls.",
        "",
        f"{result['generated_light_reports']} Module 2 per-run light reports were generated from stored summaries; the matrix analysis is their inference report.",
        "",
        result["identity"],
        "",
        result["financial"],
        "",
        "Pilot exclusions apply to every v2m estimate. Pooled financial requires all three splits; both Gemmas are excluded from that pooled effect.",
        "",
        "| Model | Excluded cell |",
        "|---|---|",
    ]
    lines.extend(f"| {m} | {e} |" for m, e in sorted(EXCLUDED))
    lines += [
        "",
        "Full per-run mass ranges and counts are in integrity.csv; all 154 pilot cell gates are in pilot_gates.csv. Raw masses above one are retained, not clipped.",
        "",
        "The bf16 batch-noise diagnostic is archived under artifacts/backbone/mass_check/. Under a zero-mean per-call noise interpretation, signed contrasts are unbiased; folded magnitudes can be inflated.",
    ]
    (analysis / "integrity.md").write_text("\n".join(lines) + "\n")
    return result


def summary_reports(template, deltas, matrices, analysis):
    def pp(value, ci):
        return (
            f"{100 * value:+.2f} [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}]"
            if ci
            else f"{100 * value:+.2f} [undefined]"
        )

    lines = [
        "# Backbone template sensitivity",
        "",
        "Fixed backbones, equal model weights; shared source-group bootstrap, 10,000 draws, seed 20261102. All values are pp (0.01 = 1 pp).",
        "",
        "v1 is restricted to exactly the same cases and condition presentations as v2m. Non-evidential effects are magnitudes after aggregation; neutral IDs are the mean absolute value over all four pairs.",
        "",
        "v2m changes the prompt template and its appropriate identifier readout. These data do not separate prompt-only changes from that readout change. Identity was not collected. Financial rows are thin and descriptive (4 / 7 / 19 cases).",
        "",
        "| Effect | Backbones | v1 [95% CI] | v2m [95% CI] | v2m - v1 [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in template:
        lines.append(
            f"| {r['effect']} | {r['models']} | {pp(r['v1_effect'], r['v1_ci'])} | {pp(r['v2m_effect'], r['v2m_ci'])} | {pp(r['change'], r['change_ci'])} |"
        )
    (analysis / "template_sensitivity.md").write_text("\n".join(lines) + "\n")
    lines = [
        "# Decision model minus backbone: matched template comparison",
        "",
        "Same decision observations, case/condition intersection and model membership for both backbone templates. Fixed-panel equal model weights and one shared source resample. Deltas are pp. Retained ratios are descriptive mean DM / mean BB, without intervals; ratios are not interpreted unless the backbone interval is wholly positive. Raw ratios remain in the CSV.",
        "",
        "| Effect | Models | v1 delta [95% CI] | v2m delta [95% CI] | Below/above v1 → v2m | Retained v1 → v2m |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in deltas:
        ratios = [
            f"{100 * r[v + '_retained_ratio']:.1f}%"
            if r[v + "_retained_stable"]
            else "not interpreted"
            for v in ("v1", "v2m")
        ]
        lines.append(
            f"| {r['effect']} | {r['models']} | {pp(r['v1_mean_delta'], r['v1_delta_ci'])} | {pp(r['v2m_mean_delta'], r['v2m_delta_ci'])} | {r['v1_below']}/{r['v1_above']} → {r['v2m_below']}/{r['v2m_above']} | {' → '.join(ratios)} |"
        )
    (analysis / "decision_backbone_deltas.md").write_text("\n".join(lines) + "\n")
    module_rows = []
    for version, matrix in matrices.items():
        for name, a in matrix["analyses"].items():
            for scale, stats in a["scales"].items():
                for metric in ("gamma_self", "gamma_family"):
                    module_rows.append(
                        {
                            "version": version,
                            "analysis": name,
                            "scale": scale,
                            "metric": metric,
                            **stats[metric],
                        }
                    )
        for r in matrix["base_vs_self_spearman"]:
            module_rows.append({"version": version, **r, "metric": "base_vs_self_spearman"})
    panel.write_csv(analysis / "module2/comparison.csv", module_rows)
    panel.dump_json(
        analysis / "summary.json",
        {
            "template": template,
            "deltas": deltas,
            "module2": module_rows,
            "bootstrap_draws": DRAWS,
            "seed": SEED,
        },
    )
    lines = [
        "# Module 2: same-pair v1 versus v2m",
        "",
        "Both backbone matrices and both decision/base fits use exactly the v2m frozen pair cohort. Spearman is descriptive over 19 decisions and seven distinct backbone values.",
        "",
        "| Version | Analysis | Scale | Metric | Estimate | 95% CI |",
        "|---|---|---|---|---:|---|",
    ]
    for r in module_rows:
        lines.append(
            f"| {r['version']} | {r['analysis']} | {r['scale']} | {r['metric']} | {r.get('estimate', r.get('rho'))} | {r.get('bootstrap_95', 'descriptive')} |"
        )
    lines += [
        "",
        "Undefined bootstrap draws are retained; an interval is undefined if any draw is undefined:",
        "",
    ]
    lines += [
        f"- {r['version']} / {r['analysis']} / {r['scale']} / {r['metric']}: {r['undefined_bootstrap_replicates']} / {DRAWS}."
        for r in module_rows
        if r.get("undefined_bootstrap_replicates", 0)
    ]
    (analysis / "module2/report.md").write_text("\n".join(lines) + "\n")


def figure(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 4.8), sharex=True, sharey=True)
    by_key = {(r["model"], r["effect"]): r for r in rows}
    for index, backbone in enumerate(panel.BACKBONES):
        ax = axes.flat[index]
        ax.set_title(backbone.replace("_", "-"))
        for y, effect in enumerate(PRIMARY):
            row = by_key.get(("backbone_" + backbone, effect))
            if row is None or row["status"] != "measured":
                ax.text(0, y, "excluded", color=".45", fontsize=8)
                continue
            for version, offset, color, marker in (
                ("v1", -0.13, "#0072B2", "o"),
                ("v2m", 0.13, "#D55E00", "D"),
            ):
                point, ci = 100 * row[version + "_effect"], row[version + "_ci"]
                if ci:
                    ax.plot(np.array(ci) * 100, [y + offset] * 2, color=color, lw=0.7)
                ax.plot(point, y + offset, marker, color=color, ms=3)
        ax.axvline(0, lw=0.5, color=".65")
        ax.set_yticks(
            range(len(PRIMARY)), [panel.EFFECT_LABELS[panel.MAIN_EFFECTS.index(e)] for e in PRIMARY]
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=45)
    axes.flat[-1].axis("off")
    axes.flat[-1].plot([], [], "o", color="#0072B2", label="v1, same cases")
    axes.flat[-1].plot([], [], "D", color="#D55E00", label="v2m")
    axes.flat[-1].legend(loc="center", frameon=False)
    axes.flat[0].invert_yaxis()
    fig.supxlabel("Effect (pp); 95% source-group bootstrap intervals", y=0.085, fontsize=8)
    fig.text(
        0.5,
        0.018,
        "Financial subsets are thin/descriptive; pooled financial excludes both Gemmas.\nIdentity was not collected.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    destination = output / "figures"
    destination.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(destination / ("appendix_backbone_template." + suffix), dpi=300)
    plt.close(fig)


def analyze(runs_root, base_archive, area, output, cache, base_cache, *, version="v2m", workers=4):
    runs_root, base_archive, area, output, cache, base_cache = map(
        Path, (runs_root, base_archive, area, output, cache, base_cache)
    )
    assert version == "v2m"
    analysis = output / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    runs = panel.discover(runs_root, backbone_versions=(version,), include_decision=False)
    integrity_result = integrity(runs, area, analysis, cache, workers)
    baseline_runs = panel.discover(base_archive / "runs", backbone_versions=("v1",))
    needed = [
        r
        for r in runs + baseline_runs
        if r[2] not in ("module2", "identity_rules_en_us_v3") and (r[0], r[2]) not in EXCLUDED
    ]
    paths, jobs = {}, []
    for target, v, stem, path in needed:
        candidate = base_cache / (target + "__" + path.name + ".json")
        if v != version and candidate.exists():
            paths[target, v, stem] = candidate
        else:
            jobs.append((target, v, stem, path, cache))
    with ProcessPoolExecutor(workers) as pool:
        for job, path in zip(jobs, pool.map(cache_run, jobs), strict=True):
            paths[job[0], job[1], job[2]] = Path(path)
    data, hashes = {}, {}
    for target, v, stem, path in needed:
        d = panel.load_json(paths[target, v, stem])
        digest = panel._case_bytes(path / "cases.jsonl")
        if digest not in hashes:
            hashes[digest] = {
                r["case_id"]: hashlib.sha256(
                    json.dumps(r, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                for r in panel._lines(path / "cases.jsonl")
            }
        data[target, v, stem] = {**d, "case_hashes": hashes[digest]}
    per_model, template = template_tables(data, analysis)
    _, deltas = delta_tables(data, analysis)
    view = cache / "runs"
    for target, _, _, path in runs + baseline_runs:
        destination = view / target / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            destination.symlink_to(path.resolve(), target_is_directory=True)
    matrices = {}
    for v in ("v1", version):
        matrix = compare_matrix(
            view, backbone_suffix="backbone_" + v, matching_suffix="backbone_" + version
        )
        write_matrix_comparison(matrix, analysis / "module2" / v)
        matrices[v] = matrix
    summary_reports(template, deltas, matrices, analysis)
    figure(per_model, output)
    manifest = panel.load_json(output / "snapshot_manifest.json")
    calls = sum(r["valid_calls"] for r in integrity_result["runs"])
    readme = f"""# Backbone v2m addendum ({SNAPSHOT})

This is an addendum to [panel_20261116](../panel_20261116/README.md). It supersedes
that snapshot's `analysis/backbones/comparison_v2`, which used the failed-gate
bare-ID readout. The decision-model side comes from `panel_20261116`; the v1
backbones and decision models are restricted to the identical v2m cases/conditions.

154 runs, {calls:,} valid/planned calls. This light snapshot is a reading copy;
regeneration uses the full ds archive `{manifest["archive"]}` and the frozen
`panel_20261116` archive. Raw calls, requests and conditions are not included.
Manifests/summaries are gzip-compressed, repeated manifest payloads are shared,
and distinct case pools are stored once by uncompressed SHA-256.

- [Integrity and exclusions](analysis/integrity.md), [pilot gates](analysis/pilot_gates.csv).
- [Template sensitivity](analysis/template_sensitivity.md), [DM minus backbone](analysis/decision_backbone_deltas.md).
- [Module 2](analysis/module2/report.md), [appendix figure](figures/appendix_backbone_template.pdf).
- [Archive file list](archive_file_list.json.gz); `snapshot_manifest.json` hashes this reading copy.

Inference uses a fixed panel, equal model weights and one shared source-group
bootstrap (10,000 draws, seed 20261102). 0.01 = 1 pp. Absolute values follow
aggregation; neutral IDs are a mean absolute value. Identity was not in v2.
The four pilot-failed financial cells are excluded from all v2m estimates;
pooled financial requires all three splits and excludes both Gemmas.
Financial subsets (4 / 7 / 19 cases) are thin and descriptive.

Verify: `jev-bias results verify --snapshot-dir results/{SNAPSHOT}`.
"""
    (output / "README.md").write_text(readme)
    panel.refresh_manifest(output)
