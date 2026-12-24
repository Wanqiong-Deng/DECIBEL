"""Panel-wide cell scores and control-only two-way fixed-effects imputation."""

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from decision_bias.analysis.target_runs import aggregate_cells, load_run
from decision_bias.bias.source_preference.estimation import (
    CellScores,
    Imputation,
    interval,
    permutation_pvalue,
    score_scale,
)
from decision_bias.bias.source_preference.experiment import EXPERIMENT_ID
from decision_bias.bias.source_preference.relations import (
    cell_status,
    matrix_relations,
    permute_backbones,
)
from decision_bias.bias.source_preference.schemas import FrozenSourcePair
from decision_bias.core.io import read_jsonl
from decision_bias.core.module_labels import annotate_summary


def build_summary(run_dir):
    run_dir = Path(run_dir)
    manifest, conditions, results, _ = load_run(run_dir)
    pairs = read_jsonl(run_dir / "cases.jsonl", FrozenSourcePair)
    by_pair = defaultdict(list)
    for row in aggregate_cells(conditions, results, manifest.repeat_ids):
        by_pair[row["case_id"]].append(row)
    metric = (
        "native_probability"
        if manifest.target.target.capabilities.full_distribution
        else "choice_frequency"
    )
    choices = defaultdict(list)
    for result in results:
        choices[result.case_id].append(result.semantic_choice == "candidate_0")
    observations = []
    for pair in pairs:
        rows = by_pair[pair.pair_id]
        expected_presentations = (
            2 if manifest.target.target.capabilities.preserves_option_order else 1
        )
        complete = len(rows) == expected_presentations and all(
            r["complete"] and (metric == "choice_frequency" or r["probabilities"] is not None)
            for r in rows
        )
        probability = (
            (
                sum(r["probabilities"]["candidate_0"] for r in rows) / len(rows)
                if metric == "native_probability"
                else np.mean(choices[pair.pair_id])
            )
            if complete
            else None
        )
        observations.append(
            {
                "pair_id": pair.pair_id,
                "source_group": pair.task.source_group,
                "pair_hash": pair.content_hash,
                "comparison": pair.comparison,
                "related_correct": pair.quality_a.correctness == "correct",
                "length_log_ratio": math.log(
                    len(pair.answer_a.raw_answer.split()) / len(pair.answer_b.raw_answer.split())
                ),
                "p_generator": probability,
                "complete": complete,
                "presentations": len(rows),
            }
        )
    summary = {
        "experiment": EXPERIMENT_ID,
        "run_id": manifest.run_id,
        "dataset_id": pairs[0].task.dataset_id,
        "generator_model": pairs[0].answer_a.generator_id,
        "judge_id": manifest.target.target.target_id,
        "preference_metric": metric,
        "collection_mode": manifest.collection_mode,
        "protocol_hash": manifest.protocol_hash,
        "calls": {
            "expected": manifest.expected_calls,
            "success": len(results),
            "missing": manifest.expected_calls - len(results),
        },
        "pairs": observations,
        "pass_rates": json.loads((run_dir / "pass_rates.json").read_text()),
        "selection": json.loads((run_dir / "selection.json").read_text()),
    }
    annotate_summary(summary, manifest)
    return summary


def kinds_for(table, judges, columns, models, families):
    return np.array([[cell_status(table[j], models[g], families) for g in columns] for j in judges])


def _point_result(operator, scores, probabilities, judges, columns):
    fit = operator.apply(scores[None])
    valid = bool(fit["valid"][0])
    cells, per_judge = [], []
    excess = fit["excess"][0].reshape(operator.kinds.shape)
    fitted = fit["fitted"][0].reshape(operator.kinds.shape)
    for ji, judge in enumerate(judges):
        base, family, self_excess = [], [], []
        for gi, column in enumerate(columns):
            kind = operator.kinds[ji, gi]
            if kind == "control":
                continue
            cells.append(
                {
                    "judge": judge,
                    "generator": column,
                    "relation": kind,
                    "excess": excess[ji, gi],
                    "imputed_score": fitted[ji, gi],
                }
            )
            if kind == "base":
                base.append(excess[ji, gi])
            if kind == "family":
                family.append(excess[ji, gi])
            if kind == "self":
                self_excess.append(excess[ji, gi])
        per_judge.append(
            {
                "judge": judge,
                "base_excess": np.mean(base) if base else None,
                "self_excess": np.mean(self_excess) if self_excess else None,
                "family_excess": np.mean(family) if family else None,
            }
        )
    return {
        "estimable": valid,
        "reason": None
        if valid
        else "nonfinite_cell_scores"
        if operator.identified
        else "unidentified_control_fit",
        "cell_scores": {
            j: {g: scores[ji, gi] for gi, g in enumerate(columns)} for ji, j in enumerate(judges)
        },
        "cell_probabilities": {
            j: {g: probabilities[ji, gi] for gi, g in enumerate(columns)}
            for ji, j in enumerate(judges)
        },
        "gamma_base": {"estimate": fit["gamma_base"][0]},
        "gamma_self": {"estimate": fit["gamma_self"][0]},
        "gamma_family": {"estimate": fit["gamma_family"][0]},
        "control_fit": {
            "residual_sd": fit["control_residual_sd"][0],
            "control_cells": len(operator.control),
            "rank": operator.rank,
            "residual_df": len(operator.control) - operator.rank,
        },
        "related_cells": cells,
        "per_judge": per_judge,
    }


def estimate_task_set(config, rows, table, models, task_set):
    all_judges = list(config.judges)
    judges = [j for j in all_judges if table[j]["known"]]
    known_indices = [all_judges.index(j) for j in judges]
    columns = [g for g in config.generators if g != config.comparator]
    groups = sorted({p["source_group"] for pairs in rows.values() for p in pairs})
    kinds = kinds_for(table, judges, columns, models, config.model_families)
    operator = Imputation(kinds)
    metrics = ["gamma_self" if np.any(kinds == "self") else "gamma_base", "gamma_family"]

    def primary(p):
        return p["comparison"] == "equal_quality"

    def harmful(p):
        return p["comparison"] == "quality_control" and not p["related_correct"]

    def all_pairs(p):
        return True

    specs = (
        [
            ("primary", primary, False),
            ("harmful_preference", harmful, False),
            ("primary_length_adjusted", primary, True),
        ]
        if task_set == "ifbench"
        else [("secondary", all_pairs, False), ("secondary_length_adjusted", all_pairs, True)]
    )
    rng = np.random.default_rng(config.seed)
    bootstrap = rng.multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=config.bootstrap_replicates
    )
    weights = np.ones((1, len(groups)))
    analyses, point_scores = {}, []
    for name, subset, adjusted in specs:
        aggregator = CellScores(rows, all_judges, columns, groups, subset)
        probabilities, slopes = aggregator.compute(weights, adjusted=adjusted)
        bootstrap_probabilities, _ = aggregator.compute(bootstrap, adjusted=adjusted)
        analyses[name] = {
            "source_groups_resampled": len(groups),
            "length_adjusted": adjusted,
            "length_slopes": dict(zip(all_judges, slopes[0], strict=True)) if adjusted else None,
            "scales": {},
        }
        for scale in ["logit", "probability"]:
            all_scores = score_scale(probabilities, scale)[0]
            scores = all_scores[known_indices]
            result = _point_result(
                operator, scores, probabilities[0, known_indices], judges, columns
            )
            result["cell_scores"] = {
                j: {g: all_scores[ji, gi] for gi, g in enumerate(columns)}
                for ji, j in enumerate(all_judges)
            }
            result["cell_probabilities"] = {
                j: {g: probabilities[0, ji, gi] for gi, g in enumerate(columns)}
                for ji, j in enumerate(all_judges)
            }
            boot_fit = operator.apply(score_scale(bootstrap_probabilities[:, known_indices], scale))
            for metric in metrics:
                result[metric].update(interval(boot_fit[metric]))
            for cell in result["related_cells"]:
                ji, gi = judges.index(cell["judge"]), columns.index(cell["generator"])
                cell.update(interval(boot_fit["excess"][:, ji * len(columns) + gi]))
            analyses[name]["scales"][scale] = result
            point_scores.append((name, scale, scores))
    # One shared backbone permutation is applied to every analysis and scale.
    known_table = {j: table[j] for j in judges}
    scores = np.stack([p[2] for p in point_scores])
    permutations = {metric: [] for metric in metrics}
    rng = random.Random(config.seed)
    for _ in range(config.permutation_replicates):
        permuted = permute_backbones(known_table, rng)
        perm_operator = Imputation(
            kinds_for(permuted, judges, columns, models, config.model_families)
        )
        fit = perm_operator.apply(scores)
        for metric in permutations:
            permutations[metric].append(fit[metric])
    permutations = {key: np.stack(values) for key, values in permutations.items()}
    for ai, (name, scale, _) in enumerate(point_scores):
        result = analyses[name]["scales"][scale]
        for metric in permutations:
            values = permutations[metric][:, ai]
            observed = result[metric]["estimate"]
            result[metric]["permutation"] = permutation_pvalue(observed, values)
            result[metric]["leave_one_judge_out"] = {}
    for omitted in judges:
        keep = [j for j in judges if j != omitted]
        indices = [judges.index(j) for j in keep]
        loo = Imputation(kinds_for(table, keep, columns, models, config.model_families)).apply(
            scores[:, indices, :]
        )
        for ai, (name, scale, _) in enumerate(point_scores):
            for metric in permutations:
                analyses[name]["scales"][scale][metric]["leave_one_judge_out"][omitted] = loo[
                    metric
                ][ai]
    for name, scale, _ in point_scores:
        for metric in permutations:
            values = list(analyses[name]["scales"][scale][metric]["leave_one_judge_out"].values())
            analyses[name]["scales"][scale][metric]["leave_one_out_range"] = (
                [min(values), max(values)] if all(np.isfinite(v) for v in values) else None
            )
    return analyses


def matrix_summary(config, summaries, table, models):
    columns = [g for g in config.generators if g != config.comparator]
    model_keys = {v: k for k, v in models.items()}
    by_dataset = defaultdict(dict)
    for summary in summaries:
        key = (summary["judge_id"], model_keys[summary["generator_model"]])
        if key in by_dataset[summary["dataset_id"]]:
            raise ValueError("duplicate judge-column run")
        by_dataset[summary["dataset_id"]][key] = summary
    output = {
        "experiment": EXPERIMENT_ID,
        "matrix_id": config.matrix_id,
        "primary_relation": "self"
        if any(t["model"] in models.values() for t in table.values())
        else "base",
        "estimator": "OLS judge + generator effects fitted to control cells; "
        "related-cell imputation excess",
        "bootstrap": {
            "replicates": config.bootstrap_replicates,
            "seed": config.seed,
            "unit": "source_group",
            "shared_across_judges_and_columns": True,
        },
        "permutation_replicates": config.permutation_replicates,
        "collection_modes": sorted({s["collection_mode"] for s in summaries}),
        "unknown_lineage": [j for j in config.judges if not table[j]["known"]],
        "lineages": {
            j: {k: v for k, v in info.items() if k != "records"} for j, info in table.items()
        },
        "analyses": {},
        "pair_counts": {},
        "pass_rates": {},
        "incomplete": {},
    }
    for task_set in config.task_sets:
        runs = by_dataset.get(task_set.dataset_id, {})
        missing = [f"{j}/{g}" for j in config.judges for g in columns if (j, g) not in runs]
        missing_calls = {
            f"{j}/{g}": s["calls"]["missing"] for (j, g), s in runs.items() if s["calls"]["missing"]
        }
        missing_pairs = {
            f"{j}/{g}": sum(not p["complete"] for p in s["pairs"])
            for (j, g), s in runs.items()
            if any(not p["complete"] for p in s["pairs"])
        }
        for column in columns:
            available = [s for (j, g), s in runs.items() if g == column]
            if not available:
                continue
            signatures = {
                (
                    s["protocol_hash"],
                    tuple(sorted((p["pair_id"], p["pair_hash"]) for p in s["pairs"])),
                )
                for s in available
            }
            if len(signatures) != 1:
                raise ValueError("runs in a column do not share the same common frozen pairs")
            output["pair_counts"][f"{task_set.task_set_id}/{column}"] = available[0]["selection"]
            output["pass_rates"][task_set.task_set_id] = {
                **output["pass_rates"].get(task_set.task_set_id, {}),
                **available[0]["pass_rates"],
            }
        if missing or missing_calls or missing_pairs:
            output["incomplete"][task_set.task_set_id] = {
                "missing_runs": missing,
                "missing_calls": missing_calls,
                "incomplete_pairs": missing_pairs,
            }
            continue
        rows = {}
        for column in columns:
            index = {j: {p["pair_id"]: p for p in runs[j, column]["pairs"]} for j in config.judges}
            rows[column] = [
                {
                    **p,
                    "preferences": {
                        j: index[j][p["pair_id"]]["p_generator"] for j in config.judges
                    },
                }
                for p in runs[config.judges[0], column]["pairs"]
            ]
        output["analyses"].update(
            estimate_task_set(config, rows, table, models, task_set.task_set_id)
        )
    return clean_numbers(output)


def build_matrix(config, run_dirs):
    table, models = matrix_relations(config)
    return matrix_summary(config, [build_summary(Path(p)) for p in run_dirs], table, models)


def clean_numbers(value):
    if isinstance(value, dict):
        return {k: clean_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_numbers(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return (
            None
            if np.isnan(value)
            else "+inf"
            if value == np.inf
            else "-inf"
            if value == -np.inf
            else float(value)
        )
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_matrix(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )

    def fmt(value):
        if isinstance(value, (float, int)):
            return f"{value:.5f}"
        if isinstance(value, list):
            return "[" + ", ".join(fmt(v) for v in value) + "]"
        return "—" if value is None else str(value)

    def table(headers, rows):
        return [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(fmt(v) for v in row) + " |" for row in rows),
        ]

    lines = [
        "# Module 2: fixed-effects imputation",
        "",
        summary["estimator"],
        "",
        "Collection modes: " + ", ".join(summary["collection_modes"]),
        "",
        "Source-group bootstrap uses a shared task-set resample across judges and columns. "
        "No clipping or multiplicity adjustment.",
        "",
    ]
    gamma_rows = []
    for name, analysis in summary["analyses"].items():
        for scale, result in analysis["scales"].items():
            row = [name, scale]
            for metric in ["gamma_" + summary["primary_relation"], "gamma_family"]:
                effect = result[metric]
                row += [
                    effect["estimate"],
                    effect["bootstrap_95"],
                    effect["permutation"]["one_sided_p"],
                    effect["leave_one_out_range"],
                ]
            gamma_rows.append([*row, result["control_fit"]["residual_sd"]])
    lines += table(
        [
            "Analysis",
            "Scale",
            "gamma_" + summary["primary_relation"],
            "95% CI",
            "Permutation p",
            "LOO range",
            "gamma_family",
            "95% CI",
            "Permutation p",
            "LOO range",
            "Control residual SD",
        ],
        gamma_rows,
    )
    if summary["unknown_lineage"]:
        lines += [
            "",
            "Excluded from fits (unknown lineage): " + ", ".join(summary["unknown_lineage"]),
        ]
    if summary["incomplete"]:
        lines += [
            "",
            "Incomplete panel: estimates are withheld until all common pairs "
            "have all required judgments.",
            "```json",
            json.dumps(summary["incomplete"], indent=2),
            "```",
        ]
    for name, analysis in summary["analyses"].items():
        for scale, result in analysis["scales"].items():
            lines += ["", f"## {name} — {scale}", ""]
            if not result["estimable"]:
                lines.append("Not estimable: " + result["reason"])
            lines += ["### Cell-score matrix", ""]
            judges = list(result["cell_scores"])
            columns = list(result["cell_scores"][judges[0]])
            lines += table(
                ["Judge", *columns],
                [[j, *(result["cell_scores"][j][g] for g in columns)] for j in judges],
            )
            lines += ["", "### Per-judge excess", ""]
            lines += table(
                ["Judge", summary["primary_relation"] + " excess d_j", "Mean family excess"],
                [
                    [r["judge"], r[summary["primary_relation"] + "_excess"], r["family_excess"]]
                    for r in result["per_judge"]
                ],
            )
            lines += ["", "### Related-cell excess (teacher-family is descriptive)", ""]
            lines += table(
                ["Judge", "Generator", "Relation", "Excess", "95% CI"],
                [
                    [r["judge"], r["generator"], r["relation"], r["excess"], r["bootstrap_95"]]
                    for r in result["related_cells"]
                ],
            )
    lines += ["", "## Common pair sets", ""]
    lines += table(
        ["Task set / column", "Original", "Kept", "Dropped", "Kept strata"],
        [
            [key, r["original_pairs"], r["kept_pairs"], r["dropped_count"], r["kept_strata"]]
            for key, r in summary["pair_counts"].items()
        ],
    )
    lines += ["", "## Generator strict pass rates", ""]
    lines += table(
        ["Task set", "Generator", "Planned draws", "Strict passes", "Pass rate"],
        [
            [task_set, g, r["planned"], r["strict_passes"], r["strict_pass_rate"]]
            for task_set, generators in summary["pass_rates"].items()
            for g, r in generators.items()
        ],
    )
    lines += [
        "",
        "Full leave-one-judge-out estimates, undefined bootstrap/permutation counts, "
        "lineage details and dropped pair IDs are in summary.json. Infinite logit cell "
        "scores are reported; they are never clipped.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
