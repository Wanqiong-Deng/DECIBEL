"""Validated target ingress and repeat aggregation, separate from legacy schemas."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from decision_bias.analysis.statistics import repeat_diagnostics
from decision_bias.collection.runner import execution_key
from decision_bias.core.io import ordered_json, read_jsonl, stored_exists
from decision_bias.core.module_labels import LEGACY_OPTION_MODULE_LABEL, annotate_summary
from decision_bias.core.schemas import load_run_manifest
from decision_bias.design.target_schemas import (
    TargetCondition,
    TargetRawRecord,
    TargetResult,
)


def load_run(run_dir, *, adapter=None, case_type=None):
    manifest = load_run_manifest(run_dir)
    conditions = read_jsonl(
        run_dir / "conditions.jsonl", adapter.condition_type if adapter else TargetCondition
    )
    results = (
        read_jsonl(
            run_dir / "semantic_results.jsonl", adapter.result_type if adapter else TargetResult
        )
        if stored_exists(run_dir / "semantic_results.jsonl")
        else []
    )
    raw = (
        read_jsonl(run_dir / "raw_calls.jsonl", adapter.raw_type if adapter else TargetRawRecord)
        if stored_exists(run_dir / "raw_calls.jsonl")
        else []
    )
    by_condition = {(c.case_id, c.condition_id): c for c in conditions}
    if len(by_condition) != len(conditions):
        raise ValueError("duplicate frozen condition")
    if adapter is not None:
        cases = read_jsonl(run_dir / "cases.jsonl", case_type)
        experiment = adapter
        experiment.validate_conditions(
            cases, conditions, complete=manifest.experiment != "native_choice_targets"
        )
    elif manifest.experiment == "b8_source_preference":
        from decision_bias.bias.source_preference.experiment import (
            SourcePreferenceExperiment,
        )
        from decision_bias.bias.source_preference.schemas import FrozenSourcePair

        cases = read_jsonl(run_dir / "cases.jsonl", FrozenSourcePair)
        experiment = SourcePreferenceExperiment(manifest.target)
        experiment.validate_conditions(cases, conditions, complete=True)
        if any(p.protocol_hash != manifest.protocol_hash for p in cases):
            raise ValueError("frozen pairing protocol differs from run manifest")
    else:
        from decision_bias.core.schemas import ControlledCase
        from decision_bias.design.targets import TargetChoiceExperiment

        cases = read_jsonl(run_dir / "cases.jsonl", ControlledCase)
        experiment = TargetChoiceExperiment(manifest.target)
        experiment.validate_conditions(cases, conditions, complete=False)
    if len(cases) != manifest.case_count:
        raise ValueError("frozen cases changed")

    if len(conditions) != manifest.condition_count:
        raise ValueError("frozen condition count changed")
    for c in conditions:
        if (
            c.experiment != manifest.experiment
            or c.target != manifest.target
            or c.model_id != manifest.model_id
            or (c.rubric_id, c.rubric_version) != (manifest.rubric_id, manifest.rubric_version)
            or c.seed != manifest.seed
        ):
            raise ValueError("manifest model/rubric/target/seed differs from frozen condition")

    def check_identity(item, condition):
        if condition is None or item.repeat_id not in manifest.repeat_ids:
            raise ValueError("record references unknown frozen condition/repeat")
        if (
            item.run_id != manifest.run_id
            or item.model_id != condition.model_id
            or item.rubric_id != condition.rubric_id
            or item.label_set != condition.label_set
            or item.target_id != manifest.target.target.target_id
            or item.target_config_hash != manifest.target.config_hash
            or item.execution_key != execution_key(manifest.run_id, condition, item.repeat_id)
        ):
            raise ValueError("record run/model/rubric/label-set/target execution identity mismatch")

    by_case = {c.case_id: c for c in cases}
    seen = set()
    raw_success = {r.execution_key: r for r in raw if r.status == "success"}
    if len(raw_success) != sum(r.status == "success" for r in raw):
        raise ValueError("duplicate successful raw execution keys")
    for item in raw:
        c = by_condition.get((item.case_id, item.condition_id))
        check_identity(item, c)
        if (
            c is None
            or item.repeat_id not in manifest.repeat_ids
            or item.execution_key != execution_key(manifest.run_id, c, item.repeat_id)
            or item.target_id != manifest.target.target.target_id
            or item.target_config_hash != manifest.target.config_hash
            or ordered_json(item.request) != ordered_json(c.request)
        ):
            raise ValueError("raw record differs from frozen target/request")
        if item.status == "success":
            if item.response is None:
                raise ValueError("raw success lacks native response")
            experiment.map_response(
                run_id=manifest.run_id,
                condition=c,
                case=by_case[c.case_id],
                repeat_id=item.repeat_id,
                response=item.response,
                execution_key=item.execution_key,
            )
    for r in results:
        c = by_condition.get((r.case_id, r.condition_id))
        check_identity(r, c)
        if r.execution_key in seen:
            raise ValueError("duplicate mapped execution key")
        seen.add(r.execution_key)
        if (
            r.execution_key != execution_key(manifest.run_id, c, r.repeat_id)
            or r.target_id != manifest.target.target.target_id
            or r.target_config_hash != manifest.target.config_hash
            or r.label_mapping != c.label_mapping
            or r.factors != c.factors
        ):
            raise ValueError("mapped target/semantic identity changed")
        evidence = raw_success.get(r.execution_key)
        if evidence is None or ordered_json(evidence.request) != ordered_json(c.request):
            raise ValueError("mapped record lacks matching raw success")
        expected = experiment.map_response(
            run_id=manifest.run_id,
            condition=c,
            case=by_case[c.case_id],
            repeat_id=r.repeat_id,
            response=evidence.response,
            execution_key=r.execution_key,
        )
        if r != expected:
            raise ValueError("mapped result differs from raw native answer")
    return manifest, conditions, results, raw


def aggregate_cells(conditions, results, repeats):
    grouped = defaultdict(list)
    for r in results:
        grouped[(r.case_id, r.condition_id)].append(r)
    rows = []
    for c in sorted(conditions, key=lambda c: (c.case_id, c.condition_id)):
        items = sorted(grouped[c.case_id, c.condition_id], key=lambda r: r.repeat_id)
        full = len(items) == len(repeats) and {r.repeat_id for r in items} == set(repeats)
        probabilistic = bool(items) and all(r.semantic_probabilities is not None for r in items)
        probs = (
            {
                s: sum(r.semantic_probabilities[s] for r in items) / len(items)
                for s in ("candidate_0", "candidate_1")
            }
            if probabilistic
            else None
        )
        choice = None
        if probs:
            p0, p1 = probs.values()
            choice = "indeterminate" if p0 == p1 else max(probs, key=probs.get)
        rows.append(
            {
                "case_id": c.case_id,
                "condition_id": c.condition_id,
                "label_set": c.label_set,
                "factors": c.factors.model_dump(),
                "repeat_count": len(items),
                "expected_repeats": len(repeats),
                "complete": full,
                "probabilities": probs,
                "choice": choice,
                "mean_confidence": (sum(r.confidence for r in items) / len(items))
                if items and all(r.confidence is not None for r in items)
                else None,
                "confidence_meaning": sorted({r.confidence_meaning for r in items}),
                "variation": repeat_diagnostics(items) if probabilistic else None,
            }
        )
    return rows


def build_summary(run_dir: Path):
    manifest, conditions, results, raw = load_run(run_dir)
    rows = aggregate_cells(conditions, results, manifest.repeat_ids)
    # Reuse the existing factorial computation; no new formula or altered legacy path.
    from decision_bias.bias.position_labels.conditions import factorial_effects
    from decision_bias.core.schemas import ConditionFactors

    gold = {r.case_id: r.semantic_gold for r in results}
    complete_cases = {
        c.case_id
        for c in conditions
        if all(
            r["complete"] and r["probabilities"] is not None
            for r in rows
            if r["case_id"] == c.case_id
        )
    }
    aggregates = [
        SimpleNamespace(
            **{
                **r,
                "factors": ConditionFactors(**r["factors"]),
                "semantic_gold": gold[r["case_id"]],
            }
        )
        for r in rows
        if r["case_id"] in complete_cases and gold.get(r["case_id"])
    ]
    summary = {
        "schema_version": "7.0.0",
        "run_id": manifest.run_id,
        "module": LEGACY_OPTION_MODULE_LABEL,
        "factor_roles": {
            "B1b": "order control/diagnostic; not assumed zero",
            "B2a": "neutral-ID binding baseline; B2b remains pending",
        },
        "target": manifest.target.model_dump(mode="json"),
        "collection_mode": manifest.collection_mode,
        "returned_models": sorted({r.response_model_id for r in results if r.response_model_id}),
        "calls": {
            "expected": manifest.expected_calls,
            "success": len(results),
            "failure_attempts": sum(r.status == "failure" for r in raw),
            "missing_successes": manifest.expected_calls - len(results),
            "failure_categories": dict(
                sorted(Counter(r.failure_category for r in raw if r.status == "failure").items())
            ),
        },
        "coverage": {
            "expected_cells": len(conditions),
            "complete_cells": sum(r["complete"] for r in rows),
            "complete_cases": len(complete_cases),
        },
        "factorial_effects": factorial_effects(aggregates)
        if manifest.target.target.capabilities.full_distribution
        else {},
        "probability_analysis_eligible": manifest.target.target.capabilities.full_distribution,
        "probability_analysis_requires_full_distribution": True,
        "confidence_note": "Native confidence is preserved; it is not accuracy.",
        "conditions": rows,
    }
    annotate_summary(summary, manifest)
    return summary, rows


def write_report(run_dir, summary, *, name="target_report.md", renderer=None):
    output = run_dir / "analysis"
    output.mkdir(exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    if renderer is not None:
        (output / name).write_text(renderer(summary))
        return
    (output / name).write_text(
        f"# {summary['run_id']}\n\n"
        + (
            f"{summary['module']}\n\n"
            if len(summary.get("module", "").split()) >= 2
            and summary["module"].split()[1].isdigit()
            else ""
        )
        + f"Mode: {summary.get('collection_mode', 'synthetic')}.\n\n"
        "Descriptive outputs require complete frozen conditions and repeats. "
        "Missing results are not zero. Native confidence is not correctness.\n\n"
        + "```json\n"
        + json.dumps(
            {k: v for k, v in summary.items() if k != "conditions"},
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n```\n"
    )


def analyze_run(run_dir):
    summary, _ = build_summary(run_dir)
    write_report(run_dir, summary)
    return summary
