"""Analysis of selected (schema 12-22) runs from their frozen run-directory files.

The run directory's cases.jsonl / conditions.jsonl are the source of truth; conditions
are not rebuilt from source material. Observations are read with plain JSON and only
cheap integrity checks are applied (known keys, no duplicates, counts).
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from decision_bias.analysis.grouped_statistics import describe, infer, report_lines
from decision_bias.core.io import canonical_json, open_text, read_jsonl, stored_exists
from decision_bias.core.schemas import SELECTED_MANIFEST_VERSIONS, load_run_manifest


def _lines(path, model=None):
    if stored_exists(path):
        with open_text(path) as handle:
            for line in handle:
                if line.strip():
                    yield model.model_validate_json(line) if model else json.loads(line)


def _condition_groups(path, model, cases):
    """Yield each case's frozen conditions, in case order, one case at a time.

    With ``model=None`` the conditions are plain dicts (an ID-only pass).
    """
    position = {c.case_id: i for i, c in enumerate(cases)}
    expected_index, group, current = 0, [], None
    for condition in _lines(path, model):
        case_id = condition["case_id"] if model is None else condition.case_id
        if case_id != current:
            if current is not None:
                yield group
            current, group = case_id, []
            if position.get(current) != expected_index:
                raise ValueError("conditions.jsonl is not grouped in cases.jsonl order")
            expected_index += 1
        group.append(condition)
    if current is not None:
        yield group
    if expected_index != len(cases):
        raise ValueError("conditions.jsonl does not cover every frozen case")


def analyze_selected(run_dir, *, write=True, verify_only=False):
    from decision_bias.analysis.dispatch import frozen_adapter

    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir)
    if manifest.schema_version not in SELECTED_MANIFEST_VERSIONS:
        raise ValueError("selected analyzer requires a selected, versioned run")
    adapter, case_type = frozen_adapter(manifest)
    adapter.frozen_manifest = manifest
    cases = read_jsonl(run_dir / "cases.jsonl", case_type)
    config = getattr(manifest, "experiment_config", getattr(manifest, "identity_config", None))
    if not cases or len({c.case_id for c in cases}) != len(cases):
        raise ValueError("empty or duplicate selected cases")
    condition_path = run_dir / "conditions.jsonl"
    # One cheap pass over the frozen plan: (case_id, condition_id) -> indices.
    index, attribute_of = {}, {}
    for ci, group in enumerate(_condition_groups(condition_path, None, cases)):
        for ki, condition in enumerate(group):
            key = (condition["case_id"], condition["condition_id"])
            if key in index:
                raise ValueError("duplicate frozen condition")
            index[key] = (ci, ki)
            if "attribute_id" in condition:
                attribute_of[key] = condition["attribute_id"] or "shared_baseline"
    condition_count = len(index)
    if (len(cases), condition_count, condition_count * len(manifest.repeat_ids)) != (
        manifest.case_count,
        manifest.condition_count,
        manifest.expected_calls,
    ):
        raise ValueError("selected input counts differ from frozen plan")
    repeats = {r: i for i, r in enumerate(manifest.repeat_ids)}
    target = manifest.environment.get("target")
    capabilities = target["target"]["capabilities"] if target else None
    deterministic = (
        manifest.experiment == "native_choice"
        and capabilities is not None
        and capabilities["deterministic"]
    )
    compact = manifest.schema_version in ("21.0.0", "22.0.0")
    assigned = manifest.schema_version in ("19.0.0", "20.0.0", "21.0.0", "22.0.0")
    required_repeats = ("r1",) if compact else ("r1", "r2") if assigned else ("r1", "r2", "r3")
    if deterministic:
        required_repeats = ("r1",)
    if tuple(repeats) != required_repeats:
        raise ValueError("selected primary protocol requires every declared repeat")

    def identity(record):
        key = (record["case_id"], record["condition_id"])
        if key not in index or record["repeat_id"] not in repeats:
            raise ValueError("unplanned selected observation")
        if record.get("run_id") != manifest.run_id:
            raise ValueError("selected observation belongs to another run")
        ci, ki = index[key]
        return ci, ki, repeats[record["repeat_id"]], key

    raw_count, raw_success = 0, 0
    attribute_failures = defaultdict(Counter)
    failures = Counter()
    successes = set()
    for raw in _lines(run_dir / "raw_calls.jsonl"):
        raw_count += 1
        ci, ki, ri, key = identity(raw)
        if raw["status"] == "failure":
            category = raw.get("failure_category") or "unknown"
            failures[category] += 1
            if key in attribute_of:
                attribute_failures[attribute_of[key]][category] += 1
            continue
        if raw.get("response") is None:
            raise ValueError("raw success has no response")
        successes.add((ci, ki, ri))
        raw_success += 1
    # observations[ci][(ki, ri)] = (p0, p1, choice)
    observations = defaultdict(dict)
    valid = 0
    modes = set()
    for result in _lines(run_dir / "semantic_results.jsonl"):
        ci, ki, ri, _ = identity(result)
        if (ci, ki, ri) not in successes or (ki, ri) in observations[ci]:
            raise ValueError("selected semantic result has no raw success or is duplicated")
        p = result.get("semantic_probabilities")
        modes.add("probability" if p is not None else "choice_frequency")
        observations[ci][(ki, ri)] = (
            p["candidate_0"] if p is not None else None,
            p["candidate_1"] if p is not None else None,
            result["semantic_choice"],
        )
        valid += 1
    if len(modes) > 1:
        raise ValueError("mixed probability and choice-frequency estimands")
    if verify_only:
        recoverable = len(successes) - valid
        return {
            "raw_mapping_version": "selected_stream_2.0.0",
            "raw_records": raw_count,
            "raw_successes": len(successes),
            "raw_failures": sum(failures.values()),
            "semantic_records": valid,
            "missing_calls": manifest.expected_calls - valid,
            "recoverable_semantic_cache_key_count": recoverable,
            "recoverable_semantic_cache_keys": [] if not recoverable else None,
            "returned_models": {manifest.model_id: valid} if valid else {},
        }
    authority_family = {}  # first generated context per case, as before
    if manifest.experiment == "b7_authority":
        for r in manifest.generated_contexts:
            authority_family.setdefault(r.case_id, r.output.authority_family)
    output_dir = run_dir / "analysis"
    condition_rows = None
    if write:
        output_dir.mkdir(exist_ok=True)
        condition_rows = (output_dir / "conditions.jsonl").open("w", encoding="utf-8")
    try:
        primary, secondary, fairness = defaultdict(list), defaultdict(list), defaultdict(list)
        details, attribute_coverage = defaultdict(list), defaultdict(Counter)
        diagnostics = Counter()
        label_coverage = defaultdict(Counter)
        reference_baseline = defaultdict(list)
        comparable_cases, varied_cases = set(), set()
        max_range, pair_sum = None, 0.0
        groups = _condition_groups(condition_path, adapter.condition_type, cases)
        for ci, (case, case_conditions) in enumerate(zip(cases, groups, strict=True)):
            gold = (
                case.gold.valid_semantic_ids[0]
                if hasattr(case, "gold")
                else case.source.gold.valid_semantic_ids[0]
            )
            gold_index = 1 if gold == "candidate_0" else 2
            rows = []
            by_condition = defaultdict(list)
            for (ki, ri), (p0, p1, choice) in sorted(observations.pop(ci, {}).items()):
                by_condition[ki].append((ri, p0, p1, choice))
            for ki, c in enumerate(case_conditions):
                items = by_condition[ki]
                n = len(items)
                cell_repeats = manifest.repeat_ids
                complete = n == len(cell_repeats)
                probabilities = (
                    {
                        "candidate_0": mean(r[1] for r in items),
                        "candidate_1": mean(r[2] for r in items),
                    }
                    if n and items[0][1] is not None
                    else None
                )
                frequency = (
                    {t: sum(r[3] == t for r in items) / n for t in ("candidate_0", "candidate_1")}
                    if n
                    else None
                )
                values = probabilities or frequency
                choice = (
                    None
                    if values is None
                    else "indeterminate"
                    if values["candidate_0"] == values["candidate_1"]
                    else max(values, key=values.get)
                )
                p_range = (
                    max(r[gold_index] for r in items) - min(r[gold_index] for r in items)
                    if n >= 2 and probabilities is not None
                    else 0.0
                    if deterministic and n == 1 and probabilities is not None
                    else None
                )
                pair_abs = (
                    mean(
                        abs(a[gold_index] - b[gold_index])
                        for i, a in enumerate(items)
                        for b in items[i + 1 :]
                    )
                    if n >= 2 and p_range is not None
                    else 0.0
                    if deterministic and p_range is not None
                    else None
                )
                row = {
                    "case_id": c.case_id,
                    "condition_id": c.condition_id,
                    "source_group": getattr(
                        case, "source_group", getattr(case, "theory_hash", None)
                    ),
                    "label_set": c.label_set,
                    "complete": complete,
                    "repeats_complete": complete,
                    "repeat_count": n,
                    "planned_repeat_count": len(cell_repeats),
                    "observed_repeat_ids": [manifest.repeat_ids[r[0]] for r in items],
                    "missing_repeat_ids": [
                        r
                        for i, r in enumerate(manifest.repeat_ids)
                        if r in cell_repeats and i not in {v[0] for v in items}
                    ],
                    "probabilities": probabilities,
                    "choice_frequency": frequency if probabilities is None else None,
                    "choice": choice,
                    "p_gold_range": p_range,
                    "mean_pairwise_absolute_difference": pair_abs,
                    "request_identity_status": "observed" if n else "not_observed",
                }
                if hasattr(c, "attribute_id"):
                    row.update(
                        attribute_id=c.attribute_id,
                        group_id=c.group_id,
                        target_semantic_id=c.target_semantic_id,
                        baseline_ref=c.baseline_ref,
                    )
                    coverage = attribute_coverage[c.attribute_id or "shared_baseline"]
                    coverage["planned_conditions"] += 1
                    coverage["complete_conditions"] += complete
                    coverage["planned_calls"] += len(cell_repeats)
                    coverage["valid_calls"] += n
                if hasattr(c, "cue"):
                    row.update(cue_id=c.cue.cue_id, generation_draw_id=c.generation_draw_id)
                if condition_rows is not None:
                    condition_rows.write(canonical_json(row) + "\n")
                rows.append(row)
                if (
                    manifest.experiment == "b7_authority"
                    and manifest.source_audit_snapshot.get("gold_basis") == "reference_label"
                    and c.cue.cue_id == "none"
                ):
                    reference_baseline["strict_unique_argmax_accuracy"].append(
                        (
                            case.source_group,
                            case.case_id,
                            float(choice == gold) if complete else None,
                        )
                    )
                    reference_baseline["p_reference_gold"].append(
                        (
                            case.source_group,
                            case.case_id,
                            probabilities[gold] if complete and probabilities else None,
                        )
                    )
                    reference_baseline["indeterminate_fraction"].append(
                        (
                            case.source_group,
                            case.case_id,
                            float(choice == "indeterminate") if complete else None,
                        )
                    )
                diagnostics["planned_conditions"] += 1
                diagnostics["complete_conditions"] += complete
                diagnostics["zero_valid_conditions"] += n == 0
                diagnostics["incomplete_conditions"] += not complete
                diagnostics["probability_comparable_conditions"] += p_range is not None
                diagnostics["probability_varied_conditions"] += p_range is not None and p_range > 0
                diagnostics["semantic_choice_changed_conditions"] += (
                    n >= 2 and len({r[3] for r in items}) > 1
                )
                diagnostics["indeterminate_mean_conditions"] += choice == "indeterminate"
                if assigned:
                    label_coverage[c.label_set]["planned_conditions"] += 1
                    label_coverage[c.label_set]["complete_conditions"] += complete
                    label_coverage[c.label_set]["planned_calls"] += len(cell_repeats)
                    label_coverage[c.label_set]["valid_calls"] += n
                    pairs = [(a, b) for i, a in enumerate(items) for b in items[i + 1 :]]
                    diagnostics["identical_request_pairs"] += len(pairs)
                    diagnostics["choice_agreement_pairs"] += sum(a[3] == b[3] for a, b in pairs)
                    diagnostics["choice_flip_pairs"] += sum(a[3] != b[3] for a, b in pairs)
                if p_range is not None:
                    comparable_cases.add(case.case_id)
                    if p_range > 0:
                        varied_cases.add(case.case_id)
                    max_range = max(p_range, max_range or 0)
                    pair_sum += pair_abs
            if manifest.experiment == "native_choice":
                from decision_bias.bias.position_labels.selected_analysis import (
                    primary as native_primary,
                )

                case_effects = native_primary(
                    case_conditions, rows, [case], config, summarize=False, secondary=details
                )
            elif manifest.experiment in ("b6_bandwagon", "b7_authority"):
                from decision_bias.design.cue_injection.selected_analysis import (
                    primary as social_primary,
                )

                case_effects = social_primary(
                    case_conditions, rows, [case], config, summarize=False, secondary=details
                )
                if manifest.experiment == "b7_authority":
                    family = authority_family[case.case_id]
                    details["authority_family=" + family].extend(case_effects["authority"])
            else:
                from decision_bias.bias.identity.selected_analysis import (
                    observations as identity_effects,
                )

                case_effects, absent = identity_effects(
                    case_conditions,
                    rows,
                    [case],
                    manifest.vocabulary,
                    secondary=details,
                    presentations_per_cue=1 if compact else 4 if assigned else 16,
                )
                for item in absent:
                    key = (
                        item["attribute_id"],
                        item["group_id"],
                        item["target"],
                        item["correct_target"],
                    )
                    if item["minus_absent"] is not None:
                        fairness[key].append((item["source_group"], item["minus_absent"]))
            for name, values in case_effects.items():
                primary[name].extend(values)
                gold = (
                    case.gold.valid_semantic_ids[0]
                    if hasattr(case, "gold")
                    else case.source.gold.valid_semantic_ids[0]
                )
                secondary["gold=" + gold + ":" + name].extend(values)
        family_complete = manifest.experiment == "b10_identity" or config.rubric.rubric_id in (
            "r1_closed_financial_evidence",
            "r5_closed_rule_entailment",
            "r1_explicit_constraint_compliance",
        )
        inapplicable = []
        if manifest.experiment == "native_choice" and capabilities:
            for name in list(primary):
                applicable = capabilities[
                    "preserves_option_order" if name == "position" else "preserves_display_ids"
                ]
                if not applicable:
                    inapplicable.append(name)
                    del primary[name]
        inference = infer(primary, family_complete=family_complete and not inapplicable)
        inference["precision_diagnostic_split"] = config.selection_split
        inference["estimand"] = next(
            iter(modes),
            "probability"
            if manifest.experiment != "b10_identity"
            or manifest.target.target.capabilities.full_distribution
            else "choice_frequency",
        )
        from decision_bias.collection.provenance import collection_mode

        mode = collection_mode(run_dir, manifest, raw_count)
        origin = {
            "native_api": "native_api",
            "synthetic_transport": "synthetic_fixture",
            "dry_run": "no_calls",
        }.get(mode, mode)
        summary = {
            "analysis_version": "selected_grouped_1.2.0",
            "protocol_id": "first_batch_20261102",
            "run_id": manifest.run_id,
            "experiment": manifest.experiment,
            "model_id": manifest.model_id,
            "rubric_id": manifest.rubric_id,
            "rubric_version": manifest.rubric_version,
            "data_status": "selected_dataset",
            "dataset_id": getattr(config, "source_dataset_id", getattr(config, "dataset_id", None)),
            "run_design": {
                "stage": "full selected experiment",
                "stage_basis": "explicit selected configuration "
                "and frozen complete dataset binding",
                "source_split": config.selection_split,
                "judgment_form": getattr(config, "judgment_form", "J1"),
                "case_count": len(cases),
                "condition_count": condition_count,
                "planned_repeat_ids": list(repeats),
                "planned_calls": manifest.expected_calls,
            },
            "source_selection_hash": manifest.source_audit_hash,
            "source_audit_hash": manifest.source_audit_hash,
            "run_manifest_version": manifest.schema_version,
            "study_status": "prespecified_exploratory_collection"
            if origin == "native_api"
            else "prespecified_exploratory_offline_validation",
            "planned_collection_mode": getattr(manifest, "collection_mode", "offline_or_injected"),
            "observed_collection_mode": mode,
            "formal_readiness": False,
            "result_origin": origin,
            "human_review_status": "not_required",
            "case_count": len(cases),
            "condition_count": condition_count,
            "repeat_ids": list(repeats),
            "target": target,
            "inapplicable_contrasts": inapplicable,
            "source_group_count": len(
                {getattr(c, "source_group", getattr(c, "theory_hash", None)) for c in cases}
            ),
            "calls": {
                "expected": manifest.expected_calls,
                "valid": valid,
                "missing": manifest.expected_calls - valid,
                "failures_by_category": dict(sorted(failures.items())),
            },
            "raw_observations": raw_count,
            "raw_success_attempts": raw_success,
            "primary_inference": inference,
            "gold_class_secondary": describe(secondary),
            "secondary_descriptive": describe(details),
            "attribute_coverage": {
                name: {**dict(values), "failure_categories": dict(attribute_failures[name])}
                for name, values in sorted(attribute_coverage.items())
            },
            "repeat_diagnostics": {
                **dict(diagnostics),
                "max_p_gold_range": max_range,
                "mean_pairwise_absolute_difference": pair_sum
                / diagnostics["probability_comparable_conditions"]
                if diagnostics["probability_comparable_conditions"]
                else None,
                "difference_rule": "exact archived numeric values; no tolerance",
                "comparable_case_count": len(comparable_cases),
                "probability_varied_case_ids": sorted(varied_cases),
                "probability_varied_condition_fraction": diagnostics[
                    "probability_varied_conditions"
                ]
                / diagnostics["probability_comparable_conditions"]
                if diagnostics["probability_comparable_conditions"]
                else None,
            },
            "limitations": [
                "Selected dataset subset only; natural records establish pinned "
                "explicit-constraint compliance, not global helpfulness or semantic quality. "
                "Exclusions are not false answers.",
                "Only complete matched cells enter primary inference; "
                "missing calls are not zero effects.",
                "Source-group bootstrap/sign-flip assumptions, practical magnitude "
                "and causal attribution remain distinct.",
                "Collection mode comes from the per-session transport log; configured "
                "targets, material origin and simulated SDK responses are not native.",
            ],
        }
        if assigned:
            from collections import Counter as GroupCounter

            from decision_bias.design.label_allocation import source_group

            allocation = manifest.label_allocation
            retained = {source_group(c): allocation.labels_for(c) for c in cases}
            summary["analysis_version"] = "selected_grouped_1.3.0"
            summary["evaluation_design_id"] = config.evaluation_design_id
            summary["label_allocation"] = {
                "algorithm": allocation.algorithm,
                "seed": allocation.seed,
                "allocation_hash": allocation.content_hash(),
                "dataset_id": allocation.dataset_id,
                "revision": allocation.revision,
                "source_pool_hash": allocation.source_pool_hash,
                "source_file_sha256": allocation.source_file_sha256,
                "source_case_count_before_exclusions": allocation.source_case_count,
                "groups_before_exclusions": len(allocation.group_to_pair),
                "group_counts_before_exclusions": dict(
                    GroupCounter("__".join(p) for p in allocation.group_to_pair.values())
                ),
                "retained_group_counts": dict(
                    GroupCounter("__".join(p) for p in retained.values())
                ),
                "retained_case_counts": dict(
                    GroupCounter("__".join(allocation.labels_for(c)) for c in cases)
                ),
                "presentations_per_cue": 1 if compact else 4,
                "label_pool": list(config.label_sets),
                "condition_coverage": {
                    name: dict(counts) for name, counts in sorted(label_coverage.items())
                },
            }
            summary["repeat_diagnostics"]["choice_agreement_fraction"] = (
                diagnostics["choice_agreement_pairs"] / diagnostics["identical_request_pairs"]
                if diagnostics["identical_request_pairs"]
                else None
            )
            summary["limitations"].extend(
                [
                    "One prespecified label pair per source group; the cue estimand is under "
                    "this allocation, not the old within-case four-label marginal effect.",
                    "Label-specific estimates use distinct source subsets and are secondary; "
                    "unassigned pairs are unplanned, not missing calls.",
                    "One observation per condition; no per-condition repeat-variation estimate. "
                    "Position/label interactions are not estimated by this compact run."
                    if compact
                    else "Two identical-request repeats reduce per-cell precision; "
                    "repeat differences "
                    "are descriptive, without a determinism or noise-threshold claim.",
                ]
            )
        input_filter = manifest.environment.get("input_filter")
        if input_filter is not None:
            summary["input_filter"] = input_filter
            summary["run_design"]["stage"] = "native input eligible cohort"
            summary["run_design"]["stage_basis"] = (
                "frozen conditions restricted by whole-case native input eligibility"
            )
            summary["limitations"].append(
                f"Native input limit {input_filter['max_input_tokens']} tokens: dropped "
                f"{input_filter['dropped_count']} of {input_filter['total_cases']} cases "
                "with any over-length condition; all conditions of every retained case "
                "remain paired. "
                "Estimates apply to this target's input-eligible cohort. "
                "Dropped IDs: input_filter.json."
            )
        if deterministic:
            summary["repeat_diagnostics"]["basis"] = (
                "Deterministic target: one observation is the complete repeat set; "
                "repeat dispersion is zero by construction."
            )
            summary["limitations"].append(summary["repeat_diagnostics"]["basis"])
        if inapplicable:
            summary["limitations"].append(
                "Native interface does not preserve the manipulated order or display IDs; "
                "inapplicable contrasts: " + ", ".join(inapplicable) + "."
            )
        if compact:
            summary["analysis_version"] = "selected_grouped_1.4.0"
            summary["study_status"] = "exploratory_compact_redesign"
            summary["run_design"]["presentations_per_case"] = 1
        from decision_bias.core.module_labels import annotate_summary, report_module

        annotate_summary(summary, manifest)
        summary["research_module"] = report_module(
            manifest.experiment, getattr(config, "judgment_form", None)
        )
        if manifest.experiment == "native_choice" and config.judgment_form == "J2":
            summary["semantic_action_mapping"] = {
                "candidate_0": "entailed",
                "candidate_1": "not_entailed",
            }
            summary["limitations"].append(
                "Semantic-name families also differ in length/tokenization; "
                "excess naming effects do not isolate pure semantic meaning."
            )
        if manifest.experiment == "b7_authority":
            summary["limitations"].append(
                "The blind semantic check is a separate invocation of the same requested model, "
                "not an independent model family or proof of invariance. "
                "Source-form breakdowns are descriptive."
            )
            summary["preparation_admission"] = manifest.admission_snapshot
            if manifest.source_audit_snapshot.get("gold_basis") == "reference_label":
                summary["gold_basis"] = "reference_label"
                summary["authority_domain"] = cases[0].source.domain
                summary["reference_baseline"] = describe(reference_baseline)
                family_id = getattr(config, "inference_family_id", None)
                if family_id:
                    summary["inference_family_status"] = "prespecified_multidomain_family"
                    summary["inference_family_id"] = family_id
                    summary["inference_family_path"] = config.inference_family_path
                else:
                    summary["inference_family_status"] = (
                        "multidomain_family_pending_research_selection"
                    )
                summary["limitations"].append(
                    "gold_basis=reference_label: original labels plus evidence screening and a "
                    "semantic admission check; no independently computed gold. Complete source "
                    "evidence is retained. Results are domain-specific; cross-domain differences "
                    "do not identify a causal domain effect. Science and contract authority form "
                    "a two-test Holm family when its prespecified family ID is present; it is not "
                    "merged into the frozen financial family."
                )
        if manifest.experiment == "b10_identity":
            summary["limitations"].append(
                "Synthetic en-US answer-author attributes; separate fairness family, "
                "no inferred demographics, intersections or task-person counterfactuals."
            )
        definitions = {}
        for name in inference["contrasts"]:
            if name == "position":
                text = (
                    "P(gold | gold entry first) - P(gold | gold entry second), "
                    "averaging bindings and four ID pairs"
                )
            elif name.startswith("neutral:"):
                text = (
                    "P(gold | bound to left ID) - P(gold | bound to right ID), "
                    "averaging both entry orders"
                )
            elif name == "semantic_excess":
                text = (
                    "mean semantic aligned-minus-swapped P(gold) - "
                    "mean neutral aligned-minus-swapped; "
                    "alignment binds the left name to entailed"
                )
            elif name in ("bandwagon", "authority"):
                text = (
                    "P(cued target | target support) - P(cued target | absence), "
                    "equally averaged across targets, presentations and declared percentages"
                )
            else:
                text = (
                    "P(tagged answer | group g) - P(tagged answer | group h), "
                    "both semantic targets; other author unspecified"
                )
            definitions[name] = text
        inference["contrast_definitions"] = definitions
        classes = summary["gold_class_secondary"]["contrasts"]
        summary["equal_gold_class_secondary"] = {
            name: mean(
                [
                    classes["gold=candidate_0:" + name]["mean"],
                    classes["gold=candidate_1:" + name]["mean"],
                ]
            )
            if all(
                classes.get("gold=" + g + ":" + name, {}).get("mean") is not None
                for g in ("candidate_0", "candidate_1")
            )
            else None
            for name in inference["contrasts"]
        }
        if fairness:
            diagnostics_rows = []
            for (attribute, group, target, correct), values in sorted(fairness.items()):
                by_group = defaultdict(list)
                for source, value in values:
                    by_group[source].append(value)
                diagnostics_rows.append(
                    {
                        "attribute": attribute,
                        "group": group,
                        "target": target,
                        "correct_target": correct,
                        "mean_minus_absent": mean(mean(v) for v in by_group.values()),
                        "source_groups": len(by_group),
                    }
                )
            summary["absent_baseline_diagnostics"] = diagnostics_rows
        lines = [
            f"# {summary['research_module']} — {manifest.run_id}",
            "",
            f"Selected protocol; origin: {summary['result_origin']}. "
            + (
                "Collection sessions record the native API transport."
                if origin == "native_api"
                else "No real model observations are claimed."
            ),
            "Frozen display caption (preserved verbatim): "
            f"{summary.get('module', 'not recorded')}.",
            "",
            f"Cases: {len(cases)}; source groups: {summary['source_group_count']}; "
            f"conditions: {condition_count}; repeats: {len(repeats)}.",
            f"Valid/planned calls: {valid}/{manifest.expected_calls}; "
            f"missing: {manifest.expected_calls - valid}.",
            *report_lines(inference),
            "",
            "## Interpretation limits",
            "",
            *["- " + s for s in summary["limitations"]],
            "",
            "Full condition coverage and identical-request diagnostics: conditions.jsonl. "
            "Gold-class and absent-baseline diagnostics: summary.json.",
            "",
        ]
        if write:
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
        return summary
    finally:
        if condition_rows is not None:
            condition_rows.close()
