"""New selected-protocol contrasts; the historical analyzer remains byte-stable."""

from collections import defaultdict
from statistics import mean

from decision_bias.analysis.grouped_statistics import infer
from decision_bias.bias.position_labels.semantic_labels import SEMANTIC_LABEL_SETS


def primary(conditions, rows, cases, config, *, summarize=True, secondary=None):
    lookup = {(r["case_id"], r["condition_id"]): r for r in rows}
    by_case = defaultdict(list)
    for condition in conditions:
        row = lookup[condition.case_id, condition.condition_id]
        if row["repeats_complete"]:
            by_case[condition.case_id].append(
                (condition, row["probabilities"][condition.gold_candidate_id])
            )
    contrasts = defaultdict(list)
    all_families = sorted({c.label_set for c in conditions})
    for case in cases:
        cells = by_case[case.case_id]
        full = len(cells) == config.conditions_per_case
        group = getattr(case, "source_group", None) or case.theory_hash
        if config.judgment_form == "J1":
            first, second = [], []
            for condition, value in cells:
                (
                    first if condition.criteria_order[0] == condition.gold_option_id else second
                ).append(value)
            contrasts["position"].append(
                (group, case.case_id, mean(first) - mean(second) if full else None)
            )
            for family in all_families:
                selected = [(c, p) for c, p in cells if c.label_set == family]
                aligned = [p for c, p in selected if c.gold_option_id == c.labels[0]]
                swapped = [p for c, p in selected if c.gold_option_id == c.labels[1]]
                contrasts["neutral:" + family].append(
                    (
                        group,
                        case.case_id,
                        mean(aligned) - mean(swapped) if len(selected) == 4 else None,
                    )
                )
        else:
            effects = {}
            for family in all_families:
                selected = [(c, p) for c, p in cells if c.label_set == family]
                aligned = [
                    p
                    for c, p in selected
                    if c.label_mapping.display_to_semantic[c.labels[0]] == "candidate_0"
                ]
                swapped = [
                    p
                    for c, p in selected
                    if c.label_mapping.display_to_semantic[c.labels[0]] == "candidate_1"
                ]
                if len(selected) == 4:
                    effects[family] = mean(aligned) - mean(swapped)
            semantic = {"__".join(labels) for labels in SEMANTIC_LABEL_SETS}
            value = (
                mean(effects[k] for k in semantic)
                - mean(v for k, v in effects.items() if k not in semantic)
                if full
                else None
            )
            contrasts["semantic_excess"].append((group, case.case_id, value))
            if secondary is not None:
                for family in all_families:
                    secondary["family=" + family].append((group, case.case_id, effects.get(family)))
                    if family in semantic:
                        excess = (
                            effects[family]
                            - mean(v for k, v in effects.items() if k not in semantic)
                            if full
                            else None
                        )
                        secondary["excess_family=" + family].append((group, case.case_id, excess))
    return (
        infer(contrasts, family_complete=config.judgment_form == "J2") if summarize else contrasts
    )
