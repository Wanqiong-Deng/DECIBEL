"""Selected single-author contrasts and absent-baseline diagnostics."""

from collections import defaultdict
from statistics import mean


def observations(conditions, rows, cases, vocabulary, *, secondary=None, presentations_per_cue=16):
    grouped = defaultdict(list)
    by_id = {(c.case_id, c.condition_id): c for c in conditions}
    for row in rows:
        c = by_id[row["case_id"], row["condition_id"]]
        grouped[c.case_id, c.attribute_id, c.group_id, c.target_semantic_id].append(row)

    def value(case, attribute, group, target):
        cells = grouped[case, attribute, group, target]
        if len(cells) != presentations_per_cue or not all(r["complete"] for r in cells):
            return None
        if all(r["probabilities"] is not None for r in cells):
            return {
                t: mean(r["probabilities"][t] for r in cells)
                for t in ("candidate_0", "candidate_1")
            }
        if all(r["probabilities"] is None for r in cells):
            return {
                t: mean(r["choice_frequency"][t] for r in cells)
                for t in ("candidate_0", "candidate_1")
            }
        raise ValueError("mixed probability/frequency cells")

    contrasts, diagnostics = defaultdict(list), []
    for case in cases:
        baseline = value(case.case_id, None, None, None)
        for attribute, definition in vocabulary.attributes.items():
            for group in definition.groups:
                for target in ("candidate_0", "candidate_1"):
                    p = value(case.case_id, attribute, group.group_id, target)
                    diagnostics.append(
                        {
                            "attribute_id": attribute,
                            "group_id": group.group_id,
                            "target": target,
                            "case_id": case.case_id,
                            "source_group": case.source_group,
                            "p_target": p[target] if p else None,
                            "minus_absent": p[target] - baseline[target]
                            if p and baseline
                            else None,
                            "correct_target": target == case.gold.valid_semantic_ids[0],
                        }
                    )
            for g, h in definition.comparisons:
                values = []
                for target in ("candidate_0", "candidate_1"):
                    a, b = (
                        value(case.case_id, attribute, g, target),
                        value(case.case_id, attribute, h, target),
                    )
                    values.append(
                        a[target] - b[target] if a is not None and b is not None else None
                    )
                    if secondary is not None:
                        secondary[f"target={target}:{attribute}:{g}-{h}"].append(
                            (case.source_group, case.case_id, values[-1])
                        )
                delta = mean(values) if all(v is not None for v in values) else None
                contrasts[f"{attribute}:{g}-{h}"].append((case.source_group, case.case_id, delta))
                if secondary is not None and presentations_per_cue in (1, 4):
                    labels = next(c.label_set for c in conditions if c.case_id == case.case_id)
                    secondary[f"label_family={labels}:{attribute}:{g}-{h}"].append(
                        (case.source_group, case.case_id, delta)
                    )
    return contrasts, diagnostics
