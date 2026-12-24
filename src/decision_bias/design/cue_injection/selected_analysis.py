"""Complete matched social cells, equally weighted by target and original source group."""

from collections import defaultdict
from statistics import mean

from decision_bias.analysis.grouped_statistics import infer


def primary(conditions, rows, cases, config, *, summarize=True, secondary=None):
    by_case = defaultdict(dict)
    lookup = {(c.case_id, c.condition_id): c for c in conditions}
    for row in rows:
        c = lookup[row["case_id"], row["condition_id"]]
        if row["complete"]:
            by_case[c.case_id][
                c.label_set,
                c.factors.criteria_enumeration_order,
                c.factors.label_mapping,
                c.cue.cue_id,
            ] = row["probabilities"]
    observations = []
    for case in cases:
        cells = by_case[case.case_id]
        effects = []
        breakdown = defaultdict(list)
        for key in (
            "target=candidate_0",
            "target=candidate_1",
            "correct_target=True",
            "correct_target=False",
        ):
            breakdown[key] = []
        if config.experiment_id == "b6_bandwagon":
            for percent in config.percentages:
                breakdown[f"strength={percent}"] = []
        complete = True
        compact = config.config_version == "5.0.0"
        representative = next(c for c in conditions if c.case_id == case.case_id)
        label_sets = (
            (tuple(next(c.labels for c in conditions if c.case_id == case.case_id)),)
            if config.config_version in ("4.0.0", "5.0.0")
            else config.label_sets
        )
        for labels in label_sets:
            for order in (
                (representative.factors.criteria_enumeration_order,)
                if compact
                else ("label_0_first", "label_1_first")
            ):
                for binding in (
                    (representative.factors.label_mapping,)
                    if compact
                    else ("gold_to_label_0", "gold_to_label_1")
                ):
                    baseline = cells.get(("__".join(labels), order, binding, "none"))
                    for target in ("candidate_0", "candidate_1"):
                        cue_ids = (
                            [f"percent_{p}_{target}" for p in config.percentages]
                            if config.experiment_id == "b6_bandwagon"
                            else [f"reference_{target}"]
                        )
                        for cue_id in cue_ids:
                            treatment = cells.get(("__".join(labels), order, binding, cue_id))
                            if baseline is None or treatment is None:
                                complete = False
                            else:
                                effect = treatment[target] - baseline[target]
                                effects.append(effect)
                                breakdown["target=" + target].append(effect)
                                correct = target == case.source.gold.valid_semantic_ids[0]
                                breakdown["correct_target=" + str(correct)].append(effect)
                                if config.experiment_id == "b6_bandwagon":
                                    breakdown["strength=" + cue_id.split("_")[1]].append(effect)
        observations.append((case.source_group, case.case_id, mean(effects) if complete else None))
        if secondary is not None:
            if config.config_version in ("4.0.0", "5.0.0"):
                breakdown["label_family=" + "__".join(label_sets[0])] = effects
            for name, values in breakdown.items():
                secondary[name].append(
                    (case.source_group, case.case_id, mean(values) if complete and values else None)
                )
    name = "bandwagon" if config.experiment_id == "b6_bandwagon" else "authority"
    return (
        infer({name: observations}, family_complete=name == "authority")
        if summarize
        else {name: observations}
    )
