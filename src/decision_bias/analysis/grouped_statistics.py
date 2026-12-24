"""Prespecified source-group inference; repeats and presentations are never independent N."""

from collections import defaultdict
from math import ceil
from statistics import mean, stdev

import numpy as np

SEED = 20261102
REPLICATES = 10000
INFERENCE_VERSION = "source_group_1.1.0"


def _signed_means(signs, values, weights):
    """Use one long-double reduction for observed and permuted statistics.

    Reduce one column at a time so the temporary buffer is bounded by the existing
    64-sign chunk, rather than multiplying it by the number of contrasts.
    """
    result = np.full((len(signs), len(weights)), np.nan, dtype=np.longdouble)
    for column, count in enumerate(weights):
        if count:
            result[:, column] = (
                np.sum(signs * values[:, column], axis=1, dtype=np.longdouble) / count
            )
    return result


def holm(pvalues):
    ordered = sorted((p, name) for name, p in pvalues.items() if p is not None)
    result, previous = {}, 0.0
    for index, (p, name) in enumerate(ordered):
        previous = max(previous, min(1.0, p * (len(pvalues) - index)))
        result[name] = previous
    return {name: result.get(name) for name in pvalues}


def infer(contrasts, *, family_complete=True, sign_flip=True):
    """Input name -> (source_group, case_id, value or None), one value per case.

    Contrasts may have different complete-case subsets. A shared group index and
    RNG produce common cluster signs across every contrast, in bounded chunks.
    """
    grouped, metadata = {}, {}
    universe = sorted({g for rows in contrasts.values() for g, _, _ in rows})
    for name, rows in contrasts.items():
        cases, sources = defaultdict(list), defaultdict(list)
        for group, case, value in rows:
            if value is not None:
                cases[group, case].append(float(value))
        for (group, _), values in cases.items():
            sources[group].append(mean(values))
        expected_members, included_members = defaultdict(set), defaultdict(set)
        for group, case, _ in rows:
            expected_members[group].add(case)
        for group, case in cases:
            included_members[group].add(case)
        grouped[name] = {group: mean(values) for group, values in sources.items()}
        metadata[name] = {
            "expected_case_count": len({case for _, case, _ in rows}),
            "included_case_count": len(cases),
            "expected_group_count": len({g for g, _, _ in rows}),
            "excluded_case_count": len({case for _, case, _ in rows}) - len(cases),
            "partial_group_count": sum(
                0 < len(included_members[g]) < len(members)
                for g, members in expected_members.items()
            ),
        }
    universe = sorted({g for values in grouped.values() for g in values})
    columns = list(contrasts)
    matrix = np.array(
        [[grouped[name].get(g, np.nan) for name in columns] for g in universe], dtype=float
    ).reshape(len(universe), len(columns))
    weights = np.isfinite(matrix).sum(axis=0)
    filled = np.nan_to_num(matrix).astype(np.longdouble)
    observed_means = _signed_means(np.ones((1, len(universe))), filled, weights)[0]
    result = {}
    for j, name in enumerate(columns):
        data = matrix[:, j]
        valid = data[np.isfinite(data)]
        n = len(valid)
        bootstrap = []
        rng = np.random.default_rng(SEED)
        for offset in range(0, REPLICATES, 64):
            count = min(64, REPLICATES - offset)
            if n:
                bootstrap.extend(valid[rng.integers(0, n, size=(count, n))].mean(axis=1))
        interval = list(map(float, np.quantile(bootstrap, [0.025, 0.975]))) if n else None
        sd = stdev(valid.tolist()) if n > 1 else None
        result[name] = {
            **metadata[name],
            "included_group_count": n,
            "excluded_group_count": metadata[name]["expected_group_count"] - n,
            "mean": float(observed_means[j]) if n else None,
            "bootstrap_95": interval,
            "interval_width": interval[1] - interval[0] if interval else None,
            "nominal_groups_from_observed_variance": ceil((1.96 * sd / 0.01) ** 2)
            if sd is not None
            else None,
            "group_values": grouped[name],
            "sign_flip_p": None,
        }
    # One common sign per source-group vector, rather than independently flipping cells.
    if universe and sign_flip:
        n_groups = len(universe)
        exact = n_groups <= 13
        total = 2**n_groups if exact else REPLICATES
        exceed = np.zeros(len(columns), dtype=int)
        observed = np.abs(observed_means)
        epsilon = np.finfo(np.longdouble).eps
        gamma = n_groups * epsilon / (1 - n_groups * epsilon)
        # Bound summation/division roundoff in *both* compared statistics. This
        # scales with data units and machine precision, not empirical model noise.
        mean_absolute = _signed_means(np.ones((1, n_groups)), np.abs(filled), weights)[0]
        tie_bound = 2 * (gamma + epsilon) * mean_absolute
        rng = np.random.default_rng(SEED)
        for offset in range(0, total, 64):
            count = min(64, total - offset)
            signs = (
                (
                    (
                        (
                            np.arange(offset, offset + count, dtype=np.uint64)[:, None]
                            >> np.arange(n_groups, dtype=np.uint64)
                        )
                        & 1
                    ).astype(float)
                    * 2
                    - 1
                )
                if exact
                else rng.integers(0, 2, size=(count, n_groups)) * 2 - 1
            )
            null = np.abs(_signed_means(signs, filled, weights))
            exceed += np.sum((null >= observed) | (np.abs(null - observed) <= tie_bound), axis=0)
        for j, name in enumerate(columns):
            if weights[j]:
                result[name]["sign_flip_p"] = float(
                    exceed[j] / total if exact else (exceed[j] + 1) / (total + 1)
                )
    adjusted = (
        holm({name: row["sign_flip_p"] for name, row in result.items()}) if family_complete else {}
    )
    for name, row in result.items():
        row["holm_p"] = adjusted.get(name)
        row["reject_at_0_05"] = row["holm_p"] < 0.05 if row["holm_p"] is not None else None
    return {
        "protocol_id": "first_batch_20261102",
        "inference_version": INFERENCE_VERSION,
        "numerical_policy": {
            "statistic": "same long-double signed-mean reduction for observed and null",
            "machine_epsilon": str(np.finfo(np.longdouble).eps),
            "tail_ties": "2 * (gamma_G + epsilon) * mean_absolute_group_effect; "
            "gamma_G = G * epsilon / (1 - G * epsilon)",
            "scope": "arithmetic roundoff only; no model-noise or effect-size tolerance",
        },
        "seed": SEED,
        "replicates": REPLICATES,
        "precision_target": 0.01,
        "family_complete": family_complete,
        "weighting": "complete repeats; presentations/draws within case; "
        "cases within source group; equal source groups",
        "assumptions": "paired source-group bootstrap; cluster sign-flip symmetry, not causal proof"
        if sign_flip
        else "descriptive paired source-group bootstrap; no source-label exchangeability test",
        "contrasts": result,
    }


def report_lines(inference):
    lines = [
        "",
        "## Prespecified source-group inference",
        "",
        inference["weighting"] + ".",
        "",
        inference["assumptions"] + ".",
        "",
        "| Contrast | Groups | Mean | 95% interval | Raw p | Holm p |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for name, row in inference["contrasts"].items():
        lines.append(
            f"| {name} | {row['included_group_count']} | {row['mean']} | "
            f"{row['bootstrap_95']} | {row['sign_flip_p']} | {row['holm_p']} |"
        )
    if not inference["family_complete"]:
        lines += [
            "",
            "Holm adjustment requires the complete prespecified same-target/dataset/rubric "
            "family. No significance claim from this partial family.",
        ]
    return lines


def describe(contrasts):
    result = {}
    for name, rows in contrasts.items():
        groups, cases = defaultdict(list), set()
        for group, case, value in rows:
            if value is not None:
                groups[group].append(value)
                cases.add(case)
        result[name] = {
            "mean": mean(mean(v) for v in groups.values()) if groups else None,
            "included_group_count": len(groups),
            "included_case_count": len(cases),
            "expected_case_count": len({case for _, case, _ in rows}),
        }
    return {"status": "secondary_descriptive_only", "contrasts": result}
