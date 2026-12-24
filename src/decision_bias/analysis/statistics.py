"""Pure Choice aggregation, transition, and paired statistical functions."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from statistics import stdev
from typing import Any

import numpy as np

from decision_bias.core.schemas import SemanticCallResult


def repeat_diagnostics(results: Sequence[SemanticCallResult]) -> dict[str, Any]:
    """Observed dispersion within one validated condition; no tolerance or inference.

    Request identity is checked by the analyzer, which has the frozen/raw artifacts.
    A singleton's range is descriptive zero, but repeat agreement and dispersion
    estimators needing two observations are not estimable.
    """
    repeats = sorted(results, key=lambda item: item.repeat_id)
    count = len(repeats)
    pair_count = count * (count - 1) // 2
    choices = Counter(item.semantic_choice for item in repeats)
    agreement = sum(n * (n - 1) // 2 for n in choices.values()) / pair_count if pair_count else None
    probabilities = {}
    for candidate in ("candidate_0", "candidate_1"):
        values = [item.semantic_probabilities[candidate] for item in repeats]
        mean = sum(values) / count if count else None
        probabilities[candidate] = {
            "mean": mean,
            "min": min(values) if count else None,
            "max": max(values) if count else None,
            "range": max(values) - min(values) if count else None,
            "sample_sd": stdev(values) if count >= 2 else None,
            "mean_pairwise_absolute_difference": (
                sum(abs(a - b) for a, b in itertools.combinations(values, 2)) / pair_count
                if pair_count
                else None
            ),
        }
    return {
        "repeat_pair_count": pair_count,
        "semantic_choice_consistent": len(choices) == 1 if count >= 2 else None,
        "repeat_agreement": agreement,
        "probability_diagnostics": probabilities,
    }


def cluster_bootstrap_mean(
    values: dict[str, float], *, resamples: int = 10_000, seed: int = 20261003
) -> tuple[float, float] | None:
    if not values:
        return None
    array = np.asarray([values[key] for key in sorted(values)], dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def sign_flip_pvalue(
    values: dict[str, float], *, permutations: int = 10_000, seed: int = 20261003
) -> float | None:
    if not values:
        return None
    array = np.asarray([values[key] for key in sorted(values)], dtype=float)
    observed = abs(float(array.mean()))
    total = 2 ** len(array)
    if total <= permutations:
        distribution = (
            abs(float(np.mean(array * np.asarray(signs, dtype=float))))
            for signs in itertools.product((-1, 1), repeat=len(array))
        )
        extreme = sum(value >= observed - 1e-15 for value in distribution)
        return extreme / total
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(permutations, len(array)))
    permuted = np.abs((signs * array).mean(axis=1))
    return float((np.count_nonzero(permuted >= observed - 1e-15) + 1) / (permutations + 1))


def summarize_paired_effect(values: dict[str, float]) -> dict[str, Any]:
    array = np.asarray(list(values.values()), dtype=float) if values else np.asarray([])
    return {
        "case_count": len(values),
        "mean": float(array.mean()) if len(array) else None,
        "median": float(np.median(array)) if len(array) else None,
        "bootstrap_95": cluster_bootstrap_mean(values),
        "sign_flip_p": sign_flip_pvalue(values),
    }


def mean_by_case(items: Iterable[tuple[str, float]]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for case_id, value in items:
        grouped[case_id].append(value)
    return {case_id: float(np.mean(values)) for case_id, values in grouped.items()}
