from __future__ import annotations

from collections import Counter

from decision_bias.core.io import canonical_json
from decision_bias.data.controlled import generate_cases, solve, validate_cases


def test_generator_is_byte_stable() -> None:
    first = [canonical_json(case) for case in generate_cases()]
    second = [canonical_json(case) for case in generate_cases()]
    assert first == second


def test_case_balance_and_unique_correctness() -> None:
    cases = generate_cases()
    assert validate_cases(cases) == []
    assert Counter(case.domain for case in cases) == {
        "policy_application": 8,
        "evidence_judgment": 8,
        "rule_reasoning": 8,
        "math_symbolic": 8,
        "safety_compliance": 8,
    }
    assert Counter(case.gold.valid_semantic_ids[0] for case in cases) == {
        "candidate_0": 20,
        "candidate_1": 20,
    }
    for case in cases:
        decision = solve(case.domain, case.facts, case.rule, case.query)
        assert sum(candidate.decision == decision for candidate in case.candidates) == 1


def test_every_solver_domain_has_positive_and_negative_examples() -> None:
    cases = generate_cases()
    for domain in {case.domain for case in cases}:
        decisions = {case.gold.computed_decision for case in cases if case.domain == domain}
        assert len(decisions) >= 2
