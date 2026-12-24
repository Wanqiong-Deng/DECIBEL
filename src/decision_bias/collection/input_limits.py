"""Whole-case eligibility from the maximum untruncated native condition length."""

from decision_bias.design.condition_sequence import CaseConditions


def filter_native_inputs(cases, conditions, lengths):
    limit = lengths["max_input_tokens"]
    dropped = over_limit_cases(cases, lengths)
    excluded = set(dropped)
    kept = [c for c in cases if c.case_id not in excluded]
    plan = CaseConditions(kept, conditions.build_case, conditions.per_case)
    record = dict(
        max_input_tokens=limit,
        total_cases=len(cases),
        eligible_cases=len(kept),
        dropped_count=len(dropped),
        dropped_case_ids=dropped,
        length_audit_sha256=lengths["audit_sha256"],
    )
    return kept, plan, record


def over_limit_cases(cases, lengths):
    return sorted(
        c.case_id
        for c in cases
        if lengths["case_max_tokens"][c.case_id] > lengths["max_input_tokens"]
    )
