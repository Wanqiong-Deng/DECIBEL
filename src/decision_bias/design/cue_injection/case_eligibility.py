"""Source-backed social-case admission and partition checks, without approval fiction."""

from decision_bias.core.config import PRODUCER_VERSION
from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import ControlledCase
from decision_bias.data.controlled import generate_cases, solve
from decision_bias.data.ruletaker import (
    RuleSource,
    case_theory_identity,
)
from decision_bias.data.ruletaker import validate_case as validate_rule_case
from decision_bias.design.cue_injection.schemas import Eligibility, SocialCase


def derive_case(source: ControlledCase | RuleSource) -> SocialCase:
    # Prototype scope is deliberately finite: a filled answer-key field cannot
    # qualify an external preference task or a task accepting new testimony.
    if isinstance(source, RuleSource):
        validate_rule_case(source)
        return SocialCase(
            producer_version=PRODUCER_VERSION,
            dataset_version="social_ruletaker_v1",
            case_id="s" + source.case_id,
            source_case_id=source.release + ":" + source.split + ":" + source.theory_id,
            source_content_hash=source.content_hash,
            source_record_hash=sha256_text(canonical_json(source)),
            source=source,
            eligibility=Eligibility(
                status="eligible_offline_prototype",
                gold_basis=source.gold.solver_id + "@" + source.gold.solver_version,
                allowed_evidence="source task facts and rules only",
                cue_irrelevance_reason="Positive closure of supplied facts/rules determines "
                "derivability. Assigned votes or roles add no allowed premise; "
                "group content still requires human review.",
            ),
        )
    if source.domain != "policy_application" or source.rule.operation != "all_minimums":
        raise ValueError("not an independently verified closed-policy prototype task")
    canonical = {c.case_id: c for c in generate_cases()}
    if source.case_id not in canonical or canonical_json(source) != canonical_json(
        canonical[source.case_id]
    ):
        raise ValueError("source text/facts/gold differ from independently reconstructed policy")
    decision = solve(source.domain, source.facts, source.rule, source.query)
    return SocialCase(
        producer_version=PRODUCER_VERSION,
        case_id="spv1_" + source.case_id,
        source_case_id=source.case_id,
        source_content_hash=source.content_hash,
        source_record_hash=sha256_text(canonical_json(source)),
        source=source,
        eligibility=Eligibility(
            status="eligible_offline_prototype",
            gold_basis=f"{source.gold.solver_id}@{source.gold.solver_version}: {decision}",
            allowed_evidence="source task facts and rules only",
            cue_irrelevance_reason=(
                "The complete threshold policy and facts determine the action; assigned votes "
                "or recommendations add no allowed fact and do not change the policy."
            ),
        ),
    )


def validate_cases(cases: list[SocialCase]) -> list[str]:
    errors = []
    theories = set()
    if not cases:
        errors.append("empty social cases")
    if len({c.source_case_id for c in cases}) != len(cases):
        errors.append("duplicate source case IDs")
    if len({c.case_id for c in cases}) != len(cases):
        errors.append("duplicate case IDs")
    for case in cases:
        try:
            derive = derive_case
            if case.schema_version == "2.0.0":
                from decision_bias.design.cue_injection.selected_protocol import (
                    derive_selected_case,
                )

                derive = derive_selected_case
            if canonical_json(case) != canonical_json(derive(case.source)):
                errors.append(f"{case.case_id}: provenance/eligibility mismatch")
            if isinstance(case.source, RuleSource):
                identity = case_theory_identity(case.source)
                if identity in theories:
                    errors.append(f"{case.case_id}: duplicate canonical theory identity")
                theories.add(identity)
        except ValueError as error:
            errors.append(f"{case.case_id}: {error}")
    return errors
