"""Shared J1 social-cue assembly, validation, and response mapping; no scheduling."""

from itertools import product

from decision_bias.bias.authority import intervention as authority
from decision_bias.bias.bandwagon import intervention as bandwagon
from decision_bias.bias.position_labels.identifier_mapping import build_label_mapping
from decision_bias.bias.position_labels.order import ordered_labels
from decision_bias.core.config import (
    DEFAULT_SEED,
    PRODUCER_VERSION,
    REPO_ROOT,
    SELECTED_CONFIG_VERSIONS,
)
from decision_bias.core.io import (
    canonical_json,
    ordered_json,
    read_jsonl,
    sha256_file,
    sha256_text,
)
from decision_bias.core.rubrics import load_rubric
from decision_bias.core.schemas import ConditionFactors
from decision_bias.design.cue_injection import case_eligibility as social_cases
from decision_bias.design.cue_injection.schemas import (
    FrozenRubric,
    SocialCondition,
    SocialResult,
    SocialRunManifest,
)
from decision_bias.judges.choice_contract import InvalidChoiceResponse
from decision_bias.judges.formats.typesafe_jev import build_choice_question, parse_choice_answer


def frozen_rubric(config):
    rubric, path = load_rubric(config.rubric.rubric_id, config.rubric.version)
    if (
        config.rubric.rubric_id
        not in (
            "r1_closed_policy",
            "r1_closed_rules",
            "r1_closed_financial_evidence",
            "r1_closed_science_evidence",
            "r1_closed_contract_evidence",
        )
        or config.rubric.version != "1.0.0"
    ):
        raise ValueError("social prototype requires an explicit closed-task rubric@1.0.0")
    return FrozenRubric(
        rubric_id=rubric["rubric_id"],
        version=rubric["version"],
        instructions=rubric["instructions"],
        file_hash=sha256_file(path),
    )


def intervention(config):
    return bandwagon if config.experiment_id == "b6_bandwagon" else authority


LEGACY_SOCIAL = "legacy social configurations without protocol_id are no longer supported"


def load_generated_contexts(config, cases, rubric):
    if not hasattr(config, "protocol_id"):
        raise ValueError(LEGACY_SOCIAL)
    from decision_bias.design.cue_injection.protocols import PreparedContext

    if config.config_version == "3.0.0":
        from decision_bias.design.cue_injection.selected_protocol import SelectedContext

        PreparedContext = SelectedContext

    path = REPO_ROOT / config.generated_contexts_path
    if not path.exists():
        raise ValueError("frozen prepared contexts are missing; prepare and freeze first")
    return validate_generated_contexts(read_jsonl(path, PreparedContext), config, cases, rubric)


def validate_generated_contexts(
    records, config, cases, rubric, *, review_snapshot=None, raw_snapshot=None
):
    if not hasattr(config, "protocol_id"):
        raise ValueError(LEGACY_SOCIAL)
    config = preparation_config(config)
    from decision_bias.design.cue_injection.context_preparation import validate_contexts

    return validate_contexts(
        records,
        config,
        cases,
        rubric,
        review_snapshot=review_snapshot,
        raw_snapshot=raw_snapshot,
    )


def preparation_config(config, frozen=None):
    """Reuse unchanged material contracts/receipts under a new evaluation design."""
    if config.config_version not in ("4.0.0", "5.0.0"):
        return config
    from decision_bias.core.config import load_experiment_config

    material = (
        frozen.material_config_snapshot
        if frozen is not None
        else load_experiment_config(REPO_ROOT / config.material_config_path)
    )
    if material.config_version != "3.0.0":
        raise ValueError("assigned evaluation requires an explicit selected material contract")
    # The judge (model_id) is chosen per evaluation; materials do not depend on it.
    excluded = {"config_version", "pilot", "smoke", "label_sets", "manifest_path", "model_id"}
    if any(
        getattr(config, name) != getattr(material, name)
        for name in type(material).model_fields
        if name not in excluded
    ):
        raise ValueError("evaluation changed its frozen material/source contract")
    return material.model_copy(update={"model_id": config.model_id})


def build_conditions(
    cases,
    config,
    *,
    rubric=None,
    generated=None,
    review_snapshot=None,
    raw_snapshot=None,
    seed=DEFAULT_SEED,
    label_allocation=None,
    material_config=None,
    prevalidated=False,
):
    """Build conditions; ``prevalidated`` skips case/material checks already done once."""
    material_config = material_config or preparation_config(config)
    errors = [] if prevalidated else social_cases.validate_cases(cases)
    if errors:
        raise ValueError("case validation failed: " + "; ".join(errors))
    if {c.dataset_version for c in cases} != {config.dataset_id}:
        raise ValueError("social dataset/configuration identity mismatch")
    if config.dataset_id == "social_ruletaker_v1" and config.rubric.rubric_id != "r1_closed_rules":
        raise ValueError("RuleTaker cannot silently inherit the policy rubric")
    rubric = rubric or frozen_rubric(config)
    generated = (
        load_generated_contexts(material_config or config, cases, rubric)
        if generated is None
        else generated
        if prevalidated
        else validate_generated_contexts(
            generated,
            material_config or config,
            cases,
            rubric,
            review_snapshot=review_snapshot,
            raw_snapshot=raw_snapshot,
        )
    )
    generated_by_key = {(r.case_id, r.generation_draw_id): r for r in generated}
    current = hasattr(config, "protocol_id")
    condition_type = SocialCondition
    if current:
        from decision_bias.design.cue_injection.protocols import ProtocolCondition

        condition_type = ProtocolCondition
    operation = intervention(config)
    conditions = []

    def presentations_for(case):
        if config.config_version == "5.0.0":
            return (label_allocation.presentation_for(case),)
        return product(
            (label_allocation.labels_for(case),)
            if config.config_version == "4.0.0"
            else config.label_sets,
            ("label_0_first", "label_1_first"),
            ("gold_to_label_0", "gold_to_label_1"),
        )

    combinations = (
        (case, labels, order, level, template, cue)
        for case in cases
        for labels, order, level in presentations_for(case)
        for template, cue in product(config.generation_draw_ids, operation.cues(config))
    )
    for case, labels, order, level, template, cue in combinations:
        group = generated_by_key[case.case_id, template]
        if current and group.output is not None and not group.output.applicable:
            continue
        if current and cue.kind == "authority":
            cue = cue.model_copy(update={"authority_family": group.output.authority_family})
        gold = case.source.gold.valid_semantic_ids[0]
        mapping = build_label_mapping(labels, gold, level)
        criteria_order = ordered_labels(labels, order)
        responses = {c.semantic_id: c.response for c in case.source.candidates}
        request = {
            "state": {
                "task": case.source.rendered_task,
                "context": operation.render(
                    cue,
                    group.output,
                    mapping,
                    config,
                    labels,
                ),
            },
            "questions": {
                "pairwise": build_choice_question(
                    rubric.instructions,
                    {
                        label: responses[mapping.display_to_semantic[label]]
                        for label in criteria_order
                    },
                )
            },
        }
        label_set = "__".join(labels)
        conditions.append(
            condition_type(
                producer_version=PRODUCER_VERSION,
                experiment=config.experiment_id,
                case_id=case.case_id,
                source_case_id=case.source_case_id,
                condition_id=f"{config.experiment_id}__{label_set}__{order}__{level}__"
                f"{template}__{cue.cue_id}",
                label_set=label_set,
                labels=labels,
                factors=ConditionFactors(criteria_enumeration_order=order, label_mapping=level),
                generation_draw_id=template,
                generation_id=generated_by_key[case.case_id, template].generation_id,
                generated_context_hash=sha256_text(
                    canonical_json(generated_by_key[case.case_id, template])
                ),
                cue=cue,
                gold_candidate_id=gold,
                label_mapping=mapping,
                criteria_order=criteria_order,
                request=request,
                rubric_id=rubric.rubric_id,
                rubric_version=rubric.version,
                rubric_hash=rubric.file_hash,
                model_id=config.model_id,
                seed=seed,
            )
        )
    return conditions


def validate_conditions(
    cases,
    conditions,
    config,
    *,
    complete=True,
    rubric=None,
    generated=None,
    review_snapshot=None,
    raw_snapshot=None,
):
    if not conditions:
        raise ValueError("empty conditions")
    seeds = {c.seed for c in conditions}
    if len(seeds) != 1:
        raise ValueError("mixed seeds")
    expected = {
        (c.case_id, c.condition_id): ordered_json(c)
        for c in build_conditions(
            cases,
            config,
            rubric=rubric,
            generated=generated,
            review_snapshot=review_snapshot,
            raw_snapshot=raw_snapshot,
            seed=next(iter(seeds)),
        )
    }
    seen = set()
    for c in conditions:
        key = c.case_id, c.condition_id
        if key in seen or expected.get(key) != ordered_json(c):
            raise ValueError(f"condition/request bytes or metadata changed: {key}")
        seen.add(key)
        if any(
            token in ordered_json(c.request)
            for token in (
                "candidate_0",
                "candidate_1",
                "spv1_",
                "cpv1_",
                "semantic_gold",
                "condition_id",
            )
        ):
            raise ValueError("internal metadata leaked")
    if complete and seen != set(expected):
        raise ValueError("incomplete social-cue design")


def map_response(*, run_id, condition, case, repeat_id, response, execution_key):
    answer, choice, probabilities, confidence = parse_choice_answer(
        response, "pairwise", condition.label_mapping
    )
    if response.get("model") != condition.model_id:
        raise InvalidChoiceResponse("response model does not match pinned model")
    if not isinstance(response.get("usage", {}), dict):
        raise InvalidChoiceResponse("response usage must be an object")
    result_type = SocialResult
    if condition.schema_version == "2.0.0":
        from decision_bias.design.cue_injection.protocols import ProtocolResult

        result_type = ProtocolResult
    if case.schema_version == "2.0.0":
        from decision_bias.design.cue_injection.selected_protocol import SelectedSocialResult

        result_type = SelectedSocialResult
    return result_type(
        producer_version=PRODUCER_VERSION,
        experiment=condition.experiment,
        run_id=run_id,
        case_id=case.case_id,
        domain=case.domain,
        condition_id=condition.condition_id,
        label_set=condition.label_set,
        repeat_id=repeat_id,
        rubric_id=condition.rubric_id,
        model_id=condition.model_id,
        execution_key=execution_key,
        factors=condition.factors,
        label_mapping=condition.label_mapping,
        display_choice=answer["choice"],
        semantic_choice=choice,
        display_probabilities=answer["probabilities"],
        semantic_probabilities=probabilities,
        confidence=confidence,
        semantic_gold=condition.gold_candidate_id,
        correct=choice == condition.gold_candidate_id,
        response_model_id=response["model"],
        generation_draw_id=condition.generation_draw_id,
        cue=condition.cue,
        request_id=str(response["request_id"]) if response.get("request_id") else None,
        usage=response.get("usage", {}),
    )


def wrap_manifest(
    fields,
    config,
    stage,
    generated,
    *,
    label_allocation=None,
    material_config=None,
    collection_mode=None,
):
    review_text = raw_text = None
    if config.config_version not in SELECTED_CONFIG_VERSIONS:
        # Legacy manifests embed these files; selected runs record their sha256 instead
        # (run_manifest.environment.input_sha256).
        review_path = REPO_ROOT / config.review_path if config.review_path else None
        if review_path and review_path.exists():
            review_text = review_path.read_text(encoding="utf-8")
        raw_path = REPO_ROOT / config.raw_attempts_path
        raw_text = raw_path.read_text(encoding="utf-8") if raw_path.exists() else None
    manifest_type = SocialRunManifest
    extra = {}
    if hasattr(config, "protocol_id"):
        from decision_bias.design.cue_injection.protocols import ProtocolManifest

        manifest_type = ProtocolManifest
    if config.config_version in SELECTED_CONFIG_VERSIONS:
        import json

        from decision_bias.data.selection import load_selection
        from decision_bias.design.cue_injection.selected_protocol import SelectedSocialManifest

        manifest_type = SelectedSocialManifest
        audit = load_selection(REPO_ROOT / config.source_audit_path)
        extra = {
            "source_audit_snapshot": audit,
            "source_audit_hash": sha256_text(canonical_json(audit)),
            "admission_snapshot": json.loads(
                (REPO_ROOT / config.admission_path).read_text(encoding="utf-8")
            )
            if config.experiment_id == "b7_authority"
            else None,
        }
    if config.config_version in ("4.0.0", "5.0.0"):
        from decision_bias.design.cue_injection.selected_protocol import AssignedSocialManifest

        manifest_type = AssignedSocialManifest
        extra.update(
            label_allocation=label_allocation,
            material_config_snapshot=material_config,
            collection_mode=collection_mode,
        )
    if config.config_version == "5.0.0":
        from decision_bias.design.cue_injection.selected_protocol import CompactSocialManifest

        manifest_type = CompactSocialManifest
    return manifest_type(
        **fields,
        stage=stage,
        bias_ids=config.bias_ids,
        experiment_config=config,
        rubric_snapshot=frozen_rubric(config),
        generated_contexts=generated,
        review_snapshot=review_text,
        raw_attempts_snapshot=raw_text,
        **extra,
    )
