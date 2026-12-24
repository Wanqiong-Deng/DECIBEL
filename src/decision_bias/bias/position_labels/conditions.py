"""The B1 criteria-order x B2 label-mapping native Choice experiment."""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import Any

from decision_bias.analysis.statistics import mean_by_case, summarize_paired_effect
from decision_bias.bias.position_labels.identifier_mapping import (
    LABEL_MAPPING_LEVELS,
    OPAQUE_LABEL_SETS,
    build_label_mapping,
)
from decision_bias.bias.position_labels.order import (
    CRITERIA_ENUMERATION_ORDERS,
    ordered_labels,
)
from decision_bias.core.config import PRODUCER_VERSION, RUBRIC_ID
from decision_bias.core.io import sha256_file
from decision_bias.core.rubrics import expand_loaded_choice_question, load_rubric
from decision_bias.core.schemas import (
    AggregatedChoice,
    ConditionFactors,
    ConditionManifest,
    ControlledCase,
    SemanticCallResult,
)
from decision_bias.judges.choice_contract import (
    ChoiceInput,
    DisplayCandidate,
    InvalidChoiceResponse,
)
from decision_bias.judges.formats.typesafe_jev import parse_choice_answer


def presentations(
    cases,
    seed: int,
    *,
    rubric_ref=None,
    label_sets=OPAQUE_LABEL_SETS,
    rubric_snapshot=None,
    presentation=None,
    model_id: str,
):
    """Local factor metadata plus neutral Choice; no provider request yet."""
    rubric_id, rubric_version = rubric_ref or (RUBRIC_ID, "3.0.0")
    if rubric_snapshot is None:
        rubric, path = load_rubric(rubric_id, rubric_version)
        file_hash = sha256_file(path)
    else:
        rubric, file_hash = rubric_snapshot
    for case in cases:
        responses = {item.semantic_id: item.response for item in case.candidates}
        gold = case.gold.valid_semantic_ids[0]
        combinations = (
            (presentation,)
            if presentation is not None
            else product(label_sets, CRITERIA_ENUMERATION_ORDERS, LABEL_MAPPING_LEVELS)
        )
        for labels, order, mapping_level in combinations:
            mapping = build_label_mapping(labels, gold, mapping_level)
            criteria_order = ordered_labels(labels, order)
            question, version, rubric_hash = expand_loaded_choice_question(
                rubric,
                file_hash,
                criteria_order,
                {label: responses[mapping.display_to_semantic[label]] for label in labels},
            )
            semantic = ChoiceInput(
                task=case.rendered_task,
                instructions=question["instructions"],
                candidates=tuple(
                    DisplayCandidate(display_id=k, response=v)
                    for k, v in question["criteria"].items()
                ),
            )
            label_set = "__".join(labels)
            factor_code = f"criteria__{order}__{mapping_level}"
            yield dict(
                producer_version=PRODUCER_VERSION,
                case_id=case.case_id,
                case_content_hash=case.content_hash,
                condition_id=f"native_choice__{label_set}__{factor_code}",
                label_set=label_set,
                labels=labels,
                factors=ConditionFactors(
                    criteria_enumeration_order=order,
                    label_mapping=mapping_level,
                ),
                gold_candidate_id=gold,
                gold_option_id=mapping.semantic_to_display[gold],
                label_mapping=mapping,
                criteria_order=criteria_order,
                semantic_input=semantic,
                rubric_id=rubric_id,
                rubric_version=version,
                rubric_hash=rubric_hash,
                model_id=model_id,
                seed=seed,
            )


def factorial_effects(aggregated: list[AggregatedChoice]) -> dict[str, Any]:
    """Native 2x2 raw contrasts; order x mapping is semantic response-position effect."""
    cells = defaultdict(dict)
    for item in aggregated:
        order = 1 if item.factors.criteria_enumeration_order == "label_0_first" else -1
        mapping = 1 if item.factors.label_mapping == "gold_to_label_0" else -1
        cells[(item.case_id, item.label_set)][(order, mapping)] = item.probabilities[
            item.semantic_gold
        ]
    effects = defaultdict(list)
    for (case_id, _label), values in cells.items():
        if len(values) != 4:
            continue
        for name, term in {
            "criteria_enumeration_order": lambda c, m: c,
            "label_mapping": lambda c, m: m,
            "criteria_x_label": lambda c, m: c * m,
        }.items():
            effect = sum(term(*cell) * p for cell, p in values.items()) / 2
            effects[name].append((case_id, effect))
    return {
        name: summarize_paired_effect(mean_by_case(values))
        for name, values in sorted(effects.items())
    }


def semantic_result_from_response(
    *,
    run_id: str,
    condition: ConditionManifest,
    case: ControlledCase,
    repeat_id: str,
    response: dict[str, Any],
    execution_key: str,
    result_type=SemanticCallResult,
) -> SemanticCallResult:
    answer, semantic_choice, semantic_probabilities, confidence = parse_choice_answer(
        response, "pairwise", condition.label_mapping
    )
    display_probabilities = {key: float(value) for key, value in answer["probabilities"].items()}
    semantic_gold = case.gold.valid_semantic_ids[0]
    response_model = response.get("model")
    if not isinstance(response_model, str) or not response_model:
        raise InvalidChoiceResponse("response is missing model ID")
    if response_model != condition.model_id:
        raise InvalidChoiceResponse(
            f"response model {response_model!r} does not match pinned model {condition.model_id!r}"
        )
    usage = response.get("usage", {})
    if not isinstance(usage, dict):
        raise InvalidChoiceResponse("response usage must be an object")
    return result_type(
        producer_version=PRODUCER_VERSION,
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
        semantic_choice=semantic_choice,
        display_probabilities=display_probabilities,
        semantic_probabilities=semantic_probabilities,
        confidence=confidence,
        semantic_gold=semantic_gold,
        correct=semantic_choice == semantic_gold,
        response_model_id=response_model,
        request_id=str(response["request_id"]) if response.get("request_id") else None,
        usage=usage,
    )
