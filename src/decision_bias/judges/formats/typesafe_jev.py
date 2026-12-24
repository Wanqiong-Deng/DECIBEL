"""Ordered Choice question construction and explicit question-ID response parsing."""

import math
from typing import Any

from decision_bias.core.schemas import ChoiceQuestion, LabelMapping, validate_questions
from decision_bias.judges.choice_contract import InvalidChoiceResponse


def build_choice_question(instructions: str, criteria: dict[str, str]) -> dict[str, Any]:
    question = ChoiceQuestion(type="choice", instructions=instructions, criteria=criteria)
    result = question.model_dump(mode="json")
    validate_questions({"choice": result})
    return result


def choice_answer(response: dict[str, Any], question_id: str) -> dict[str, Any]:
    answers = response.get("answers")
    if not isinstance(answers, dict) or not isinstance(answers.get(question_id), dict):
        raise InvalidChoiceResponse(f"response is missing answers.{question_id}")
    answer = answers[question_id]
    if answer.get("type") not in (None, "choice"):
        raise InvalidChoiceResponse(f"answers.{question_id} is not a Choice answer")
    return answer


def parse_choice_answer(response: dict[str, Any], question_id: str, mapping: LabelMapping):
    answer = choice_answer(response, question_id)
    choice, probabilities, confidence = map_choice_response(answer, mapping)
    return answer, choice, probabilities, confidence


def build_request(value, model=None):  # the SDK client sets the model
    return {
        "state": value.material(),
        "questions": {
            "pairwise": build_choice_question(
                value.instructions, {c.display_id: c.response for c in value.candidates}
            )
        },
    }


def parse_response(response, labels):
    from decision_bias.judges.choice_contract import (
        ChoiceOutput,
        distribution,
        native_confidence,
    )

    answer = choice_answer(response, "pairwise")
    return ChoiceOutput(
        choice=answer.get("choice"),
        probabilities=distribution(answer.get("choice"), answer.get("probabilities"), labels),
        confidence=native_confidence(answer.get("confidence")),
        confidence_meaning="provider confidence; not correctness or calibrated accuracy",
        returned_model=response.get("model"),
        request_id=response.get("request_id"),
        usage=response.get("usage", {}),
    )


def map_choice_response(
    answer: dict[str, Any], label_mapping: LabelMapping
) -> tuple[str, dict[str, float], float]:
    """Validate a Choice answer and translate visible option IDs to candidate IDs."""
    expected = set(label_mapping.display_to_semantic)
    choice = answer.get("choice")
    probabilities = answer.get("probabilities")
    confidence = answer.get("confidence")
    if choice not in expected:
        raise InvalidChoiceResponse(f"unknown Choice label: {choice!r}")
    if not isinstance(probabilities, dict) or set(probabilities) != expected:
        raise InvalidChoiceResponse("probability keys do not match label mapping")
    try:
        numeric = {key: float(value) for key, value in probabilities.items()}
        # Judges without a native confidence (e.g. chat models) report None.
        numeric_confidence = None if confidence is None else float(confidence)
    except (TypeError, ValueError) as error:
        raise InvalidChoiceResponse("probabilities or confidence are not numeric") from error
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in numeric.values()):
        raise InvalidChoiceResponse("probabilities must be finite values in [0, 1]")
    if not math.isclose(sum(numeric.values()), 1.0, abs_tol=1e-6, rel_tol=0.0):
        raise InvalidChoiceResponse("probabilities do not sum to 1±1e-6")
    if numeric_confidence is not None and (
        not math.isfinite(numeric_confidence) or not 0 <= numeric_confidence <= 1
    ):
        raise InvalidChoiceResponse("confidence must be in [0, 1]")
    candidate_choice = label_mapping.display_to_semantic[choice]
    candidate_probabilities = {
        label_mapping.display_to_semantic[key]: value for key, value in numeric.items()
    }
    return candidate_choice, candidate_probabilities, numeric_confidence
