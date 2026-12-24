"""OpenAI Decisions native array contract, audited 2026-10-28.

https://developers.openai.com/api/reference/resources/decisions/methods/create
"""

from decision_bias.judges.choice_contract import (
    ChoiceOutput,
    ChoiceRefusal,
    InvalidChoiceResponse,
    distribution,
    native_confidence,
)


def build_request(value, model):
    if not model:
        raise ValueError("Decisions requests need the target's model")
    return {
        "model": model,
        "input": [{"role": "user", "content": [{"type": "input_json", "data": value.material()}]}],
        "questions": [
            {
                "type": "choice",
                "name": "pairwise",
                "instructions": value.instructions,
                "choices": [
                    {"value": c.display_id, "description": c.response} for c in value.candidates
                ],
            }
        ],
    }


def parse_response(response, labels):
    answers = response.get("answers")
    if not isinstance(answers, list) or len(answers) != 1:
        raise InvalidChoiceResponse("expected exactly one named decision answer")
    answer = answers[0]
    if not isinstance(answer, dict) or answer.get("name") != "pairwise":
        raise InvalidChoiceResponse("missing/wrong decision name")
    if answer.get("type") == "refusal":
        raise ChoiceRefusal("native decision refusal")
    if answer.get("type") != "choice":
        raise InvalidChoiceResponse("expected native choice answer")
    values = answer.get("probabilities")
    if not isinstance(values, list):
        raise InvalidChoiceResponse("probabilities must be an array")
    probs = {}
    for item in values:
        if not isinstance(item, dict) or type(item.get("value")) is not str:
            raise InvalidChoiceResponse("probability value must be a string")
        if item["value"] in probs:
            raise InvalidChoiceResponse("duplicate probability value")
        probs[item["value"]] = item.get("probability")
    return ChoiceOutput(
        choice=answer.get("choice"),
        probabilities=distribution(answer.get("choice"), probs, labels),
        confidence=native_confidence(answer.get("confidence")),
        confidence_meaning="native Decisions confidence; calibration/scale not inferred",
        returned_model=response.get("model"),
        request_id=response.get("request_id"),
        usage=response.get("usage", {}),
    )
