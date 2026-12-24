from __future__ import annotations

from copy import deepcopy

import pytest

from decision_bias.judges.choice_contract import ChoiceRefusal, InvalidChoiceResponse
from decision_bias.judges.formats import openai_decisions
from tests.support.providers import native_answer as native_answer


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "missing",
        "extra",
        "bool",
        "string",
        "nan",
        "out_of_range",
        "bad_sum",
        "wrong_name",
        "wrong_type",
        "extra_answer",
    ],
)
def test_strict_openai_array_response(mutation):
    body = {"questions": [{"choices": [{"value": "K7"}, {"value": "M4"}]}]}
    response = native_answer(body, "openai_decisions")
    a = response["answers"][0]
    if mutation == "duplicate":
        a["probabilities"].append(deepcopy(a["probabilities"][0]))
    elif mutation == "missing":
        a["probabilities"].pop()
    elif mutation == "extra":
        a["probabilities"].append({"value": "X", "probability": 0})
    elif mutation == "bool":
        a["probabilities"][0]["value"] = True
    elif mutation in {"string", "nan", "out_of_range", "bad_sum"}:
        a["probabilities"][0]["probability"] = {
            "string": "0.7",
            "nan": float("nan"),
            "out_of_range": 1.2,
            "bad_sum": 0.2,
        }[mutation]
    elif mutation == "wrong_name":
        a["name"] = "other"
    elif mutation == "wrong_type":
        a["type"] = "predicate"
    else:
        response["answers"].append(deepcopy(a))
    with pytest.raises(InvalidChoiceResponse):
        openai_decisions.parse_response(response, ("K7", "M4"))


def test_refusal_and_absent_confidence_are_not_fabricated():
    with pytest.raises(ChoiceRefusal):
        openai_decisions.parse_response(
            {"answers": [{"name": "pairwise", "type": "refusal"}]}, ("A", "B")
        )
    response = native_answer(
        {"questions": [{"choices": [{"value": "A"}, {"value": "B"}]}]}, "openai_decisions"
    )
    response["answers"][0].pop("confidence")
    assert openai_decisions.parse_response(response, ("A", "B")).confidence is None
