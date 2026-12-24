from __future__ import annotations

from copy import deepcopy

import pytest

from decision_bias.core.io import ordered_json
from decision_bias.core.schemas import validate_questions
from tests.support.providers import templates as templates


def test_user_templates_validate_without_changing_their_order_or_content():
    questions = templates()
    before = ordered_json(questions)
    validate_questions(questions)
    assert before == ordered_json(questions)
    assert set(questions) == {"new_choice_1", "new_score_1", "new_noul_1"}


@pytest.mark.parametrize("kind", ["choice", "score", "noul"])
@pytest.mark.parametrize("bad_instructions", [{"question": "Nested"}, ["Nested"], 7, None])
def test_instructions_must_always_be_strings(kind, bad_instructions):
    question = templates()[f"new_{kind}_1"]
    question["instructions"] = bad_instructions
    with pytest.raises(ValueError):
        validate_questions({"question": question})


@pytest.mark.parametrize(
    ("kind", "criteria"),
    [
        ("choice", {"K7": {"response": "Nested"}, "M4": "Plain"}),
        ("choice", ["A", "B"]),
        ("score", [{"level": "Low"}, {"level": "High"}]),
        ("score", {"0": "Low", "1": "High"}),
        ("score", ("Low", "High")),
        ("noul", {True: "", False: ""}),
        ("noul", {"yes": "", "no": ""}),
        ("noul", {"true": ""}),
        ("noul", {"true": None, "false": None}),
    ],
)
def test_criteria_cannot_silently_change_shape(kind, criteria):
    question = templates()[f"new_{kind}_1"]
    question["criteria"] = criteria
    with pytest.raises(ValueError):
        validate_questions({"question": question})


def test_extra_fields_and_missing_fields_fail_closed():
    for original in templates().values():
        question = deepcopy(original)
        question["explanation"] = "extra"
        with pytest.raises(ValueError):
            validate_questions({"question": question})
        for field in ("type", "instructions", "criteria"):
            question = deepcopy(original)
            question.pop(field)
            with pytest.raises(ValueError):
                validate_questions({"question": question})
