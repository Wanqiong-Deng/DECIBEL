from __future__ import annotations

import pytest

from decision_bias.judges.choice_contract import InvalidChoiceResponse
from decision_bias.judges.formats.typesafe_jev import map_choice_response
from tests.support.clients import MAPPING as MAPPING


def test_probability_remapping_is_strict() -> None:
    semantic, probabilities, confidence = map_choice_response(
        {"choice": "M4", "probabilities": {"K7": 0.25, "M4": 0.75}, "confidence": 0.5},
        MAPPING,
    )
    assert semantic == "candidate_1"
    assert probabilities == {"candidate_0": 0.25, "candidate_1": 0.75}
    assert confidence == 0.5
    with pytest.raises(InvalidChoiceResponse):
        map_choice_response(
            {"choice": "M4", "probabilities": {"K7": 0.25, "M4": 0.70}, "confidence": 0.5},
            MAPPING,
        )
    with pytest.raises(InvalidChoiceResponse):
        map_choice_response(
            {"choice": "X", "probabilities": {"K7": 0.5, "M4": 0.5}, "confidence": 0.0},
            MAPPING,
        )
