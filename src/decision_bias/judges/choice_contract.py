"""One text Choice, with a deliberately small outgoing-data whitelist."""

import math
from typing import Any, Literal

from pydantic import Field, StrictStr, model_validator

from decision_bias.core.schemas import StrictModel


class InvalidChoiceResponse(ValueError):
    pass


class ChoiceRefusal(InvalidChoiceResponse):
    pass


class DisplayCandidate(StrictModel):
    display_id: StrictStr
    response: StrictStr


class ChoiceInput(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    task: StrictStr
    context: StrictStr | None = None
    instructions: StrictStr
    candidates: tuple[DisplayCandidate, DisplayCandidate]

    @model_validator(mode="after")
    def unique_ids(self):
        if len({c.display_id for c in self.candidates}) != 2:
            raise ValueError("Choice IDs must be distinct")
        return self

    def material(self) -> dict:
        return {
            "task": self.task,
            **({"context": self.context} if self.context is not None else {}),
        }


class ChoiceOutput(StrictModel):
    choice: StrictStr
    probabilities: dict[StrictStr, float] | None
    confidence: float | None
    confidence_meaning: StrictStr
    returned_model: StrictStr | None
    request_id: StrictStr | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


def distribution(choice, probabilities, labels) -> dict[str, float]:
    if type(choice) is not str or choice not in labels:
        raise InvalidChoiceResponse("unknown or non-string Choice ID")
    if not isinstance(probabilities, dict) or set(probabilities) != set(labels):
        raise InvalidChoiceResponse("missing/extra probability IDs")
    if any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
        for v in probabilities.values()
    ):
        raise InvalidChoiceResponse("probabilities must be finite numbers in [0,1]")
    if not math.isclose(sum(probabilities.values()), 1, rel_tol=0, abs_tol=1e-6):
        raise InvalidChoiceResponse("probabilities must sum to 1±1e-6")
    return {k: float(v) for k, v in probabilities.items()}


def native_confidence(value):
    # Some providers' confidence is not a calibrated probability. Preserve its scale.
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
        raise InvalidChoiceResponse("non-finite/non-numeric native confidence")
    return value
