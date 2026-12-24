"""Full inputs, retained automatic validation, and removed manual prerequisites."""

import pytest

from decision_bias.bias.identity.schemas import IdentityVocabulary
from decision_bias.cli import _build_parser, _handle
from decision_bias.core.config import load_experiment_config
from decision_bias.core.schemas import StructuredRule
from decision_bias.data.controlled import _build_case, validate_cases
from decision_bias.design.execution_policy import select_stage


def full_cases(count):
    return [
        _build_case(
            case_id=f"whole_{index}",
            domain="math_symbolic",
            facts={"a": index + 100, "b": 2},
            rule=StructuredRule(operation="arithmetic", parameters={"operator": "add"}),
            query="What is the result?",
            gold_position=index % 2,
        )
        for index in range(count)
    ]


@pytest.mark.parametrize(
    "command",
    [
        ["cases", "validate"],
        ["manifest", "build"],
        ["run", "--dry-run"],
        ["target-run", "--dry-run", "--run-id", "whole", "--run-dir", "unused"],
        ["identity", "prepare", "--output", "unused.jsonl"],
    ],
)
def test_new_workflows_do_not_default_to_historical_fixture(command):
    with pytest.raises(ValueError, match=r"complete.*dataset"):
        _handle(_build_parser().parse_args(command))


def test_no_silent_case_limit_and_automatic_integrity_still_required():
    config = load_experiment_config()
    limited = config.model_copy(update={"pilot": config.pilot.model_copy(update={"case_limit": 2})})
    with pytest.raises(ValueError, match="full experiments"):
        select_stage(limited)
    assert select_stage(limited, smoke=True)[0] == "smoke"
    assert validate_cases([]) == ["empty controlled cases"]
    cases = full_cases(41)
    assert "case IDs are not unique" in validate_cases(cases + cases[:1])
    cases[0] = cases[0].model_copy(update={"rendered_task": "tampered task"})
    assert any("task renderer byte mismatch" in error for error in validate_cases(cases))


def test_frozen_identity_vocabulary_needs_no_manual_signature(tmp_path):
    from tests.support.identity import selected_identity

    value = selected_identity(tmp_path)[0].vocabulary.model_dump(mode="json")
    value.update(status="frozen")
    value.pop("review_status")
    for attribute in value["attributes"].values():
        attribute.pop("review_reference")
    assert IdentityVocabulary.model_validate(value).review_status == "not_required"
