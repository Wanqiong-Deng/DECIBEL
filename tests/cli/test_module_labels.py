"""H006-01 changes future display text while preserving historical machine IDs."""

from types import SimpleNamespace

import pytest

from decision_bias.cli import _build_parser
from decision_bias.core.module_labels import MODULE_NAMES, annotate_summary


@pytest.mark.parametrize(
    "experiment,number",
    [
        ("native_choice", 1),
        ("native_choice_targets", 1),
        ("b8_source_preference", 2),
        ("b6_bandwagon", 3),
        ("b7_authority", 4),
        ("b10_identity", 5),
    ],
)
def test_frozen_future_display_and_historical_summary_preservation(experiment, number):
    summary = {"experiment": experiment, "module": "historical text"}
    annotate_summary(summary, SimpleNamespace(environment={}))
    assert summary == {"experiment": experiment, "module": "historical text"}
    annotate_summary(
        summary, SimpleNamespace(environment={"report_module": MODULE_NAMES[experiment]})
    )
    assert summary["module"].startswith(f"Module {number} ")
    assert summary["experiment"] == experiment


def test_help_displays_order_without_renaming_arguments():
    help_text = _build_parser().format_help()
    assert all(f"Module {n}" in " ".join(help_text.split()) for n in range(1, 6))
    assert _build_parser().parse_args(["run", "--dry-run"]).experiment == "native_choice"


def test_source_rename_preserves_frozen_display_without_exposing_teacher_commands():
    old_name = "Module 2 Base-generated response preference"
    summary = {"experiment": "b8_source_preference"}
    annotate_summary(summary, SimpleNamespace(environment={"report_module": old_name}))
    assert summary["module"] == old_name
    expected = "Module 2 Base-, Teacher-, and Self-Preference Bias"
    assert MODULE_NAMES["b8_source_preference"] == expected
    help_text = _build_parser().format_help()
    assert "Base-, Teacher-, and Self-Preference Bias" in " ".join(help_text.split())
    commands = _build_parser()._subparsers._group_actions[0].choices
    assert "sources" in commands and "b8" in commands and "self-pref" not in commands
