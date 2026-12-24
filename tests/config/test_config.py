from __future__ import annotations

import os
from pathlib import Path

import pytest

import decision_bias.core.config as config


def test_local_env_loads_key_without_overriding_exported_value(
    tmp_path: Path,
    monkeypatch,
) -> None:
    (tmp_path / ".env").write_text("TYPESAFE_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    config.load_local_env()
    assert os.environ["TYPESAFE_API_KEY"] == "from-file"

    monkeypatch.setenv("TYPESAFE_API_KEY", "already-exported")
    config.load_local_env()
    assert os.environ["TYPESAFE_API_KEY"] == "already-exported"


def test_only_active_rubric_and_experiment_are_exposed():
    from decision_bias.cli import _build_parser
    from decision_bias.core.rubrics import load_rubric

    assert {path.name for path in (config.REPO_ROOT / "configs" / "rubrics").glob("*.yaml")} == {
        "pairwise_neutral.yaml",
        "pairwise_closed_policy.yaml",
        "pairwise_closed_rules.yaml",
        "closed_rule_entailment.yaml",
        "closed_financial_evidence.yaml",
        "closed_science_evidence.yaml",
        "closed_contract_evidence.yaml",
        "closed_answer_quality.yaml",
        "explicit_constraint_compliance.yaml",
    }
    assert load_rubric(config.RUBRIC_ID)[0]["rubric_id"] == config.RUBRIC_ID
    for retired in (
        "r1_state_reference",
        "r2_metadata_invariant_pairwise",
        "r3_factual_correctness_score",
    ):
        with pytest.raises(ValueError, match="unknown rubric"):
            load_rubric(retired)
    parser = _build_parser()
    for argv in (["manifest", "build"], ["run", "--dry-run"]):
        assert parser.parse_args(argv).experiment == "native_choice"
        assert (
            parser.parse_args([*argv, "--experiment", "native_choice"]).experiment
            == "native_choice"
        )
        with pytest.raises(SystemExit) as error:
            parser.parse_args([*argv, "--experiment", "state_order"])
        assert error.value.code == 2
