from __future__ import annotations

import pytest
import yaml

from decision_bias.core.config import DEFAULT_EXPERIMENT_CONFIG, load_experiment_config
from decision_bias.design.registry import get_experiment, select_experiment
from tests.support.resources import REPO_ROOT


@pytest.mark.parametrize("name", ["b2b_semantic_name", "b9_version_framing", "score", "unknown"])
def test_unimplemented_experiments_are_not_runnable(name):
    with pytest.raises(ValueError, match="unknown or unimplemented experiment"):
        get_experiment(name)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("experiment_id", "other", "validation error"),
        ("config_version", "9.0.0", "not supported"),
        ("rubric_id", "missing", "validation error"),
        ("rubric_version", "9.0.0", "validation error"),
        ("primitive", "score", "validation error"),
        ("judgment_form", "J3", "validation error"),
    ],
)
def test_invalid_experiment_or_rubric_configuration_is_rejected(tmp_path, field, value, match):
    config = yaml.safe_load(DEFAULT_EXPERIMENT_CONFIG.read_text())
    if field == "rubric_id":
        config["rubric"]["rubric_id"] = value
    elif field == "rubric_version":
        config["rubric"]["version"] = value
    elif field == "primitive":
        config["rubric"]["primitive"] = value
    else:
        config[field] = value
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=match):
        select_experiment(config_path=path)


def test_duplicate_yaml_keys_and_repeat_ids_are_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(DEFAULT_EXPERIMENT_CONFIG.read_text() + "experiment_id: native_choice\n")
    with pytest.raises(ValueError, match="duplicate YAML keys"):
        load_experiment_config(path)
    config = yaml.safe_load(DEFAULT_EXPERIMENT_CONFIG.read_text())
    config["pilot"]["repeat_ids"] = ["r1", "r1"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="nonempty and unique"):
        load_experiment_config(path)


def test_rubric_duplicate_versions_ambiguity_and_primitive_mismatch(tmp_path, monkeypatch):
    import decision_bias.core.rubrics as rubrics

    directory = tmp_path / "configs/rubrics"
    directory.mkdir(parents=True)
    original = REPO_ROOT / "configs/rubrics/pairwise_neutral.yaml"
    first, second = directory / "one.yaml", directory / "two.yaml"
    first.write_text(original.read_text())
    second.write_text(original.read_text())
    monkeypatch.setattr(rubrics, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="duplicate rubric ID/version"):
        rubrics.load_rubric("r1_neutral_pairwise", "3.0.0")
    value = yaml.safe_load(original.read_text())
    value["version"] = "4.0.0"
    second.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="ambiguous rubric version"):
        rubrics.load_rubric("r1_neutral_pairwise")
    assert rubrics.load_rubric("r1_neutral_pairwise", "3.0.0")[0]["version"] == "3.0.0"
    value["primitive"] = "score"
    second.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError, match="primitive mismatch"):
        rubrics.load_rubric("r1_neutral_pairwise", "4.0.0")
