from __future__ import annotations

import pytest

from decision_bias.core.api_config import (
    api_status,
    credential,
    load_api_config,
    typesafe_profile,
)
from decision_bias.core.io import canonical_json
from tests.support.config import catalog as catalog
from tests.support.config import save_config as save_config


def test_default_catalog_separates_roles_from_adapter_and_live_availability():
    config = load_api_config()
    report = api_status(config, environ={})
    assert report["network_calls"] == 0 and not report["credential_values_included"]
    assert report["roles"]["decision_target"]["workflow_implemented"]
    assert not report["roles"]["decision_target"]["ready_for_request_validation"]
    assert config.for_role("perturbation_generator").provider == "codex_cli"
    assert config.for_role("perturbation_generator").api_key_env is None
    assert config.for_role("perturbation_generator").model_id == "gpt-6-luna"
    assert not report["roles"]["answer_generator"]["workflow_implemented"]
    for offline in ("openai_decisions", "cloudflare_clef"):
        assert report["profiles"][offline]["adapter_implemented"]


@pytest.mark.parametrize(
    "change",
    [
        "version",
        "duplicate",
        "unknown_role",
        "unknown_profile",
        "inline_secret",
        "url_secret",
        "bad_env",
        "unknown_provider",
    ],
)
def test_invalid_catalog_fails_without_echoing_secret_values(tmp_path, change):
    data = catalog()
    secret = "sk-fictional-do-not-echo"
    if change == "version":
        data["config_version"] = "99.0.0"
    elif change == "unknown_role":
        data["roles"]["unexpected"] = "jev_1_13"
    elif change == "unknown_profile":
        data["roles"]["decision_target"] = "missing"
    elif change == "inline_secret":
        data["profiles"]["jev_1_13"]["api_key"] = secret
    elif change == "url_secret":
        data["profiles"]["jev_1_13"]["base_url"] = f"https://user:{secret}@api.typesafe.ai"
    elif change == "bad_env":
        data["profiles"]["jev_1_13"]["api_key_env"] = secret
    elif change == "unknown_provider":
        data["profiles"]["jev_1_13"]["provider"] = "invented_adapter"
    path = save_config(tmp_path, data)
    if change == "duplicate":
        path.write_text(path.read_text() + "config_version: 1.0.0\n")
    with pytest.raises(ValueError) as error:
        load_api_config(path)
    assert secret not in str(error.value)


def test_missing_file_and_role_binding_never_fall_back(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_api_config(tmp_path / "absent.yaml")
    data = catalog()
    data["roles"]["perturbation_generator"] = None
    with pytest.raises(ValueError, match="no selected profile"):
        load_api_config(save_config(tmp_path, data)).for_role("perturbation_generator")


def test_role_status_and_credential_resolution_never_return_secret_values(tmp_path, monkeypatch):
    data = catalog()
    data["profiles"]["jev_1_13"]["api_key_env"] = "CUSTOM_JEV_API_KEY"
    data["profiles"]["answer_llm"].update(
        provider="anthropic",
        model_id="answer-only-model",
        base_url="https://api.anthropic.com",
        api_version="2023-06-01",
    )
    config = load_api_config(save_config(tmp_path, data))
    monkeypatch.setenv("CUSTOM_JEV_API_KEY", "fictional-private-key")
    assert credential(config.for_role("decision_target")) == "fictional-private-key"
    report = api_status(
        config,
        environ={
            "CUSTOM_JEV_API_KEY": "fictional-private-key",
            "ANSWER_GENERATION_API_KEY": "fictional-answer-key",
        },
    )
    assert report["roles"]["decision_target"]["ready_for_request_validation"]
    assert not report["roles"]["answer_generator"]["ready_for_request_validation"]
    assert "fictional-private-key" not in canonical_json(report)
    assert "fictional-answer-key" not in canonical_json(report)
    monkeypatch.delenv("CUSTOM_JEV_API_KEY")
    with pytest.raises(ValueError, match="CUSTOM_JEV_API_KEY"):
        credential(config.for_role("decision_target"))


def test_typesafe_profile_follows_configuration(tmp_path):
    data = catalog()
    data["profiles"]["jev_1_13"].update(
        model_id="jev-1.14.0", base_url="https://different-service.example"
    )
    config = load_api_config(save_config(tmp_path, data))
    profile = typesafe_profile("jev-1.14.0", config=config)
    assert (profile.model_id, profile.base_url) == (
        "jev-1.14.0",
        "https://different-service.example",
    )
    with pytest.raises(ValueError, match="no typesafe profile"):
        typesafe_profile("jev-1.13.0", config=config)
    status = api_status(config, environ={"TYPESAFE_API_KEY": "fictional"})
    assert status["roles"]["decision_target"]["ready_for_request_validation"]
