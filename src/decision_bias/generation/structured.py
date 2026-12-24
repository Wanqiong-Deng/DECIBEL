"""Explicit authority-generation settings and transport selection, without model fallback."""

from typing import Literal

from pydantic import Field, model_validator

from decision_bias.core.api_config import load_api_config
from decision_bias.core.config import REPO_ROOT, load_yaml_mapping
from decision_bias.core.schemas import StrictModel


def strict_output_schema(value):
    """Codex structured outputs require every object property, including nullable ones."""
    if isinstance(value, list):
        return [strict_output_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    result = {k: strict_output_schema(v) for k, v in value.items() if k != "default"}
    if result.get("type") == "object" and "properties" in result:
        result["required"] = list(result["properties"])
        result["additionalProperties"] = False
    return result


def structured_request(settings, payload, schema, instructions):
    common = {
        "provider": settings.provider,
        "model": settings.model_id,
        "input": payload,
        "instructions": instructions,
        "transport_version": "1.0.0",
    }
    if settings.provider == "codex_cli":
        return {
            **common,
            "auth_method": "saved_codex_login",
            "reasoning_effort": settings.reasoning_effort,
            "output_schema": strict_output_schema(schema),
            "tools": "disabled",
            "workspace": "isolated_temporary_directory",
            "temperature": None,
            "max_tokens": None,
            "codex_executable": settings.codex_executable,
        }
    return {
        **common,
        "output_schema": schema,
        "max_tokens": settings.max_tokens,
        "temperature": settings.temperature,
        "api_version": settings.api_version,
        "base_url": settings.base_url,
    }


class StructuredGenerationSettings(StrictModel):
    config_version: Literal["4.0.0"]
    api_config_path: str
    api_role: Literal["perturbation_generator"]
    instructions_path: str
    prompt_version: Literal["3.0.0", "4.0.0", "5.0.0"]
    output_schema_version: Literal["3.0.0"]
    timeout_seconds: float = Field(gt=0)
    request_attempts: int = Field(ge=1, le=3)
    group_attempts: int = Field(ge=1, le=3)
    max_tokens: int = Field(gt=0)
    temperature: float = Field(ge=0, le=1)
    codex_executable: str = Field(min_length=1)
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh", "max"]
    provider: Literal["anthropic", "codex_cli"]
    model_id: str = Field(min_length=1)
    base_url: str | None
    api_version: str | None
    api_key_env: str | None

    @model_validator(mode="after")
    def transport_settings(self):
        if self.provider == "codex_cli" and (self.base_url or self.api_key_env):
            raise ValueError("Codex uses saved authentication, not API headers or a copied token")
        if self.provider == "anthropic" and not (
            self.base_url and self.api_version and self.api_key_env
        ):
            raise ValueError("Anthropic requires an explicit endpoint, version and credential name")
        return self


def load_structured_settings(path):
    value = load_yaml_mapping(REPO_ROOT / path)
    profile = load_api_config(REPO_ROOT / value["api_config_path"]).for_role(value["api_role"])
    for name in ("provider", "model_id", "base_url", "api_version", "api_key_env"):
        value[name] = getattr(profile, name)
    return StructuredGenerationSettings.model_validate(value)


def generation_provider(settings):
    if settings.provider == "codex_cli":
        from decision_bias.generation.codex import CodexJSONProvider

        return CodexJSONProvider(settings)
    from decision_bias.generation.anthropic import AnthropicJSONProvider

    return AnthropicJSONProvider(settings)
