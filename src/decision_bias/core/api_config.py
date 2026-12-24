"""Non-secret API profiles and role bindings, shared across actual provider adapters.

Profiles describe connections/models. They neither implement a native protocol nor
authorize collection. Existing Jev execution remains pinned to its original service/model.
"""

import os
import re
import shutil
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, StrictStr, ValidationError, model_validator

from decision_bias.core.config import REPO_ROOT, load_yaml_mapping
from decision_bias.core.schemas import StrictModel

DEFAULT_API_CONFIG = REPO_ROOT / "configs/api.yaml"
Role = Literal["decision_target", "perturbation_generator", "answer_generator"]
ROLES = ("decision_target", "perturbation_generator", "answer_generator")
IMPLEMENTED_ADAPTERS = {
    "typesafe",
    "anthropic",
    "openai_decisions",
    "cloudflare_workers_ai",
    "codex_cli",
    "openai_compatible",
    "typed_decision_http",
}
# Servers the user runs (local or LAN): plain HTTP and no key are allowed.
SELF_HOSTED = ("openai_compatible", "typed_decision_http")


class APIProfile(StrictModel):
    provider: (
        Literal[
            "typesafe",
            "anthropic",
            "openai_decisions",
            "openai_responses",
            "cloudflare_workers_ai",
            "codex_cli",
            "openai_compatible",
            "typed_decision_http",
        ]
        | None
    )
    model_id: StrictStr | None = None
    base_url: StrictStr | None
    api_key_env: str | None = Field(pattern=r"^[A-Z][A-Z0-9_]*$")
    api_version: StrictStr | None = None
    account_id_env: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9_]*$")

    @model_validator(mode="after")
    def validate_values(self):
        if self.provider == "codex_cli":
            if self.api_key_env is not None or self.base_url is not None:
                raise ValueError("Codex uses its saved login; no copied API key or endpoint")
        elif self.api_key_env is None and self.provider not in SELF_HOSTED:
            raise ValueError("HTTP profiles require a credential environment-variable name")
        if self.model_id is not None and not self.model_id.strip():
            raise ValueError("model_id must be explicit or null, never an empty string")
        if self.base_url is not None:
            url = urlsplit(self.base_url)
            # A self-hosted OpenAI-compatible server may be plain HTTP on a local network.
            schemes = ("https", "http") if self.provider in SELF_HOSTED else ("https",)
            if (
                url.scheme not in schemes
                or not url.hostname
                or url.username
                or url.password
                or url.query
                or url.fragment
            ):
                raise ValueError("base_url must be HTTPS without credentials, query or fragment")
        return self


class APIConfig(StrictModel):
    config_version: Literal["1.0.0"]
    profiles: dict[str, APIProfile]
    roles: dict[Role, str | None]

    @model_validator(mode="after")
    def validate_bindings(self):
        if not self.profiles or any(not re.fullmatch(r"[a-z][a-z0-9_]*", p) for p in self.profiles):
            raise ValueError("API profile names must be explicit lower-case identifiers")
        if set(self.roles) != set(ROLES):
            raise ValueError("all three API roles must be declared")
        if any(p is not None and p not in self.profiles for p in self.roles.values()):
            raise ValueError("API role references an unknown profile")
        return self

    def for_role(self, role: Role) -> APIProfile:
        profile_id = self.roles[role]
        if profile_id is None:
            raise ValueError(f"API role {role} has no selected profile")
        return self.profiles[profile_id]


def load_api_config(path: Path | str | None = None) -> APIConfig:
    resolved = DEFAULT_API_CONFIG if path is None else REPO_ROOT / Path(path).expanduser()
    try:
        return APIConfig.model_validate(load_yaml_mapping(resolved))
    except ValidationError as error:
        # Do not echo accidentally pasted credential values from invalid YAML.
        fields = [
            ".".join(str(v) for v in e["loc"]) + ": " + e["type"]
            for e in error.errors(include_input=False)
        ]
        raise ValueError("invalid API configuration: " + "; ".join(fields)) from None


def credential(profile: APIProfile) -> str:
    if profile.api_key_env is None:
        raise ValueError("this profile uses Codex-managed authentication")
    value = os.environ.get(profile.api_key_env, "").strip()
    if not value:
        raise ValueError(f"{profile.api_key_env} is not set; use the ignored .env or environment")
    return value


def typesafe_profile(model_id: str, *, config=None) -> APIProfile:
    """The configured TypeSafe profile for ``model_id`` (decision_target role preferred)."""
    config = config or load_api_config()
    candidates = [
        p for p in config.profiles.values() if (p.provider, p.model_id) == ("typesafe", model_id)
    ]
    try:
        preferred = config.for_role("decision_target")
    except ValueError:
        preferred = None
    if preferred is not None and preferred in candidates:
        return preferred
    if not candidates:
        raise ValueError(f"no typesafe profile for model {model_id!r} in configs/api.yaml")
    return candidates[0]


def api_status(config: APIConfig, *, environ=None) -> dict:
    """Local presence/implementation checks only; never test a key or contact a service."""
    environ = os.environ if environ is None else environ
    profiles = {}
    for name, p in config.profiles.items():
        profiles[name] = {
            "provider": p.provider,
            "model_id": p.model_id,
            "base_url": p.base_url,
            "api_key_env": p.api_key_env,
            "credential_present": bool(environ.get(p.api_key_env, "").strip())
            if p.api_key_env
            else None,
            "account_id_env": p.account_id_env,
            "account_id_present": bool(environ.get(p.account_id_env, "").strip())
            if p.account_id_env
            else None,
            "adapter_implemented": p.provider in IMPLEMENTED_ADAPTERS,
            **(
                {
                    "codex_executable_present": bool(shutil.which("codex")),
                    "authentication_status": "saved_login_managed_by_codex_not_checked",
                }
                if p.provider == "codex_cli"
                else {}
            ),
        }
    roles = {}
    for role, name in config.roles.items():
        p = config.profiles[name] if name else None
        workflow = bool(p) and (
            (role == "decision_target" and p.provider == "typesafe")
            or (role == "perturbation_generator" and p.provider in ("anthropic", "codex_cli"))
        )
        configured = bool(
            p
            and p.provider
            and p.model_id
            and (
                (p.base_url and profiles[name]["credential_present"])
                or (p.provider == "codex_cli" and profiles[name]["codex_executable_present"])
            )
            and (p.provider != "anthropic" or p.api_version)
        )
        roles[role] = {
            "profile": name,
            "workflow_implemented": role != "answer_generator",
            "selected_profile_supported": workflow,
            "ready_for_request_validation": bool(workflow and configured),
        }
    return {
        "config_version": config.config_version,
        "implemented_adapters": sorted(IMPLEMENTED_ADAPTERS),
        "network_calls": 0,
        "credential_values_included": False,
        "profiles": profiles,
        "roles": roles,
        "note": "Key presence is not authentication, live verification, or experiment approval.",
    }
