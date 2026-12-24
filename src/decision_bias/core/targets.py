"""Strict deployment identity, referencing rather than duplicating API profiles."""

import os
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from decision_bias.core.api_config import APIProfile, load_api_config
from decision_bias.core.config import REPO_ROOT, load_yaml_mapping
from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import StrictModel
from decision_bias.judges.contracts import TargetCapabilities

TARGET_DIR = REPO_ROOT / "configs/targets"


def target_config_files(directory=None) -> dict[str, Path]:
    """Every target YAML in configs/targets/, keyed by its declared target_id."""
    files = {}
    for path in sorted((directory or TARGET_DIR).glob("*.yaml")):
        target_id = load_yaml_mapping(path)["target_id"]
        if target_id in files:
            raise ValueError(f"duplicate target ID: {target_id}")
        files[target_id] = path
    return files


class TargetConfig(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    target_id: str
    provider: Literal[
        "typesafe", "openai_decisions", "cloudflare_workers_ai", "typed_decision_http"
    ]
    api_profile: str
    requested_model: str
    interface_version: str
    adapter_version: Literal["1.0.0"] = "1.0.0"
    capabilities: TargetCapabilities
    evidence_urls: tuple[str, ...]
    version_limitations: str
    weights_revision: str | None = None
    loader_revision: str | None = None
    head_revision: str | None = None
    temperature: float | None = None
    quantization: str | None = None
    max_input_tokens: int | None = None
    serving: dict | None = None


class TargetSnapshot(StrictModel):
    target: TargetConfig
    profile: APIProfile
    config_hash: str

    @model_validator(mode="after")
    def identity(self):
        if (self.profile.provider, self.profile.model_id) != (
            self.target.provider,
            self.target.requested_model,
        ):
            raise ValueError("target and API profile disagree")
        if not self.target.capabilities.text_choice:
            raise ValueError("target does not support text Choice")
        if self.target.capabilities.verification == "planned":
            raise ValueError("target adapter is not offline verified")
        if not self.profile.base_url:
            raise ValueError("target profile has no endpoint")
        return self


def load_target(target_id: str, *, api_config=None) -> TargetSnapshot:
    # No path traversal or arbitrary dynamic imports from a configuration.
    if not target_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in target_id):
        raise ValueError("invalid target ID")
    paths = target_config_files()
    if target_id not in paths:
        raise ValueError(f"unknown target ID: {target_id}")
    target = TargetConfig.model_validate(load_yaml_mapping(paths[target_id]))
    if target.serving is not None and target.serving["loader"] == "backbone":
        version = os.environ.get("DMBE_BACKBONE_TEMPLATE", "v1")
        template = (REPO_ROOT / f"configs/backbone/prompt_{version}.txt").read_text()
        readout = {}
        if version == "v2":
            from decision_bias.judges.backbone import V2_FORM_TEMPLATES

            readout = {
                "readout": "multi_form_v1",
                "form_templates": list(V2_FORM_TEMPLATES),
            }
        target = target.model_copy(
            update={
                "interface_version": target.interface_version.replace(
                    ".v1:", ".v2m:" if version == "v2" else ".v1:"
                ),
                "serving": {
                    **target.serving,
                    "template": version,
                    "template_sha256": sha256_text(template),
                    **readout,
                },
            }
        )
    config = api_config or load_api_config()
    if target.api_profile not in config.profiles:
        raise ValueError("unknown API profile")
    profile = config.profiles[target.api_profile]
    if profile.model_id is None:
        # The model is named once, in the target; the profile only says how to connect.
        profile = profile.model_copy(update={"model_id": target.requested_model})
    return TargetSnapshot(
        target=target,
        profile=profile,
        config_hash=sha256_text(canonical_json({"target": target, "profile": profile})),
    )
