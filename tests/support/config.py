from __future__ import annotations

import yaml

from decision_bias.core.api_config import load_api_config


def catalog():
    value = load_api_config().model_dump(mode="json")
    # Existing tests exercise the original unconfigured HTTP catalog explicitly.
    value["roles"]["perturbation_generator"] = "perturbation_llm"
    return value


def save_config(tmp_path, data):
    path = tmp_path / "api.yaml"
    path.write_text(yaml.safe_dump(data))
    return path
