"""Canonical rubric loading and TypeSafe Choice expansion."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from decision_bias.core.config import REPO_ROOT, load_yaml_mapping
from decision_bias.core.io import sha256_file
from decision_bias.judges.formats.typesafe_jev import build_choice_question


def load_rubric(
    rubric_id: str, version: str | None = None, *, primitive: str = "choice"
) -> tuple[dict[str, Any], Path]:
    candidates = sorted((REPO_ROOT / "configs" / "rubrics").glob("*.yaml"))
    registered = {}
    for path in candidates:
        value = load_yaml_mapping(path)
        identity = (value.get("rubric_id"), str(value.get("version")))
        if identity in registered:
            raise ValueError(f"duplicate rubric ID/version: {identity}")
        registered[identity] = (value, path)
    matches = [
        item
        for (identifier, revision), item in registered.items()
        if identifier == rubric_id and (version is None or revision == version)
    ]
    if not matches:
        raise ValueError(f"unknown rubric ID/version: {rubric_id}@{version or '*'}")
    if len(matches) != 1:
        raise ValueError(f"ambiguous rubric version: {rubric_id}; select an explicit version")
    value, path = matches[0]
    if primitive != "choice" or value.get("primitive") != primitive:
        raise ValueError(f"{rubric_id} primitive mismatch; only Choice is executable")
    return value, path


def expand_choice_question(
    rubric_id: str,
    ordered_candidate_ids: Sequence[str],
    responses: dict[str, str] | None = None,
    *,
    rubric_version: str | None = None,
) -> tuple[dict[str, Any], str, str]:
    if len(ordered_candidate_ids) != 2 or len(set(ordered_candidate_ids)) != 2:
        raise ValueError("pairwise Choice requires two unique candidate IDs")
    rubric, path = load_rubric(rubric_id, rubric_version)
    return expand_loaded_choice_question(
        rubric, sha256_file(path), ordered_candidate_ids, responses
    )


def expand_loaded_choice_question(rubric, rubric_hash, ordered_candidate_ids, responses):
    """Expand a validated assembly-local snapshot; executable prose still comes from YAML."""
    if len(ordered_candidate_ids) != 2 or len(set(ordered_candidate_ids)) != 2:
        raise ValueError("pairwise Choice requires two unique candidate IDs")
    template = rubric["criteria_template"]
    if not isinstance(template, str) or template != "{response}":
        raise ValueError("criteria_template must be the exact response string placeholder")
    if responses is None or set(responses) != set(ordered_candidate_ids):
        raise ValueError("native Choice requires exact response text for both option IDs")
    criteria = {
        candidate_id: template.format(response=responses[candidate_id])
        for candidate_id in ordered_candidate_ids
    }
    question = build_choice_question(rubric["instructions"], criteria)
    return question, str(rubric["version"]), rubric_hash
