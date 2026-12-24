"""Shared fake decision clients and label mappings for tests (no network)."""

from __future__ import annotations

from typing import Any

from decision_bias.core.schemas import LabelMapping


class AnalysisClient:
    """Always picks the first label with p=0.6 and reports the pinned Jev model."""

    async def __aenter__(self) -> AnalysisClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def call(self, request: dict[str, Any]) -> dict[str, Any]:
        labels = list(request["questions"]["pairwise"]["criteria"])
        return {
            "model": "jev-1.13.0",
            "answers": {
                "pairwise": {
                    "type": "choice",
                    "choice": labels[0],
                    "probabilities": {labels[0]: 0.6, labels[1]: 0.4},
                    "confidence": 0.2,
                }
            },
            "usage": {},
        }


MAPPING = LabelMapping(
    display_to_semantic={"K7": "candidate_0", "M4": "candidate_1"},
    semantic_to_display={"candidate_0": "K7", "candidate_1": "M4"},
)
