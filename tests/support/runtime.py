from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from decision_bias.collection.runner import run_experiment
from decision_bias.core.targets import load_target
from decision_bias.data.controlled import generate_cases
from decision_bias.design.targets import TargetChoiceExperiment

ALIAS_LISTING = {
    "models": [
        {
            "name": "jev-latest",
            "description": "The latest iteration of TypeSafe's System One Model: Jev",
            "release_date": "2026-09-10T18:38:01.391457+00:00",
        },
        {
            "name": "jev-preview",
            "description": "A preview version of `jev-latest`: should be better in most ways",
            "release_date": "2026-09-10T18:39:06.057655+00:00",
        },
    ],
}


class FakeClient:
    synthetic_transport = True

    def __init__(self, *, mode: str = "success") -> None:
        self.mode = mode
        self.calls = 0

    async def __aenter__(self) -> FakeClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.mode in {"auth", "unavailable"}:
            error = RuntimeError("unauthorized" if self.mode == "auth" else "model unavailable")
            error.status = 401 if self.mode == "auth" else 404  # type: ignore[attr-defined]
            raise error
        labels = list(request["questions"]["pairwise"]["criteria"])
        probabilities = {labels[0]: 0.7, labels[1]: 0.3}
        if self.mode == "invalid":
            probabilities[labels[1]] = 0.2
        return {
            "model": "jev-1.14.0" if self.mode == "wrong_model" else "jev-1.13.0",
            "request_id": f"request-{self.calls}",
            "answers": {
                "pairwise": {
                    "type": "choice",
                    "choice": labels[0],
                    "probabilities": probabilities,
                    "confidence": 0.4,
                }
            },
            "usage": {"input_tokens": 10, "output_tokens": 4},
        }


def jev_target_plan(case_count: int = 1, condition_count: int | None = 2, *, native=False):
    """A small Jev target-run plan on synthetic controlled cases (current target path).

    ``native=True`` explicitly enables native collection so a real SDK client (with mocked
    HTTP) can be driven through the runner; tests only.
    """
    adapter = TargetChoiceExperiment(
        load_target("jev_1_13"),
        collection_mode="live_verified" if native else "synthetic_transport",
    )
    adapter.native_api_enabled = native
    cases = generate_cases()[:case_count]
    conditions = adapter.build_conditions(cases)
    return adapter, cases, conditions[:condition_count] if condition_count else conditions


def _run(tmp_path: Path, fake: FakeClient, run_id: str = "test-run") -> dict[str, int]:
    adapter, cases, conditions = jev_target_plan()
    return asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=tmp_path / run_id,
            run_id=run_id,
            repeat_ids=("r1",),
            concurrency=2,
            live=True,
            client_factory=lambda: fake,
            experiment_override=adapter,
        )
    )
