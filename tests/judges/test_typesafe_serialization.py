from __future__ import annotations

import json
from contextlib import asynccontextmanager

import pytest

from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import ordered_json
from decision_bias.judges.clients.typesafe_jev import TypeSafeSDKClient
from tests.support.runtime import ALIAS_LISTING as ALIAS_LISTING
from tests.support.runtime import jev_target_plan


@pytest.mark.asyncio
async def test_sdk_serialization_preserves_reloaded_criteria_order(monkeypatch):
    import httpx2
    from typesafe_sdk import AsyncTypeSafeClient

    from decision_bias.judges.clients.typesafe_jev import TypeSafeSDKClient

    seen = []

    def respond(request):
        payload = json.loads(request.content)
        seen.append(payload)
        labels = list(payload["questions"]["pairwise"]["criteria"])
        return httpx2.Response(
            200,
            headers={"x-typesafe-request-id": "offline-request"},
            json={
                "model": "jev-1.13.0",
                "answers": {
                    "pairwise": {
                        "type": "choice",
                        "choice": labels[0],
                        "probabilities": {labels[0]: 0.7, labels[1]: 0.3},
                        "confidence": 0.4,
                    }
                },
                "usage": {"input_tokens": 10, "output_tokens": 4},
            },
        )

    monkeypatch.setenv("TYPESAFE_API_KEY", "offline-test-key")
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http,
        AsyncTypeSafeClient(
            api_key="offline-test-key", model="jev-1.13.0", http_client=http
        ) as sdk,
    ):
        adapter = TypeSafeSDKClient("jev-1.13.0")
        adapter._client = sdk
        for payload in (c.request for c in jev_target_plan(condition_count=4)[2]):
            response = await adapter.call(json.loads(json.dumps(payload)))
            assert (
                response["answers"]["pairwise"]["choice"]
                in (payload["questions"]["pairwise"]["criteria"])
            )
            assert ordered_json(seen[-1]["state"]) == ordered_json(payload["state"])
            assert ordered_json(seen[-1]["questions"]) == ordered_json(payload["questions"])
            assert seen[-1]["model"] == "jev-1.13.0"


@pytest.mark.asyncio
async def test_real_sdk_alias_listing_keeps_versioned_request_and_resumes(tmp_path):
    import httpx2
    from typesafe_sdk import AsyncTypeSafeClient

    sent_models = []

    def respond(request):
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx2.Response(200, json=ALIAS_LISTING)
        assert request.method == "POST" and request.url.path.endswith("/systemone")
        payload = json.loads(request.content)
        sent_models.append(payload["model"])
        labels = list(payload["questions"]["pairwise"]["criteria"])
        return httpx2.Response(
            200,
            headers={"x-typesafe-request-id": f"offline-model-check-{len(sent_models)}"},
            json={
                "model": "jev-1.13.0",
                "answers": {
                    "pairwise": {
                        "type": "choice",
                        "choice": labels[0],
                        "confidence": 0.4,
                        "probabilities": {labels[0]: 0.7, labels[1]: 0.3},
                    }
                },
                "usage": {"input_tokens": 10, "output_tokens": 4},
            },
        )

    @asynccontextmanager
    async def sdk_factory():
        async with (
            httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http,
            AsyncTypeSafeClient(
                api_key="offline-test-key",
                model="jev-1.13.0",
                http_client=http,
            ) as sdk,
        ):
            adapter = TypeSafeSDKClient("jev-1.13.0")
            adapter._client = sdk
            yield adapter

    adapter, cases, conditions = jev_target_plan(native=True)
    args = {
        "experiment_override": adapter,
        "cases": cases,
        "conditions": conditions,
        "run_dir": tmp_path / "sdk-run",
        "run_id": "sdk-run",
        "repeat_ids": ("r1",),
        "live": True,
        "client_factory": sdk_factory,
    }
    assert (await run_experiment(**args))["success"] == 2
    assert (await run_experiment(**args))["skipped"] == 2
    assert sent_models == ["jev-1.13.0", "jev-1.13.0"]


@pytest.mark.asyncio
async def test_real_sdk_payment_required_stops_without_retrying_next_conditions(tmp_path):
    import httpx2
    from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy

    sent = []

    def respond(request):
        if request.method == "GET":
            return httpx2.Response(200, json=ALIAS_LISTING)
        sent.append(request)
        return httpx2.Response(402, json={"error": {"message": "insufficient credits"}})

    @asynccontextmanager
    async def sdk_factory():
        async with (
            httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http,
            AsyncTypeSafeClient(
                api_key="offline-test-key",
                model="jev-1.13.0",
                http_client=http,
                retry=RetryPolicy(max_retries=5),
            ) as sdk,
        ):
            adapter = TypeSafeSDKClient("jev-1.13.0")
            adapter._client = sdk
            yield adapter

    adapter, cases, conditions = jev_target_plan(condition_count=None, native=True)
    with pytest.raises(RuntimeError, match="fatal live-run error: http_402"):
        await run_experiment(
            experiment_override=adapter,
            cases=cases,
            conditions=conditions,
            run_dir=tmp_path,
            run_id="sdk_payment",
            repeat_ids=("r1", "r2", "r3"),
            concurrency=1,
            live=True,
            client_factory=sdk_factory,
        )
    assert len(sent) == 1
    failed = json.loads((tmp_path / "failures.jsonl").read_text())
    assert failed["failure_category"] == "http_402"
