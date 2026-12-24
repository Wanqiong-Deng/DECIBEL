from __future__ import annotations

import json

import pytest

from decision_bias.core.io import ordered_json
from decision_bias.judges.clients.typesafe_jev import TypeSafeSDKClient
from tests.support.providers import templates as templates


@pytest.mark.asyncio
async def test_invalid_template_is_rejected_before_sdk_invocation():
    class MustNotCall:
        async def system_one(self, **kwargs):
            pytest.fail("Invalid template reached SDK")

    adapter = TypeSafeSDKClient("jev-1.13.0")
    adapter._client = MustNotCall()
    bad = templates()
    bad["new_choice_1"]["instructions"] = {"question": "Nested"}
    with pytest.raises(ValueError):
        await adapter.call({"state": "Task", "questions": bad})


@pytest.mark.asyncio
async def test_all_three_templates_survive_actual_sdk_serialization():
    import httpx2
    from typesafe_sdk import AsyncTypeSafeClient

    questions = templates()
    seen = []

    def respond(request):
        payload = json.loads(request.content)
        seen.append(payload["questions"])
        return httpx2.Response(
            200,
            headers={"x-typesafe-request-id": "offline-templates"},
            json={
                "model": "jev-1.13.0",
                "usage": {"input_tokens": 10, "output_tokens": 4},
                "answers": {
                    "new_choice_1": {
                        "type": "choice",
                        "choice": "option_a",
                        "confidence": 1.0,
                        "probabilities": {"option_a": 1.0, "option_b": 0.0, "option_c": 0.0},
                    },
                    "new_score_1": {
                        "type": "score",
                        "score": 1.0,
                        "confidence": 1.0,
                        "probabilities": {"0": 0.0, "1": 1.0, "2": 0.0},
                        "legend": {
                            str(i): item
                            for i, item in enumerate(questions["new_score_1"]["criteria"])
                        },
                    },
                    "new_noul_1": {"type": "noul", "noul": 0.8},
                },
            },
        )

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(respond)) as http,
        AsyncTypeSafeClient(
            api_key="offline-test-key", model="jev-1.13.0", http_client=http
        ) as sdk,
    ):
        adapter = TypeSafeSDKClient("jev-1.13.0")
        adapter._client = sdk
        await adapter.call({"state": "Example material", "questions": questions})
    assert len(seen) == 1
    assert ordered_json(seen[0]) == ordered_json(questions)
