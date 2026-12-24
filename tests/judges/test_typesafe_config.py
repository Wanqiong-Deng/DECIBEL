from __future__ import annotations

import json

import httpx2
import pytest

from decision_bias.core import api_config
from decision_bias.judges.clients.typesafe_jev import TypeSafeSDKClient
from tests.support.config import catalog as catalog
from tests.support.config import save_config as save_config


@pytest.mark.asyncio
@pytest.mark.parametrize("long_context", [False, True])
async def test_actual_typesafe_sdk_reads_central_profile_without_changing_request_bytes(
    tmp_path,
    monkeypatch,
    long_context,
):
    # Import SDK annotations while httpx2.AsyncClient is still the real class.
    __import__("typesafe_sdk")
    data = catalog()
    data["profiles"]["jev_1_13"]["api_key_env"] = "CUSTOM_JEV_API_KEY"
    path = save_config(tmp_path, data)
    monkeypatch.setattr(api_config, "DEFAULT_API_CONFIG", path)
    monkeypatch.setattr("decision_bias.judges.clients.typesafe_jev.load_local_env", lambda: None)
    monkeypatch.setenv("CUSTOM_JEV_API_KEY", "fictional-sdk-key")
    monkeypatch.delenv("TYPESAFE_BASE_URL", raising=False)
    from tests.support.runtime import jev_target_plan

    condition = jev_target_plan()[2][0]
    sent = []

    def handler(request):
        assert request.url.host == "api.typesafe.ai"
        # The actual SDK chooses its documented authentication header.
        assert any("fictional-sdk-key" in value for value in request.headers.values())
        assert (request.headers.get("TypeSafe-Danger-Zone-Long-Context") == "true") is long_context
        payload = json.loads(request.content)
        sent.append(payload)
        labels = list(condition.request["questions"]["pairwise"]["criteria"])
        return httpx2.Response(
            200,
            headers={"x-typesafe-request-id": "fictional-profile-sdk-request"},
            json={
                "model": "jev-1.13.0",
                "answers": {
                    "pairwise": {
                        "type": "choice",
                        "choice": labels[0],
                        "confidence": 0.5,
                        "probabilities": {labels[0]: 0.6, labels[1]: 0.4},
                    }
                },
                "usage": {},
            },
        )

    real_client = httpx2.AsyncClient
    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        lambda **kwargs: real_client(**kwargs, transport=httpx2.MockTransport(handler)),
    )
    async with TypeSafeSDKClient("jev-1.13.0", long_context=long_context) as client:
        result = await client.call(condition.request)
    assert result["model"] == "jev-1.13.0"
    assert sent[0]["state"] == condition.request["state"]
    assert sent[0]["questions"] == condition.request["questions"]
    assert list(sent[0]["questions"]["pairwise"]["criteria"]) == list(
        condition.request["questions"]["pairwise"]["criteria"]
    )
