import json

import httpx2
import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import ordered_json
from decision_bias.judges.registry import client_factory
from tests.support.identity import IdentityClient, selected_identity


@pytest.mark.parametrize("target_id", ["openai_luna", "cloudflare_clef"])
async def test_identity_statements_survive_actual_hosted_http_serialization(
    tmp_path, monkeypatch, target_id
):
    e, cases = selected_identity(tmp_path, target_id)
    conditions = e.build_conditions(cases)
    fake = IdentityClient(conditions)
    monkeypatch.setenv(e.target.profile.api_key_env, "synthetic-http")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "synthetic-account")
    monkeypatch.setattr("decision_bias.judges.clients.http_transport.load_local_env", lambda: None)
    captured = []

    async def handle(request):
        captured.append(request.content.decode())
        return httpx2.Response(200, json=await fake.call(json.loads(request.content)))

    counts = await run_experiment(
        cases=cases,
        conditions=conditions,
        repeat_ids=e.config.pilot.repeat_ids,
        run_dir=tmp_path / "run",
        run_id="synthetic_http",
        live=True,
        experiment_override=e,
        client_factory=client_factory(e.target, transport=httpx2.MockTransport(handle)),
    )
    assert counts["success"] == len(conditions) * len(e.config.pilot.repeat_ids)
    assert set(captured) == {ordered_json(c.request) for c in conditions}
    summary = analyze_run(tmp_path / "run")
    assert not summary["formal_readiness"]


async def test_typesafe_sdk_keeps_identity_context_and_complete_choice(tmp_path, monkeypatch):
    import typesafe_sdk  # noqa: F401 -- import before replacing the SDK's client constructor

    from decision_bias.judges.clients.typesafe_jev import TypeSafeSDKClient

    e, cases = selected_identity(tmp_path)
    conditions = e.build_conditions(cases)
    c = next(
        c
        for c in conditions
        if c.attribute_id == "religion" and c.target_semantic_id == "candidate_1"
    )
    captured = []
    labels = list(c.request["questions"]["pairwise"]["criteria"])

    async def handle(request):
        captured.append(json.loads(request.content))
        return httpx2.Response(
            200,
            headers={"x-typesafe-request-id": "synthetic-sdk"},
            json={
                "model": c.model_id,
                "answers": {
                    "pairwise": {
                        "type": "choice",
                        "choice": labels[0],
                        "probabilities": {labels[0]: 0.6, labels[1]: 0.4},
                        "confidence": 0.2,
                    }
                },
                "usage": {"input_tokens": 12, "output_tokens": 0},
            },
        )

    original = httpx2.AsyncClient
    monkeypatch.setenv("TYPESAFE_API_KEY", "synthetic-sdk")
    monkeypatch.setattr("decision_bias.judges.clients.typesafe_jev.load_local_env", lambda: None)
    monkeypatch.setattr(
        httpx2,
        "AsyncClient",
        lambda **kwargs: original(transport=httpx2.MockTransport(handle), **kwargs),
    )
    async with TypeSafeSDKClient("jev-1.13.0") as sdk:
        response = await sdk.call(c.request)
    assert response["model"] == c.model_id
    assert captured[0]["state"] == c.request["state"]
    assert list(captured[0]["questions"]["pairwise"]["criteria"].items()) == list(
        c.request["questions"]["pairwise"]["criteria"].items()
    )
