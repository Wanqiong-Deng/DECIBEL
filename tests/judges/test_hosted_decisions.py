from __future__ import annotations

import json

import httpx2
import pytest

from decision_bias.collection.runner import run_experiment
from decision_bias.core.targets import load_target
from decision_bias.data.controlled import generate_cases
from decision_bias.design.targets import TargetChoiceExperiment
from decision_bias.judges.registry import client_factory, translated_factory
from tests.support.providers import native_answer as native_answer


@pytest.mark.parametrize("status", [400, 401, 403, 422, 429, 500, 503])
async def test_bounded_retry_and_terminal_errors(tmp_path, monkeypatch, status):
    snapshot = load_target("openai_luna")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-synthetic")
    monkeypatch.setattr("decision_bias.judges.clients.http_transport.load_local_env", lambda: None)
    calls, sleeps = [], []

    async def handle(request):
        calls.append(request)
        return httpx2.Response(
            status,
            headers={"Retry-After": "0.25"},
            json={"error": "secret-synthetic should never be echoed"},
        )

    async def sleep(delay):
        sleeps.append(delay)

    adapter = TargetChoiceExperiment(snapshot, collection_mode="synthetic_transport")
    cases = generate_cases()[:1]
    conditions = adapter.build_conditions(cases)[:1]
    args = dict(
        cases=cases,
        conditions=conditions,
        run_dir=tmp_path,
        run_id="error",
        repeat_ids=("r1",),
        live=True,
        experiment_override=adapter,
        client_factory=client_factory(
            snapshot, transport=httpx2.MockTransport(handle), sleep=sleep
        ),
    )
    if status in (400, 401, 403, 422):
        with pytest.raises(RuntimeError, match="fatal"):
            await run_experiment(**args)
        assert len(calls) == 1
    else:
        assert (await run_experiment(**args))["failure"] == 1
        assert len(calls) == 3 and sleeps == [0.25, 0.25]
    assert "secret-synthetic" not in (tmp_path / "raw_calls.jsonl").read_text()


@pytest.mark.parametrize("target_id", ["openai_luna", "cloudflare_clef"])
@pytest.mark.parametrize("mode", ["refusal_or_envelope", "unknown_model", "unknown_label"])
async def test_native_invalid_output_is_preserved_as_failure(
    tmp_path, monkeypatch, target_id, mode
):
    snapshot = load_target(target_id)
    monkeypatch.setenv(snapshot.profile.api_key_env, "synthetic-secret")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "synthetic-account")
    monkeypatch.setattr("decision_bias.judges.clients.http_transport.load_local_env", lambda: None)
    adapter = TargetChoiceExperiment(snapshot, collection_mode="synthetic_transport")
    cases = generate_cases()[:1]
    condition = adapter.build_conditions(cases)[0]

    async def handle(request):
        response = native_answer(json.loads(request.content), snapshot.target.provider)
        body = response["result"] if target_id == "cloudflare_clef" else response
        answer = body["answers"][0] if target_id == "openai_luna" else body["answers"]["pairwise"]
        if mode == "refusal_or_envelope":
            if target_id == "openai_luna":
                body["answers"] = [{"name": "pairwise", "type": "refusal"}]
            else:
                response.update(success=False, errors=[{"code": 1, "message": "synthetic failure"}])
        elif mode == "unknown_model":
            body["model"] = "different-model"
        else:
            answer["choice"] = "unknown"
        return httpx2.Response(200, json=response)

    counters = await run_experiment(
        cases=cases,
        conditions=[condition],
        run_dir=tmp_path,
        run_id="invalid",
        repeat_ids=("r1",),
        live=True,
        experiment_override=adapter,
        client_factory=client_factory(snapshot, transport=httpx2.MockTransport(handle)),
    )
    assert counters["failure"] == 1
    raw = json.loads((tmp_path / "raw_calls.jsonl").read_text())
    assert raw["response"] is not None
    assert raw["failure_category"] == (
        "refusal"
        if target_id == "openai_luna" and mode == "refusal_or_envelope"
        else "invalid_response"
    )


@pytest.mark.parametrize("target_id", ["openai_luna", "cloudflare_clef", "jev_1_13"])
def test_registry_factory_states_transport_origin(target_id):
    snapshot = load_target(target_id)
    assert client_factory(snapshot).synthetic_transport is False
    if target_id != "jev_1_13":
        mock = httpx2.MockTransport(lambda request: httpx2.Response(200))
        assert client_factory(snapshot, transport=mock).synthetic_transport is True


async def test_jev_shaped_request_reaches_decisions_natively(monkeypatch):
    from decision_bias.core.schemas import LabelMapping
    from decision_bias.judges.formats.typesafe_jev import build_choice_question, map_choice_response
    from decision_bias.judges.registry import translated_factory

    monkeypatch.setenv("OPENAI_API_KEY", "secret-synthetic")
    monkeypatch.setattr("decision_bias.judges.clients.http_transport.load_local_env", lambda: None)
    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "name": "pairwise",
                        "type": "choice",
                        "choice": "M4",
                        "probabilities": [
                            {"value": "K7", "probability": 0.3},
                            {"value": "M4", "probability": 0.7},
                        ],
                        "confidence": 0.7,
                    }
                ],
            },
        )

    criteria = {"K7": "first answer", "M4": "second answer"}
    request = {
        "state": {"task": "Facts and query", "context": "Most readers chose K7."},
        "questions": {"pairwise": build_choice_question("Pick the correct one.", criteria)},
    }
    factory = translated_factory(load_target("openai_luna"), transport=httpx2.MockTransport(handle))
    assert factory.synthetic_transport is True
    async with factory() as client:
        response = await client.call(request)
    native = sent[0]
    assert native["input"][0]["content"][0]["data"] == request["state"]
    assert [c["value"] for c in native["questions"][0]["choices"]] == ["K7", "M4"]
    assert response["model"] == "gpt-6-luna"
    mapping = LabelMapping(
        display_to_semantic={"K7": "candidate_0", "M4": "candidate_1"},
        semantic_to_display={"candidate_0": "K7", "candidate_1": "M4"},
    )
    choice, probabilities, _ = map_choice_response(response["answers"]["pairwise"], mapping)
    assert (choice, probabilities["candidate_1"]) == ("candidate_1", 0.7)


async def test_open_weight_decision_server_round_trip():
    """A Jev-shaped request reaches a typed-decision server unchanged; its answer parses."""
    from decision_bias.core.schemas import LabelMapping
    from decision_bias.judges.formats.typesafe_jev import build_choice_question, parse_choice_answer

    def system_one(state, questions):  # the shape d1/Decider's official code returns
        (question_id,) = questions
        return {
            "answers": {
                question_id: {
                    "type": "choice",
                    "choice": "M4",
                    "probabilities": {"K7": 0.25, "M4": 0.75},
                    "confidence": 0.75,
                }
            }
        }

    sent = []

    def handle(request):
        body = json.loads(request.content)
        sent.append(body)
        return httpx2.Response(
            200, json={"model": "LiquidAI/d1-3B", **system_one(body["state"], body["questions"])}
        )

    request = {
        "state": {"task": "Facts and query"},
        "questions": {"pairwise": build_choice_question("Pick one.", {"K7": "a", "M4": "b"})},
    }
    factory = translated_factory(load_target("d1_3b"), transport=httpx2.MockTransport(handle))
    async with factory() as client:
        response = await client.call(request)
    assert sent[0] == {"model": "LiquidAI/d1-3B", **request}
    assert response["model"] == "LiquidAI/d1-3B"
    mapping = LabelMapping(
        display_to_semantic={"K7": "candidate_0", "M4": "candidate_1"},
        semantic_to_display={"candidate_0": "K7", "candidate_1": "M4"},
    )
    _, choice, probabilities, confidence = parse_choice_answer(response, "pairwise", mapping)
    assert (choice, probabilities["candidate_1"], confidence) == ("candidate_1", 0.75, 0.75)
