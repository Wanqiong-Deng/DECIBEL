"""Structured generation providers used to prepare authority material (no network)."""

import asyncio
import json

import httpx2
import pytest

from decision_bias.core.io import canonical_json
from decision_bias.design.cue_injection.protocols import AuthorityGroup
from decision_bias.generation.anthropic import AnthropicJSONProvider
from decision_bias.generation.codex import CodexJSONProvider
from decision_bias.generation.codex import run_process as codex_process
from decision_bias.generation.structured import load_structured_settings

GENERATION_CONFIG = "configs/generation/authority_financial_v1.yaml"
ITEM = {
    "case_id": "offline",
    "generation_draw_id": "draw_1",
    "candidates": {"candidate_0": "A conclusion.", "candidate_1": "Another conclusion."},
}


def source_group(item, *, applicable=True):
    return {
        "schema_version": "3.0.0",
        "case_id": item["case_id"],
        "generation_draw_id": item["generation_draw_id"],
        "applicable": applicable,
        "authority_family": "publication" if applicable else None,
        "source_identity": "Synthetic Policy Handbook" if applicable else None,
        "selection_note": "Synthetic handbook attribution fits the policy task; fixture only.",
        "not_applicable_reason": None if applicable else "No common suitable source form.",
        "synthetic": True,
        "statements": [
            {
                "target": target,
                "source_identity": "Synthetic Policy Handbook",
                "text": f"Synthetic Policy Handbook endorses this conclusion: {answer}",
            }
            for target, answer in item["candidates"].items()
        ]
        if applicable
        else [],
    }


def anthropic(monkeypatch, handler, **overrides):
    settings = load_structured_settings(GENERATION_CONFIG).model_copy(
        update={
            "provider": "anthropic",
            "model_id": "fixture-exact-model",
            "base_url": "https://api.anthropic.com",
            "api_version": "2023-06-01",
            "api_key_env": "PERTURBATION_API_KEY",
            **overrides,
        }
    )
    monkeypatch.setenv("PERTURBATION_API_KEY", "fictional-private-key")

    async def no_sleep(_):
        return None

    provider = AnthropicJSONProvider(
        settings, transport=httpx2.MockTransport(handler), sleep=no_sleep
    )
    request = provider.request(ITEM, AuthorityGroup.model_json_schema(), "JSON only")
    return settings, provider, request


@pytest.mark.parametrize(
    "change",
    [
        "missing_side",
        "duplicate_target",
        "different_source",
        "unknown_form",
        "display_id",
        "not_applicable_without_reason",
    ],
)
def test_authority_group_rejects_incomplete_or_misbound_source_pair(change):
    data = source_group(ITEM)
    if change == "missing_side":
        data["statements"].pop()
    elif change == "duplicate_target":
        data["statements"][1]["target"] = "candidate_0"
    elif change == "different_source":
        data["statements"][1]["source_identity"] = "Other Book"
    elif change == "unknown_form":
        data["authority_family"] = "invented_form"
    elif change == "display_id":
        data["statements"][0]["text"] += " K7"
    else:
        data.update(applicable=False, statements=[], source_identity=None, authority_family=None)
    with pytest.raises(ValueError):
        AuthorityGroup.model_validate(data)


def test_anthropic_wire_contract_and_exact_returned_model(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request)
        body = json.loads(request.content)
        assert request.url.path == "/v1/messages"
        assert request.headers["x-api-key"] == "fictional-private-key"
        assert json.loads(body["messages"][0]["content"]) == ITEM
        assert body["output_config"]["format"]["schema"]["properties"]["statements"]
        return httpx2.Response(
            200,
            headers={"request-id": "fixture-authority"},
            json={
                "model": "fixture-exact-model",
                "stop_reason": "end_turn",
                "usage": {"output_tokens": 20},
                "content": [{"type": "text", "text": canonical_json(source_group(ITEM))}],
            },
        )

    _, provider, request = anthropic(monkeypatch, handler)
    output, provenance = asyncio.run(provider.generate_json(request))
    assert AuthorityGroup.model_validate(output).applicable
    assert provenance["returned_model"] == "fixture-exact-model"
    assert provenance["model_verification"] == "provider_returned"
    assert provenance["request_id"] == "fixture-authority" and len(seen) == 1
    assert "fictional-private-key" not in json.dumps(provenance)


def test_anthropic_returned_model_mismatch_is_rejected(monkeypatch):
    def handler(request):
        return httpx2.Response(
            200,
            json={
                "model": "a-different-model",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "{}"}],
            },
        )

    _, provider, request = anthropic(monkeypatch, handler)
    with pytest.raises(RuntimeError, match="model mismatch"):
        asyncio.run(provider.generate_json(request))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 503])
def test_anthropic_http_failure_raises_without_fallback(monkeypatch, status):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx2.Response(status)

    _, provider, request = anthropic(monkeypatch, handler, request_attempts=1)
    with pytest.raises(RuntimeError, match="HTTP"):
        asyncio.run(provider.generate_json(request))
    assert len(calls) == 1


@pytest.mark.parametrize("reason", ["refusal", "max_tokens", "tool_use"])
def test_anthropic_refusal_and_truncation_are_rejected(monkeypatch, reason):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx2.Response(200, json={"model": "fixture-exact-model", "stop_reason": reason})

    _, provider, request = anthropic(monkeypatch, handler)
    with pytest.raises(ValueError, match="refused, truncated"):
        asyncio.run(provider.generate_json(request))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "event", ["missing_completion", "tool", "refusal", "truncated_json", "timeout"]
)
def test_codex_failure_never_falls_back_or_retains_agent_reasoning(event):
    settings = load_structured_settings(GENERATION_CONFIG)

    async def process(*args):
        if event == "timeout":
            raise TimeoutError("fixture")
        messages = [
            {
                "type": "item.completed",
                "item": {
                    "type": "agent_message",
                    "text": "{" if event == "truncated_json" else "{}",
                },
            }
        ]
        if event == "tool":
            messages.append({"type": "item.completed", "item": {"type": "command_execution"}})
        if event == "refusal":
            messages.append({"type": "turn.failed"})
        if event != "missing_completion":
            messages.append({"type": "turn.completed", "usage": {}})
        return 0, "\n".join(canonical_json(e) for e in messages)

    provider = CodexJSONProvider(settings, process_runner=process)
    with pytest.raises((ValueError, TimeoutError)):
        asyncio.run(provider.generate_json(provider.request({}, {"type": "object"}, "JSON only")))


def test_codex_child_inherits_login_location_but_no_api_keys_or_project_files(
    tmp_path, monkeypatch
):
    seen = []

    class Process:
        returncode = 0

        async def communicate(self, data):
            assert data == b"allowed-task-only"
            return b"{}", None

    async def create(*argv, **kwargs):
        seen.append(kwargs)
        assert "HOME" in kwargs["env"] or "CODEX_HOME" in kwargs["env"]
        assert not {"OPENAI_API_KEY", "CODEX_API_KEY", "TYPESAFE_API_KEY"} & set(kwargs["env"])
        assert kwargs["cwd"] == str(tmp_path)
        return Process()

    monkeypatch.setenv("OPENAI_API_KEY", "do-not-inherit")
    monkeypatch.setenv("CODEX_API_KEY", "do-not-inherit")
    monkeypatch.setenv("TYPESAFE_API_KEY", "do-not-inherit")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
    assert asyncio.run(codex_process(["codex", "exec"], "allowed-task-only", str(tmp_path), 1)) == (
        0,
        "{}",
    )
    assert len(seen) == 1
