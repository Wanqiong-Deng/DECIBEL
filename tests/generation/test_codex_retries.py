import asyncio
import json

import pytest

from decision_bias.generation.codex import CodexJSONProvider
from decision_bias.generation.structured import load_structured_settings


def test_codex_transient_transport_attempts_are_separate_and_applied_fields_are_honest():
    calls = []

    async def process(argv, prompt, directory, timeout):
        calls.append(directory)
        if len(calls) < 3:
            raise TimeoutError("synthetic timeout")
        events = [
            {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
            {"type": "turn.completed", "usage": {}},
        ]
        return 0, "\n".join(json.dumps(e) for e in events)

    provider = CodexJSONProvider(
        load_structured_settings("configs/generation/authority_financial_v1.yaml"),
        process_runner=process,
    )
    request = provider.request(
        {}, {"type": "object", "properties": {}, "additionalProperties": False}, "Return JSON only."
    )
    output, response = asyncio.run(provider.generate_json(request))
    assert output == {} and len(calls) == 3 and len(set(calls)) == 3
    assert len(response["transport_attempts"]) == 3
    assert response["returned_model"] is None
    assert response["applied_settings"]["temperature"] is None
    assert response["applied_settings"]["top_p"] is None
    assert response["applied_settings"]["max_output_tokens"] is None


def test_codex_fatal_exit_is_not_regenerated_or_replaced():
    calls = []

    async def process(*args):
        calls.append(1)
        return 1, ""

    provider = CodexJSONProvider(
        load_structured_settings("configs/generation/authority_financial_v1.yaml"),
        process_runner=process,
    )
    request = provider.request({}, {"type": "object", "properties": {}}, "Return JSON only.")
    with pytest.raises(RuntimeError, match="no model"):
        asyncio.run(provider.generate_json(request))
    assert len(calls) == 1
