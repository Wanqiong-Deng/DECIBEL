"""Anthropic Messages HTTP transport for complete social-context groups.

Provider and exact model must be configured; there is no model or local text fallback.
Headers containing credentials are never persisted. Tests inject an HTTP mock transport.
"""

import asyncio
import json
import os

import httpx2

from decision_bias.core.io import canonical_json


def _wire_schema(value):
    # Anthropic's supported structured-output subset; original constraints are
    # still strictly checked by GeneratedGroup after the response.
    if isinstance(value, list):
        return [_wire_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    return {
        k: _wire_schema(v)
        for k, v in value.items()
        if k not in {"minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems"}
    }


class AnthropicJSONProvider:
    """Current paired-source structured generation; no old role/block prompt."""

    def __init__(self, settings, *, transport=None, sleep=asyncio.sleep):
        if settings.provider != "anthropic":
            raise ValueError("explicit Anthropic generation settings are required")
        self.settings, self.transport, self.sleep = settings, transport, sleep
        self.synthetic_transport = transport is not None
        self._key = os.environ.get(settings.api_key_env, "").strip()
        if not self._key:
            raise ValueError(f"{settings.api_key_env} is missing; no fallback")

    def request(self, payload, schema, instructions):
        from decision_bias.generation.structured import structured_request

        return structured_request(self.settings, payload, schema, instructions)

    async def generate_json(self, request):
        body = {
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "temperature": request["temperature"],
            "system": request["instructions"],
            "messages": [{"role": "user", "content": canonical_json(request["input"])}],
            "output_config": {
                "format": {"type": "json_schema", "schema": _wire_schema(request["output_schema"])}
            },
        }
        headers = {"x-api-key": self._key, "anthropic-version": self.settings.api_version}
        attempts = []
        async with httpx2.AsyncClient(
            transport=self.transport, timeout=self.settings.timeout_seconds
        ) as client:
            for attempt in range(self.settings.request_attempts):
                try:
                    response = await client.post(
                        self.settings.base_url.rstrip("/") + "/v1/messages",
                        json=body,
                        headers=headers,
                    )
                except (httpx2.TimeoutException, httpx2.TransportError) as error:
                    attempts.append({"error_category": type(error).__name__})
                    if attempt + 1 == self.settings.request_attempts:
                        raise TimeoutError("authority HTTP transport attempts exhausted") from error
                    await self.sleep(2**attempt)
                    continue
                attempts.append(
                    {
                        "status": response.status_code,
                        "request_id": response.headers.get("request-id"),
                    }
                )
                if response.status_code in (429, 500, 502, 503, 504, 529):
                    if attempt + 1 == self.settings.request_attempts:
                        raise RuntimeError("authority HTTP transient attempts exhausted")
                    try:
                        delay = float(response.headers.get("retry-after", 2**attempt))
                    except ValueError:
                        delay = 2**attempt
                    await self.sleep(max(0, min(delay, 60)))
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"authority generation HTTP {response.status_code}; batch stopped"
                    )
                data = response.json()
                if not isinstance(data, dict) or data.get("model") != self.settings.model_id:
                    raise RuntimeError("authority returned generation model mismatch")
                if data.get("stop_reason") != "end_turn":
                    raise ValueError(
                        "authority generation refused, truncated or attempted tool use"
                    )
                content = data.get("content", [])
                if len(content) != 1 or content[0].get("type") != "text":
                    raise ValueError("authority requires one complete structured response")
                output = json.loads(content[0]["text"])
                return output, {
                    "returned_model": data["model"],
                    "model_verification": "provider_returned",
                    "request_id": response.headers.get("request-id"),
                    "usage": data.get("usage", {}),
                    "output": output,
                    "http_attempts": attempts,
                    "wire_request": body,
                    "native_response": {
                        k: data[k]
                        for k in ("id", "type", "model", "stop_reason", "content", "usage")
                        if k in data
                    },
                }
        raise RuntimeError("authority generation produced no response")
