"""Small async HTTP boundary shared by the two hosted native decision APIs."""

import asyncio
from contextlib import suppress
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx2

from decision_bias.core.api_config import credential
from decision_bias.core.config import load_local_env
from decision_bias.core.io import ordered_json
from decision_bias.judges.choice_contract import InvalidChoiceResponse
from decision_bias.judges.contracts import ProviderHTTPError


class DecisionHTTPClient:
    def __init__(self, profile, *, transport=None, sleep=asyncio.sleep, max_retries=2):
        self.profile, self.transport, self.sleep = profile, transport, sleep
        self.synthetic_transport = isinstance(transport, httpx2.MockTransport)
        self.max_retries = max_retries
        self.client = None

    def endpoint(self):
        raise NotImplementedError

    async def __aenter__(self):
        load_local_env()
        self.url = self.endpoint()
        self.client = httpx2.AsyncClient(
            transport=self.transport,
            timeout=60,
            headers={
                "Authorization": "Bearer " + credential(self.profile),
                "Content-Type": "application/json",
            },
        )
        return self

    async def __aexit__(self, *args):
        await self.client.aclose()

    async def call(self, request):
        attempts = []
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.client.post(self.url, content=ordered_json(request).encode())
            except httpx2.TransportError:
                if attempt == self.max_retries:
                    raise ConnectionError("decision transport failed (details redacted)") from None
                attempts.append({"attempt": attempt + 1, "status": "transport_error"})
                await self.sleep(2**attempt)
                continue
            attempts.append({"attempt": attempt + 1, "status": response.status_code})
            retryable = response.status_code == 429 or 500 <= response.status_code <= 599
            if retryable and attempt < self.max_retries:
                retry = response.headers.get("retry-after")
                delay = 2**attempt
                if retry:
                    try:
                        delay = max(0, float(retry))
                    except ValueError:
                        with suppress(ValueError, TypeError):
                            delay = max(
                                0,
                                (parsedate_to_datetime(retry) - datetime.now(UTC)).total_seconds(),
                            )
                await self.sleep(delay)
                continue
            if response.status_code >= 400:
                raise ProviderHTTPError(response.status_code, response={"http_attempts": attempts})
            try:
                body = response.json()
            except ValueError:
                raise InvalidChoiceResponse("provider returned non-JSON data") from None
            if not isinstance(body, dict):
                raise InvalidChoiceResponse("provider returned non-object JSON")
            request_id = response.headers.get("x-request-id") or response.headers.get("cf-ray")
            return {
                **body,
                **({"request_id": request_id} if request_id else {}),
                "_transport": {"attempts": attempts},
            }
        raise AssertionError("unreachable")
