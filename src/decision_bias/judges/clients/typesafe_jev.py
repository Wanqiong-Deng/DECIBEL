"""Narrow adapter around the official asynchronous TypeSafe SDK."""

from __future__ import annotations

import logging
from typing import Any, Protocol

from decision_bias.core.api_config import credential, typesafe_profile
from decision_bias.core.config import load_local_env
from decision_bias.core.schemas import validate_questions


class AsyncJevClient(Protocol):
    async def __aenter__(self) -> AsyncJevClient: ...

    async def __aexit__(self, *args: Any) -> None: ...

    async def call(self, request: dict[str, Any]) -> dict[str, Any]: ...


class TypeSafeSDKClient:
    """TypeSafe SDK 0.7.2 adapter used only at the external API boundary."""

    def __init__(self, model_id: str, *, profile=None, long_context: bool = False) -> None:
        self.profile = profile
        self.model_id = model_id
        self.long_context = long_context
        self._client: Any = None
        self._http_client: Any = None

    async def __aenter__(self) -> TypeSafeSDKClient:
        load_local_env()
        profile = self.profile or typesafe_profile(self.model_id)
        api_key = credential(profile)
        try:
            import httpx2
            from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy
        except ImportError as error:
            raise RuntimeError(
                "Live execution requires typesafe-sdk[http2]==0.7.2; install the project "
                "dependencies."
            ) from error
        logging.getLogger("typesafe_sdk").setLevel(logging.WARNING)
        self._http_client = httpx2.AsyncClient(http2=True)
        self._client = AsyncTypeSafeClient(
            model=self.model_id,
            api_key=api_key,
            base_url=profile.base_url,
            http_client=self._http_client,
            headers=({"TypeSafe-Danger-Zone-Long-Context": "true"} if self.long_context else None),
            retry=RetryPolicy(max_retries=5),
        )
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client is not None:
            await self._client.__aexit__(*args)
        if self._http_client is not None:
            await self._http_client.aclose()

    async def call(self, request: dict[str, Any]) -> dict[str, Any]:
        validate_questions(request.get("questions"))
        result = await self._client.system_one(
            state=request["state"], questions=request["questions"]
        )
        if getattr(result, "raw_http_response", None) is not None:
            raw = result.raw_http_response.json()
        elif hasattr(result, "model_dump"):
            raw = result.model_dump(mode="json")
        else:
            raise RuntimeError("SDK returned an unsupported response type")
        request_id = getattr(result, "request_id", None)
        if request_id is not None and "request_id" not in raw:
            raw["request_id"] = str(request_id)
        return raw
