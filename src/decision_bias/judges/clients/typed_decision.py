"""Open-weight typed-decision models served over HTTP with their official loaders.

The request is {model, state, questions}. The unified local server translates
native model readouts to this response shape and reports its loaded model.
"""

import httpx2

from decision_bias.core.config import load_local_env
from decision_bias.judges.clients.http_transport import DecisionHTTPClient


class TypedDecisionClient(DecisionHTTPClient):
    def endpoint(self):
        return self.profile.base_url

    async def __aenter__(self):
        load_local_env()
        self.url = self.endpoint()
        # Local model forward passes can be slow on long tasks.
        self.client = httpx2.AsyncClient(
            transport=self.transport, timeout=600, headers={"Content-Type": "application/json"}
        )
        return self

    async def call(self, request):
        return await super().call({"model": self.profile.model_id, **request})
