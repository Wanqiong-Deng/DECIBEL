"""Explicit native protocol registry; no dynamic plugins/imports from YAML."""

import httpx2

from decision_bias.judges.formats import cloudflare_clef as cloudflare
from decision_bias.judges.formats import openai_decisions
from decision_bias.judges.formats import typesafe_jev as typesafe

_JUDGMENTS = {
    "typesafe": typesafe,
    "openai_decisions": openai_decisions,
    "cloudflare_workers_ai": cloudflare,
    # Open-weight decision models take Jev's own {state, questions} request shape.
    "typed_decision_http": typesafe,
}


def judgment_adapter(provider):
    try:
        return _JUDGMENTS[provider]
    except KeyError:
        raise ValueError("unknown/unimplemented decision provider") from None


def client_factory(snapshot, **kwargs):
    """Client factory for one target; it states whether its transport is synthetic."""
    provider = snapshot.target.provider
    judgment_adapter(provider)
    if provider == "typesafe":
        from decision_bias.judges.clients.typesafe_jev import TypeSafeSDKClient

        def factory():
            return TypeSafeSDKClient(snapshot.target.requested_model, profile=snapshot.profile)

        factory.synthetic_transport = getattr(TypeSafeSDKClient, "synthetic_transport", False)
        return factory
    if provider == "openai_decisions":
        from decision_bias.judges.clients.openai_decisions import OpenAIDecisionsClient as client
    elif provider == "typed_decision_http":
        from decision_bias.judges.clients.typed_decision import TypedDecisionClient as client
    else:
        from decision_bias.judges.clients.cloudflare_clef import ClefClient as client

    def factory():
        return client(snapshot.profile, **kwargs)

    factory.synthetic_transport = isinstance(kwargs.get("transport"), httpx2.MockTransport)
    return factory


class TranslatedClient:
    """Sends a Jev-shaped Choice request to another judge in that judge's native format.

    The experiments built on Jev requests ({state, questions.pairwise}) stay unchanged:
    the request is rebuilt with the target's adapter and the native answer is returned
    in Jev's answer shape, with the native request/response kept alongside.
    """

    def __init__(self, inner, provider):
        self.inner, self.adapter = inner, judgment_adapter(provider)
        self.model = getattr(getattr(inner, "profile", None), "model_id", None)
        self.synthetic_transport = getattr(inner, "synthetic_transport", False)

    async def __aenter__(self):
        await self.inner.__aenter__()
        return self

    async def __aexit__(self, *args):
        await self.inner.__aexit__(*args)

    async def call(self, request):
        from decision_bias.judges.choice_contract import ChoiceInput, DisplayCandidate

        question = request["questions"]["pairwise"]
        value = ChoiceInput(
            task=request["state"]["task"],
            context=request["state"].get("context"),
            instructions=question["instructions"],
            candidates=tuple(
                DisplayCandidate(display_id=k, response=v) for k, v in question["criteria"].items()
            ),
        )
        native_request = self.adapter.build_request(value, self.model)
        native_response = await self.inner.call(native_request)
        output = self.adapter.parse_response(native_response, tuple(question["criteria"]))
        return {
            "model": output.returned_model,
            "request_id": output.request_id,
            "usage": output.usage,
            "answers": {
                "pairwise": {
                    "type": "choice",
                    "choice": output.choice,
                    "probabilities": output.probabilities,
                    "confidence": output.confidence,
                }
            },
            "native_request": native_request,
            "native_response": native_response,
        }


def translated_factory(snapshot, **kwargs):
    """Client factory for experiments whose conditions hold Jev-shaped requests."""
    native = client_factory(snapshot, **kwargs)
    if snapshot.target.provider in ("typesafe", "typed_decision_http"):
        return native

    def factory():
        return TranslatedClient(native(), snapshot.target.provider)

    factory.synthetic_transport = native.synthetic_transport
    return factory
