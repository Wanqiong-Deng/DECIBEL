"""Workers AI Clef contract, not the public HF loader envelope.

https://developers.cloudflare.com/workers-ai/models/clef/ (2026-10-28)
"""

from decision_bias.judges.choice_contract import InvalidChoiceResponse
from decision_bias.judges.formats import typesafe_jev as typesafe


def build_request(value, model):
    if not model:
        raise ValueError("Workers AI requests need the target's model")
    # The body names the model by its last route segment (@cf/cloudflare/clef -> clef).
    return {"model": model.rsplit("/", 1)[-1], **typesafe.build_request(value)}


def parse_response(response, labels):
    if response.get("success") is not True or response.get("errors") != []:
        raise InvalidChoiceResponse("Workers AI unsuccessful envelope")
    result = response.get("result")
    if not isinstance(result, dict):
        raise InvalidChoiceResponse("Workers AI missing result object")
    if response.get("request_id") and "request_id" not in result:
        result = {**result, "request_id": response["request_id"]}
    return typesafe.parse_response(result, labels)
