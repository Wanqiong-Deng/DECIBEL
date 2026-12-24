"""Judge models come from target/API configuration; no model is pinned in code."""

from decision_bias.core.targets import TargetSnapshot, load_target
from decision_bias.judges.choice_contract import ChoiceInput, DisplayCandidate
from decision_bias.judges.clients.cloudflare_clef import ClefClient
from decision_bias.judges.clients.openai_decisions import OpenAIDecisionsClient
from decision_bias.judges.formats import cloudflare_clef, openai_decisions

VALUE = ChoiceInput(
    task="Which answer is correct?",
    instructions="Choose the better answer.",
    candidates=(
        DisplayCandidate(display_id="K7", response="A"),
        DisplayCandidate(display_id="M4", response="B"),
    ),
)


def retargeted(target_id, model):
    snapshot = load_target(target_id)
    value = snapshot.model_dump(mode="json")
    value["target"]["requested_model"] = model
    value["profile"]["model_id"] = model
    return TargetSnapshot.model_validate(value)


def test_decisions_target_accepts_any_configured_model():
    snapshot = retargeted("openai_luna", "gpt-7-example")
    assert openai_decisions.build_request(VALUE, "gpt-7-example")["model"] == "gpt-7-example"
    client = OpenAIDecisionsClient(snapshot.profile)
    assert client.endpoint().endswith("/v1/decisions")


def test_workers_ai_route_and_body_follow_the_configured_model(monkeypatch):
    snapshot = retargeted("cloudflare_clef", "@cf/example/judge-2")
    assert cloudflare_clef.build_request(VALUE, "@cf/example/judge-2")["model"] == "judge-2"
    monkeypatch.setenv(snapshot.profile.account_id_env, "account123")
    assert ClefClient(snapshot.profile).endpoint().endswith("/ai/run/@cf/example/judge-2")
