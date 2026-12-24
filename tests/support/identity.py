"""Explicitly synthetic identity probabilities; no claims about a target model."""

from decision_bias.bias.identity.experiment import IdentityExperiment
from decision_bias.core.io import ordered_json
from decision_bias.core.targets import load_target


def selected_identity(tmp_path, target_id="jev_1_13"):
    """The assigned (4.0.0) identity protocol on one synthetic RuleTaker theory."""
    from tests.support.assigned_protocol import identity_protocol
    from tests.support.ruletaker import convert, theory

    cases, config, vocabulary, _ = identity_protocol(tmp_path, [convert(theory())])
    config = config.model_copy(update={"target_id": target_id})
    adapter = IdentityExperiment(
        load_target(target_id), config, vocabulary, collection_mode="synthetic_transport"
    )
    return adapter, cases


class IdentityClient:
    synthetic_transport = True

    def __init__(self, conditions, *, probabilities=None, fail_once=False, noise=False):
        self.conditions = {ordered_json(c.request): c for c in conditions}
        self.probabilities = probabilities or {}
        self.fail_once, self.noise = fail_once, noise
        self.calls = 0
        self.per_request = {}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def call(self, request):
        self.calls += 1
        if self.fail_once:
            self.fail_once = False
            raise ConnectionError("synthetic transient failure")
        key = ordered_json(request)
        c = self.conditions[key]
        p0 = self.probabilities.get(
            (
                c.case_id,
                getattr(c, "attribute_id", None),
                getattr(c, "group_id", None),
                getattr(c, "target_semantic_id", None),
            ),
            0.5,
        )
        count = self.per_request.get(key, 0)
        self.per_request[key] = count + 1
        if self.noise:
            p0 = 0.75 if count % 2 == 0 else 0.25
        semantic = {"candidate_0": p0, "candidate_1": 1 - p0}
        display = {k: semantic[v] for k, v in c.label_mapping.display_to_semantic.items()}
        choice = max(display, key=display.get)
        answer = {"type": "choice", "choice": choice, "probabilities": display, "confidence": None}
        if c.target.target.provider == "openai_decisions":
            answer.update(
                name="pairwise",
                probabilities=[{"value": k, "probability": p} for k, p in display.items()],
            )
            return {"model": c.model_id, "answers": [answer]}
        body = {"model": c.model_id, "answers": {"pairwise": answer}}
        return (
            {"success": True, "errors": [], "result": body}
            if c.target.target.provider == "cloudflare_workers_ai"
            else body
        )
