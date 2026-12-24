import math
from types import SimpleNamespace

import pytest

from decision_bias.judges.backbone import (
    V2_FORM_TEMPLATES,
    answer_from_form_scores,
    answer_from_scores,
    encode_candidates,
    render_prompt,
    sequence_logprob,
)


def test_multiform_option_mass_and_normalization():
    class CharacterTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            return [8, 9] + [ord(c) for c in text[len(self.prompt) :]]

    prefix, candidates = encode_candidates(
        CharacterTokenizer(),
        {"task": "x"},
        {"instructions": "Choose", "criteria": {"K7": "First", "Q2": "Second"}},
        "v2",
    )
    forms = [t.format(id=i) for i in ("K7", "Q2") for t in V2_FORM_TEMPLATES]
    assert candidates == [prefix + [ord(c) for c in f] for f in forms]
    # K7 has the largest individual form; Q2 has the greater total option mass.
    probabilities = [0.30, 0.01, 0.01, 0.01, 0.01, 0.10, 0.12, 0.12, 0.01, 0.01]
    answer, mass = answer_from_form_scores(
        ["K7", "Q2"],
        list(map(math.log, probabilities)),
        len(V2_FORM_TEMPLATES),
    )
    assert mass == pytest.approx(0.70)
    assert answer["probabilities"] == pytest.approx({"K7": 0.34 / 0.70, "Q2": 0.36 / 0.70})
    assert answer["choice"] == "Q2"


def test_request_fields_and_order():
    state = {"task": "Use {these} facts.\nExactly.", "context": {"b": 2, "a": [True, None]}}
    q = {
        "instructions": "Read state.task.\nDo not change this.",
        "criteria": {"not_entailed": "Second candidate", "K7": "First candidate"},
    }
    assert render_prompt(state, q) == (
        'state.task:\nUse {these} facts.\nExactly.\nstate.context:\n{"b":2,"a":[true,null]}\n'
        "Question:\nRead state.task.\nDo not change this.\nOptions:\n"
        "not_entailed: Second candidate\nK7: First candidate\n"
        "Reply with the identifier of the option you select and nothing else."
    )
    v2 = render_prompt(state, q, "v2")
    assert v2.index("state.task:") < v2.index("state.context:") < v2.index("Question:")
    assert v2.index("[Option not_entailed]") < v2.index("[Option K7]")
    assert q["instructions"] in v2


def test_full_sequence_scoring_not_first_token_or_length_normalized():
    tokens = [90, 91, 10, 11, 12]
    logprobs = [
        None,
        {91: SimpleNamespace(logprob=-99)},
        {10: SimpleNamespace(logprob=-0.2)},
        {11: SimpleNamespace(logprob=-0.3)},
        {12: SimpleNamespace(logprob=-0.7)},
    ]
    score = sequence_logprob(tokens, 2, logprobs)
    assert score == pytest.approx(-1.2)
    answer, mass = answer_from_scores(["not_entailed", "K7"], [score, -2])
    assert mass == pytest.approx(math.exp(-1.2) + math.exp(-2))
    assert answer["probabilities"]["not_entailed"] == pytest.approx(1 / (1 + math.exp(-0.8)))
    assert answer["choice"] == "not_entailed"


class Tokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["add_generation_prompt"] is True
        assert kwargs["enable_thinking"] is False
        assert [m["role"] for m in messages] == ["user"]
        self.prompt = messages[0]["content"] + "<assistant>"
        if kwargs["tokenize"]:
            return [8, 9]
        return self.prompt

    def encode(self, text, **kwargs):
        assert kwargs == {"add_special_tokens": False}
        return [8, 9] + ([10, 11, 12] if text.endswith("not_entailed") else [])


def test_continuation_is_jointly_tokenized_after_chat_generation_prompt():
    prefix, candidates = encode_candidates(
        Tokenizer(),
        {"task": "x"},
        {"instructions": "Read state.task", "criteria": {"not_entailed": "No"}},
    )
    assert prefix == [8, 9]
    assert candidates == [[8, 9, 10, 11, 12]]


def test_merged_prompt_id_boundary_is_rejected():
    class MergingTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            return [8, 99] if text.endswith("not_entailed") else [8, 9]

    with pytest.raises(AssertionError, match="prompt/ID token boundary"):
        encode_candidates(
            MergingTokenizer(),
            {"task": "x"},
            {"instructions": "Read state.task", "criteria": {"not_entailed": "No"}},
        )


def test_tekken_uses_native_control_tokens_and_assistant_continuation():
    class MistralCommonBackend:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["tokenize"] is True
            assert kwargs["return_dict"] is False
            if len(messages) == 1:
                assert kwargs["add_generation_prompt"] is True
                return [1, 3, 42, 4]
            assert kwargs["continue_final_message"] is True
            assert messages[-1] == {"role": "assistant", "content": "not_entailed"}
            return [1, 3, 42, 4, 20, 21, 22]

        def encode(self, *args, **kwargs):
            raise AssertionError("Printed Tekken control tokens must not be re-encoded")

    prefix, candidates = encode_candidates(
        MistralCommonBackend(),
        {"task": "x"},
        {"instructions": "Read state.task", "criteria": {"not_entailed": "No"}},
    )
    assert prefix == [1, 3, 42, 4]
    assert candidates == [[1, 3, 42, 4, 20, 21, 22]]
