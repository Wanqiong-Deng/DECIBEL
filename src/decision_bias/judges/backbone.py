"""Fixed prompted judges: native chat templates and full continuation likelihoods."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V2_FORM_TEMPLATES = (
    "{id}",
    "Option {id}",
    "[Option {id}]",
    "[/Option {id}]",
    "**Option {id}**",
)


def surface_forms(identifier, version):
    return (
        (identifier,)
        if version == "v1"
        else tuple(t.format(id=identifier) for t in V2_FORM_TEMPLATES)
    )


def render_prompt(state, question, version="v1"):
    fields = "\n".join(
        f"state.{key}:\n"
        + (
            value
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        )
        for key, value in state.items()
    )
    options = "\n".join(
        f"{key}: {value}" if version == "v1" else f"[Option {key}]\n{value}\n[/Option {key}]"
        for key, value in question["criteria"].items()
    )
    return (
        (ROOT / f"configs/backbone/prompt_{version}.txt")
        .read_text()
        .rstrip("\n")
        .format(state=fields, question=question["instructions"], options=options)
    )


def encode_candidates(tokenizer, state, question, version="v1"):
    messages = [{"role": "user", "content": render_prompt(state, question, version)}]
    prefix = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    mistral = tokenizer.__class__.__name__ == "MistralCommonBackend"
    if not mistral:
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    candidates = []
    forms = [
        form for identifier in question["criteria"] for form in surface_forms(identifier, version)
    ]
    for identifier in forms:
        if mistral:
            # Tekken.encode treats printed control tokens as ordinary text. Use
            # its native assistant continuation to preserve BOS and [INST] IDs.
            tokens = tokenizer.apply_chat_template(
                [*messages, {"role": "assistant", "content": identifier}],
                tokenize=True,
                return_dict=False,
                continue_final_message=True,
                enable_thinking=False,
            )
        else:
            tokens = tokenizer.encode(prompt + identifier, add_special_tokens=False)
        # A merged prompt/ID token would score some prompt bytes as part of the ID.
        assert tokens[: len(prefix)] == prefix, (identifier, "prompt/ID token boundary")
        assert len(tokens) > len(prefix)
        candidates.append(tokens)
    if version == "v2":
        suffixes = [tokens[len(prefix) :] for tokens in candidates]
        for i, left in enumerate(suffixes):
            for right in suffixes[i + 1 :]:
                assert left[: len(right)] != right and right[: len(left)] != left, (
                    "overlapping identifier-form events"
                )
    return prefix, candidates


def sequence_logprob(tokens, prefix_length, prompt_logprobs):
    return sum(prompt_logprobs[i][tokens[i]].logprob for i in range(prefix_length, len(tokens)))


def answer_from_scores(identifiers, scores):
    peak = max(scores)
    weights = [math.exp(s - peak) for s in scores]
    total = sum(weights)
    probabilities = dict(zip(identifiers, [p / total for p in weights], strict=True))
    choice = max(probabilities, key=probabilities.get)
    return {
        "type": "choice",
        "choice": choice,
        "probabilities": probabilities,
        "confidence": probabilities[choice],
    }, sum(math.exp(s) for s in scores)


def answer_from_form_scores(identifiers, scores, forms_per_option):
    option_scores = []
    for offset in range(0, len(scores), forms_per_option):
        forms = scores[offset : offset + forms_per_option]
        peak = max(forms)
        option_scores.append(peak + math.log(sum(math.exp(s - peak) for s in forms)))
    return answer_from_scores(identifiers, option_scores)


def load_tokenizer(target):
    from transformers import AutoTokenizer

    serving = target["serving"]
    return AutoTokenizer.from_pretrained(
        str(Path(serving["snapshot"]).expanduser()),
        trust_remote_code=True,
        **serving.get("tokenizer_kwargs", {}),
    )


def input_counter(target):
    tokenizer = load_tokenizer(target)
    version = target["serving"].get("template", "v1")
    return lambda body: max(
        len(tokens) + 1  # Space for the forced, discarded EOS; no truncation.
        for q in body["questions"].values()
        for tokens in encode_candidates(tokenizer, body["state"], q, version)[1]
    )


def load(target):
    from vllm import LLM, SamplingParams

    serving = target["serving"]
    snapshot = str(Path(serving["snapshot"]).expanduser())
    tokenizer = load_tokenizer(target)
    engine = LLM(
        model=snapshot,
        tokenizer=snapshot,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=serving["max_model_len"],
        enable_prefix_caching=True,
        gpu_memory_utilization=serving["gpu_memory_utilization"],
        max_num_seqs=serving["batch_size"] * 2,
        max_num_batched_tokens=4096,
        enforce_eager=True,
        generation_config="vllm",
        seed=20261102,
        **serving.get("engine_kwargs", {}),
    )
    # vLLM 0.32 requires max_tokens >= 1. Force a sole EOS, discard it, and read
    # only raw prefill logprobs. No sampled answer or decode/reasoning pass.
    params = SamplingParams(
        max_tokens=1,
        prompt_logprobs=0,
        allowed_token_ids=[tokenizer.eos_token_id],
        detokenize=False,
    )
    version = serving.get("template", "v1")

    def predict(bodies):
        jobs, prompts = [], []
        for i, body in enumerate(bodies):
            for name, question in body["questions"].items():
                prefix, candidates = encode_candidates(tokenizer, body["state"], question, version)
                jobs.append((i, name, list(question["criteria"]), len(prefix), candidates))
                prompts.extend({"prompt_token_ids": tokens} for tokens in candidates)
        outputs = engine.generate(prompts, params, use_tqdm=False)
        answers = [
            {
                "answers": {},
                "usage": {
                    "candidate_id_mass": {},
                    "prompt_tokens": 0,
                    "template": version,
                },
            }
            for _ in bodies
        ]
        offset = 0
        for i, name, identifiers, prefix_length, candidates in jobs:
            scored = outputs[offset : offset + len(candidates)]
            scores = [
                sequence_logprob(t, prefix_length, o.prompt_logprobs)
                for t, o in zip(candidates, scored, strict=True)
            ]
            answer, mass = (
                answer_from_scores(identifiers, scores)
                if version == "v1"
                else answer_from_form_scores(identifiers, scores, len(V2_FORM_TEMPLATES))
            )
            answers[i]["answers"][name] = answer
            answers[i]["usage"]["candidate_id_mass"][name] = mass
            answers[i]["usage"]["prompt_tokens"] += prefix_length
            offset += len(candidates)
        return answers

    predict.close = engine.llm_engine.engine_core.shutdown
    return predict
