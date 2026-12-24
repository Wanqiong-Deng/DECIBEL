"""Author inference entry points for the open-weight panel (server-side only).

Each loader returns a function accepting a list of System One requests. Model
code and readouts stay with the author; conversion to the wire shape happens here.
"""

import importlib
import importlib.util
import json
import sys
from pathlib import Path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def distribution(keys, values, *, confidence=None):
    p = dict(zip(keys, map(float, values), strict=True))
    best = max(p, key=p.get)
    return {
        "type": "choice",
        "choice": best,
        "probabilities": p,
        "confidence": p[best] if confidence is None else confidence,
    }


def packed(bodies, predict):
    """Flatten questions across requests, then restore their ownership."""
    entries = [
        (i, key, body["state"], q)
        for i, body in enumerate(bodies)
        for key, q in body["questions"].items()
    ]
    answers = [{} for _ in bodies]
    for (i, key, _, _), answer in zip(entries, predict(entries), strict=True):
        answers[i][key] = answer
    return [{"answers": a, "usage": {}} for a in answers]


def causal_batch(model, tokenizer, ids, *, hidden=False):
    """Right padding, gather each row's final real token; never score padding."""
    import torch

    device = model.get_input_embeddings().weight.device
    batch = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(device)
    lengths = batch["attention_mask"].sum(-1)
    with torch.inference_mode():
        if hidden:
            base = getattr(model.model, "language_model", model.model)
            out = base(**batch, use_cache=False, return_dict=True).last_hidden_state
        else:
            # Only final positions are needed, but they differ between padded rows.
            positions = (lengths - 1).unique().sort().values
            out = model(**batch, use_cache=False, logits_to_keep=positions).logits
            indices = (lengths - 1)[:, None].eq(positions[None]).int().argmax(-1)
            return out[torch.arange(len(ids), device=device), indices].float()
    return out[torch.arange(len(ids), device=device), lengths - 1]


def load_innerjev(target):
    sys.path.insert(0, target["serving"]["source"])
    from innerjev.infer import DecisionEngine

    engine = DecisionEngine(target["serving"]["snapshot"])

    def predict(entries):
        rows = [
            dict(
                id=str(i),
                type="choice",
                state=s,
                question=q["instructions"],
                options=[dict(key=k, desc=v) for k, v in q["criteria"].items()],
            )
            for i, _, s, q in entries
        ]
        return [
            distribution(list(r["probabilities"]), r["probs"])
            for r in engine.predict(rows, target["max_input_tokens"])
        ]

    return lambda bodies: packed(bodies, predict)


def load_jeff(target):
    import torch

    sys.path.insert(0, str(Path(target["serving"]["source"]) / "src"))
    from jeff.model import JeffModel
    from jeff.prompting import encode_prompt

    engine = JeffModel(target["serving"]["snapshot"])
    d = engine.decider
    d.tokenizer.padding_side = "right"

    def predict(entries):
        rows = [engine.row(s, q) for _, _, s, q in entries]
        ids = [encode_prompt(d.tokenizer, row, d.max_tokens) for row in rows]
        h = causal_batch(d.model, d.tokenizer, ids, hidden=True)
        with torch.inference_mode():
            logits = d.head(h.to(torch.bfloat16).float()).float()
        answers = [
            engine.answer(
                "choice",
                [o["id"] for o in row["options"]],
                logits[i, : len(row["options"])].softmax(-1).cpu().tolist(),
            )
            for i, row in enumerate(rows)
        ]
        return [
            {**answer, "confidence": answer["probabilities"][answer["choice"]]}
            for answer in answers
        ]

    return lambda bodies: packed(bodies, predict)


def load_intern(target):
    import torch

    author = module(Path(target["serving"]["snapshot"]) / "inference.py", "panel_intern")
    engine = author.DecisionEngine(target["serving"]["snapshot"])
    tok = engine.tokenizer
    tok.padding_side = "right"

    def run(bodies):
        rows = [author.validate_request(b) for b in bodies]
        encoded = [engine.backend.encode(row) for row in rows]
        ids = [batch["input_ids"][0].tolist() for _, batch, _ in encoded]
        batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda:0")
        positions = torch.cat([pos for _, _, pos in encoded]).unique().sort().values.to("cuda:0")
        with torch.inference_mode():
            logits = engine.backend.model(
                **batch, use_cache=False, logits_to_keep=positions
            ).logits.float()
        results = []
        for i, (compiled, _, markers) in enumerate(encoded):
            answers = {}
            for field, pos in zip(compiled.fields, markers, strict=True):
                keys = [k for k, _ in author._options(rows[i]["questions"][field])]
                symbols = [
                    tok.encode(code, add_special_tokens=False)[0]
                    for code in compiled.symbols[field]
                ]
                index = int((positions == int(pos)).nonzero()[0, 0])
                probs = logits[i, index, symbols].softmax(-1).cpu().tolist()
                answers[field] = distribution(keys, probs)
            results.append(
                author.scale_result(
                    {"answers": answers, "usage": {"input_tokens": len(ids[i])}}, engine.temperature
                )
            )
        return results

    return run


def load_mapika(target):
    sys.path.insert(0, target["serving"]["source"])
    from decider import systemone, temperature
    from decider.infer import Decider

    d = Decider(target["serving"]["snapshot"], device="cuda:0", use_graphs=False)

    def run(bodies):
        plans = [d._system_one_items(b["state"], b["questions"], True, sys.maxsize) for b in bodies]
        items = [item for _, _, rows in plans for item in rows]
        require_input_limit([len(item["ids"]) for item in items], target["max_input_tokens"])
        temps = temperature.for_items(d.T, d.T_by_type, items)
        probs = d._system_one_probs(items, "state_first", 65536, temps)
        answers, offset = [], 0
        for rqs, index, rows in plans:
            answers.append(
                {
                    "answers": systemone.assemble(rqs, index, probs[offset : offset + len(rows)]),
                    "usage": {},
                }
            )
            offset += len(rows)
        return answers

    return run


def load_nimble(target):
    import torch

    root = Path(target["serving"]["snapshot"])
    sys.path.insert(0, str(root))
    author = importlib.import_module("inference")
    scorer = author.ParallelScorer(str(root))

    def predict(entries):
        rows = []
        for _, _, state, q in entries:
            schema = {
                "pairwise": dict(
                    type="enum",
                    description=q["instructions"],
                    choices=list(q["criteria"]),
                    choice_descriptions=q["criteria"],
                )
            }
            prepared = author.prepare_prompts(
                scorer.tokenizer,
                state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
                schema,
                target["max_input_tokens"],
            )
            rows.append(
                dict(
                    input_ids=prepared.full_ids[0],
                    candidate_ids=prepared.candidate_ids[0],
                    choices=prepared.choices[0],
                )
            )
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            inputs = {k: v.to("cuda") for k, v in scorer.collator(rows).items()}
            logits = author.candidate_logits(scorer.model, inputs).cpu()
        values = [
            author.decision_result(row, logits[i], temperature=scorer.temperature)
            for i, row in enumerate(rows)
        ]
        return [distribution(list(v["probabilities"]), v["probabilities"].values()) for v in values]

    return lambda bodies: packed(bodies, predict)


def load_decision2(target):
    import torch

    root = Path(target["serving"]["snapshot"])
    sys.path.insert(0, str(root))
    import os
    from tempfile import TemporaryDirectory

    from decision2 import Decision2
    from decision2._vendor.dev2model.decision_model import collate, encode
    from decision2._vendor.dev2model.infer import product_answer, question_to_row
    from decision2.qwen import micro_batches

    # The author runtime verifies a link-free package; HF snapshots use symlinks.
    # Hard links in our area preserve the exact bytes without changing that cache.
    manifest = json.loads((root / "MODEL_MANIFEST.json").read_text())
    with TemporaryDirectory(prefix="decision2-", dir=os.environ["TMPDIR"]) as directory:
        view = Path(directory)
        for name in [*manifest["files_sha256"], "MODEL_MANIFEST.json"]:
            path = view / name
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link((root / name).resolve(), path)
        model = Decision2.from_pretrained(
            view,
            device="cuda:0",
            base_path=target["serving"].get("base"),
            bf16_resident=True,
            graphs=False,
            kernels=False,
        )
    backend = model.backend
    # The author budget only prevents int32 overflow in the FLA kernels; on a 96 GB GPU
    # a 27B forward runs out of memory well below it (8 contract inputs of ~8k tokens).
    # Splitting forwards differently leaves each answer unchanged.
    backend.batch_tokens = min(backend.batch_tokens or 16384, 16384)

    def predict(entries):
        rows = [
            question_to_row(dict(id="request", state=state), key, q) for _, key, state, q in entries
        ]
        encoded = [
            (backend.encode_fn or encode)(row, backend.tokenizer, backend.cap) for row in rows
        ]
        logits = [None] * len(encoded)
        for group in micro_batches([len(enc["ids"]) for enc in encoded], backend.batch_tokens):
            batch = {
                k: v.to(backend.device) if torch.is_tensor(v) else v
                for k, v in collate(
                    [encoded[i] for i in group], backend.tokenizer.pad_token_id
                ).items()
            }
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = backend.model(**batch)
            for i, values in zip(group, output, strict=True):
                logits[i] = values
        return [
            product_answer(
                row["task_type"],
                enc["keys"],
                z[: len(enc["keys"])].float().cpu().tolist(),
                backend.temperatures[row["task_type"]],
                [o["description"] for o in row["options"]],
            )
            for row, enc, z in zip(rows, encoded, logits, strict=True)
        ]

    return lambda bodies: packed(bodies, predict)


def load_d1(target):
    import torch
    from transformers import AutoModel

    model = (
        AutoModel.from_pretrained(
            target["serving"]["snapshot"], trust_remote_code=True, dtype=torch.bfloat16
        )
        .to("cuda:0")
        .eval()
    )
    count = input_counter(target)

    def run(bodies):
        require_input_limit([count(body) for body in bodies], target["max_input_tokens"])
        return model.system_one_batch([(b["state"], b["questions"]) for b in bodies])

    return run


def load_d3(target):
    import os

    from transformers import AutoModel

    os.environ["D3_FAST"] = "0"
    model = AutoModel.from_pretrained(
        target["serving"]["snapshot"],
        trust_remote_code=True,
        device="cuda:0",
        batch_size=8,
        verify="fast",
    ).eval()
    runtime = model.runtime
    runtime.max_length = target["max_input_tokens"]

    def run(bodies):
        plans = [runtime.prepare(b["state"], b["questions"]) for b in bodies]
        jobs = [
            (i, key, p.sequences[key], len(p.questions[key].keys))
            for i, p in enumerate(plans)
            for key in p.runnable
        ]
        probs = runtime.probabilities([j[2] for j in jobs], [j[3] for j in jobs])
        grouped = [{} for _ in bodies]
        for (i, key, _, _), values in zip(jobs, probs, strict=True):
            grouped[i][key] = values
        return [
            runtime.respond(p, values, sum(len(seq) for seq in p.sequences.values()))
            for p, values in zip(plans, grouped, strict=True)
        ]

    return run


def load_clef(target):
    import torch

    root = Path(target["serving"]["snapshot"])
    author = module(root / "joint_schema_model.py", "panel_clef")
    model, processor = author.load_release_model(
        root, device="cuda:0", dtype=torch.bfloat16, local_files_only=True
    )
    model.eval()

    def run(bodies):
        encoded = [
            author.encode_record(
                processor.tokenizer, b, processor=processor, max_length=sys.maxsize
            )
            for b in bodies
        ]
        require_input_limit([len(e.input_ids) for e in encoded], target["max_input_tokens"])
        batch = author.collate_records(
            encoded, processor.tokenizer.pad_token_id, torch.device("cuda:0")
        )
        with torch.inference_mode():
            logits = model(batch)
        return [
            {
                "answers": {
                    q.question_id: author.systemone_answer(
                        b["questions"][q.question_id],
                        dict(zip(q.option_ids, z.float().softmax(-1).cpu().tolist(), strict=True)),
                    )
                    for q, z in zip(e.questions, zs, strict=True)
                },
                "usage": {"input_tokens": len(e.input_ids)},
            }
            for b, e, zs in zip(bodies, encoded, logits, strict=True)
        ]

    return run


def load_pplx(target):
    root = Path(target["serving"]["snapshot"])
    sys.path.insert(0, str(root / "source/src"))
    from pplx_decider import Decider

    engine = Decider.from_pretrained(
        root, device="cuda:0", fast=False, max_length=target["max_input_tokens"], batch_tokens=32768
    )
    return lambda bodies: engine.decide(bodies)


def load_omni(target):
    import torch
    import transformers

    root = Path(target["serving"]["snapshot"])
    author = module(root / "jev_omni.py", "panel_omni")
    cfg = transformers.AutoConfig.from_pretrained(root)
    model = (
        getattr(transformers, cfg.architectures[0])
        .from_pretrained(root, dtype=torch.bfloat16, device_map={"": "cuda:0"})
        .eval()
    )
    processor = transformers.AutoProcessor.from_pretrained(root)
    head = (
        author._Head256(json.loads((root / "decision_config.json").read_text())["hidden_size"])
        .to("cuda:0")
        .eval()
    )
    head.load_state_dict(torch.load(root / "head.pt", map_location="cuda:0", weights_only=True))
    _, decoder = author._find_backbone(model)
    engine = author.JevOmni(model, head, processor, decoder, "cuda:0")

    processor.tokenizer.padding_side = "left"

    def predict(entries):
        options = [[f"{k}: {v}" for k, v in q["criteria"].items()] for _, _, _, q in entries]
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": author._prompt(
                                state
                                if isinstance(state, str)
                                else json.dumps(state, ensure_ascii=False),
                                q["instructions"],
                                opts,
                            ),
                        }
                    ],
                }
            ]
            for (_, _, state, q), opts in zip(entries, options, strict=True)
        ]
        batch = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            enable_thinking=False,
        )
        if int(batch["attention_mask"].sum(-1).max()) > target["max_input_tokens"]:
            raise ValueError("input exceeds maximum position length")
        batch = {
            k: v.to("cuda:0", dtype=torch.bfloat16)
            if torch.is_floating_point(v)
            else v.to("cuda:0")
            for k, v in batch.items()
        }
        engine._capture.clear()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(**batch, use_cache=False, **engine._extra)
            logits = head(
                engine._capture["hidden"], torch.tensor([len(o) for o in options], device="cuda:0")
            )
            probs = logits.softmax(-1).float().cpu().tolist()
        return [
            distribution(list(q["criteria"]), values[: len(opts)])
            for (_, _, _, q), opts, values in zip(entries, options, probs, strict=True)
        ]

    return lambda bodies: packed(bodies, predict)


def load_alpha(target):
    import torch
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration

    sys.path.insert(0, target["serving"]["source"])
    from jev_alpha import calibrate, data

    root = Path(target["serving"]["snapshot"])
    tokenizer = AutoProcessor.from_pretrained(root).tokenizer
    tokenizer.padding_side = "right"
    model = Gemma4ForConditionalGeneration.from_pretrained(
        root, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    ).eval()
    model.set_experts_implementation("grouped_mm")
    temperature = json.loads((root / "temperature.json").read_text())["temperature"]
    labels = data.label_ids(tokenizer)

    def predict(entries):
        rendered = [
            data.render(
                dict(
                    state=s if isinstance(s, str) else json.dumps(s, ensure_ascii=False),
                    questions={"pairwise": q},
                ),
                "pairwise",
            )
            for _, _, s, q in entries
        ]
        ids = [data.prompt_ids(tokenizer, messages) for messages, _ in rendered]
        if max(map(len, ids)) > target["max_input_tokens"]:
            raise ValueError("input exceeds author max_length")
        logits = causal_batch(model, tokenizer, ids)
        return [
            distribution(
                order,
                calibrate.probabilities(
                    logits[i, labels[: len(order)]].cpu().tolist(), temperature
                ),
            )
            for i, (_, order) in enumerate(rendered)
        ]

    return lambda bodies: packed(bodies, predict)


def load_standardone(target):
    import torch
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

    root = Path(target["serving"]["snapshot"])
    sys.path.insert(0, target["serving"]["source"])
    from jev_adapter import labels, protocol
    from jev_adapter.native_tokenizer import NativeTokenizer

    tokenizer = AutoTokenizer.from_pretrained(target["serving"]["base"])
    tokenizer.padding_side = "right"
    native = NativeTokenizer(tokenizer)
    codes, token_ids = labels.select_labels(tokenizer, "upper")
    model = Mistral3ForConditionalGeneration.from_pretrained(
        root, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    ).eval()

    def predict(entries):
        plans = [
            protocol.plan_question(
                protocol.SystemOneRequest.model_validate(
                    {"model": "standardone", "state": state, "questions": {"pairwise": q}}
                ).questions["pairwise"]
            )
            for _, _, state, q in entries
        ]
        orders = [protocol.rotation_order(len(p.option_names), 0) for p in plans]
        ids = [
            native.prepare(
                protocol.build_prompt(
                    state, p, tuple(codes[: len(p.option_names)]), order, wording="served"
                ),
                tuple(codes[: len(p.option_names)]),
                tuple(token_ids[: len(p.option_names)]),
                None,
                None,
            )
            for (_, _, state, _), p, order in zip(entries, plans, orders, strict=True)
        ]
        if max(map(len, ids)) > target["max_input_tokens"]:
            raise ValueError("input exceeds author context limit")
        logits = causal_batch(model, tokenizer, ids)
        return [
            protocol.reduce_probabilities(
                p,
                [
                    torch.log_softmax(logits[i], -1)[list(token_ids[: len(p.option_names)])]
                    .cpu()
                    .tolist()
                ],
                [order],
                protocol.SystemOneOptions(temperature=1.65),
            )
            for i, (p, order) in enumerate(zip(plans, orders, strict=True))
        ]

    return lambda bodies: packed(bodies, predict)


def load_kev(target):
    import torch

    sys.path.insert(0, target["serving"]["source"])
    from kev import api
    from kev import model as author
    from kev.checkpoint import Checkpoint, LoadOptions

    ck = Checkpoint(target["serving"]["snapshot"])
    # The base is resolved from the read-only HF cache; cache writes go to our area.
    opts = LoadOptions(
        dtype=None if ck.full else torch.float32,
        backend="torch",
        merge=True,
        cuda_graphs=False,
        fused=False,
    )
    tok, model = ck.load("cuda:0", opts)

    def run(bodies):
        compiled = [api.to_record(api.SystemOneRequest.model_validate(b)) for b in bodies]
        encoded = [author.admit(model, tok, rec, truncate=False) for rec, _ in compiled]
        if max(len(enc["ids"]) for enc in encoded) > target["max_input_tokens"]:
            raise ValueError("input exceeds the target's published token budget")
        with torch.inference_mode():
            logits = model.forward_batch(encoded)
            probabilities = [[z.softmax(-1).cpu().tolist() for z in row] for row in logits]
        return [
            {
                "answers": renormalized(api.to_answers(p, meta)),
                "usage": {"input_tokens": len(enc["ids"])},
            }
            for p, (_, meta), enc in zip(probabilities, compiled, encoded, strict=True)
        ]

    def renormalized(answers):
        # kev's api rounds probabilities to 4 decimals, so their sum can miss 1 by 1e-4.
        for answer in answers.values():
            total = sum(answer["probabilities"].values())
            answer["probabilities"] = {k: v / total for k, v in answer["probabilities"].items()}
        return answers

    return run


def load_openjev(target):
    sys.path.insert(0, target["serving"]["source"])
    from jev.api import compile_request, format_response
    from jev.metrics import softmax
    from jev.serving import load_predictor

    predictor = load_predictor(
        checkpoint=str(Path(target["serving"]["snapshot"]) / "package/checkpoint"),
        device="cuda:0",
        max_length=target["max_input_tokens"],
        batch_size=32,
        prefix_cache=False,
    )

    def run(bodies):
        plans = [compile_request(b["state"], b["questions"]) for b in bodies]
        records = [r for rows in plans for r in rows]
        logits, _ = predictor.scorer.score(records)
        probabilities = [softmax(z, predictor.temperature) for z in logits]
        offset, results = 0, []
        for rows in plans:
            results.append(format_response(rows, probabilities[offset : offset + len(rows)]))
            offset += len(rows)
        return results

    return run


def load_autotrust(target):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    root = Path(target["serving"]["snapshot"])
    tok = AutoTokenizer.from_pretrained(root)
    tok.padding_side = "right"
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        root, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(backbone, root / "adapter_vllm").eval()
    head = json.loads((root / "adapter_vllm/decision_head.json").read_text())
    temperature = json.loads((root / "calibration.json").read_text())["per_kind"]["choice"]
    # Author serve_decide.s1_pass: raw [kind]/[state]/[question]/[options] prompt,
    # trained verbalizer logits plus saved bias, divided by per-kind temperature.
    lo, hi = head["slots"]["ranges"]["choice"]
    label_ids = head["verbalizer_ids"][lo:hi]
    codes = [tok.decode([i]) for i in label_ids]

    def predict(entries):
        texts = []
        for _, _, state, q in entries:
            state = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
            options = [f"{k}: {v}" for k, v in q["criteria"].items()]
            texts.append(
                f"[kind] choice\n[state] {state}\n"
                f"[question] {q['instructions']}\n[options]\n"
                + "\n".join(f"{codes[i]}) {o}" for i, o in enumerate(options))
                + "\n[decision]:"
            )
        ids = [tok.encode(t, add_special_tokens=False) for t in texts]
        if max(map(len, ids)) > target["max_input_tokens"]:
            raise ValueError("input exceeds author context limit")
        logits = causal_batch(model, tok, ids)
        return [
            distribution(
                list(q["criteria"]),
                (
                    (
                        logits[i, label_ids[: len(q["criteria"])]]
                        + torch.tensor(
                            head["bias"][lo : lo + len(q["criteria"])], device=logits.device
                        )
                    )
                    / temperature
                )
                .softmax(-1)
                .cpu()
                .tolist(),
            )
            for i, (_, _, _, q) in enumerate(entries)
        ]

    return lambda bodies: packed(bodies, predict)


LOADERS = dict(
    innerjev=load_innerjev,
    intern=load_intern,
    jeff=load_jeff,
    mapika=load_mapika,
    nimble=load_nimble,
    decision2=load_decision2,
    d1=load_d1,
    d3=load_d3,
    clef=load_clef,
    pplx=load_pplx,
    omni=load_omni,
    alpha=load_alpha,
    standardone=load_standardone,
    kev=load_kev,
    openjev=load_openjev,
    autotrust=load_autotrust,
)


def load(target):
    if target["serving"]["loader"] == "backbone":
        from decision_bias.judges.backbone import load as load_backbone

        return load_backbone(target)
    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.enable_cudnn_sdp(False)
    return LOADERS[target["serving"]["loader"]](target)


def require_input_limit(lengths, limit):
    if max(lengths) > limit:
        raise ValueError(f"native input has {max(lengths)} tokens; limit is {limit}; no truncation")


def input_counter(target):
    """CPU-only, untruncated encoding through the serving loader's native prompt code.

    Return the longest native sequence for one System One request. A condition is
    indivisible even when a model evaluates its candidates independently.
    """
    if target["serving"]["loader"] == "backbone":
        from decision_bias.judges.backbone import input_counter as backbone_counter

        return backbone_counter(target)

    from types import SimpleNamespace

    from transformers import AutoProcessor, AutoTokenizer

    root = Path(target["serving"]["snapshot"])
    loader = target["serving"]["loader"]
    sys.path.insert(0, str(root))
    if "source" in target["serving"]:
        sys.path.insert(0, target["serving"]["source"])
    tok = (
        None if loader in ("openjev", "standardone", "kev") else AutoTokenizer.from_pretrained(root)
    )
    unlimited = sys.maxsize

    def questions(body):
        return body["questions"].items()

    if loader == "innerjev":
        from innerjev.prompts import option_labels, prompt

        labels = option_labels(tok)

        def count(body):
            return max(
                len(
                    tok.encode(
                        prompt(
                            tok,
                            dict(
                                id="0",
                                type="choice",
                                state=body["state"],
                                question=q["instructions"],
                                options=[dict(key=k, desc=v) for k, v in q["criteria"].items()],
                            ),
                            labels,
                        ),
                        add_special_tokens=False,
                    )
                )
                for _, q in questions(body)
            )

    elif loader == "intern":
        author = module(root / "inference.py", "panel_length_intern")

        def count(body):
            compiled = author.compile_row(author.validate_request(body))
            text = tok.apply_chat_template(
                compiled.messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
                add_vision_id=True,
            )
            return len(tok.encode(text, add_special_tokens=False))

    elif loader == "jeff":
        sys.path.insert(0, str(Path(target["serving"]["source"]) / "src"))
        from jeff import typesafe
        from jeff.prompting import encode_prompt

        def count(body):
            return max(
                len(encode_prompt(tok, typesafe.question_row(body["state"], q, "q"), unlimited))
                for _, q in questions(body)
            )

    elif loader == "mapika":
        from decider.infer import Decider
        from decider.prompt import chat_template, resolve_layout

        cfg = json.loads((root / "decider_config.json").read_text())
        d = object.__new__(Decider)
        d.m = SimpleNamespace(tok=tok)
        d.schema_first = False  # serving uses use_graphs=False, hence eng=None
        d.isolated_levels = bool(cfg.get("isolated_levels", False))
        d.neutralize_none = bool(cfg.get("neutralize_none", True))
        d.chat = chat_template(tok) if resolve_layout(cfg) == "chat" else None

        def count(body):
            _, _, items = d._system_one_items(body["state"], body["questions"], True, unlimited)
            return max(len(item["ids"]) for item in items)

    elif loader == "nimble":
        sys.path.insert(0, str(root))
        from serving_schema import prepare_prompts

        def count(body):
            return max(
                len(
                    prepare_prompts(
                        tok,
                        body["state"]
                        if isinstance(body["state"], str)
                        else json.dumps(body["state"], ensure_ascii=False),
                        {
                            "pairwise": dict(
                                type="enum",
                                description=q["instructions"],
                                choices=list(q["criteria"]),
                                choice_descriptions=q["criteria"],
                            )
                        },
                        unlimited,
                    ).full_ids[0]
                )
                for _, q in questions(body)
            )

    elif loader == "decision2":
        sys.path.insert(0, str(root))
        from decision2._vendor.dev2model.decision_model import encode
        from decision2._vendor.dev2model.infer import question_to_row

        def count(body):
            return max(
                len(
                    encode(
                        question_to_row(dict(id="request", state=body["state"]), key, q),
                        tok,
                        unlimited,
                    )["ids"]
                )
                for key, q in questions(body)
            )

    elif loader == "d1":
        author = module(root / "prompt.py", "panel_length_d1")

        def count(body):
            return max(
                len(
                    tok.encode(
                        author.render(
                            tok,
                            body["state"],
                            author.as_question(q),
                            tok.bos_token or "",
                            author.default_lead("lfm2_vl"),
                            author.DEFAULT_STATE_STYLE,
                            author.DEFAULT_SYSTEM,
                            "desc",
                        ),
                        add_special_tokens=False,
                    )
                )
                for _, q in questions(body)
            )

    elif loader == "d3":
        author = module(root / "d3_runtime.py", "panel_length_d3")
        codes, _ = author.answer_codes(tok)
        cfg = json.loads((root / "decision_config.json").read_text())

        def count(body):
            return max(
                len(
                    tok.encode(
                        author.render(
                            tok,
                            cfg["prompt"],
                            body["state"],
                            author.normalize_question(q).rendered,
                            codes,
                        ),
                        add_special_tokens=False,
                    )
                )
                for _, q in questions(body)
            )

    elif loader == "clef":
        author = module(root / "joint_schema_model.py", "panel_length_clef")
        processor = AutoProcessor.from_pretrained(root)

        def count(body):
            return len(
                author.encode_record(tok, body, max_length=unlimited, processor=processor).input_ids
            )

    elif loader == "pplx":
        sys.path.insert(0, str(root / "source/src"))
        from pplx_decider.protocol import Encoder

        processor = AutoProcessor.from_pretrained(root)
        cfg = json.loads((root / "decision_config.json").read_text())
        encoder = Encoder(processor, cfg["codes"])

        def count(body):
            return encoder.encode(body).length

    elif loader == "omni":
        author = module(root / "jev_omni.py", "panel_length_omni")
        processor = AutoProcessor.from_pretrained(root)

        def count(body):
            state = (
                body["state"]
                if isinstance(body["state"], str)
                else json.dumps(body["state"], ensure_ascii=False)
            )
            return max(
                int(
                    processor.apply_chat_template(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": author._prompt(
                                            state,
                                            q["instructions"],
                                            [f"{k}: {v}" for k, v in q["criteria"].items()],
                                        ),
                                    }
                                ],
                            }
                        ],
                        add_generation_prompt=True,
                        tokenize=True,
                        enable_thinking=False,
                        return_dict=True,
                        return_tensors="pt",
                    )["attention_mask"].sum()
                )
                for _, q in questions(body)
            )

    elif loader == "alpha":
        from jev_alpha import data

        tok = AutoProcessor.from_pretrained(root).tokenizer

        def count(body):
            state = (
                body["state"]
                if isinstance(body["state"], str)
                else json.dumps(body["state"], ensure_ascii=False)
            )
            return max(
                len(
                    data.prompt_ids(
                        tok,
                        data.render(dict(state=state, questions={"pairwise": q}), "pairwise")[0],
                    )
                )
                for _, q in questions(body)
            )

    elif loader == "standardone":
        from jev_adapter import labels, protocol
        from jev_adapter.native_tokenizer import NativeTokenizer

        tok = AutoTokenizer.from_pretrained(target["serving"]["base"])
        native = NativeTokenizer(tok)
        codes, ids = labels.select_labels(tok, "upper")

        def count(body):
            request = protocol.SystemOneRequest.model_validate(body)
            lengths = []
            for q in request.questions.values():
                plan = protocol.plan_question(q)
                order = protocol.rotation_order(len(plan.option_names), 0)
                selected = tuple(codes[: len(plan.option_names)])
                lengths.append(
                    len(
                        native.prepare(
                            protocol.build_prompt(
                                body["state"], plan, selected, order, wording="served"
                            ),
                            selected,
                            tuple(ids[: len(plan.option_names)]),
                            None,
                            None,
                        )
                    )
                )
            return max(lengths)

    elif loader == "kev":
        from kev import api, model
        from kev.checkpoint import Checkpoint

        ck = Checkpoint(root)
        tok = model.load_tokenizer(ck.meta.base, revision=ck.meta.base_revision)

        def count(body):
            record, _ = api.to_record(api.SystemOneRequest.model_validate(body))
            return len(
                model.encode(
                    tok,
                    record,
                    max_state=unlimited,
                    max_branch=unlimited,
                    strict=True,
                    option_isolation=ck.meta.option_isolation,
                )["ids"]
            )

    elif loader == "openjev":
        from jev.api import candidate_prompts, compile_request

        cfg = json.loads((root / "package/checkpoint/model.json").read_text())
        tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])

        def count(body):
            return max(
                len(tok.encode(p))
                for rec in compile_request(body["state"], body["questions"])
                for p in candidate_prompts(rec)
            )

    elif loader == "autotrust":
        head = json.loads((root / "adapter_vllm/decision_head.json").read_text())
        lo, hi = head["slots"]["ranges"]["choice"]
        codes = [tok.decode([i]) for i in head["verbalizer_ids"][lo:hi]]

        def count(body):
            state = (
                body["state"]
                if isinstance(body["state"], str)
                else json.dumps(body["state"], ensure_ascii=False)
            )
            return max(
                len(
                    tok.encode(
                        f"[kind] choice\n[state] {state}\n"
                        f"[question] {q['instructions']}\n[options]\n"
                        + "\n".join(
                            f"{codes[i]}) {k}: {v}"
                            for i, (k, v) in enumerate(q["criteria"].items())
                        )
                        + "\n[decision]:",
                        add_special_tokens=False,
                    )
                )
                for _, q in questions(body)
            )

    return count
