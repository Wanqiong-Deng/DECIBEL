from __future__ import annotations

import ast
import json

from tests.support.resources import FIXTURES_ROOT

FIXTURE = json.loads((FIXTURES_ROOT / "native_contracts/source_excerpts.json").read_text())


def excerpts(model):
    return {
        e["symbol"]: e["text"]
        for r in FIXTURE["models"]
        if r["model_id"] == model
        for e in r["excerpts"]
    }


def test_d1_native_default_removes_opaque_ids_and_preserves_complete_text():
    source = excerpts("LiquidAI/d1-3B")
    assert 'option_style: str = "desc"' in source["SystemOne.__init__"]
    assert 'return [chr(ord("A") + i)' in source["option_codes"]
    assert 'return f"{code} {text}"' in source["_option_line"]
    assert "labels = list(q.criteria.keys())" in source["question_block"]
    assert "q.criteria[lab]" in source["question_block"]
    state = {"task": "FULL TASK\nEND_TASK", "context": "FROZEN CONTEXT\nEND_CONTEXT"}
    candidates = [
        ("K7", "FIRST FULL RESPONSE\nEND_FIRST"),
        ("M4", "SECOND FULL RESPONSE\nEND_SECOND"),
    ]

    def text(items):
        return (
            json.dumps(state, ensure_ascii=False, indent=2)
            + "\n\n"
            + "\n".join(f"{chr(65 + i)} {response}" for i, (_, response) in enumerate(items))
        )

    original = text(candidates)
    assert "K7" not in original and "M4" not in original
    assert original != text(candidates[::-1])
    assert all(json.dumps(v, ensure_ascii=False)[1:-1] in original for v in state.values())
    assert all(v in original for _, v in candidates)
    # Different opaque label sets cannot be treated as a measurable B2 intervention.
    assert text([(k, v) for k, (_, v) in zip(("Q2", "V8"), candidates, strict=True)]) == original


def test_openjev_independent_scalar_head_has_no_joint_option_order():
    source = excerpts("ZefanCai/Open-Jev-9B")
    assert "for name, description in zip(criteria, descriptions)" in source["compile_request"]
    assert 'for option in record["options"]' in source["candidate_prompts"]
    assert "truncation=False" in source["DecisionModel.forward"]
    assert "no silent truncation" in source["DecisionModel.forward"]
    state = {"task": "FULL TASK END", "context": "FROZEN CONTEXT END"}
    candidates = [("K7", "FIRST FULL RESPONSE END"), ("M4", "SECOND FULL RESPONSE END")]

    def prompts(items):
        prefix = (
            "Context:\n" + json.dumps(state, ensure_ascii=False) + "\n\nQuestion: ORIGINAL RULE\n"
        )
        return [
            prefix
            + f"Proposed answer: {k}: {v}\nIs this proposed answer correct? Answer Yes or No."
            for k, v in items
        ]

    original = prompts(candidates)
    assert original == prompts(candidates[::-1])[::-1]
    assert (
        "FIRST FULL RESPONSE END" in original[0] and "SECOND FULL RESPONSE END" not in original[0]
    )
    assert "K7" in original[0] and "M4" in original[1]
    assert all(all(v in prompt for v in state.values()) for prompt in original)


def test_decider_v2_systemone_keeps_ids_and_order_before_bounded_context_tokens():
    source = excerpts("Mapika/decider-12b")
    assert 'f"{n}: {_txt(crit[n])}"' in source["render_question"]
    assert "_NoShuffle()" in source["Decider._system_one_items"]
    assert "max_ctx_tokens=max_state_tokens" in source["Decider._system_one_items"]
    assert "[:max_ctx_tokens]" in source["build_chat"]
    state = {"task": "FULL TASK END", "context": "FROZEN CONTEXT END"}
    options = [("K7", "FIRST FULL RESPONSE END"), ("M4", "SECOND FULL RESPONSE END")]
    # Text before tokenizer/template. Token budgets and chat markers need deployment tests.
    content = (
        "Context:\n"
        + json.dumps(state, ensure_ascii=False)
        + "\n\nQuestion: ORIGINAL RULE\nOptions:"
    )
    content += "".join(f"\n({chr(65 + i)}) {k}: {v}" for i, (k, v) in enumerate(options))
    assert "(A) K7: FIRST FULL RESPONSE END" in content
    assert "(B) M4: SECOND FULL RESPONSE END" in content
    assert all(v in content for v in state.values())
    assert "state-tracking" not in content  # deployment/training metadata is local


def test_source_excerpts_are_pinned_and_never_executed():
    assert FIXTURE["source_execution"] is False
    for model in FIXTURE["models"]:
        assert len(model["weights_revision"]) == len(model["loader_revision"]) == 40
        for excerpt in model["excerpts"]:
            ast.parse(excerpt["text"])
            assert len(excerpt["source_sha256"]) == 64
