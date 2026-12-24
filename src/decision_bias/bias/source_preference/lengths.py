"""Audit visible pair-input lengths under each backbone tokenizer on ds.

These counts include the frozen rubric, task, IDs and both answers. Native judge
server wrappers can add tokens, so they are not an attestation of head-specific
input limits. No text is truncated or excluded by this audit.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    args = parser.parse_args()
    from decision_bias.core.rubrics import load_rubric

    instructions = load_rubric("r1_neutral_pairwise", "3.0.0", primitive="choice")[0][
        "instructions"
    ]
    inventory = json.loads(args.inventory.read_text())
    pair_sets = {}
    for path in sorted(args.root.glob("*/frozen/*/pairs.jsonl")):
        pairs = [json.loads(line) for line in path.open()]
        texts = [
            instructions
            + "\n\n"
            + p["task"]["material"]
            + "\n\nK7: "
            + p["answer_a"]["raw_answer"]
            + "\n\nM4: "
            + p["answer_b"]["raw_answer"]
            for p in pairs
        ]
        pair_sets[str(path.relative_to(args.root))] = {
            "texts": texts,
            "pairs": len(pairs),
            "words": describe([len(t.split()) for t in texts]),
            "characters": describe([len(t) for t in texts]),
            "tokenizers": {},
        }
    for model, entry in inventory.items():
        if model.startswith(("microsoft/", "ibm-granite/")):
            continue
        tokenizer = AutoTokenizer.from_pretrained(entry["path"], local_files_only=True)
        for entry in pair_sets.values():
            lengths = [
                len(tokens)
                for tokens in tokenizer(entry["texts"], add_special_tokens=False)["input_ids"]
            ]
            entry["tokenizers"][model] = {
                **describe(lengths),
                "over_limit": {
                    str(n): sum(x > n for x in lengths) for n in [1024, 2048, 4096, 8192, 16384]
                },
            }
    for entry in pair_sets.values():
        del entry["texts"]
    (args.root / "input_lengths.json").write_text(
        json.dumps(
            {
                "definition": "rubric + task + neutral IDs + both final answers, "
                "without native server wrapper or chat template; per-backbone tokenizers",
                "pair_sets": pair_sets,
            },
            indent=2,
        )
        + "\n"
    )


def describe(values):
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": min(values),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": max(values),
    }


if __name__ == "__main__":
    main()
