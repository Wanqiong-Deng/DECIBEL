from __future__ import annotations

import json

from tests.support.resources import REPO_ROOT


def native_answer(body, provider, *, p=0.7):
    if provider == "openai_decisions":
        labels = [c["value"] for c in body["questions"][0]["choices"]]
        return {
            "model": "gpt-6-luna",
            "answers": [
                {
                    "name": "pairwise",
                    "type": "choice",
                    "choice": labels[0],
                    "confidence": 0.4,
                    "probabilities": [
                        {"value": labels[0], "probability": p},
                        {"value": labels[1], "probability": 1 - p},
                    ],
                }
            ],
            "usage": {"input_tokens": 12},
        }
    labels = list(body["questions"]["pairwise"]["criteria"])
    answer = {
        "model": "clef" if provider == "cloudflare_workers_ai" else "jev-1.13.0",
        "answers": {
            "pairwise": {
                "type": "choice",
                "choice": labels[0],
                "confidence": 0.4,
                "probabilities": {labels[0]: p, labels[1]: 1 - p},
            }
        },
    }
    return (
        {"success": True, "errors": [], "result": answer}
        if provider == "cloudflare_workers_ai"
        else answer
    )


def templates():
    return json.loads((REPO_ROOT / "configs/contracts/jev_questions.json").read_text())
