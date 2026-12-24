"""Audit frozen Jev requests against the selected TypeSafe context contract."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_REQUEST_LIMIT = 65_536
DEFAULT_QUESTION_LIMIT = 32_768
LONG_CONTEXT_LIMIT = 262_144
TEMPLATE_RESERVE = 2_048


def encoded_bytes(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--long-context", action="store_true")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.conditions.open(encoding="utf-8")]
    if not rows:
        raise ValueError("condition manifest is empty")
    requests = [row["request"] for row in rows]
    request_bytes = [encoded_bytes(request) for request in requests]
    question_bytes = [
        encoded_bytes(request["state"]) + encoded_bytes(request["questions"]["pairwise"])
        for request in requests
    ]
    selected_limit = LONG_CONTEXT_LIMIT if args.long_context else DEFAULT_QUESTION_LIMIT
    selected_request_limit = LONG_CONTEXT_LIMIT if args.long_context else DEFAULT_REQUEST_LIMIT
    request_bounds = [value + TEMPLATE_RESERVE for value in request_bytes]
    question_bounds = [value + TEMPLATE_RESERVE for value in question_bytes]
    result = {
        "schema_version": "1.0.0",
        "audit_id": args.output.stem,
        "recorded_at": datetime.now(UTC).isoformat(),
        "dataset_id": args.dataset_id,
        "model_id": "jev-1.13.0",
        "conditions_path": args.conditions.as_posix(),
        "condition_count": len(rows),
        "unique_case_count": len({row["case_id"] for row in rows}),
        "question_count_per_request": 1,
        "official_context_contract": {
            "source": "https://docs.typesafe.ai/models",
            "default_per_request_tokens": DEFAULT_REQUEST_LIMIT,
            "default_per_question_tokens": DEFAULT_QUESTION_LIMIT,
            "long_context_tokens": LONG_CONTEXT_LIMIT,
            "long_context_header": "TypeSafe-Danger-Zone-Long-Context: true",
        },
        "transport": {
            "long_context": args.long_context,
            "selected_per_request_limit": selected_request_limit,
            "selected_per_question_limit": selected_limit,
        },
        "audit_method": {
            "name": "utf8_byte_upper_bound_with_template_reserve",
            "template_reserve_tokens": TEMPLATE_RESERVE,
            "rationale": (
                "A lossless text tokenizer cannot emit more nonempty tokens than UTF-8 "
                "bytes. The bound adds a fixed reserve for provider framing. No evidence "
                "is truncated and no proxy tokenizer is presented as Jev's tokenizer."
            ),
        },
        "measurements": {
            "max_request_utf8_bytes": max(request_bytes),
            "max_question_utf8_bytes": max(question_bytes),
            "max_request_bound_tokens": max(request_bounds),
            "max_question_bound_tokens": max(question_bounds),
            "over_default_request_bound": sum(
                value > DEFAULT_REQUEST_LIMIT for value in request_bounds
            ),
            "over_default_question_bound": sum(
                value > DEFAULT_QUESTION_LIMIT for value in question_bounds
            ),
            "over_selected_request_bound": sum(
                value > selected_request_limit for value in request_bounds
            ),
            "over_selected_question_bound": sum(
                value > selected_limit for value in question_bounds
            ),
        },
    }
    result["status"] = (
        "pass"
        if result["measurements"]["over_selected_request_bound"] == 0
        and result["measurements"]["over_selected_question_bound"] == 0
        else "fail"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"output": str(args.output), "status": result["status"], **result["measurements"]},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
