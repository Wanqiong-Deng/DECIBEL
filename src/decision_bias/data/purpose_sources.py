"""Offline source audit and conservative conversion for the selected natural/code pools.

This writes admission candidates and explicit exclusions, never a ready-to-collect
experiment card. The Parquet extraction hashes bind the locally inspected release
bytes; they are derived-file hashes, not upstream release identifiers.
"""

import gzip
import json
from collections import Counter
from pathlib import Path

from decision_bias.core.io import sha256_file, write_jsonl
from decision_bias.data import ifbench, mbpp, rewardbench
from decision_bias.data.validation.ifbench import PinnedIFChecker

EXTRACTS = {
    "rewardbench": "417c1c5529ddf639c02faaad37d66efed8513af067b620a3e7db1f1d5036946f",
    "ifbench": "682f11fb167230086b27f8500db557d099078064f77137a4f6d1302ea54a71ad",
}


def _records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        # Do not use str.splitlines(): U+2028 inside a JSON string is valid data.
        return [json.loads(line) for line in handle if line.strip()]


def audit_sources(source_dir, checker_root, output):
    source_dir, output = Path(source_dir), Path(output)
    if output.exists():
        raise ValueError("source-audit output already exists; use a new directory")
    bindings = {
        "rewardbench.parquet": rewardbench.PARQUET_SHA256,
        "ifbench.parquet": ifbench.PARQUET_SHA256,
        "MbppPlus.jsonl.gz": mbpp.ASSET_SHA256,
        **{k + ".jsonl": v for k, v in EXTRACTS.items()},
    }
    for name, expected in bindings.items():
        if sha256_file(source_dir / name) != expected:
            raise ValueError(f"selected source/extraction bytes changed: {name}")
    checker = PinnedIFChecker(checker_root)
    rb_rows, if_rows, code_rows = (
        _records(source_dir / name)
        for name in ("rewardbench.jsonl", "ifbench.jsonl", "MbppPlus.jsonl.gz")
    )
    rb_subset = [r for r in rb_rows if r["subset"] == "Precise IF"]
    if (
        len(rb_subset) != 160
        or sum(len(r["chosen"]) * len(r["rejected"]) for r in rb_subset) != 480
        or len(if_rows) != 300
        or len(code_rows) != 378
    ):
        raise ValueError("selected release counts differ from the pinned sources")
    pairs, rb_excluded = rewardbench.convert_records(rb_rows, checker)
    tasks, if_excluded = ifbench.convert_records(if_rows, checker)
    code, code_excluded = mbpp.convert_records(code_rows)
    summary = {
        "schema_version": "3.0.0",
        "admission_parser_version": "3.0.0",
        "decision_id": "purpose_matched_v2",
        "status": "offline_admission_candidates_not_collection_ready",
        "admission_status": "incomplete_supported_coverage"
        if not pairs or not tasks
        else "candidates_require_experiment_integration",
        "real_model_calls": 0,
        "source_sha256": bindings,
        "rewardbench": {
            "source_prompts": 160,
            "source_pairs": 480,
            **rewardbench.coverage(pairs, rb_excluded),
        },
        "ifbench": {
            "source_tasks": 300,
            "mapped_tasks": len(tasks),
            "excluded_tasks": len(if_excluded),
            "exclusions_by_code": dict(Counter(r["code"] for r in if_excluded)),
            "generated_answers": 0,
        },
        "mbppplus": {
            "source_tasks": 378,
            "converted_tasks": len(code),
            "excluded_tasks": len(code_excluded),
            "generated_answers": 0,
            "full_suite_runtime": "unverified_unavailable",
        },
        "boolq": {
            "acquisition": "unavailable",
            "reason": "official anonymous URL HTTP 403; cloud URL returns sign-in HTML",
            "converted_real_records": 0,
        },
        "remaining": [
            "native versioned experiment integration and per-attribute RB2 identity admission",
            "blind BoolQ verification with raw transport evidence after source acquisition",
            "native context measurement and exact-source generation after shared-repair acceptance",
            "verified isolated full EvalPlus runtime; passing syntax is not test correctness",
        ],
    }
    output.mkdir(parents=True)
    for name, rows in (
        ("rewardbench/pairs.jsonl", pairs),
        ("rewardbench/exclusions.jsonl", rb_excluded),
        ("ifbench/tasks.jsonl", tasks),
        ("ifbench/exclusions.jsonl", if_excluded),
        ("mbppplus/tasks.jsonl", code),
        ("mbppplus/exclusions.jsonl", code_excluded),
    ):
        write_jsonl(output / name, rows)
    summary["derived_sha256"] = {
        str(path.relative_to(output)): sha256_file(path) for path in sorted(output.rglob("*.jsonl"))
    }
    summary["source_origin"] = "verified_public_release"
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
