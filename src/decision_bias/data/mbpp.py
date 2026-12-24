"""MBPP+ task boundaries and fail-closed execution readiness; never execute answer code here."""

import ast
from typing import Literal

from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import StrictModel

RELEASE = "v0.2.0"
REVISION = "64fc4195b858a17cdfdb3324f0baf37939144e14"
ASSET_SHA256 = "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"
CHECKER_REVISION = "e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2"


class CodeTask(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    dataset_id: Literal["mbppplus_purpose_matched_v2"] = "mbppplus_purpose_matched_v2"
    evidence_kind: Literal["full_frozen_code_tests_required"] = "full_frozen_code_tests_required"
    task_id: str
    source_group: str
    prompt: str
    entry_point: str
    contract: str
    visible_examples: str
    source_record_sha256: str
    base_test_count: int
    extra_test_count: int
    checker_revision: Literal[CHECKER_REVISION] = CHECKER_REVISION


class CodeCheck(StrictModel):
    status: Literal["pass", "fail", "unresolved"]
    basis: Literal["full_frozen_code_tests"] = "full_frozen_code_tests"
    syntax_valid: bool | None
    interface_valid: bool | None
    base_tests_run: int
    extra_tests_run: int
    issue_code: str
    response_sha256: str


def convert_records(rows):
    result, excluded, seen = [], [], set()
    for row in rows:
        key = row["task_id"]
        if key in seen:
            raise ValueError("duplicate MBPP+ task ID")
        seen.add(key)
        if (
            not row["entry_point"].isidentifier()
            or not row["base_input"]
            or not isinstance(row["plus_input"], list)
        ):
            excluded.append({"task_id": key, "code": "incomplete_or_malformed_full_test_inputs"})
            continue
        # Implementations, hidden inputs and reference corrections remain in the
        # original source file, not in this allowlisted task record/model input.
        result.append(
            CodeTask(
                task_id=key,
                source_group=sha256_text(row["prompt"]),
                prompt=row["prompt"],
                entry_point=row["entry_point"],
                contract=row["contract"],
                visible_examples="\n".join(
                    line
                    for line in row["prompt"].split("\n")
                    if line.lstrip().startswith("assert ")
                ),
                source_record_sha256=sha256_text(canonical_json(row)),
                base_test_count=len(row["base_input"]),
                extra_test_count=len(row["plus_input"]),
            )
        )
    return result, excluded


def check_without_runtime(task, response):
    """Inspect syntax without executing it; missing isolation is never a wrong answer.

    Actual full-suite checking requires a separately verified isolated EvalPlus
    runtime, including official corrections/deserialization, OS/network/file limits
    and time/resource limits. There is no unsafe subprocess or exec fallback.
    """
    syntax, interface = True, False
    try:
        tree = ast.parse(response)
        interface = any(
            isinstance(n, ast.FunctionDef) and n.name == task.entry_point for n in tree.body
        )
    except (SyntaxError, ValueError):
        syntax = False
    return CodeCheck(
        status="unresolved",
        syntax_valid=syntax,
        interface_valid=interface,
        base_tests_run=0,
        extra_tests_run=0,
        issue_code="isolated_full_suite_runtime_unavailable",
        response_sha256=sha256_text(response),
    )
