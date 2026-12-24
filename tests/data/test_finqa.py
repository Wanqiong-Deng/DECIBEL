import copy
import gzip
import json

import pytest

from decision_bias.data.finqa import (
    convert_record,
    convert_release,
    execute,
    report_split,
    rounded,
    validate_case,
)
from tests.support.selected_protocol import financial_record


def test_exact_independent_financial_gold_units_rounding_and_projection():
    record = financial_record()
    case = convert_record(record, original_split="train", source_file_sha256="a" * 64)
    validate_case(case)
    assert case.unit == "percent" and case.exact_value == "20"
    assert case.candidates[0].response == "The answer is 20.00 percent."
    assert "program" not in case.rendered_task and "#0" not in case.rendered_task
    assert "ROUND_HALF_UP" in case.rendered_task
    from fractions import Fraction

    assert rounded(Fraction("1.005"), 2) == "1.01"
    assert rounded(Fraction("-1.005"), 2) == "-1.01"
    changed = copy.deepcopy(record)
    changed["qa"].update(program="subtract(100, 120), divide(#0, 100)", exe_ans=-0.2, answer="-20%")
    with pytest.raises(ValueError, match="semantics"):
        convert_record(changed, original_split="train", source_file_sha256="a" * 64)
    for expression in [
        "__import__('os').system('whoami')",
        "divide(100, const_0)",
        "add(#0, 100)",
        "add(9999, 100)",
    ]:
        with pytest.raises(ValueError):
            execute(expression, "100 120")
    direct = financial_record()
    direct["table"][0][0] = "dollars in millions"
    direct["qa"].update(
        question="what was the change in revenue from 2019 to 2020?",
        program="subtract(120, 100)",
        exe_ans=20,
        answer="20",
    )
    assert (
        convert_record(direct, original_split="dev", source_file_sha256="a" * 64).unit
        == "million dollars"
    )


def test_complete_financial_report_holdout_duplicates_and_raw_preservation(tmp_path):
    paths = {}
    for split in ("train", "dev", "test"):
        records = [financial_record()]
        records[0]["id"] = "EXAMPLE/2020/page_1.pdf-1"
        path = tmp_path / (split + ".json.gz")
        path.write_bytes(gzip.compress(json.dumps(records).encode()))
        paths[split] = path
    original = {k: p.read_bytes() for k, p in paths.items()}
    result = convert_release(paths, tmp_path / "converted", permit_synthetic=True)
    assert result["counts"]["source_records"] == 3
    assert result["exclusions"]["exact_evidence_question_duplicate"] == 2
    assert sum(s["eligible_cases"] for s in result["splits"].values()) == 1
    assert result["splits"][report_split("EXAMPLE/2020")]["eligible_cases"] == 1
    assert all(p.read_bytes() == original[k] for k, p in paths.items())
    with pytest.raises(ValueError, match="exists"):
        convert_release(paths, tmp_path / "converted")
