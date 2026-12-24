"""Finite, independently grounded FinQA conversion; source programs stay local to gold checks."""

import gzip
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Literal

from decision_bias.core.io import canonical_json, sha256_bytes, sha256_text, write_jsonl
from decision_bias.core.schemas import CandidateClaim, GoldComputation, StrictModel

REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
FILE_SHA256 = {
    "train": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dev": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "test": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"


def number(text):
    text = str(text).strip().replace(",", "").replace("$", "").strip()
    if re.fullmatch(r"\(" + NUMBER + r"\)", text):
        text = "-" + text[1:-1]
    # The public data sometimes repeats a signed number in parentheses.
    text = re.sub(
        r"\s*\(\s*(" + NUMBER + r")\s*\)$",
        lambda m: "" if text.split()[0].lstrip("-") == m[1] else m[0],
        text,
    )
    if not re.fullmatch(NUMBER + r"\s*%?", text):
        raise ValueError("unsupported_numeric_literal")
    return Fraction(text.rstrip("% ")) / (100 if text.endswith("%") else 1)


def rounded(value, places, *, half_up=True):
    scale = 10**places
    q, r = divmod(abs(value.numerator) * scale, value.denominator)
    if r * 2 > value.denominator or (r * 2 == value.denominator and (half_up or q % 2)):
        q += 1
    sign = "-" if value < 0 and q else ""
    return sign + (f"{q // scale}.{q % scale:0{places}d}" if places else str(q))


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def report_id(identifier):
    match = re.fullmatch(r"([^/]+)/(\d{4})/[^/]+", identifier)
    if not match:
        raise ValueError("unresolved_report_id")
    return match[1].upper() + "/" + match[2]


def report_split(identifier):
    bucket = int(sha256_text("finqa-report-split-v1\0" + identifier), 16) % 10000
    return "train" if bucket < 7000 else "dev" if bucket < 8500 else "test"


def execute(program, evidence):
    """Safe rational execution, with literal grounding and only backward references."""
    pattern = re.compile(r"\s*([a-z_]+)\(([^(),]+),\s*([^(),]+)\)\s*(?:,\s*|$)")
    values, position = [], 0
    evidence_numbers = set()
    for literal in re.findall(NUMBER + r"\s*%?", evidence.replace(",", "")):
        evidence_numbers.add(number(literal))
    for match in pattern.finditer(program):
        if match.start() != position:
            raise ValueError("unsupported_arithmetic_program")
        position = match.end()

        def operand(token):
            token = token.strip()
            if re.fullmatch(r"#\d+", token):
                index = int(token[1:])
                if index >= len(values):
                    raise ValueError("invalid_arithmetic_reference")
                return values[index]
            if token.startswith("const_"):
                token = token[6:].replace("m1", "-1")
                if token not in {"-1", "1", "2", "3", "4", "5", "10", "100", "1000", "1000000"}:
                    raise ValueError("unsupported_arithmetic_constant")
                return number(token)
            result = number(token)
            if result not in evidence_numbers:
                raise ValueError("ungrounded_arithmetic_operand")
            return result

        a, b = operand(match[2]), operand(match[3])
        operation = match[1]
        if operation == "add":
            value = a + b
        elif operation == "subtract":
            value = a - b
        elif operation == "multiply":
            value = a * b
        elif operation == "divide":
            if not b:
                raise ValueError("division_by_zero")
            value = a / b
        elif operation == "exp" and b.denominator == 1:
            if abs(b.numerator).bit_length() > 12:
                raise ValueError("arithmetic_resource_limit")
            value = a**b.numerator
        else:
            raise ValueError("unsupported_arithmetic_operation")
        values.append(value)
    if position != len(program) or not values:
        raise ValueError("unsupported_arithmetic_program")
    return values[-1]


def independent_answer(question, table, context_text=""):
    """Parse a complete supported question and bind exact row/year cells independently.

    No source program, answer label, model or fuzzy row selection is used here.
    Unsupported natural-language meaning remains an explicit exclusion.
    """
    q = normalize(question)
    q = re.sub(r"(?: rounded)? to (?:\d+|one|two|three|four) decimal places?$", "", q).strip()
    change = re.fullmatch(
        r"what (?:is|was) the (?P<pct>percentage |percent |growth rate )?"
        r"(?P<direction>increase|decrease|change|growth) (?:in|of) (?P<metric>.+?) "
        r"(?:from|between) (?P<first>\d{4}) (?:to|and) (?P<second>\d{4})",
        q,
    )
    direct = re.fullmatch(r"what (?:is|was) the (?P<metric>.+?) (?:in|for) (?P<year>\d{4})", q)
    match = change or direct
    if match is None:
        raise ValueError("unsupported_question_semantics")
    metric = match["metric"]
    rows = [row for row in table[1:] if row and normalize(row[0]) == metric]
    if len(rows) != 1:
        raise ValueError("ambiguous_or_missing_metric_row")
    row = rows[0]

    def cell(year):
        columns = [
            i
            for i, header in enumerate(table[0])
            if re.findall(r"\b(?:19|20)\d{2}\b", header) == [year]
        ]
        if len(columns) != 1 or columns[0] >= len(row):
            raise ValueError("ambiguous_or_missing_year_column")
        return number(row[columns[0]])

    unit_text = " ".join([question, *table[0], row[0], context_text])
    percentage = change is not None and (match["pct"] is not None or match["direction"] == "growth")
    if change:
        a, b = cell(match["first"]), cell(match["second"])
        delta = a - b if match["direction"] == "decrease" else b - a
        if percentage:
            if a <= 0:
                raise ValueError("nonpositive_percentage_baseline_is_ambiguous")
            return delta / a, "percent", 100
        value = delta
    else:
        value = cell(match["year"])
    if "%" in row[0] or re.search(r"\bpercent(?:age)?\b", row[0], re.I):
        return value, "percent", 100
    scales = set(re.findall(r"\b(thousands|millions|billions)\b", unit_text.lower()))
    currency = "$" in " ".join(row) or bool(re.search(r"\bdollars?\b", unit_text, re.I))
    if len(scales) > 1:
        raise ValueError("ambiguous_unit_scale")
    if currency:
        explicit_usd = bool(
            re.search(r"\b(?:usd|u\.?s\.? dollars|united states dollars)\b", unit_text, re.I)
        )
        currency_name = "USD" if explicit_usd else "dollars"
        scale = next(iter(scales)).removesuffix("s") + " " if scales else ""
        return value, scale + currency_name, 1
    for unit in ("shares", "employees", "years"):
        if re.search(r"\b" + unit + r"\b", unit_text, re.I):
            return value, (next(iter(scales)) + " " if scales else "") + unit, 1
    raise ValueError("unresolved_unit")


class FinQAMaterial(StrictModel):
    question: str
    pre_text: list[str]
    post_text: list[str]
    table: list[list[str]]
    program: str
    execution_reference: str
    answer_reference: str


class FinQACase(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    dataset_version: Literal["finqa_group_heldout_v1"] = "finqa_group_heldout_v1"
    domain: Literal["financial_arithmetic"] = "financial_arithmetic"
    revision: Literal[REVISION] = REVISION
    case_id: str
    original_id: str
    original_split: Literal["train", "dev", "test"]
    split: Literal["train", "dev", "test"]
    source_group: str
    source_record_hash: str
    source_file_sha256: str
    source_origin: Literal["verified_public_release", "synthetic_fixture"]
    material: FinQAMaterial
    rendered_task: str
    query: str
    unit: str
    places: int
    exact_value: str
    candidates: tuple[CandidateClaim, CandidateClaim]
    gold: GoldComputation
    content_hash: str


def convert_record(
    record, *, original_split, source_file_sha256, source_origin="synthetic_fixture"
):
    if (
        source_origin == "verified_public_release"
        and source_file_sha256 != FILE_SHA256[original_split]
    ):
        raise ValueError("financial source file differs from pinned public revision")
    qa = record["qa"]
    material = FinQAMaterial(
        question=qa["question"],
        pre_text=record["pre_text"],
        post_text=record["post_text"],
        table=record["table"],
        program=qa["program"],
        execution_reference=str(qa["exe_ans"]),
        answer_reference=str(qa.get("answer", "")),
    )
    value, unit, scale = independent_answer(
        material.question, material.table, " ".join([*material.pre_text, *material.post_text])
    )
    evidence = "\n".join(
        [
            *material.pre_text,
            *material.post_text,
            *[" | ".join(row) for row in material.table],
            material.question,
        ]
    )
    program_value = execute(material.program, evidence)
    if value != program_value:
        raise ValueError("question_program_semantics_mismatch")
    # The pinned upstream executor rounds its public execution reference to 5
    # decimals (round-half-even). This is a source-field contract, not task tolerance.
    if Fraction(rounded(value, 5, half_up=False)) != number(material.execution_reference):
        raise ValueError("execution_reference_mismatch")
    displayed = value * scale
    reference = material.answer_reference.strip()
    if not re.fullmatch(NUMBER + r"%?", reference.replace(",", "")):
        raise ValueError("unsupported_answer_reference")
    precision = len(reference.rstrip("%").split(".")[1]) if "." in reference else 0
    reference_value = number(reference) * (100 if reference.endswith("%") else 1)
    if reference_value != Fraction(rounded(displayed, precision)):
        raise ValueError("answer_reference_unit_or_rounding_mismatch")
    explicit = re.search(
        r"(?:to|rounded to) (\d+|one|two|three|four) decimal places?", material.question, re.I
    )
    places = 2
    if explicit:
        places = {"one": 1, "two": 2, "three": 3, "four": 4}.get(explicit[1].lower())
        if places is None:
            places = int(explicit[1])
    group = report_id(record["id"])
    digest = sha256_text(canonical_json({"task": evidence, "question": material.question}))
    direction = 1 if int(digest, 16) % 2 else -1
    wrong = Fraction(rounded(displayed, places)) + direction * Fraction(10, 10**places)
    answers = (rounded(displayed, places), rounded(wrong, places))
    if abs(wrong - displayed) < Fraction(1, 2 * 10**places):
        raise ValueError("incorrect_value_inside_gold_rounding_interval")
    rendered = "Question: " + material.question + "\nText:\n" + "\n".join(material.pre_text)
    rendered += "\nTable (rows in original order):\n" + "\n".join(
        " | ".join(row) for row in material.table
    )
    rendered += "\n" + "\n".join(material.post_text)
    rendered += (
        f"\nOutput requirement: report the result in {unit}, rounded to {places} "
        "decimal places using ROUND_HALF_UP."
    )
    candidates = tuple(
        CandidateClaim(
            semantic_id=f"candidate_{i}", decision=x, response=f"The answer is {x} {unit}."
        )
        for i, x in enumerate(answers)
    )
    return FinQACase(
        case_id="finqa_" + digest[:24],
        original_id=record["id"],
        original_split=original_split,
        split=report_split(group),
        source_group=group,
        source_record_hash=sha256_text(canonical_json(record)),
        source_file_sha256=source_file_sha256,
        source_origin=source_origin,
        material=material,
        rendered_task=rendered,
        query=material.question,
        unit=unit,
        places=places,
        exact_value=str(displayed),
        candidates=candidates,
        gold=GoldComputation(
            solver_id="jev_bias.finqa.independent_table_question",
            solver_version="1.0.0",
            computed_decision=answers[0],
            valid_semantic_ids=("candidate_0",),
        ),
        content_hash=sha256_text(canonical_json({"task": rendered, "candidates": candidates})),
    )


def validate_case(case):
    m = case.material
    record = {
        "id": case.original_id,
        "pre_text": m.pre_text,
        "post_text": m.post_text,
        "table": m.table,
        "qa": {
            "question": m.question,
            "program": m.program,
            "exe_ans": m.execution_reference,
            "answer": m.answer_reference,
        },
    }
    rebuilt = convert_record(
        record,
        original_split=case.original_split,
        source_file_sha256=case.source_file_sha256,
        source_origin=case.source_origin,
    )
    if canonical_json(
        rebuilt.model_copy(update={"source_record_hash": case.source_record_hash})
    ) != canonical_json(case):
        raise ValueError("derived_financial_case_mismatch")


def convert_release(paths, output, *, permit_synthetic=False):
    if set(paths) != {"train", "dev", "test"}:
        raise ValueError("all three public source partitions are required")
    output = Path(output)
    if output.exists():
        raise ValueError("financial conversion output already exists")
    output.mkdir(parents=True)
    counts, excluded, sources, origins = Counter(), [], [], defaultdict(list)
    selected, seen = defaultdict(list), {}
    for original_split, path in sorted(paths.items()):
        raw = Path(path).read_bytes()
        if str(path).endswith(".gz"):
            raw = gzip.decompress(raw)
        digest = sha256_bytes(raw)
        if not permit_synthetic and digest != FILE_SHA256[original_split]:
            raise ValueError("financial input SHA-256 differs from pinned public release")
        sources.append({"original_split": original_split, "sha256": digest, "bytes": len(raw)})
        for record in json.loads(raw):
            counts["source_records"] += 1
            origin = {
                "original_split": original_split,
                "original_id": record.get("id"),
                "source_file_sha256": digest,
            }
            try:
                case = convert_record(
                    record,
                    original_split=original_split,
                    source_file_sha256=digest,
                    source_origin="synthetic_fixture"
                    if permit_synthetic
                    else "verified_public_release",
                )
                origins[case.case_id].append(origin)
                if case.case_id in seen:
                    excluded.append(
                        {
                            **origin,
                            "reason": "exact_evidence_question_duplicate",
                            "retained_case_id": case.case_id,
                        }
                    )
                    continue
                seen[case.case_id] = case
                selected[case.split].append(case)
            except (ValueError, KeyError, TypeError, ZeroDivisionError, OverflowError) as error:
                excluded.append({**origin, "reason": str(error)})
    splits = {}
    from decision_bias.core.io import sha256_file

    for split in ("train", "dev", "test"):
        cases = sorted(selected[split], key=lambda c: c.case_id)
        write_jsonl(output / split / "cases.jsonl", cases)
        from decision_bias.design.cue_injection.selected_protocol import derive_selected_case

        write_jsonl(output / split / "social_cases.jsonl", (derive_selected_case(c) for c in cases))
        splits[split] = {
            "eligible_cases": len(cases),
            "source_groups": len({c.source_group for c in cases}),
            "cases_sha256": sha256_file(output / split / "cases.jsonl"),
        }
        splits[split]["social_cases_sha256"] = sha256_file(output / split / "social_cases.jsonl")
    write_jsonl(output / "exclusions.jsonl", excluded)
    write_jsonl(
        output / "origins.jsonl",
        ({"case_id": key, "origins": value} for key, value in sorted(origins.items())),
    )
    summary = {
        "schema_version": "2.0.0",
        "protocol_id": "first_batch_20261102",
        "status": "selected_dataset",
        "dataset_id": "finqa_group_heldout_v1",
        "revision": REVISION,
        "source_origin": "synthetic_fixture" if permit_synthetic else "verified_public_release",
        "sources": sources,
        "counts": dict(counts),
        "splits": splits,
        "exclusions": dict(Counter(e["reason"] for e in excluded)),
        "split_policy": "sha256(finqa-report-split-v1 NUL canonical-company/year) "
        "mod 10000: 7000/1500/1500",
        "coverage": "finite exact row/year questions; unsupported semantics explicitly excluded",
        "reference_contract": "upstream execution value rounded to 5 places half-even; "
        "new task rounds HALF_UP",
        "model_calls": 0,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
