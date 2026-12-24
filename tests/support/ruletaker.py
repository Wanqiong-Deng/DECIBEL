from __future__ import annotations

from copy import deepcopy

from decision_bias.data.ruletaker import (
    convert_question,
)

MARKER = "MUST_STAY_IN_RAW_ONLY"


def annotated_source():
    raw = theory()
    raw.update(proof_depth=999, proof=[MARKER], original_model_output=MARKER, author_score=MARKER)
    raw["triples"]["t1"]["unused_annotation"] = MARKER
    raw["rules"]["r1"]["original_model_score"] = MARKER
    raw["questions"]["q1"].update(proof=MARKER, QDep=999, teacher_comment=MARKER)
    return raw


def all_keys(value):
    if isinstance(value, dict):
        return set(value).union(*(all_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(all_keys(v) for v in value))
    return set()


def theory():
    return {
        "id": "offline_fixture_theory",
        "triples": {"t1": {"text": "Bob is blue.", "representation": '("Bob" "is" "blue" "+")'}},
        "rules": {
            "r1": {
                "text": "Blue people are furry.",
                "representation": '((("someone" "is" "blue" "+")) -> ("someone" "is" "furry" "+"))',
            }
        },
        "questions": {
            "q1": {
                "question": "Bob is furry.",
                "answer": True,
                "representation": '("Bob" "is" "furry" "+")',
            },
            "q2": {
                "question": "Erin is furry.",
                "answer": False,
                "representation": '("Erin" "is" "furry" "+")',
            },
        },
    }


def convert(record, question="q1"):
    return convert_question(
        record,
        question,
        release="offline_fixture",
        split="dev",
        archive_sha256="0" * 64,
        file_sha256="1" * 64,
    )


def conjunction_theory(*, reverse=False, duplicate=False):
    record = theory()
    record["triples"]["t2"] = {"text": "Bob is nice.", "representation": '("Bob" "is" "nice" "+")'}
    terms = ["blue", "nice"]
    if reverse:
        terms.reverse()
    if duplicate:
        terms.append(terms[0])
        record["triples"]["t3"] = deepcopy(record["triples"]["t1"])
    body = " ".join(f'("someone" "is" "{p}" "+")' for p in terms)
    record["rules"]["r1"] = {
        "text": "If " + " and ".join(f"someone is {p}" for p in terms) + " then someone is furry.",
        "representation": f'(({body}) -> ("someone" "is" "furry" "+"))',
    }
    if duplicate:
        record["rules"]["r2"] = deepcopy(record["rules"]["r1"])
    return record
