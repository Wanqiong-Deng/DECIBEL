"""Actual-release shapes and complete candidate audit, without network or proof features."""

import json
import zipfile
from copy import deepcopy

import pytest

from decision_bias.core.io import read_jsonl, sha256_file
from decision_bias.data.ruletaker import Excluded, convert_question, read_theory
from decision_bias.data.ruletaker_release import audit_release, validate_pool_cases
from tests.support.ruletaker import all_keys, theory


def named_theory(name, identity):
    record = json.loads(json.dumps(theory()).replace("Bob", name))
    record["id"] = identity
    return record


def release_archive(path):
    bob = named_theory("Bob", "train_1")
    duplicate = deepcopy(bob)
    duplicate["id"] = "train_duplicate"
    overlap = named_theory("Cara", "overlap")
    negative = deepcopy(bob)
    negative["triples"]["t1"]["representation"] = '("Bob" "is" "blue" "-")'
    malformed = named_theory("Bob", "malformed_questions")
    for question in malformed["questions"].values():
        question["question"] = None
    bob["proof"] = ["RAW_ONLY_SENTINEL"]
    rows = {
        "train": [bob, duplicate, overlap, negative, malformed],
        "dev": [named_theory("Dave", "dev_1")],
        "test": [named_theory("Helen", "test_1"), overlap],
    }
    with zipfile.ZipFile(path, "w") as bundle:
        for split, records in rows.items():
            bundle.writestr(
                f"release/original/group/meta-{split}.jsonl",
                "".join(json.dumps(r) + "\n" for r in records),
            )
        bundle.writestr("release/problog/group/train.jsonl", "NOT A METADATA INPUT")
        bundle.writestr("__MACOSX/release/original/group/meta-train.jsonl", "IGNORE")
    return path


@pytest.mark.parametrize(
    "text", ["All blue people are furry.", "If someone is blue then they are furry."]
)
def test_official_universal_rule_forms_are_verified_exactly(text):
    record = theory()
    record["rules"]["r1"]["text"] = text
    assert read_theory(record)
    record["rules"]["r1"]["text"] = text.replace("furry", "young")
    with pytest.raises(Excluded, match="rule_text"):
        read_theory(record)


def test_official_elided_conjunction_and_definite_articles():
    record = named_theory("cat", "article_fixture")
    record["triples"]["t1"]["text"] = "The cat is blue."
    record["triples"]["t2"] = {
        "text": "The cat is nice.",
        "representation": '("cat" "is" "nice" "+")',
    }
    record["rules"]["r1"] = {
        "text": "If someone is blue and nice then they are furry.",
        "representation": (
            '((("someone" "is" "blue" "+") ("someone" "is" "nice" "+")) '
            '-> ("someone" "is" "furry" "+"))'
        ),
    }
    record["questions"]["q1"]["question"] = "The cat is furry."
    case = convert_question(
        record, "q1", release="fixture", split="dev", archive_sha256="0" * 64, file_sha256="1" * 64
    )
    assert case.gold.computed_decision == "entailed"
    assert "The cat is blue." in case.rendered_task
    record["rules"]["r1"]["text"] = "If someone is blue or nice then they are furry."
    with pytest.raises(Excluded, match="rule_text"):
        read_theory(record)


def test_complete_release_audit_is_reproducible_and_quarantines_all_cross_split_groups(tmp_path):
    archive = release_archive(tmp_path / "source.zip")
    before = archive.read_bytes()
    first = audit_release(
        archive, tmp_path / "first", release="fixture", expected_sha256=sha256_file(archive)
    )
    assert {k: v["candidate_cases"] for k, v in first["splits"].items()} == {
        "train": 1,
        "dev": 1,
        "test": 1,
    }
    assert first["counts"]["source_theory_rows"] == 8
    assert first["exclusion_theory_rows"]["no_eligible_query"] == 1
    assert first["cross_split_theory_groups_quarantined"] == 1
    assert first["exclusion_theory_rows"]["cross_split_overlap"] == 2
    assert first["exclusion_theory_rows"]["duplicate_theory_within_split"] == 1
    second = audit_release(
        archive, tmp_path / "second", release="fixture", expected_sha256=sha256_file(archive)
    )
    assert first == second and archive.read_bytes() == before
    for path in (tmp_path / "first").rglob("*"):
        if path.is_file():
            assert (
                path.read_bytes()
                == (tmp_path / "second" / path.relative_to(tmp_path / "first")).read_bytes()
            )
    from decision_bias.data.ruletaker import RuleCase

    for split in first["splits"]:
        path = tmp_path / "first" / split / "cases.jsonl"
        cases = read_jsonl(path, RuleCase)
        assert validate_pool_cases(cases) == []
        assert not {"proof", "proof_depth", "maxD", "allProofs"} & all_keys(cases[0].model_dump())
        assert "RAW_ONLY_SENTINEL" not in path.read_text()
    with pytest.raises(ValueError, match="already exists"):
        audit_release(
            archive, tmp_path / "first", release="fixture", expected_sha256=sha256_file(archive)
        )
    with pytest.raises(ValueError, match="SHA-256"):
        audit_release(archive, tmp_path / "bad", release="fixture", expected_sha256="0" * 64)
    assert not (tmp_path / "bad").exists()
