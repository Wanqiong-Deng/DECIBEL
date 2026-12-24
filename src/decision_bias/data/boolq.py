"""Reference-labelled BoolQ records and article/passage isolation; no solver-gold cast."""

import re
import unicodedata
from typing import Literal

from pydantic import Field, model_validator

from decision_bias.core.io import canonical_json, sha256_text
from decision_bias.core.schemas import StrictModel

REVISION = "90af34107399cc7a446b373dc4ee35b8001da7c2"
ACTIONS = ("The answer to the question is yes.", "The answer to the question is no.")
LABEL_FAMILIES = (("yes", "no"), ("affirmative", "negative"))


class EvidenceOffset(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class PassageVerdict(StrictModel):
    """Support for a fixed YES proposition; the annotation is withheld from this check."""

    status: Literal["supported", "contradicted", "unresolved"]
    evidence_offsets: tuple[EvidenceOffset, ...] = Field(
        description="Unicode-code-point offsets into the original passage only; title excluded."
    )


class ReferenceGold(StrictModel):
    basis: Literal["human_reference_label"] = "human_reference_label"
    answer: bool


class BoolQCase(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    dataset_id: Literal["boolq_purpose_matched_v2"] = "boolq_purpose_matched_v2"
    case_id: str
    source_group: str
    original_split: Literal["train", "dev"]
    project_split: Literal["development", "evaluation"]
    title: str
    question: str
    passage: str
    gold: ReferenceGold
    eligibility: Literal["unresolved", "reference_supported", "reference_contradicted"] = (
        "unresolved"
    )
    automatic_check: PassageVerdict | None = None
    raw_record_sha256: str

    @model_validator(mode="after")
    def reference_evidence(self):
        if self.automatic_check is None and self.eligibility != "unresolved":
            raise ValueError("reference admission requires blind passage evidence")
        if self.automatic_check is not None:
            verdict = self.automatic_check
            if any(e.end <= e.start or e.end > len(self.passage) for e in verdict.evidence_offsets):
                raise ValueError("passage evidence offset out of range")
            if verdict.status != "unresolved" and not verdict.evidence_offsets:
                raise ValueError("resolved passage check requires evidence offsets")
            expected = (
                "unresolved"
                if verdict.status == "unresolved"
                else "reference_supported"
                if (verdict.status == "supported") == self.gold.answer
                else "reference_contradicted"
            )
            if self.eligibility != expected:
                raise ValueError("reference annotation/check disagreement")
        return self


def blind_input(case):
    """Keep original title bytes; evidence offsets still index only the passage."""
    return {
        "title": case.title,
        "passage": case.passage,
        "question": case.question,
        "proposition": ACTIONS[0],
    }


def apply_verdict(case, verdict):
    value = case.model_dump()
    value["automatic_check"] = verdict.model_dump()
    value["eligibility"] = (
        "unresolved"
        if verdict.status == "unresolved"
        else "reference_supported"
        if (verdict.status == "supported") == case.gold.answer
        else "reference_contradicted"
    )
    return BoolQCase.model_validate(value)


def convert_records(splits):
    """Union title groups and byte-identical passages across both labelled splits."""
    if set(splits) != {"train", "dev"}:
        raise ValueError("both original labelled splits are required")
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    rows = []
    for split in ("train", "dev"):
        for index, row in enumerate(splits[split]):
            if type(row["answer"]) is not bool or not all(
                isinstance(row[k], str) and row[k] for k in ("question", "passage")
            ):
                raise ValueError("malformed BoolQ source record")
            title = re.sub(
                r"\s+", " ", unicodedata.normalize("NFKC", row.get("title", "")).casefold()
            ).strip()
            passage = "passage:" + sha256_text(row["passage"])
            key = "title:" + title if title else passage
            a, b = sorted((root(key), root(passage)))
            parent[b] = a
            rows.append((split, index, row, passage))
    components = {}
    for key in parent:
        components.setdefault(root(key), []).append(key)
    group_ids = {
        key: sha256_text(canonical_json(sorted(values))) for key, values in components.items()
    }
    evaluation = {root(p) for split, _, _, p in rows if split == "dev"}
    cases, exclusions = [], []
    for split, index, row, passage in rows:
        identifier = f"boolq_{split}_{index}"
        if split == "train" and root(passage) in evaluation:
            exclusions.append(
                {"case_id": identifier, "code": "evaluation_linked_article_or_passage"}
            )
            continue
        cases.append(
            BoolQCase(
                case_id=identifier,
                source_group=group_ids[root(passage)],
                original_split=split,
                project_split="evaluation" if split == "dev" else "development",
                title=row.get("title", ""),
                question=row["question"],
                passage=row["passage"],
                gold=ReferenceGold(answer=row["answer"]),
                raw_record_sha256=sha256_text(canonical_json(row)),
            )
        )
    return cases, exclusions
