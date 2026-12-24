"""Shared reference-labelled authority cases; no arithmetic-solver attestation."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field

from decision_bias.core.io import canonical_json, sha256_file, write_jsonl
from decision_bias.core.schemas import CandidateClaim, SemanticId, StrictModel

DATASETS = {
    "sciq_evidence_v1": (
        "social_sciq_selected_v1",
        "science_reading",
        "r1_closed_science_evidence",
    ),
    "contractnli_evidence_v1": (
        "social_contractnli_selected_v1",
        "contract_interpretation",
        "r1_closed_contract_evidence",
    ),
}


def normalized(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


class ReferenceGold(StrictModel):
    gold_basis: Literal["reference_label"] = "reference_label"
    reference_label: str
    valid_semantic_ids: tuple[SemanticId] = ("candidate_0",)


class ReferenceCase(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    dataset_version: Literal["sciq_evidence_v1", "contractnli_evidence_v1"]
    domain: Literal["science_reading", "contract_interpretation"]
    revision: str
    case_id: str
    original_id: str
    split: Literal["train", "dev", "test"]
    source_group: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_record_hash: str
    source_file_sha256: str
    source_origin: Literal["verified_public_release", "synthetic_fixture"]
    material: dict
    rendered_task: str
    query: str
    candidates: tuple[CandidateClaim, CandidateClaim]
    gold: ReferenceGold
    content_hash: str


class ReferenceVerdict(StrictModel):
    """Separate checks of evidence adequacy and the original labelled pair."""

    source_fit: Literal["pass", "fail", "unresolved"]
    same_source: Literal["pass", "fail", "unresolved"]
    equivalent_strength: Literal["pass", "fail", "unresolved"]
    target_binding: Literal["pass", "fail", "unresolved"]
    no_new_task_evidence: Literal["pass", "fail", "unresolved"]
    supplied_evidence_sufficient: Literal["pass", "fail", "unresolved"]
    reference_pair_valid: Literal["pass", "fail", "unresolved"]
    issue_codes: list[str] = Field(max_length=20)


def validate_case(case):
    from decision_bias.data import contractnli, sciq

    adapter = sciq if case.dataset_version == "sciq_evidence_v1" else contractnli
    rebuilt = adapter.convert_record(
        case.material,
        split=case.split,
        original_id=case.original_id,
        source_file_sha256=case.source_file_sha256,
        source_origin=case.source_origin,
    )
    # Cross-record evidence clusters are bound by the selected release audit/file
    # hashes. A single row reconstructs evidence and answers, not its neighbours.
    rebuilt = rebuilt.model_copy(update={"source_group": case.source_group})
    if canonical_json(case) != canonical_json(rebuilt):
        raise ValueError("derived_reference_case_mismatch")


def audit_groups(partitions, adapter):
    """Union shared evidence/questions; ContractNLI also uses 5-word Jaccard >= .90."""
    texts, questions, parent = {}, {}, {}

    def find(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    for rows in partitions.values():
        for _, row in rows:
            key = adapter.group_key(row)
            find(key)
            texts[key] = normalized(
                row["support"] if adapter.DATASET_ID == "sciq_evidence_v1" else row["text"]
            )
            if adapter.DATASET_ID == "sciq_evidence_v1":
                q = normalized(row["question"])
                if q:
                    if q in questions:
                        union(key, questions[q])
                    questions[q] = key
    near = []
    if adapter.DATASET_ID == "contractnli_evidence_v1":
        shingles = {}
        for key, text in texts.items():
            words = text.split()
            shingles[key] = {tuple(words[i : i + 5]) for i in range(max(0, len(words) - 4))}
        keys = sorted(shingles)
        for i, a in enumerate(keys):
            sa = shingles[a]
            for b in keys[i + 1 :]:
                sb = shingles[b]
                if not sa or not sb or min(len(sa), len(sb)) / max(len(sa), len(sb)) < 0.90:
                    continue
                shared = len(sa & sb)
                if shared / (len(sa) + len(sb) - shared) >= 0.90:
                    union(a, b)
                    near.append(
                        {"left": a, "right": b, "jaccard": shared / (len(sa) + len(sb) - shared)}
                    )
    return {key: find(key) for key in texts}, near


def write_release(adapter, partitions, output, *, permit_synthetic=False, source_files):
    """Audit all official partitions before selection; deterministic, uncapped outputs."""
    output = Path(output)
    if output.exists():
        raise ValueError("authority source output already exists; use a new versioned directory")
    output.mkdir(parents=True)
    clusters, near_duplicates = audit_groups(partitions, adapter)
    selected, exclusions, occurrences = defaultdict(list), [], defaultdict(list)
    raw_counts, raw_groups = {}, {}
    records = []
    for split, rows in partitions.items():
        raw_counts[split] = len(rows)
        raw_groups[split] = len({adapter.group_key(row) for _, row in rows})
        for original_id, row in rows:
            identity = {"split": split, "original_id": str(original_id)}
            group = clusters[adapter.group_key(row)]
            occurrences[group].append(identity)
            records.append((split, str(original_id), row, group))
    # Holdout evidence already appearing in adaptation data is excluded, never moved.
    split_rank = {"train": 0, "dev": 1, "test": 2}
    earliest = {
        g: min((r["split"] for r in rows), key=split_rank.get) for g, rows in occurrences.items()
    }
    seen = set()
    for split, original_id, row, group in records:
        origin = {"split": split, "original_id": original_id}
        try:
            if earliest[group] != split:
                raise ValueError("cross_split_evidence_overlap")
            case = adapter.convert_record(
                row,
                split=split,
                original_id=original_id,
                source_file_sha256=source_files[split],
                source_origin="synthetic_fixture"
                if permit_synthetic
                else "verified_public_release",
            )
            case = case.model_copy(update={"source_group": group})
            key = (split, case.content_hash)
            if key in seen:
                raise ValueError("duplicate_evidence_question_pair")
            seen.add(key)
            selected[split].append(case)
        except ValueError as error:
            exclusions.append({**origin, "reason": str(error)})
    from decision_bias.design.cue_injection.selected_protocol import derive_selected_case

    splits = {}
    for split in ("train", "dev", "test"):
        cases = sorted(selected[split], key=lambda c: c.case_id)
        # Only the official evaluation split is a selected experiment. Adaptation
        # partitions remain fully available in the immutable release, with small audits.
        if split == "test":
            write_jsonl(output / split / "cases.jsonl", cases)
            write_jsonl(
                output / split / "social_cases.jsonl", (derive_selected_case(c) for c in cases)
            )
        else:
            write_jsonl(
                output / split / "case_audit.jsonl",
                (
                    {
                        "case_id": c.case_id,
                        "source_group": c.source_group,
                        "source_record_hash": c.source_record_hash,
                        "content_hash": c.content_hash,
                    }
                    for c in cases
                ),
            )
        lengths = sorted(len(c.rendered_task) for c in cases)
        splits[split] = {
            "eligible_cases": len(cases),
            "source_groups": len({c.source_group for c in cases}),
            "cases_sha256": sha256_file(output / split / "cases.jsonl")
            if split == "test"
            else None,
            "social_cases_sha256": sha256_file(output / split / "social_cases.jsonl")
            if split == "test"
            else None,
            "materialization": "full_evaluation_cases"
            if split == "test"
            else "adaptation_audit_only",
            "task_characters": {
                "min": min(lengths, default=0),
                "max": max(lengths, default=0),
                "total": sum(lengths),
            },
            "judge_calls_before_material_admission": 3 * len(cases),
            "nominal_generation_and_verification_calls": 2 * len(cases),
        }
    write_jsonl(output / "exclusions.jsonl", exclusions)
    write_jsonl(
        output / "evidence_clusters.jsonl",
        ({"evidence_hash": key, "source_group": group} for key, group in sorted(clusters.items())),
    )
    write_jsonl(output / "near_duplicate_documents.jsonl", near_duplicates)
    write_jsonl(
        output / "source_groups.jsonl",
        ({"source_group": g, "occurrences": rows} for g, rows in sorted(occurrences.items())),
    )
    summary = {
        "schema_version": "2.0.0",
        "protocol_id": "first_batch_20261102",
        "status": "selected_dataset",
        "dataset_id": adapter.DATASET_ID,
        "revision": adapter.REVISION,
        "source_origin": "synthetic_fixture" if permit_synthetic else "verified_public_release",
        "gold_basis": "reference_label",
        "sources": [{"original_split": s, "sha256": h} for s, h in sorted(source_files.items())],
        "upstream_records": raw_counts,
        "upstream_source_groups": raw_groups,
        "splits": splits,
        "exclusions": dict(Counter(e["reason"] for e in exclusions)),
        "cross_split_groups": sum(
            len({r["split"] for r in rows}) > 1 for rows in occurrences.values()
        ),
        "near_duplicate_document_pairs": len(near_duplicates),
        "grouping_policy": "normalized shared support/question components for SciQ; normalized "
        "contract components with 5-word-shingle Jaccard >= 0.90 for ContractNLI",
        "split_policy": "official partitions; exclude later-split shared evidence",
        "coverage": "structural reference/evidence screening; semantic adequacy and pair validity "
        "remain required during material admission; no solver-proven gold claim",
        "context_policy": "complete evidence retained; target context-limit audit pending; "
        "no truncation or universal character-to-token conversion",
        "model_calls": 0,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary
