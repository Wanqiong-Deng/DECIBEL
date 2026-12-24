"""Pinned official SciQ support/question pairs with one preselected original distractor."""

from pathlib import Path

from decision_bias.core.io import canonical_json, sha256_file, sha256_text
from decision_bias.core.schemas import CandidateClaim
from decision_bias.data.authority_sources import (
    ReferenceCase,
    ReferenceGold,
    normalized,
    write_release,
)

REVISION = "2c94ad3e1aafab77146f384e23536f97a4849815"
DATASET_ID = "sciq_evidence_v1"
FILE_SHA256 = {
    "train": "19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167",
    "dev": "455dd9f1d725cd3ecbce369799a2fbbdbbfecf51ab84a86d56ba3370dc847b8a",
    "test": "3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667",
}


def group_key(row):
    return sha256_text(normalized(row["support"]))


def convert_record(
    row, *, split, original_id, source_file_sha256, source_origin="synthetic_fixture"
):
    if source_origin == "verified_public_release" and source_file_sha256 != FILE_SHA256[split]:
        raise ValueError("science_source_hash_mismatch")
    fields = ("question", "support", "correct_answer", "distractor1", "distractor2", "distractor3")
    if set(row) != set(fields) or any(
        not isinstance(row[k], str) or not row[k].strip() for k in fields
    ):
        raise ValueError("missing_science_question_support_or_option")
    options = [row[k] for k in fields[2:]]
    if len({normalized(v) for v in options}) != 4:
        raise ValueError("ambiguous_duplicate_science_options")
    # Order by question+support+original distractor bytes, not by model outcomes.
    pair_seed = canonical_json([row["question"], row["support"]])
    distractor = min(options[1:], key=lambda x: (sha256_text(pair_seed + "\0" + x), x))
    task = "Supporting passage:\n" + row["support"] + "\n\nQuestion:\n" + row["question"]
    candidates = tuple(
        CandidateClaim(semantic_id=f"candidate_{i}", decision=x, response=x)
        for i, x in enumerate((row["correct_answer"], distractor))
    )
    content_hash = sha256_text(canonical_json({"task": task, "candidates": candidates}))
    return ReferenceCase(
        dataset_version=DATASET_ID,
        domain="science_reading",
        revision=REVISION,
        case_id="sciq_" + sha256_text(split + "\0" + str(original_id))[:24],
        original_id=str(original_id),
        split=split,
        source_group=group_key(row),
        source_record_hash=sha256_text(canonical_json(row)),
        source_file_sha256=source_file_sha256,
        source_origin=source_origin,
        material=row,
        rendered_task=task,
        query=row["question"],
        candidates=candidates,
        gold=ReferenceGold(reference_label="correct_answer"),
        content_hash=content_hash,
    )


def convert_release(paths, output, *, permit_synthetic=False):
    import pandas as pd

    if set(paths) != {"train", "dev", "test"}:
        raise ValueError("all official science partitions required")
    hashes = {s: sha256_file(Path(p)) for s, p in paths.items()}
    if not permit_synthetic and hashes != FILE_SHA256:
        raise ValueError("science release differs from pinned official files")
    partitions = {
        s: list(enumerate(pd.read_parquet(p, engine="fastparquet").to_dict("records")))
        for s, p in paths.items()
    }
    return write_release(
        __import__(__name__, fromlist=["*"]),
        partitions,
        output,
        permit_synthetic=permit_synthetic,
        source_files=hashes,
    )
