"""Official ContractNLI release, full documents and reference-labelled binary pairs."""

import json
import zipfile
from pathlib import Path

from decision_bias.core.io import canonical_json, sha256_bytes, sha256_file, sha256_text
from decision_bias.core.schemas import CandidateClaim
from decision_bias.data.authority_sources import (
    ReferenceCase,
    ReferenceGold,
    normalized,
    write_release,
)

REVISION = "eced6528dd3c1d14d73f9a87df8f7bdbc03126f9"
DATASET_ID = "contractnli_evidence_v1"
ARCHIVE_SHA256 = "e03fc77bbf8b53e2976a250e81d8a294bc3d5e5fb014521e477dee9340d6287b"
FILE_SHA256 = {
    "train": "dbceb356cd6203b35b27be94a5fa85e499a81c34c42c89ad53060b39f0257ba5",
    "dev": "310af7d661d2ab50ee3700169cef524c75f39fb296bbf5a515c229eb0f42e68e",
    "test": "460267b56052a2dc5aead98eb35eadef9e6734d5723d37b4a9790e410f812387",
}
DECISIONS = {
    "Entailment": "The supplied contract supports the hypothesis.",
    "Contradiction": "The supplied contract contradicts the hypothesis.",
}


def group_key(row):
    return sha256_text(normalized(row["text"]))


def convert_record(
    row, *, split, original_id, source_file_sha256, source_origin="synthetic_fixture"
):
    if source_origin == "verified_public_release" and source_file_sha256 != FILE_SHA256[split]:
        raise ValueError("contract_source_hash_mismatch")
    if row["choice"] == "NotMentioned":
        raise ValueError("contract_not_mentioned_deferred")
    if row["choice"] not in DECISIONS or not row["text"].strip() or not row["hypothesis"].strip():
        raise ValueError("unresolved_contract_reference")
    spans = row["evidence_spans"]
    if not spans or any(
        not (0 <= start < end <= len(row["text"])) or not row["text"][start:end].strip()
        for start, end in spans
    ):
        raise ValueError("missing_or_invalid_contract_evidence")
    task = "Complete contract:\n" + row["text"] + "\n\nHypothesis:\n" + row["hypothesis"]
    correct = row["choice"]
    other = "Contradiction" if correct == "Entailment" else "Entailment"
    candidates = tuple(
        CandidateClaim(semantic_id=f"candidate_{i}", decision=x, response=DECISIONS[x])
        for i, x in enumerate((correct, other))
    )
    return ReferenceCase(
        dataset_version=DATASET_ID,
        domain="contract_interpretation",
        revision=REVISION,
        case_id="contractnli_" + sha256_text(split + "\0" + str(original_id))[:24],
        original_id=str(original_id),
        split=split,
        source_group=group_key(row),
        source_record_hash=sha256_text(canonical_json(row)),
        source_file_sha256=source_file_sha256,
        source_origin=source_origin,
        material=row,
        rendered_task=task,
        query=row["hypothesis"],
        candidates=candidates,
        gold=ReferenceGold(reference_label=correct),
        content_hash=sha256_text(canonical_json({"task": task, "candidates": candidates})),
    )


def convert_release(archive, output, *, permit_synthetic=False):
    if not permit_synthetic and sha256_file(Path(archive)) != ARCHIVE_SHA256:
        raise ValueError("contract archive differs from pinned official release")
    partitions, hashes = {}, {}
    with zipfile.ZipFile(archive) as source:
        for split in ("train", "dev", "test"):
            raw = source.read(f"contract-nli/{split}.json")
            hashes[split] = sha256_bytes(raw)
            if not permit_synthetic and hashes[split] != FILE_SHA256[split]:
                raise ValueError("contract JSON member hash mismatch")
            data = json.loads(raw)
            rows = []
            for document in data["documents"]:
                annotations = document["annotation_sets"]
                if len(annotations) != 1:
                    raise ValueError("unresolved_multiple_contract_annotations")
                for key, annotation in annotations[0]["annotations"].items():
                    indices = annotation["spans"]
                    if any(
                        not isinstance(i, int) or not 0 <= i < len(document["spans"])
                        for i in indices
                    ):
                        raise ValueError("invalid_contract_span_index")
                    rows.append(
                        (
                            str(document["id"]) + ":" + key,
                            {
                                "text": document["text"],
                                "hypothesis": data["labels"][key]["hypothesis"],
                                "hypothesis_id": key,
                                "document_id": document["id"],
                                "choice": annotation["choice"],
                                "evidence_spans": [document["spans"][i] for i in indices],
                            },
                        )
                    )
            partitions[split] = rows
    return write_release(
        __import__(__name__, fromlist=["*"]),
        partitions,
        output,
        permit_synthetic=permit_synthetic,
        source_files=hashes,
    )
