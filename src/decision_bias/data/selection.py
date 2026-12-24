"""Selected, immutable dataset bindings; candidate audits and legacy inputs stay separate."""

import json
from pathlib import Path

PROTOCOL_ID = "first_batch_20261102"


def load_selection(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_selection(value)
    return value


def validate_selection(value):
    if value.get("status") != "selected_dataset" or value.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("expected the selected first-batch dataset manifest")
    if value.get("schema_version") != "2.0.0":
        raise ValueError("unknown selected dataset manifest version")
    if value.get("source_origin") not in ("verified_public_release", "synthetic_fixture"):
        raise ValueError("selected dataset source origin must be explicit")
    if value["source_origin"] == "verified_public_release":
        if value.get("dataset_id") == "finqa_group_heldout_v1":
            from decision_bias.data.finqa import FILE_SHA256, REVISION

            if (
                value.get("revision") != REVISION
                or {r["original_split"]: r["sha256"] for r in value["sources"]} != FILE_SHA256
            ):
                raise ValueError("selected financial revision/source hashes mismatch")
        elif value.get("dataset_id") in ("sciq_evidence_v1", "contractnli_evidence_v1"):
            from decision_bias.data import contractnli, sciq

            adapter = sciq if value["dataset_id"] == "sciq_evidence_v1" else contractnli
            if (
                value.get("revision") != adapter.REVISION
                or {r["original_split"]: r["sha256"] for r in value["sources"]}
                != adapter.FILE_SHA256
            ):
                raise ValueError("selected reference-labelled release/source hashes mismatch")
        else:
            from decision_bias.data.ruletaker_release import SELECTED_ARCHIVE_SHA256

            if (value.get("release"), value.get("archive_sha256")) != (
                "RuleTaker-V2020.2.5",
                SELECTED_ARCHIVE_SHA256,
            ):
                raise ValueError("selected rule release/archive mismatch")


# Set by --max-cases: a partial run (e.g. a smoke test) uses a subset of the split.
PARTIAL_RUN = False


def validate_binding(cases, selection, split):
    """Check the selected release, split and expected case count."""
    validate_selection(selection)
    if split not in ("train", "dev", "test") or not cases:
        raise ValueError("nonempty, explicit selected split required")
    expected = selection["splits"][split]
    count = expected.get("candidate_cases", expected.get("eligible_cases"))
    if len(cases) > count if PARTIAL_RUN else len(cases) != count:
        raise ValueError("selected split case count mismatch")
