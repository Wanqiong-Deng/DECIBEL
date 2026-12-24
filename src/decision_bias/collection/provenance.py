"""One line per collection session recording the transport actually used.

The run manifest records the *planned* collection mode; this log records what each
session really used, so data from a synthetic client can never be reported as native.
"""

import json

from decision_bias.core.io import append_jsonl, utc_now

COLLECTOR_LOG = "provenance/collector_sessions.jsonl"


def record_session(run_dir, *, run_id, model_id, collection_mode):
    raw_path = run_dir / "raw_calls.jsonl"
    append_jsonl(
        run_dir / COLLECTOR_LOG,
        {
            "schema_version": "4.0.0",
            "event": "started",
            "recorded_at": utc_now().isoformat(),
            "run_id": run_id,
            "requested_model": model_id,
            "collection_mode": collection_mode,
            # Raw bytes already present: a log that starts after observations exist
            # cannot vouch for them.
            "raw_start_offset": raw_path.stat().st_size if raw_path.exists() else 0,
        },
    )


def collection_mode(directory, manifest, raw_count):
    """Observed collection mode of a run (synthetic, dry run, native or unknown)."""
    if manifest.schema_version not in ("19.0.0", "20.0.0", "21.0.0", "22.0.0") and (
        getattr(manifest, "result_origin", None) == "synthetic_fixture"
        or getattr(manifest, "collection_mode", None) == "synthetic_transport"
    ):
        return "synthetic_transport"
    if not raw_count:
        return "dry_run"
    log = directory / COLLECTOR_LOG
    if not log.exists():
        return "unknown_historical"
    starts = [
        event
        for event in map(json.loads, filter(str.strip, log.read_text().splitlines()))
        if event.get("event") == "started"
    ]
    if not starts or min(event.get("raw_start_offset", 0) for event in starts) > 0:
        return "unknown_historical"
    modes = {event["collection_mode"] for event in starts}
    if modes == {"native_api"}:
        return "native_api"
    if modes == {"synthetic_transport"}:
        return "synthetic_transport"
    return "injected_unverified"
