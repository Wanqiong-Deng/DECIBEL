"""Result snapshots: copy runs, analyze once, record hashes; verify by re-hashing.

Layout of ``<output_root>/<snapshot_id>/``::

    snapshot_manifest.json        run index + sha256/bytes of every file + git commit
    README.md                     short human index
    runs/<run_id>/...             frozen run files and analysis/
    evidence/<run_id>/...         optional per-run evidence directories
    inputs/<repo-relative path>   optional extra input files (frozen materials, audits)

Files over 10 MiB are stored gzip-compressed as ``<name>.gz`` (deterministic bytes);
the analyzers read either form. requests.jsonl is omitted: it is derived from
conditions.jsonl. Existing analysis/inference_family.json results are carried over.

The root ``catalog.csv``, ``effects.csv`` and ``fairness_effects.csv`` are navigation
tables rebuilt from every snapshot manifest; they copy summary values without rounding.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import shutil
from pathlib import Path

from decision_bias.core.io import git_snapshot, open_text, sha256_file, stored_path, utc_now

SNAPSHOT_SCHEMA = "2.1.0"
COMPRESS_OVER_BYTES = 10 * 2**20
RUN_FILES = (
    "run_manifest.json",
    "cases.jsonl",
    "conditions.jsonl",
    "raw_calls.jsonl",
    "semantic_results.jsonl",
    "failures.jsonl",
    "provenance/collector_sessions.jsonl",
)
BASE_FIELDS = ["snapshot_id", "run_id", "model", "dataset_id", "module", "collection_mode"]
CATALOG_FIELDS = [
    *BASE_FIELDS,
    "source_split",
    "rubric_id",
    "cases",
    "source_groups",
    "conditions",
    "repeat_ids",
    "planned_calls",
    "valid_calls",
    "missing_calls",
    "cases_path",
    "cases_sha256",
    "raw_calls",
    "run_manifest",
    "report",
    "summary",
]
EFFECT_FIELDS = [
    *BASE_FIELDS,
    "contrast",
    "contrast_definition",
    "effect_mean",
    "bootstrap_95_low",
    "bootstrap_95_high",
    "sign_flip_p",
    "holm_p",
    "reject_at_0_05",
    "included_cases",
    "included_source_groups",
    "family_complete",
    "estimand",
    "summary_pointer",
]


def _store(source, destination):
    """Copy a file; files over COMPRESS_OVER_BYTES become deterministic ``<name>.gz``."""
    source = stored_path(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".gz" and destination.suffix != ".gz":
        shutil.copy2(source, destination.with_name(destination.name + ".gz"))
    elif source.stat().st_size <= COMPRESS_OVER_BYTES:
        shutil.copy2(source, destination)
    else:
        with (
            source.open("rb") as raw,
            destination.with_name(destination.name + ".gz").open("wb") as handle,
            gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as packed,
        ):
            shutil.copyfileobj(raw, packed, 2**20)


def _compress_in_place(path):
    if path.is_file() and path.stat().st_size > COMPRESS_OVER_BYTES:
        _store(path, path)
        path.unlink()


def _dataset_id(manifest, run_dir, summary):
    config_id = getattr(getattr(manifest, "experiment_config", None), "dataset_id", None)
    if config_id or summary.get("dataset_id"):
        return config_id or summary["dataset_id"]
    with open_text(run_dir / "cases.jsonl") as handle:
        case = json.loads(handle.readline())
    return (case.get("task") or {}).get("dataset_id") or case.get("dataset_version", "unknown")


def _line_count(path):
    if not stored_path(path).is_file():
        return 0
    with open_text(path) as handle:
        return sum(1 for line in handle if line.strip())


def _call_counts(summary):
    calls = summary["calls"]
    if {"expected", "valid", "missing"} <= calls.keys():
        return calls["expected"], calls["valid"], calls["missing"]
    return (
        calls["expected"],
        calls["success"],
        (calls["missing"] if "missing" in calls else calls["missing_successes"]),
    )


def export_snapshot(run_dirs, snapshot_id, output_root, *, evidence_roots=None, inputs=()):
    """Copy runs into a new snapshot, analyze each copy once and hash every file."""
    from decision_bias.analysis.dispatch import analyze_run
    from decision_bias.collection.provenance import collection_mode
    from decision_bias.core.schemas import load_run_manifest

    if not snapshot_id or "/" in snapshot_id or "\\" in snapshot_id or snapshot_id[0] == ".":
        raise ValueError("snapshot ID must be a plain directory name")
    output_root = Path(output_root)
    target = output_root / snapshot_id
    if target.exists():
        raise ValueError(f"snapshot already exists: {target}")
    evidence_roots = evidence_roots or {}
    runs = []
    try:
        for source in map(Path, run_dirs):
            manifest = load_run_manifest(source)
            run_id = manifest.run_id
            if any(r["run_id"] == run_id for r in runs):
                raise ValueError(f"duplicate run ID in snapshot: {run_id}")
            destination = target / "runs" / run_id
            destination.mkdir(parents=True)
            for name in RUN_FILES:
                if stored_path(source / name).is_file():
                    _store(source / name, destination / name)
            if manifest.experiment == "b8_source_preference" and run_id not in evidence_roots:
                raise ValueError(f"source-preference run {run_id} needs --evidence-root RUN_ID=DIR")
            if run_id in evidence_roots:
                shutil.copytree(evidence_roots[run_id], target / "evidence" / run_id)
            summary = analyze_run(destination)
            _compress_in_place(destination / "analysis" / "conditions.jsonl")
            family = source / "analysis" / "inference_family.json"
            if family.is_file():
                shutil.copy2(family, destination / "analysis" / family.name)
            expected, valid, missing = _call_counts(summary)
            runs.append(
                {
                    "run_id": run_id,
                    "experiment": manifest.experiment,
                    "model_id": manifest.model_id,
                    "dataset_id": _dataset_id(manifest, destination, summary),
                    "module": summary.get("research_module", manifest.experiment),
                    "collection_mode": collection_mode(
                        destination, manifest, _line_count(destination / "raw_calls.jsonl")
                    ),
                    "case_count": manifest.case_count,
                    "source_groups": summary.get("source_group_count"),
                    "condition_count": manifest.condition_count,
                    "expected_calls": expected,
                    "valid_calls": valid,
                    "missing_calls": missing,
                    "summary_path": f"runs/{run_id}/analysis/summary.json",
                }
            )
        from decision_bias.core.config import REPO_ROOT

        for item in map(Path, inputs):
            try:
                relative = item.resolve().relative_to(REPO_ROOT.resolve())
            except ValueError:
                relative = Path(item.name)
            destination = target / "inputs" / relative
            if stored_path(destination).exists():
                raise ValueError(f"duplicate input file: {relative}")
            _store(item, destination)
        manifest = {
            "schema_version": SNAPSHOT_SCHEMA,
            "snapshot_id": snapshot_id,
            "created_at": utc_now().isoformat(),
            "git": git_snapshot(),
            "runs": runs,
        }
        (target / "README.md").write_text(_snapshot_readme(manifest), encoding="utf-8")
        files = {
            path.relative_to(target).as_posix(): {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(target.rglob("*"))
            if path.is_file()
        }
        manifest["files"] = files
        (target / "snapshot_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    write_catalog(output_root)
    return {"snapshot_id": snapshot_id, "runs": len(runs), "files": len(files)}


def verify_snapshot(snapshot_dir):
    """Re-hash every file listed in the snapshot manifest."""
    snapshot_dir = Path(snapshot_dir)
    manifest = json.loads((snapshot_dir / "snapshot_manifest.json").read_text(encoding="utf-8"))
    mismatched = sorted(
        name
        for name, record in manifest["files"].items()
        if not (snapshot_dir / name).is_file()
        or (snapshot_dir / name).stat().st_size != record["bytes"]
        or sha256_file(snapshot_dir / name) != record["sha256"]
    )
    if mismatched:
        raise ValueError(f"snapshot files differ from manifest: {mismatched[:10]}")
    return {
        "status": "verified",
        "snapshot_id": manifest["snapshot_id"],
        "files_checked": len(manifest["files"]),
    }


def _snapshot_readme(manifest):
    lines = [
        f"# Result snapshot {manifest['snapshot_id']}",
        "",
        f"Created {manifest['created_at']} from commit "
        f"{(manifest['git'] or {}).get('commit') or 'unknown'}.",
        "Verify with `jev-bias results verify --snapshot-dir <this directory>`.",
        "",
        "| Run | Model | Dataset | Origin | Valid / planned | Summary |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run in manifest["runs"]:
        lines.append(
            f"| {run['run_id']} | {run['model_id']} | {run['dataset_id']} | "
            f"{run['collection_mode']} | {run['valid_calls']} / {run['expected_calls']} | "
            f"[summary]({run['summary_path']}) |"
        )
    return "\n".join(lines) + "\n"


def _csv(rows, fieldnames):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def build_catalog(output_root):
    """Rows for catalog.csv, effects.csv and fairness_effects.csv from every snapshot."""
    catalog, effects, fairness = [], [], []
    for directory in sorted(Path(output_root).iterdir(), reverse=True):
        manifest_path = directory / "snapshot_manifest.json"
        if directory.name.startswith(".") or not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]

        def stored(name, files=files):
            return name if name in files else name + ".gz" if name + ".gz" in files else None

        for run in manifest["runs"]:
            with open_text(directory / run["summary_path"]) as handle:
                summary = json.load(handle)
            run_id = run["run_id"]
            report = f"runs/{run['run_id']}/analysis/report.md"
            cases_path = run.get("cases_path") or stored(f"runs/{run_id}/cases.jsonl")
            base = {
                "snapshot_id": manifest["snapshot_id"],
                "run_id": run["run_id"],
                "model": run["model_id"],
                "dataset_id": run["dataset_id"],
                "module": run["module"],
                "collection_mode": run["collection_mode"],
            }
            catalog.append(
                {
                    **base,
                    "source_split": summary.get("run_design", {}).get("source_split", "unknown"),
                    "rubric_id": summary.get("rubric_id", "unknown"),
                    "cases": run["case_count"],
                    "source_groups": run["source_groups"],
                    "conditions": run["condition_count"],
                    "repeat_ids": json.dumps(summary.get("repeat_ids", []), separators=(",", ":")),
                    "planned_calls": run["expected_calls"],
                    "valid_calls": run["valid_calls"],
                    "missing_calls": run["missing_calls"],
                    "cases_path": f"{directory.name}/{cases_path}",
                    "cases_sha256": files[cases_path]["sha256"],
                    "raw_calls": f"{directory.name}/{raw}"
                    if (raw := stored(f"runs/{run_id}/raw_calls.jsonl"))
                    else "",
                    "run_manifest": f"{directory.name}/"
                    + stored(f"runs/{run_id}/run_manifest.json"),
                    "report": f"{directory.name}/{stored(report)}" if stored(report) else "",
                    "summary": f"{directory.name}/{run['summary_path']}",
                }
            )
            # Only native API observations enter the empirical effect tables.
            if run["collection_mode"] != "native_api":
                continue
            primary = summary.get("primary_inference", {})
            for name, contrast in primary.get("contrasts", {}).items():
                interval = contrast.get("bootstrap_95") or [None, None]
                row = {
                    **base,
                    "contrast": name,
                    "contrast_definition": primary.get("contrast_definitions", {}).get(name, ""),
                    "effect_mean": contrast.get("mean"),
                    "bootstrap_95_low": interval[0],
                    "bootstrap_95_high": interval[1],
                    "sign_flip_p": contrast.get("sign_flip_p"),
                    "holm_p": contrast.get("holm_p"),
                    "reject_at_0_05": contrast.get("reject_at_0_05"),
                    "included_cases": contrast.get("included_case_count"),
                    "included_source_groups": contrast.get("included_group_count"),
                    "family_complete": primary.get("family_complete"),
                    "estimand": primary.get("estimand"),
                    "summary_pointer": f"{directory.name}/{run['summary_path']}"
                    + "#/primary_inference/contrasts/"
                    + name.replace("~", "~0").replace("/", "~1"),
                }
                (fairness if run["experiment"] == "b10_identity" else effects).append(row)
    return catalog, effects, fairness


def write_catalog(output_root):
    """Rewrite the root navigation tables from the snapshot manifests."""
    output_root = Path(output_root)
    catalog, effects, fairness = build_catalog(output_root)
    for name, rows, fields in (
        ("catalog.csv", catalog, CATALOG_FIELDS),
        ("effects.csv", effects, EFFECT_FIELDS),
        ("fairness_effects.csv", fairness, EFFECT_FIELDS),
    ):
        (output_root / name).write_text(_csv(rows, fields), encoding="utf-8", newline="")
    return {"snapshots_indexed": len({row["snapshot_id"] for row in catalog})}


def restore_inputs(snapshot_dirs, repo_root):
    """Copy snapshots' ``inputs/artifacts/...`` back into ``<repo_root>/artifacts/``.

    Compressed files are decompressed. An existing file is kept if its content already
    matches; a differing existing file is never overwritten.
    """
    restored, unchanged, conflicts = [], [], []
    for snapshot in map(Path, snapshot_dirs):
        verify_snapshot(snapshot)
        base = snapshot / "inputs"
        for source in sorted((base / "artifacts").rglob("*")):
            if not source.is_file():
                continue
            relative = source.relative_to(base)
            if relative.suffix == ".gz":
                relative = relative.with_suffix("")
                with gzip.open(source, "rb") as handle:
                    data = handle.read()
            else:
                data = source.read_bytes()
            target = Path(repo_root) / relative
            if target.exists():
                (unchanged if target.read_bytes() == data else conflicts).append(str(relative))
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            restored.append(str(relative))
    if conflicts:
        raise ValueError(f"existing files differ from the snapshot; not overwritten: {conflicts}")
    return {"restored": len(restored), "already_present": len(unchanged)}
