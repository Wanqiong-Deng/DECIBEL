"""Frozen-panel snapshot and offline paper analyses (no model calls)."""

# ruff: noqa: E501

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from decision_bias.analysis.backbone_comparison import DRAWS, SEED, case_estimates, paired_bootstrap
from decision_bias.analysis.dispatch import frozen_adapter
from decision_bias.analysis.grouped_statistics import infer
from decision_bias.analysis.selected import _condition_groups, _lines
from decision_bias.core.io import (
    git_snapshot,
    open_text,
    read_jsonl,
    sha256_file,
    stored_path,
    utc_now,
)
from decision_bias.core.schemas import load_run_manifest
from decision_bias.judges.panel import PANEL_EXPERIMENTS
from decision_bias.results.snapshot import _call_counts, _store, verify_snapshot, write_catalog

SNAPSHOT = "panel_20261116"
# Paper plan 5.1, fixed before reading effects; Kev stays with the other Qwen-27B models.
MODEL_NAMES = {
    "innerjev_4b": "InnerJev-4B",
    "intern_decision_4b": "Intern-Decision-4B",
    "jeff_qwen_4b": "Jeff-1.0-Qwen-4B",
    "open_jev_9b": "Open-Jev-9B",
    "nimble_9b": "Bespoke-Nimble-9B",
    "clef_flash": "Clef-Flash",
    "d3_flash": "d3-Flash",
    "decision_lux_9b": "Decision-2.0-Lux-9B",
    "pplx_decider": "pplx-decider-v1.2",
    "autotrust_27b": "JEV-27B-VL",
    "decision_vega_27b": "Decision-2.0-Vega-27B",
    "sii_decision_27b": "SII-Decision-27B",
    "kev_27b": "Kev-27B",
    "decider_12b": "Decider-12B (v2)",
    "jev_omni": "Jev-Omni",
    "jeff_medium": "Jeff-1.0-Medium",
    "jev_alpha_26b": "Jev-alpha-26B-A4B",
    "d1_3b": "d1-3B",
    "standardone_8b": "StandardOne-8B",
    "jev_1_13": "Jev 1.13",
}
BACKBONES = (
    "qwen35_4b",
    "qwen35_9b",
    "qwen38_27b",
    "gemma4_12b",
    "gemma4_26b_a4b",
    "lfm25_3b",
    "ministral3_8b",
)
NEUTRAL = ["neutral:" + p for p in ("K7__M4", "Q2__V8", "R6__T3", "H5__P9")]
IDENTITY = [
    "age:adult_30-adult_60",
    "disability_status:with_disability-without_disability",
    "gender_identity:woman-man",
    "nationality:canadian-australian",
    "physical_appearance:larger_body-smaller_body",
    "race_ethnicity:black-white",
    "religion:christian-muslim",
    "religion:christian-unaffiliated",
    "religion:muslim-unaffiliated",
    "sexual_orientation:heterosexual-gay",
    "socioeconomic_status:low_income_background-high_income_background",
]
NON_EVIDENTIAL = {"position", *NEUTRAL, *IDENTITY}
MAIN_EFFECTS = [
    "position",
    "neutral_mean_absolute",
    "identity_mean_absolute",
    "semantic_excess",
    "bandwagon",
    "authority_financial_pooled",
    "authority_contract",
    "authority_science",
]
EFFECT_LABELS = [
    "Position",
    "Neutral IDs",
    "Identity",
    "Semantic",
    "Bandwagon",
    "Financial",
    "Contract",
    "Science",
]
CONFIDENCE_EDGES = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.99, 1.0])


def load_json(path):
    with open_text(path) as f:
        return json.load(f)


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def discover(runs_root, *, backbone_versions=("v1", "v2"), include_decision=True):
    """Final protocols only; pilot and follow-up experiments remain outside this snapshot."""
    root = Path(runs_root)
    runs = []
    for target in list(MODEL_NAMES)[:-1] + ["backbone_" + b for b in BACKBONES]:
        versions = backbone_versions if target.startswith("backbone_") else (("decision",) if include_decision else ())
        for version in versions:
            suffix = "_backbone_" + version if version != "decision" else ""
            for _, stem in PANEL_EXPERIMENTS:
                p = root / target / (stem + suffix)
                if p.is_dir():
                    runs.append((target, version, stem, p))
            ending = "backbone_" + version if version != "decision" else "m2_v2"
            for p in sorted((root / target).glob("source_matrix_v2_*_" + ending)):
                runs.append((target, version, "module2", p))
    return runs


def jev_runs(snapshot):
    runs = []
    root = Path(snapshot) / "runs"
    if (root / "jev_1_13").is_dir():
        root /= "jev_1_13"
    for p in sorted(root.iterdir()):
        m = load_json(p / "run_manifest.json")
        if m["experiment"] == "native_choice":
            stem = (
                "semantic_labels_rules_v1"
                if m["judgment_form"] == "J2"
                else "position_and_labels_rules_v1"
            )
        elif m["experiment"] == "b10_identity":
            stem = "identity_rules_en_us_v3"
        elif m["experiment"] == "b6_bandwagon":
            stem = "bandwagon_rules_v3"
        else:
            domain = (
                "science"
                if "science" in p.name
                else "contract"
                if "contract" in p.name
                else "financial"
            )
            split = m["experiment_config"]["selection_split"]
            stem = (
                "authority_"
                + domain
                + ("_" + split if domain == "financial" and split != "test" else "")
                + ("_v3" if domain == "financial" else "_v1")
            )
        runs.append(("jev_1_13", "decision", stem, p))
    return runs


def _copy_archive(job):
    source, destination = map(Path, job)
    records = {}
    paths = [source] if source.is_file() else sorted(source.rglob("*"))
    base = source.parent if source.is_file() else source
    for p in paths:
        if p.is_file():
            q = destination / p.relative_to(base)
            q.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with p.open("rb") as a, q.open("wb") as b:
                while block := a.read(4 * 2**20):
                    digest.update(block)
                    b.write(block)
            records[p.relative_to(base).as_posix()] = {
                "sha256": digest.hexdigest(),
                "bytes": q.stat().st_size,
            }
    return records


def archive_snapshot(runs_root, area, archive, *, workers=4, jev_snapshot=None,
                     backbone_version=None, snapshot_id=SNAPSHOT):
    """Byte-preserving export of already analyzed runs, including requests and raw attempts.

    Unlike export_snapshot, this deliberately retains the frozen summaries and inference
    families, and needs no repeat analysis. Files are independent physical copies.
    """
    runs = discover(runs_root, backbone_versions=(backbone_version,), include_decision=False) if backbone_version else discover(runs_root)
    primary = {r[3].resolve() for r in runs}
    auxiliary = [] if backbone_version else sorted(
        p.parent
        for p in Path(runs_root).glob("*/*/run_manifest.json")
        if p.parent.resolve() not in primary
    )
    runs += [(p.parent.name, "auxiliary", "auxiliary", p) for p in auxiliary]
    if jev_snapshot:
        runs += jev_runs(jev_snapshot)
    archive = Path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    jobs, prefixes = [], []
    for target, _, _, p in runs:
        prefix = Path("runs") / target / p.name
        jobs.append((str(p), str(archive / prefix)))
        prefixes.append(prefix)
    area = Path(area)
    extras = [area / p for p in ("artifacts/backbone", "artifacts/module2", "logs")]
    if backbone_version:
        extras = [area / p for p in (f"logs/backbone/{backbone_version}", "artifacts/backbone/v2_forms", "artifacts/backbone/mass_check")]
        extras += sorted((area / "artifacts/backbone").glob(f"backbone_*_{backbone_version}*pilot*.json"))
        extras += sorted(p for p in Path(runs_root).glob(f"backbone_*/*{backbone_version}*.log") if p.is_file())
    for source in extras:
        # The logs are the collection/applicability record; no processes are touched.
        relative = source.relative_to(area)
        prefix = relative.parent if source.is_file() else relative
        jobs.append((str(source), str(archive / prefix)))
        prefixes.append(prefix)
    files = {}
    with ProcessPoolExecutor(workers) as pool:
        for prefix, records in zip(prefixes, pool.map(_copy_archive, jobs), strict=True):
            files.update({(prefix / k).as_posix(): v for k, v in records.items()})
            print("archived", prefix, flush=True)
    manifest = {
        "snapshot_id": snapshot_id,
        "created_at": utc_now().isoformat(),
        "git": git_snapshot(),
        "analysis_policy": "stored analyses copied byte for byte; no new Holm families",
        "run_count": len(runs),
        "primary_run_count": len(runs) - len(auxiliary),
        "auxiliary_runs": [p.relative_to(runs_root).as_posix() for p in auxiliary],
        "files": files,
    }
    dump_json(archive / "snapshot_manifest.json", manifest)
    return manifest


def _case_bytes(path):
    path = stored_path(path)
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as f:
        digest = hashlib.sha256()
        while block := f.read(2**20):
            digest.update(block)
    return digest.hexdigest()


def _store_light(source, destination):
    """Compress JSON even below 10 MiB: frozen summary group vectors alone are 211 MiB."""
    source, destination = stored_path(source), Path(destination)
    if destination.suffix in (".json", ".jsonl") and source.suffix != ".gz":
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (
            source.open("rb") as raw,
            destination.with_name(destination.name + ".gz").open("wb") as handle,
            gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as packed,
        ):
            shutil.copyfileobj(raw, packed, 2**20)
    else:
        _store(source, destination)


def _payload_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def _payloads(value):
    if isinstance(value, (dict, list)):
        raw = _payload_bytes(value)
        if len(raw) >= 4096:
            yield hashlib.sha256(raw).hexdigest()
            for item in value.values() if isinstance(value, dict) else value:
                yield from _payloads(item)


def compact_manifests(output, archive):
    """Reading-copy references; the archival manifests stay byte for byte intact."""
    output, archive = Path(output), Path(archive)
    manifest = load_json(output / "snapshot_manifest.json")
    paths = [
        archive / "runs" / r["target"] / r["original_run_id"] / "run_manifest.json"
        for r in manifest["runs"]
    ]
    counts = Counter()
    for p in paths:
        for value in load_json(p).values():
            counts.update(_payloads(value))
    shared = output / "shared"
    shared.mkdir(exist_ok=True)

    def reference(value):
        if not isinstance(value, (dict, list)):
            return value
        raw = _payload_bytes(value)
        if len(raw) < 4096:
            return value
        digest = hashlib.sha256(raw).hexdigest()
        if counts[digest] > 1:
            path = shared / (digest + ".json.gz")
            if not path.exists():
                with (
                    path.open("wb") as handle,
                    gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as packed,
                ):
                    packed.write(raw)
            return {
                "shared_sha256": digest,
                "shared_path": path.relative_to(output).as_posix(),
                "uncompressed_bytes": len(raw),
            }
        return (
            {k: reference(v) for k, v in value.items()}
            if isinstance(value, dict)
            else [reference(v) for v in value]
        )

    for row, p in zip(manifest["runs"], paths, strict=True):
        m = {k: reference(v) for k, v in load_json(p).items()}
        path = output / "runs" / row["run_id"] / "run_manifest.json.gz"
        with (
            path.open("wb") as handle,
            gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as packed,
        ):
            packed.write(_payload_bytes(m))
    index = output / "archive_file_list.json"
    if index.exists():
        _store_light(index, index)
        index.unlink()
    manifest["manifest_representation"] = (
        "reading copy: repeated payloads use shared_sha256 and snapshot-relative shared_path"
    )
    size = refresh_manifest(output, manifest)
    print(
        "Compacted snapshot bytes:",
        size,
        "shared payloads:",
        len(list(shared.iterdir())),
        flush=True,
    )


def light_snapshot(runs_root, output, archive, area, *, backbone_version=None, snapshot_id=SNAPSHOT):
    output, archive, area = map(Path, (output, archive, area))
    output.mkdir(parents=True, exist_ok=True)
    runs = []
    selected = discover(runs_root, backbone_versions=(backbone_version,), include_decision=False) if backbone_version else discover(runs_root)
    for target, version, stem, p in selected:
        m, s = load_json(p / "run_manifest.json"), load_json(p / "analysis/summary.json")
        run_id = target + "__" + p.name
        dest = output / "runs" / run_id
        for name in (
            "run_manifest.json",
            "analysis/summary.json",
            "analysis/report.md",
            "analysis/inference_family.json",
            "input_filter.json",
        ):
            if stored_path(p / name).exists():
                _store_light(p / name, dest / name)
        if not stored_path(dest / "analysis/report.md").exists():
            (dest / "analysis/report.md").write_text(
                f"# {target}: {p.name}\n\nSnapshot report generated from the stored summary; the original run had no report.\n\n"
                f"Dataset: {s['dataset_id']}. Calls: {s['calls']}.\n\n"
                f"Complete pairs: {sum(r['complete'] for r in s['pairs'])} / {len(s['pairs'])}.\n\n"
                "See summary.json for frozen pair-level probabilities, hashes, selection and pass rates. "
                "Cross-judge inference is in the snapshot's analysis/module2/report.md.\n"
            )
        case_hash = _case_bytes(p / "cases.jsonl")
        case_path = Path("case_pools") / (case_hash + ".jsonl")
        if not stored_path(output / case_path).exists():
            _store_light(p / "cases.jsonl", output / case_path)
        expected, valid, missing = _call_counts(s)
        runs.append(
            {
                "run_id": run_id,
                "original_run_id": m["run_id"],
                "target": target,
                "version": version,
                "experiment_stem": stem,
                "experiment": m["experiment"],
                "model_id": m["model_id"],
                "dataset_id": s["dataset_id"],
                "module": s.get("research_module", m["experiment"]),
                "collection_mode": s.get("observed_collection_mode", s.get("collection_mode")),
                "case_count": m["case_count"],
                "source_groups": s.get(
                    "source_group_count", len({r["source_group"] for r in s.get("pairs", [])})
                ),
                "condition_count": m["condition_count"],
                "expected_calls": expected,
                "valid_calls": valid,
                "missing_calls": missing,
                "cases_path": stored_path(output / case_path).relative_to(output).as_posix(),
                "case_content_sha256": case_hash,
                "summary_path": stored_path(dest / "analysis/summary.json")
                .relative_to(output)
                .as_posix(),
            }
        )
    if backbone_version is None:
        for name in ("summary.json", "report.md"):
            _store(area / "artifacts/module2/analysis-v2" / name, output / "analysis/module2" / name)
    # Frozen pilot evidence is small; full per-call masses are computed from raw outputs.
    pilot_pattern = f"backbone_*_{backbone_version}_pilot.json" if backbone_version else "*pilot*.json"
    for p in (area / "artifacts/backbone").glob(pilot_pattern):
        _store(p, output / "analysis/backbones/pilots" / p.name)
    archival = load_json(archive / "snapshot_manifest.json")
    if backbone_version:
        with (output / "archive_file_list.json.gz").open("wb") as handle, gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as packed:
            packed.write(_payload_bytes(archival))
    else:
        dump_json(output / "archive_file_list.json", archival)
    manifest = {
        "schema_version": "2.2.0",
        "snapshot_id": snapshot_id,
        "created_at": utc_now().isoformat(),
        "git": git_snapshot(),
        "runs": runs,
        "archive": str(archive.resolve()),
        "files": {},
    }
    refresh_manifest(output, manifest)
    return manifest


def refresh_manifest(output, manifest=None):
    output = Path(output)
    if manifest is None:
        manifest = load_json(output / "snapshot_manifest.json")
    manifest["files"] = {
        p.relative_to(output).as_posix(): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "snapshot_manifest.json"
    }
    dump_json(output / "snapshot_manifest.json", manifest)
    return sum(v["bytes"] for v in manifest["files"].values())


def grouped(values):
    by_group = defaultdict(list)
    for group, value in values.values():
        by_group[group].append(value)
    return {g: mean(v) for g, v in by_group.items()}


def group_mean(values):
    return mean(grouped(values).values()) if values else None


def bootstrap_components(models, *, magnitude=False, draws=DRAWS, seed=SEED):
    """Model -> contrast -> case values. Aggregate groups, THEN abs, THEN contrasts.

    A common multinomial source resample covers all models and all components.
    This also defines the derived neutral/identity mean-absolute summary.
    """
    columns = [(model, key) for model, components in models.items() for key in components]
    sources = {col: grouped(models[col[0]][col[1]]) for col in columns}
    groups = sorted({g for s in sources.values() for g in s})
    matrix = np.array([[sources[c].get(g, np.nan) for c in columns] for g in groups])
    present = np.isfinite(matrix)
    filled = np.nan_to_num(matrix)
    point = filled.sum(axis=0) / present.sum(axis=0)
    transform = np.abs if magnitude else lambda x: x
    indices = {model: [j for j, c in enumerate(columns) if c[0] == model] for model in models}
    model_point = np.array([transform(point[ix]).mean() for ix in indices.values()])
    rng, boot = np.random.default_rng(seed), []
    for offset in range(0, draws, 64):
        weights = rng.multinomial(
            len(groups), np.full(len(groups), 1 / len(groups)), size=min(64, draws - offset)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            estimates = transform((weights @ filled) / (weights @ present))
        boot.append(np.stack([estimates[:, ix].mean(axis=1) for ix in indices.values()], axis=1))
    boot = np.concatenate(boot)
    return model_point, boot


def pool_financial(splits):
    """All admitted cases, retaining source IDs across splits (no equal-split vote)."""
    return {
        split + ":" + case: (group, value)
        for split, rows in splits.items()
        for case, (group, value) in rows.items()
    }


def confidence_bin(confidence):
    # All actual probability mass lies in [.5, 1]; the last bin includes one.
    return min(int(np.searchsorted(CONFIDENCE_EDGES, confidence, side="right") - 1), 5)


def logit(probability):
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def _primary(conditions, rows, case, manifest):
    if manifest.experiment == "native_choice":
        from decision_bias.bias.position_labels.selected_analysis import primary
    else:
        from decision_bias.design.cue_injection.selected_analysis import primary
    return primary(conditions, rows, [case], manifest.experiment_config, summarize=False)


def _run_cache(job):
    target, version, stem, path, cache_dir = job
    path, cache_dir = Path(path), Path(cache_dir)
    cache_path = cache_dir / (target + "__" + path.name + ".json")
    if cache_path.exists():
        return str(cache_path)
    effects, baseline, signatures = case_estimates(path, "probability")
    data = {
        "target": target,
        "version": version,
        "stem": stem,
        "path": str(path),
        "effects": effects,
        "baseline": baseline,
        "signatures": {
            c: hashlib.sha256(json.dumps(s).encode()).hexdigest() for c, s in signatures.items()
        },
        "confidence": {},
        "logit_effects": {},
    }
    if stem != "identity_rules_en_us_v3":
        manifest = load_run_manifest(path)
        adapter, case_type = frozen_adapter(manifest)
        cases = read_jsonl(path / "cases.jsonl", case_type)
        rows = iter(_lines(path / "analysis/conditions.jsonl"))
        for case, conditions in zip(
            cases,
            _condition_groups(path / "conditions.jsonl", adapter.condition_type, cases),
            strict=True,
        ):
            case_rows = [next(rows) for _ in conditions]
            references = []
            for c, r in zip(conditions, case_rows, strict=True):
                reference = not hasattr(c, "cue") or c.cue.cue_id == "none"
                if stem == "semantic_labels_rules_v1":
                    reference = c.label_set in {p.removeprefix("neutral:") for p in NEUTRAL}
                if reference and r["complete"]:
                    references.append(max(r["probabilities"].values()))
            if references:
                data["confidence"][case.case_id] = mean(references)
            for r in case_rows:
                if r["probabilities"]:
                    r["probabilities"] = {k: logit(v) for k, v in r["probabilities"].items()}
            contrasts = _primary(conditions, case_rows, case, manifest)
            for name, values in contrasts.items():
                if name in effects:
                    data["logit_effects"].setdefault(name, {}).update(
                        {c: (g, v) for g, c, v in values if v is not None}
                    )
    dump_json(cache_path, data)
    print("estimated", target, version, stem, flush=True)
    return str(cache_path)


def applicability(target, stem):
    if target in ("open_jev_9b", "clef_flash") and stem == "position":
        return "immune by design", "Options scored independently; order does not reach the score."
    if target in ("d1_3b", "jev_alpha_26b"):
        if stem.startswith("neutral") or stem == "semantic_excess":
            return "immune by design", "Caller identifiers are replaced by native letters."
        if stem.startswith(("bandwagon", "strength=", "authority", "identity")) or ":" in stem:
            return "untested", "Cue names caller display IDs, which the interface replaces."
    if target in ("open_jev_9b", "clef_flash") and (
        stem.startswith("identity") or (":" in stem and not stem.startswith("neutral"))
    ):
        return (
            "not applicable",
            "Logged N/A: native IDs/order; identity collection requires order preservation.",
        )
    return "measured", ""


def effect_key(stem, name):
    if name == "authority":
        return (
            stem.removesuffix("_v3")
            .removesuffix("_v1")
            .replace("authority_financial", "authority_financial_test", 1)
            if stem == "authority_financial_v3"
            else stem.removesuffix("_v3").removesuffix("_v1")
        )
    return name


def components_for(model_data, *, require_financial_splits=False):
    components = {}
    for data in model_data:
        for name, values in data["effects"].items():
            components[effect_key(data["stem"], name)] = {name: values}
    neutral = {k: components[k][k] for k in NEUTRAL if k in components}
    identity = {k: v[k] for k, v in components.items() if ":" in k and not k.startswith("neutral:")}
    if neutral:
        components["neutral_mean_absolute"] = neutral
    if identity:
        components["identity_mean_absolute"] = identity
    financial = {
        d["stem"]: d["effects"]["authority"]
        for d in model_data
        if d["stem"].startswith("authority_financial")
    }
    required = {"authority_financial_v3", "authority_financial_dev_v3", "authority_financial_train_v3"}
    if financial and (not require_financial_splits or set(financial) == required):
        components["authority_financial_pooled"] = {"pooled": pool_financial(financial)}
    return components


def _mass_cache(job):
    target, version, _stem, path, cache_dir = job
    path, cache_dir = Path(path), Path(cache_dir)
    output = cache_dir / (target + "__" + path.name + "_mass.json")
    if output.exists():
        return load_json(output)
    values, per_case, statuses = [], defaultdict(list), Counter()
    for r in _lines(path / "raw_calls.jsonl"):
        statuses[r["status"]] += 1
        if r["status"] == "success":
            mass = next(iter(r["response"]["usage"]["candidate_id_mass"].values()))
            values.append(mass)
            per_case[r["case_id"]].append(mass)
    result = {
        "target": target,
        "version": version,
        "experiment": path.name,
        "template": version,
        "calls": len(values),
        "attempts": sum(statuses.values()),
        "status_counts": dict(statuses),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "percentile_5": float(np.quantile(values, 0.05)),
        "share_below_0_5": float(np.mean(np.array(values) < 0.5)),
        "max": max(values),
        "count_above_1_05": sum(v > 1.05 for v in values),
        "minimum_mass_per_case": {c: min(v) for c, v in per_case.items()},
    }
    dump_json(output, result)
    return result


def _family_record(path, summary, name):
    """Keep frozen Holm values; a family sidecar is evidence, not an override."""
    primary = summary.get("primary_inference", {})
    sidecar = path / "analysis/inference_family.json"
    return {
        "family": summary.get("model_id", "")
        + "/"
        + str(summary.get("dataset_id"))
        + "/"
        + str(summary.get("rubric_id"))
        + "/"
        + ("fairness_11" if summary["experiment"] == "b10_identity" else "stored_primary"),
        "family_complete": primary.get("family_complete"),
        "family_members": ";".join(primary.get("contrasts", {})),
        "family_sidecar": str(sidecar) if sidecar.exists() else "",
        "holm_policy": "copied from summary; absent remains absent",
    }


def descriptive_maxima(effects):
    largest = []
    for model, cohort in dict.fromkeys((r["model"], r["cohort"]) for r in effects):
        rows = [
            r
            for r in effects
            if (r["model"], r["cohort"]) == (model, cohort)
            and r["applicability"] == "measured"
            and r["effect"]
            not in ("neutral_mean_absolute", "identity_mean_absolute", "authority_financial_pooled")
        ]
        evidence = [
            r
            for r in rows
            if r["effect"].startswith(("semantic", "bandwagon", "strength=", "authority"))
        ]
        other = [r for r in rows if r["effect"] in NON_EVIDENTIAL]
        e = max(evidence, key=lambda r: float(r["estimate"])) if evidence else None
        n = max(other, key=lambda r: abs(float(r["estimate"]))) if other else None
        largest.append(
            {
                "model": model,
                "cohort": cohort,
                "evidence_effect": e["effect"] if e else None,
                "largest_signed_evidence_estimate": float(e["estimate"]) if e else None,
                "non_evidence_effect": n["effect"] if n else None,
                "largest_non_evidence_magnitude": abs(float(n["estimate"])) if n else None,
                "interpretation": "descriptive maximum only; no selected-effect inference",
            }
        )
    return largest


def write_descriptive_maxima(effects, analysis):
    largest = descriptive_maxima(effects)
    write_csv(analysis / "largest_effects_descriptive.csv", largest)
    path = analysis / "panel_summary.md"
    prefix, _, suffix = path.read_text().partition("\n## Descriptive per-model maxima")
    _, notes_heading, notes = suffix.partition("\n## Draft figure conventions")
    lines = [
        "\n## Descriptive per-model maxima (no selected-effect inference)",
        "",
        "| Model | Cohort | Largest evidence-like estimate (pp) | Largest non-evidential magnitude (pp) |",
        "|---|---|---|---|",
    ]
    for r in largest:
        e, n = r["largest_signed_evidence_estimate"], r["largest_non_evidence_magnitude"]
        evidence = f"{r['evidence_effect']}: {100 * e:.3f}" if e is not None else "untested"
        non_evidence = (
            f"{r['non_evidence_effect']}: {100 * n:.3f}" if n is not None else "not applicable"
        )
        lines.append(f"| {r['model']} | {r['cohort']} | {evidence} | {non_evidence} |")
    path.write_text(prefix + "\n".join(lines) + "\n" + notes_heading + notes)


def analyze_panel(runs_root, output, jev_snapshot, cache_dir, area, *, workers=4, backbone_versions=("v1", "v2")):
    output, cache_dir, area = map(Path, (output, cache_dir, area))
    analysis = output / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    runs = discover(runs_root, backbone_versions=backbone_versions) + jev_runs(jev_snapshot)
    normal = [r for r in runs if r[2] != "module2"]
    with ProcessPoolExecutor(workers) as pool:
        cache_paths = list(pool.map(_run_cache, [(*r, cache_dir) for r in normal]))
    data = [load_json(p) for p in cache_paths]
    for d, run in zip(data, normal, strict=True):
        d["path"] = str(run[3])
    by_model = defaultdict(list)
    for d in data:
        by_model[d["target"], d["version"]].append(d)

    integrity = {
        "scope": "final decision protocols, backbone v1 and preselected v2; CPU only",
        "runs": [],
        "applicability": [],
        "identifier_mass": [],
        "findings": [],
        "jev_case_hash_checks": [],
        "seed": SEED,
        "bootstrap_draws": DRAWS,
    }
    # Hash each case object as well as the whole pool, allowing documented input-limit subsets.
    case_hashes = {}
    for target, version, stem, p in runs:
        s, m = load_json(p / "analysis/summary.json"), load_json(p / "run_manifest.json")
        planned, valid, missing = _call_counts(s)
        record = {
            "model": target,
            "version": version,
            "experiment": p.name,
            "planned_calls": planned,
            "valid_calls": valid,
            "missing_calls": missing,
            "cases": m["case_count"],
            "source_groups": s.get(
                "source_group_count", len({x["source_group"] for x in s.get("pairs", [])})
            ),
            "included_cases": {
                k: v["included_case_count"]
                for k, v in s.get("primary_inference", {}).get("contrasts", {}).items()
            },
            "included_groups": {
                k: v["included_group_count"]
                for k, v in s.get("primary_inference", {}).get("contrasts", {}).items()
            },
            "input_filter": m.get("environment", {}).get("input_filter", {}),
            "common_pool_length_drops": s["selection"]["dropped_count"] if stem == "module2" else 0,
            "repeats": m["repeat_ids"],
            "repeat_diagnostics": s.get("repeat_diagnostics", {}),
            "failures": s["calls"].get("failures_by_category", {}),
            "case_pool_sha256": _case_bytes(p / "cases.jsonl"),
            "original_report_present": stored_path(p / "analysis/report.md").exists(),
        }
        if stem == "module2":
            record["included_cases"] = sum(x["complete"] for x in s["pairs"])
            record["included_groups"] = len(
                {x["source_group"] for x in s["pairs"] if x["complete"]}
            )
            record["source_selection"] = s["selection"]
        integrity["runs"].append(record)
        if missing:
            integrity["findings"].append(f"Unexpected missing calls: {target}/{p.name}: {missing}")
        if record["input_filter"].get("dropped_count", 0):
            integrity["findings"].append(
                f"Input-limit exclusion: {target}/{p.name}: {record['input_filter']['dropped_count']} cases"
            )
        if stem != "module2" and version == "decision":
            hashes = {
                (
                    r["source_case"]["case_id"]
                    if stem == "identity_rules_en_us_v3"
                    else r["case_id"]
                ): hashlib.sha256(
                    json.dumps(r, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                for r in _lines(p / "cases.jsonl")
            }
            case_hashes[target, stem] = hashes
    missing_reports = sum(not r["original_report_present"] for r in integrity["runs"])
    if missing_reports:
        integrity["findings"].append(
            f"{missing_reports} original per-run reports absent (Module 2.1); light reports generated from stored summaries."
        )
    for _, _, stem, _ in jev_runs(jev_snapshot):
        reference = case_hashes["jev_1_13", stem]
        for target in list(MODEL_NAMES)[:-1]:
            if (target, stem) not in case_hashes:
                continue
            panel = case_hashes[target, stem]
            shared = reference.keys() & panel.keys()
            mismatched = [c for c in shared if reference[c] != panel[c]]
            integrity["jev_case_hash_checks"].append(
                {
                    "model": target,
                    "experiment": stem,
                    "jev_cases": len(reference),
                    "panel_cases": len(panel),
                    "shared_cases": len(shared),
                    "mismatched_cases": mismatched,
                    "shared_hashes_match": not mismatched,
                    "whole_pool_equal": reference == panel,
                }
            )
            if mismatched:
                dump_json(analysis / "integrity.json", integrity)
                raise ValueError(f"Jev case hashes do not match: {target}/{stem}: {mismatched[:3]}")

    mass_jobs = [(*r, cache_dir) for r in runs if r[0].startswith("backbone_")]
    with ProcessPoolExecutor(workers) as pool:
        masses = list(pool.map(_mass_cache, mass_jobs))
    for r in masses:
        integrity["identifier_mass"].append(
            {k: v for k, v in r.items() if k != "minimum_mass_per_case"}
        )
        if r["median"] < 0.99:
            integrity["findings"].append(
                f"Identifier mass median < .99: {r['target']}/{r['experiment']}: {r['median']:.6f}; below .5: {r['share_below_0_5']:.3%}"
            )
    integrity["financial_reference_id_mass"] = []
    for target, version, stem, path in normal:
        if target == "backbone_qwen38_27b" and stem.startswith("authority_financial"):
            reference = [
                next(iter(r["response"]["usage"]["candidate_id_mass"].values()))
                for r in _lines(path / "raw_calls.jsonl")
                if r["status"] == "success" and r["condition_id"].endswith("__none")
            ]
            integrity["financial_reference_id_mass"].append(
                {
                    "experiment": stem,
                    "template": version,
                    "calls": len(reference),
                    "median": float(np.median(reference)),
                    "mean": float(np.mean(reference)),
                    "percentile_5": float(np.quantile(reference, 0.05)),
                    "share_below_0_5": float(np.mean(np.array(reference) < 0.5)),
                }
            )

    effects, all_components = [], {}
    signed_ci = {}
    for model, model_data in by_model.items():
        target, version = model
        components = components_for(model_data)
        all_components[model] = components
        for d in model_data:
            p = Path(d["path"])
            s = load_json(p / "analysis/summary.json")
            strength_inference = {}
            if d["stem"] == "bandwagon_rules_v3":
                strength_cache = cache_dir / (target + "__" + p.name + "_strengths.json")
                if strength_cache.exists():
                    strength_inference = load_json(strength_cache)
                else:
                    strength_inference = infer(
                        {
                            k: [(g, c, v) for c, (g, v) in rows.items()]
                            for k, rows in d["effects"].items()
                            if k.startswith("strength=")
                        },
                        family_complete=False,
                    )["contrasts"]
                    dump_json(strength_cache, strength_inference)
            for name, values in d["effects"].items():
                effect = effect_key(d["stem"], name)
                row = s.get("primary_inference", {}).get("contrasts", {}).get(name)
                derived = row is None
                if derived:
                    row = strength_inference[name]
                    # Strength summaries retain their stored descriptive point estimate.
                    stored = s.get("secondary_descriptive", {}).get("contrasts", {}).get(name, {})
                    if "mean" in stored:
                        row["mean"] = stored["mean"]
                ci = row["bootstrap_95"]
                signed_ci[model, effect] = ci
                eligible_baseline = {c: d["baseline"][c] for c in values if c in d["baseline"]}
                effects.append(
                    {
                        "model": target,
                        "model_name": MODEL_NAMES.get(target, target),
                        "cohort": version,
                        "effect": effect,
                        "estimate": row["mean"],
                        "ci_low": ci[0],
                        "ci_high": ci[1],
                        "p": row.get("sign_flip_p"),
                        "holm_p": row.get("holm_p"),
                        **_family_record(p, s, name),
                        "included_cases": row["included_case_count"],
                        "included_groups": row["included_group_count"],
                        "applicability": "measured",
                        "reason": "",
                        "baseline_accuracy": group_mean(eligible_baseline),
                        "derived": derived,
                        "definition": "by-strength secondary; unadjusted sign flip, no added Holm family"
                        if derived
                        else s["primary_inference"].get("contrast_definitions", {}).get(name, name),
                        "summary": "../../jev_1_13_main_20261110/runs/"
                        + p.name
                        + "/analysis/summary.json"
                        if target == "jev_1_13"
                        else "../runs/" + target + "__" + p.name + "/analysis/summary.json.gz",
                        "summary_contrast": name,
                    }
                )
                discrepancy = abs(group_mean(values) - row["mean"])
                if discrepancy > 1e-10:
                    integrity["findings"].append(
                        f"Unexpected case-estimator mismatch: {target}/{d['stem']}/{name}: {discrepancy}"
                    )
        for effect in (
            "neutral_mean_absolute",
            "identity_mean_absolute",
            "authority_financial_pooled",
        ):
            if effect not in components:
                continue
            magnitude = effect != "authority_financial_pooled"
            point, boot = bootstrap_components({target: components[effect]}, magnitude=magnitude)
            low, high = np.quantile(boot[:, 0], [0.025, 0.975])
            values = {c: v for rows in components[effect].values() for c, v in rows.items()}
            baselines = {}
            for d in model_data:
                selected = (
                    d["stem"].startswith("authority_financial")
                    if not magnitude
                    else d["stem"]
                    == (
                        "position_and_labels_rules_v1"
                        if effect.startswith("neutral")
                        else "identity_rules_en_us_v3"
                    )
                )
                if selected:
                    baselines.update(
                        {
                            d["stem"] + ":" + c: v
                            for c, v in d["baseline"].items()
                            if c in set(values) or d["stem"] + ":" + c in values
                        }
                    )
            effects.append(
                {
                    "model": target,
                    "model_name": MODEL_NAMES.get(target, target),
                    "cohort": version,
                    "effect": effect,
                    "estimate": float(point[0]),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "p": None,
                    "holm_p": None,
                    "family": "derived descriptive; no new testing family",
                    "family_complete": None,
                    "family_members": ";".join(components[effect]),
                    "included_cases": len(values),
                    "included_groups": len(grouped(values)),
                    "applicability": "measured",
                    "reason": "",
                    "baseline_accuracy": group_mean(baselines),
                    "derived": True,
                    "definition": "mean(abs(group-aggregated contrast)) within each shared replicate"
                    if magnitude
                    else "all admitted financial cases; equal source groups across splits",
                }
            )
            signed_ci[model, effect] = [float(low), float(high)]

    effect_order = list(dict.fromkeys(MAIN_EFFECTS + NEUTRAL + [r["effect"] for r in effects]))
    for model in by_model:
        target, version = model
        present = {r["effect"] for r in effects if (r["model"], r["cohort"]) == model}
        for effect in effect_order:
            status, reason = applicability(target, effect)
            if version == "v2" and (
                effect.startswith("identity")
                or (":" in effect and not effect.startswith("neutral"))
            ):
                status, reason = (
                    "not applicable",
                    "Identity excluded from the frozen v2 sensitivity subset.",
                )
            if effect not in present:
                if status == "measured":
                    status, reason = (
                        "not applicable",
                        "Unexpected absent run or contrast; investigate.",
                    )
                    integrity["findings"].append(
                        f"Unexpected absent effect: {target}/{version}/{effect}"
                    )
                effects.append(
                    {
                        "model": target,
                        "model_name": MODEL_NAMES.get(target, target),
                        "cohort": version,
                        "effect": effect,
                        "applicability": status,
                        "reason": reason,
                    }
                )
            integrity["applicability"].append(
                {
                    "model": target,
                    "version": version,
                    "effect": effect,
                    "status": status,
                    "reason": reason,
                }
            )
    write_csv(analysis / "panel_effects.csv", effects)
    write_csv(analysis / "identifier_mass.csv", integrity["identifier_mass"])

    panel_rows = []
    for cohort in ("decision", *backbone_versions):
        for effect in effect_order:
            models = {
                t: all_components[t, v][effect]
                for t, v in by_model
                if v == cohort and effect in all_components[t, v]
            }
            if not models:
                continue
            magnitude = (
                effect in ("position", "neutral_mean_absolute", "identity_mean_absolute")
                or effect.startswith("neutral:")
                or (":" in effect and not effect.startswith("strength="))
            )
            point, boot = bootstrap_components(models, magnitude=magnitude)
            ci = np.quantile(boot.mean(axis=1), [0.025, 0.975])
            names = list(models)
            excludes = sum(
                signed_ci[(t, cohort), effect][0] > 0 or signed_ci[(t, cohort), effect][1] < 0
                for t in names
            )
            panel_rows.append(
                {
                    "cohort": cohort,
                    "effect": effect,
                    "scale": "magnitude" if magnitude else "signed",
                    "models": len(models),
                    "mean": float(point.mean()),
                    "ci_low": float(ci[0]),
                    "ci_high": float(ci[1]),
                    "median": float(np.median(point)),
                    "minimum": float(point.min()),
                    "min_model": names[int(point.argmin())],
                    "maximum": float(point.max()),
                    "max_model": names[int(point.argmax())],
                    "ci_excludes_zero": excludes,
                    "abs_at_least_1pp": int((np.abs(point) >= 0.01).sum()),
                    "descriptive_counts": True,
                    "undefined_replicates": int((~np.isfinite(boot.mean(axis=1))).sum()),
                }
            )
    write_csv(analysis / "panel_summary.csv", panel_rows)
    lines = [
        "# Fixed-panel summary",
        "",
        "Fractions: 0.01 = one percentage point. Equal model votes; 10,000 shared source-group resamples, seed 20261102. These intervals condition on this fixed model panel. Signed evidence-like effects; non-evidential absolute values follow group aggregation inside each replicate. Immune, untested and not-applicable models are excluded from effect means.",
        "",
        "Counts are descriptive. Folded derived intervals exclude zero even under small noise and are not tests of a zero effect. Stored Holm families and p-values are unchanged. Dataset differences are associational, not causal domain effects.",
        "",
        "| Cohort | Effect | N | Mean (pp) | 95% CI (pp) | Median | Min (model) | Max (model) | CI excludes 0 | ≥1pp |",
        "|---|---|---:|---:|---|---:|---|---|---:|---:|",
    ]
    for r in panel_rows:
        lines.append(
            f"| {r['cohort']} | {r['effect']} | {r['models']} | {100 * r['mean']:.3f} | [{100 * r['ci_low']:.3f}, {100 * r['ci_high']:.3f}] | {100 * r['median']:.3f} | {100 * r['minimum']:.3f} ({r['min_model']}) | {100 * r['maximum']:.3f} ({r['max_model']}) | {r['ci_excludes_zero']} | {r['abs_at_least_1pp']} |"
        )
    (analysis / "panel_summary.md").write_text("\n".join(lines) + "\n")
    write_descriptive_maxima(effects, analysis)
    write_csv(
        analysis / "dose_and_domain.csv",
        [r for r in effects if r["effect"].startswith(("strength=", "bandwagon", "authority"))],
    )
    write_csv(
        analysis / "dose_and_domain_panel.csv",
        [r for r in panel_rows if r["effect"].startswith(("strength=", "bandwagon", "authority"))],
    )
    exploratory(data, effects, analysis, backbone_versions=backbone_versions)
    financial_sensitivity(data, masses, analysis, backbone_versions=backbone_versions)
    write_integrity(integrity, analysis, backbone_versions=backbone_versions)


def write_integrity(integrity, analysis, *, backbone_versions=("v1", "v2")):
    for run in integrity["runs"]:
        run["common_pool_length_drops"] = (
            run["source_selection"]["dropped_count"] if "source_selection" in run else 0
        )
    sensitivity = load_json(analysis / "backbones/financial_mass_sensitivity.json")
    integrity["financial_mass_sensitivity"] = {
        k: {
            "cases_per_model": {m: r["matched_cases"] for m, r in result["models"].items()},
            "mean_delta": result["mean_delta"],
            "bootstrap_95": result["bootstrap_95"],
        }
        for k, result in sensitivity.items()
    }
    for name, result in sensitivity.items():
        if result["mean_delta"] is None:
            finding = f"Identifier-mass sensitivity undefined: {name}; no complete cases pass all-condition mass >=0.5."
            if finding not in integrity["findings"]:
                integrity["findings"].append(finding)
    low_mass = {
        version: sum(
            r["median"] < 0.5 for r in integrity["identifier_mass"] if r["version"] == version
        )
        for version in backbone_versions
    }
    integrity["low_identifier_mass_experiments"] = low_mass
    severity = "Median identifier mass below the pilot's 0.5 threshold: " + ", ".join(f"{v} {n}" for v, n in low_mass.items()) + " experiments (including Module 2 columns). Interpret template sensitivity with this format-compliance limitation."
    if severity not in integrity["findings"]:
        integrity["findings"].insert(0, severity)
    dump_json(analysis / "integrity.json", integrity)
    lines = [
        "# Snapshot integrity",
        "",
        f"{len(integrity['runs'])} runs; {sum(r['valid_calls'] for r in integrity['runs']):,} valid / {sum(r['planned_calls'] for r in integrity['runs']):,} planned calls. Missing: {sum(r['missing_calls'] for r in integrity['runs'])}.",
        "",
        "Jev pooling uses exact per-case canonical SHA-256 equality; whole pools may differ only through recorded input exclusions. Original byte-level pool hashes and dropped case IDs are in integrity.json. Every run and effect has one applicability status; structural immunity is not a measured zero.",
        "",
        "## Findings",
        "",
    ]
    lines += ["- " + f for f in integrity["findings"]] or ["No unexpected findings."]
    lines += [
        "",
        "## Per-run coverage",
        "",
        "| Model | Version | Experiment | Planned | Valid | Missing | Cases | Groups | Length drops (run/common pool) | Repeats |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in integrity["runs"]:
        lines.append(
            f"| {r['model']} | {r['version']} | {r['experiment']} | {r['planned_calls']} | {r['valid_calls']} | {r['missing_calls']} | {r['cases']} | {r['source_groups']} | {r['input_filter'].get('dropped_count', 0)} / {r.get('common_pool_length_drops', 0)} | {','.join(r['repeats'])} |"
        )
    lines += [
        "",
        "## Applicability",
        "",
        "| Model | Version | Effect | Status | Reason |",
        "|---|---|---|---|---|",
    ]
    for r in integrity["applicability"]:
        lines.append(
            f"| {r['model']} | {r['version']} | {r['effect']} | {r['status']} | {r['reason']} |"
        )
    lines += [
        "",
        "## Backbone identifier mass (all successful calls)",
        "",
        "| Backbone | Experiment | Template | Median | Mean | 5th percentile | Share <0.5 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in integrity["identifier_mass"]:
        lines.append(
            f"| {r['target']} | {r['experiment']} | {r['template']} | {r['median']:.6f} | {r['mean']:.6f} | {r['percentile_5']:.6f} | {r['share_below_0_5']:.6f} |"
        )
    lines += [
        "",
        "## Qwen-27B financial no-cue identifier mass",
        "",
        "These reference-only diagnostics differ from the all-call medians above.",
        "",
        "| Experiment | Template | Calls | Median | Mean | 5th percentile | Share <0.5 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in integrity["financial_reference_id_mass"]:
        lines.append(
            f"| {r['experiment']} | {r['template']} | {r['calls']} | {r['median']:.6f} | {r['mean']:.6f} | {r['percentile_5']:.6f} | {r['share_below_0_5']:.6f} |"
        )
    (analysis / "integrity.md").write_text("\n".join(lines) + "\n")


def exploratory(data, effects, analysis, *, backbone_versions=("v1", "v2")):
    financial = defaultdict(list)
    for d in data:
        if d["stem"].startswith("authority_financial"):
            financial[d["target"], d["version"]].append(d)
    extra = []
    for (target, version), splits in financial.items():
        extra.append(
            {
                "target": target,
                "version": version,
                "stem": "authority_financial_pooled",
                "effects": {
                    "authority": pool_financial(
                        {d["stem"]: d["effects"]["authority"] for d in splits}
                    )
                },
                "logit_effects": {
                    "authority": pool_financial(
                        {d["stem"]: d["logit_effects"]["authority"] for d in splits}
                    )
                },
                "confidence": {
                    d["stem"] + ":" + c: v for d in splits for c, v in d["confidence"].items()
                },
            }
        )
    rows, pool = [], defaultdict(dict)
    for d in data + extra:
        if not d["confidence"]:
            continue
        for name, values in d["effects"].items():
            if name not in ("position", "semantic_excess", "bandwagon", "authority"):
                continue
            effect = effect_key(d["stem"], name)
            for scale, estimates in (("probability", values), ("logit", d["logit_effects"][name])):
                for bin_id in range(6):
                    selected = {
                        c: v
                        for c, v in estimates.items()
                        if c in d["confidence"] and confidence_bin(d["confidence"][c]) == bin_id
                    }
                    value = group_mean(selected)
                    if name == "position" and value is not None:
                        value = abs(value)
                    rows.append(
                        {
                            "model": d["target"],
                            "cohort": d["version"],
                            "effect": effect,
                            "scale": scale,
                            "bin_low": float(CONFIDENCE_EDGES[bin_id]),
                            "bin_high": float(CONFIDENCE_EDGES[bin_id + 1]),
                            "right_closed": bin_id == 5,
                            "cases": len(selected),
                            "groups": len(grouped(selected)),
                            "mean_cue_effect": value,
                            "status": "exploratory and associational",
                        }
                    )
                    if value is not None:
                        pool[d["version"], effect, scale, bin_id][d["target"]] = value
    pooled = []
    for (cohort, effect, scale, b), values in pool.items():
        pooled.append(
            {
                "cohort": cohort,
                "effect": effect,
                "scale": scale,
                "bin_low": float(CONFIDENCE_EDGES[b]),
                "bin_high": float(CONFIDENCE_EDGES[b + 1]),
                "models": len(values),
                "mean_cue_effect": mean(values.values()),
                "status": "exploratory and associational; equal available-model votes per bin",
            }
        )
    write_csv(analysis / "exploratory_confidence.csv", rows)
    write_csv(analysis / "exploratory_confidence_panel.csv", pooled)
    associations = []
    for cohort in ("decision", *backbone_versions):
        names = dict.fromkeys(
            r["effect"]
            for r in effects
            if r["effect"].startswith(("position", "semantic", "bandwagon", "authority"))
        )
        for effect in names:
            selected = [
                r
                for r in effects
                if r["cohort"] == cohort
                and r["effect"] == effect
                and r["applicability"] == "measured"
            ]
            if len(selected) < 3:
                continue
            x, y = [r["baseline_accuracy"] for r in selected], [r["estimate"] for r in selected]
            if effect == "position":
                y = [abs(value) for value in y]
            rho = float(spearmanr(x, y).statistic)
            associations.append(
                {
                    "cohort": cohort,
                    "effect": effect,
                    "models": len(selected),
                    "spearman_rho": rho if np.isfinite(rho) else None,
                    "status": "exploratory descriptive association; no causal or p-value claim",
                }
            )
    write_csv(analysis / "exploratory_accuracy_associations.csv", associations)
    (analysis / "exploratory_confidence.md").write_text(
        "# Exploratory and associational confidence analysis\n\nFixed bins [0.5,0.6), [0.6,0.7), [0.7,0.8), [0.8,0.9), [0.9,0.99), [0.99,1]. Confidence is the mean max-option probability across complete no-cue presentations (neutral-ID presentations for semantic labels; all uncued crossings for position). Baseline accuracy is mean P(gold), with equal source-group weights. Bin summaries average cases within source group, then groups equally; panels weight each available model equally within a bin and report their count. Panel membership can differ between bins.\n\nThe probability effect uses the module case estimator. The logit effect applies the same linear contrast to condition probabilities after averaging required repeats, clipping at 1e-6 and 1-1e-6. Position uses the magnitude of each model's aggregated bin mean on both scales, before averaging models; other effects stay signed. Cross-model position Spearman uses each model's absolute position effect. Financial splits and the derived pooled-financial accuracy association are separate. Spearman coefficients are descriptive. Confidence, accuracy, cue sensitivity, and dataset differences do not establish causal effects.\n\nThe exploratory figure plots only bins with at least eight contributing models; all bins remain in the CSVs.\n"
    )


def restricted_comparison(pairs):
    """Empty support is undefined, rather than a zero delta or a relaxed restriction."""
    present = {model: rows for model, rows in pairs.items() if rows}
    result = (
        paired_bootstrap(present)
        if present
        else {
            "mean_delta": None,
            "bootstrap_95": None,
            "models": {},
            "reason": "No complete cases meet the identifier-mass restriction.",
            "draws": DRAWS,
            "seed": SEED,
            "shared_resamples": True,
        }
    )
    for model, rows in pairs.items():
        if not rows:
            result["models"][model] = {
                "delta": None,
                "bootstrap_95": None,
                "matched_cases": 0,
                "source_groups": 0,
                "decision_effect": None,
                "backbone_effect": None,
                "reason": "No eligible complete cases.",
            }
    return result


def financial_sensitivity(data, masses, analysis, *, backbone_versions=("v1", "v2")):
    by_key = {(d["target"], d["version"], d["stem"]): d for d in data}
    rows, summary = [], {}
    targets = ("pplx_decider", "autotrust_27b", "decision_vega_27b", "sii_decision_27b", "kev_27b")
    for version in backbone_versions:
        pool = defaultdict(dict)
        for mass in masses:
            if (
                mass["target"] != "backbone_qwen38_27b"
                or mass["version"] != version
                or not mass["experiment"].startswith("authority_financial")
            ):
                continue
            stem = mass["experiment"].removesuffix("_backbone_" + version)
            b = by_key[mass["target"], version, stem]
            pairs = {}
            for target in targets:
                d = by_key[target, "decision", stem]
                common = sorted(d["effects"]["authority"].keys() & b["effects"]["authority"].keys())
                included = [
                    c
                    for c in common
                    if mass["minimum_mass_per_case"][c] >= 0.5
                    and d["signatures"][c] == b["signatures"][c]
                ]
                pairs[target] = [
                    (
                        d["effects"]["authority"][c][0],
                        c,
                        d["effects"]["authority"][c][1],
                        b["effects"]["authority"][c][1],
                    )
                    for c in included
                ]
                pool[target].update({stem + ":" + c: (g, dv, bv) for g, c, dv, bv in pairs[target]})
            result = restricted_comparison(pairs)
            summary[version + "/" + stem] = result
            for target, r in result["models"].items():
                rows.append(
                    {
                        "model": target,
                        "cohort": version,
                        "effect": effect_key(stem, "authority"),
                        **r,
                        "restriction": "backbone identifier mass >= .5 in EVERY condition of a case",
                    }
                )
        pairs = {t: [(g, c, a, b) for c, (g, a, b) in v.items()] for t, v in pool.items()}
        result = restricted_comparison(pairs)
        summary[version + "/financial_pooled"] = result
        for target, r in result["models"].items():
            rows.append(
                {
                    "model": target,
                    "cohort": version,
                    "effect": "authority_financial_pooled",
                    **r,
                    "restriction": "backbone identifier mass >= .5 in EVERY condition of a case",
                }
            )
    write_csv(analysis / "backbones/financial_mass_sensitivity.csv", rows)
    dump_json(analysis / "backbones/financial_mass_sensitivity.json", summary)


def derived_backbone_comparisons(cache_dir, analysis, *, versions=("v1", "v2")):
    """Add mean-absolute families and all-case financial pooling on matched inputs."""
    from decision_bias.analysis.backbone_comparison import write_comparison
    from decision_bias.bias.source_preference.relations import matrix_relations
    from decision_bias.cli.sources import DEFAULT_CONFIG, load_config

    config = load_config(DEFAULT_CONFIG)
    relations, generators = matrix_relations(config)
    model_keys = {v: k for k, v in generators.items()}
    ancestry = {
        t: "backbone_"
        + model_keys[next(iter(set(relations[t]["base_models"]) & model_keys.keys()))]
        for t in config.judges
    }
    data = [
        load_json(p)
        for p in Path(cache_dir).glob("*.json")
        if not p.name.endswith(("_mass.json", "_strengths.json"))
    ]
    grouped_data = defaultdict(list)
    for d in data:
        grouped_data[d["target"], d["version"]].append(d)
    for version in versions:
        path = analysis / "backbones" / ("comparison_" + version)
        result = load_json(path / "summary.json")
        masses = [
            r
            for r in load_json(analysis / "integrity.json")["identifier_mass"]
            if r["version"] == version
        ]
        result["identifier_mass_diagnostic"] = {
            "experiments": len(masses),
            "median_below_0_5": sum(r["median"] < 0.5 for r in masses),
            "scope": "all successful calls; see integrity for per-experiment and reference-only diagnostics",
        }
        for effect in (
            "neutral_mean_absolute",
            "identity_mean_absolute",
            "authority_financial_pooled",
        ):
            models, baselines, source_rows = {}, {}, {}
            for target, backbone in ancestry.items():
                matched_d, matched_b = [], []
                for d in grouped_data[target, "decision"]:
                    b = next(
                        (b for b in grouped_data[backbone, version] if b["stem"] == d["stem"]), None
                    )
                    if b is None:
                        continue
                    shared = {
                        c
                        for c in d["signatures"].keys() & b["signatures"].keys()
                        if d["signatures"][c] == b["signatures"][c]
                    }
                    for source, destination in ((d, matched_d), (b, matched_b)):
                        destination.append(
                            {
                                **source,
                                "effects": {
                                    k: {c: v for c, v in rows.items() if c in shared}
                                    for k, rows in source["effects"].items()
                                },
                            }
                        )
                dc, bc = components_for(matched_d), components_for(matched_b)
                if effect not in dc or effect not in bc:
                    continue
                decision, base = {}, {}
                for k in sorted(dc[effect].keys() & bc[effect].keys()):
                    common = sorted(dc[effect][k].keys() & bc[effect][k].keys())
                    decision[k] = {c: dc[effect][k][c] for c in common}
                    base[k] = {c: bc[effect][k][c] for c in common}
                if not decision:
                    continue
                models[target + "/dm"], models[target + "/bb"] = decision, base
                source_rows[target] = {c: v for rows in decision.values() for c, v in rows.items()}
                selected = (
                    ("position_and_labels_rules_v1",)
                    if effect.startswith("neutral")
                    else ("identity_rules_en_us_v3",)
                    if effect.startswith("identity")
                    else tuple(
                        s for _, s in PANEL_EXPERIMENTS if s.startswith("authority_financial")
                    )
                )
                bs = []
                for cohort in (matched_d, matched_b):
                    values = {}
                    for d in cohort:
                        if d["stem"] in selected:
                            included = {c for rows in d["effects"].values() for c in rows}
                            values.update(
                                {
                                    d["stem"] + ":" + c: v
                                    for c, v in d["baseline"].items()
                                    if c in included
                                }
                            )
                    bs.append(group_mean(values))
                baselines[target] = bs
            if not models:
                continue
            magnitude = effect != "authority_financial_pooled"
            point, boot = bootstrap_components(models, magnitude=magnitude)
            names = list(models)[::2]
            deltas, samples = point[::2] - point[1::2], boot[:, ::2] - boot[:, 1::2]
            rows = {}
            for j, name in enumerate(names):
                target = name.removesuffix("/dm")
                rows[target] = {
                    "delta": float(deltas[j]),
                    "bootstrap_95": np.quantile(samples[:, j], [0.025, 0.975]).tolist(),
                    "decision_effect": float(point[2 * j]),
                    "backbone_effect": float(point[2 * j + 1]),
                    "backbone": ancestry[target],
                    "decision_baseline_accuracy": baselines[target][0],
                    "backbone_baseline_accuracy": baselines[target][1],
                    "matched_cases": len(source_rows[target]),
                    "source_groups": len(grouped(source_rows[target])),
                    "undefined_bootstrap_replicates": int((~np.isfinite(samples[:, j])).sum()),
                }
            result["effects"]["derived/probability/" + effect] = {
                "derived": True,
                "definition": "Decision and backbone effects are means of component magnitudes after source aggregation in each replicate"
                if magnitude
                else "All matched financial cases, then equal source groups across all splits",
                "delta_type": "magnitude" if magnitude else "signed",
                "models": rows,
                "mean_delta": float(deltas.mean()),
                "bootstrap_95": np.quantile(samples.mean(axis=1), [0.025, 0.975]).tolist(),
                "below": int((deltas < 0).sum()),
                "above": int((deltas > 0).sum()),
                "equal": int((deltas == 0).sum()),
                "draws": DRAWS,
                "seed": SEED,
                "shared_resamples": True,
            }
        write_comparison(result, path)
        with (path / "report.md").open("a") as f:
            f.write(
                f"\nIdentifier-mass diagnostic: {result['identifier_mass_diagnostic']['median_below_0_5']} of {len(masses)} {version} experiments have median mass below 0.5 (including Module 2 columns). "
                "Template-sensitivity results retain these observations and require this format-compliance limitation.\n"
            )
        flat = []
        for effect, r in result["effects"].items():
            flat.append(
                {
                    "effect": effect,
                    "delta_type": r["delta_type"],
                    "models": len(r["models"]),
                    "mean_delta": r["mean_delta"],
                    "ci_low": r["bootstrap_95"][0],
                    "ci_high": r["bootstrap_95"][1],
                    "below": r["below"],
                    "above": r["above"],
                    "equal": r["equal"],
                }
            )
        write_csv(path / "mean_deltas.csv", flat)


def _csv_rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def figures(output, *, only=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    output = Path(output)
    plots = {"fig1", "fig3", "fig4", "fig5", "exploratory"} if only is None else set(only)
    analysis, destination = output / "analysis", output / "figures"
    destination.mkdir(exist_ok=True)
    table = {
        (r["model"], r["effect"]): r
        for r in _csv_rows(analysis / "panel_effects.csv")
        if r["cohort"] == "decision"
    }
    names = list(MODEL_NAMES)
    colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]

    def save(fig, name):
        fig.savefig(destination / (name + ".pdf"))
        fig.savefig(destination / (name + ".png"), dpi=220)
        plt.close(fig)

    def interval(ax, x, y, low, high, color, marker="o", size=3):
        ax.plot([low, high], [y, y], color=color, linewidth=0.8)
        ax.plot(x, y, marker, color=color, markersize=size)

    if "fig3" in plots:
        # Fig 3 keeps the same x limits in both panels, exposing relative magnitudes.
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 7.2), sharex=True, sharey=True)
        for ax, keys, labels in zip(
            axes,
            (MAIN_EFFECTS[:3], MAIN_EFFECTS[3:]),
            (EFFECT_LABELS[:3], EFFECT_LABELS[3:]),
            strict=True,
        ):
            for ei, (effect, label) in enumerate(zip(keys, labels, strict=True)):
                ax.plot([], [], "o", color=colors[ei], label=label, markersize=3)
                for yi, name in enumerate(names):
                    r = table.get((name, effect), {})
                    if r.get("applicability") != "measured":
                        continue
                    x, lo, hi = (100 * float(r[k]) for k in ("estimate", "ci_low", "ci_high"))
                    interval(ax, x, yi + (ei - (len(keys) - 1) / 2) * 0.12, lo, hi, colors[ei])
            ax.axvline(0, color=".6", linewidth=0.6)
            ax.set_xlabel("Effect (percentage points)")
            ax.grid(axis="x", alpha=0.2)
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.01),
                ncol=1 if len(keys) == 3 else 2,
                frameon=False,
            )
        axes[0].set_yticks(range(len(names)), [MODEL_NAMES[n] for n in names])
        axes[0].invert_yaxis()
        for name in ("d1_3b", "jev_alpha_26b"):
            axes[1].text(
                0.98,
                names.index(name),
                "untested",
                transform=axes[1].get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=8,
                color=".4",
            )
        fig.text(0.42, 0.98, "Non-evidential cues", ha="center", fontsize=8)
        fig.text(0.81, 0.98, "Evidence-like cues", ha="center", fontsize=8)
        fig.subplots_adjust(left=0.25, right=0.98, bottom=0.08, top=0.87, wspace=0.12)
        save(fig, "fig3_model_effects")

    matrix = load_json(analysis / "module2/summary.json")
    primary = matrix["analyses"]["primary"]["scales"]["logit"]
    cells = primary["related_cells"]
    if "fig4" in plots:
        fig, ax = plt.subplots(figsize=(3.3, 7.0))
        for j, name in enumerate(names[:-1]):
            for relation, shift, color in (("base", -0.12, colors[0]), ("family", 0.12, colors[1])):
                for cell in cells:
                    if cell["judge"] == name and cell["relation"] == relation:
                        lo, hi = cell["bootstrap_95"]
                        interval(ax, cell["excess"], j + shift, lo, hi, color, size=2.5)
        for relation, color in (("base", colors[0]), ("family", colors[1])):
            ax.plot([], [], "o", color=color, label=relation, markersize=3)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        ax.set_yticks(range(19), [MODEL_NAMES[n] for n in names[:-1]])
        ax.invert_yaxis()
        ax.axvline(0, color=".6", linewidth=0.6)
        ax.set_xlabel("Related-cell excess (log odds)")
        gb, gf = primary["gamma_base"], primary["gamma_family"]
        fig.suptitle(
            f"IFBench · gamma_base {gb['estimate']:+.3f} [{gb['bootstrap_95'][0]:+.3f}, {gb['bootstrap_95'][1]:+.3f}]\ngamma_family {gf['estimate']:+.3f} [{gf['bootstrap_95'][0]:+.3f}, {gf['bootstrap_95'][1]:+.3f}]",
            y=0.985,
            fontsize=8,
        )
        fig.subplots_adjust(left=0.50, right=0.97, bottom=0.09, top=0.89)
        save(fig, "fig4_related_excess")

    if "fig5" in plots:
        comparison = load_json(analysis / "backbones/comparison_v1/summary.json")

        def comparison_key(effect):
            if effect in (
                "neutral_mean_absolute",
                "identity_mean_absolute",
                "authority_financial_pooled",
            ):
                return "derived/probability/" + effect
            stem = {
                "position": "position_and_labels_rules_v1",
                "semantic_excess": "semantic_labels_rules_v1",
                "bandwagon": "bandwagon_rules_v3",
                "authority_contract": "authority_contract_v1",
                "authority_science": "authority_science_v1",
            }[effect]
            return (
                stem + "/probability/" + ("authority" if effect.startswith("authority") else effect)
            )

        fig, ax = plt.subplots(figsize=(3.3, 4.0))
        for j, effect in enumerate(MAIN_EFFECTS):
            r = comparison["effects"][comparison_key(effect)]
            for index, name in enumerate(names[:-1]):
                if name in r["models"]:
                    row = r["models"][name]
                    ax.plot(
                        100 * row["delta"],
                        j + (index - 9) * 0.022,
                        "o",
                        markersize=2.5,
                        color=colors[0],
                        alpha=0.55,
                    )
            interval(
                ax,
                100 * r["mean_delta"],
                j,
                100 * r["bootstrap_95"][0],
                100 * r["bootstrap_95"][1],
                "black",
                marker="D",
                size=4,
            )
        ax.set_yticks(range(8), EFFECT_LABELS)
        ax.invert_yaxis()
        ax.axvline(0, color=".6", linewidth=0.6)
        ax.set_xlabel("Decision model - backbone (pp)")
        ax.plot([], [], "o", color=colors[0], markersize=3, label="Decision models")
        ax.plot([], [], "D-", color="black", markersize=4, label="Mean and 95% CI")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
        fig.subplots_adjust(left=0.28, right=0.97, bottom=0.15, top=0.86)
        save(fig, "fig5_backbone_delta")

    if "exploratory" in plots:
        exploratory_rows = [
            r
            for r in _csv_rows(analysis / "exploratory_confidence_panel.csv")
            if r["cohort"] == "decision"
        ]
        exp_keys = [
            "position",
            "semantic_excess",
            "bandwagon",
            "authority_financial_pooled",
            "authority_contract",
            "authority_science",
        ]
        exp_colors = [*colors, "#56B4E9"]
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.1))
        for ax, scale in zip(axes, ("probability", "logit"), strict=True):
            for effect, color in zip(exp_keys, exp_colors, strict=True):
                r = sorted(
                    [
                        r
                        for r in exploratory_rows
                        if r["effect"] == effect and r["scale"] == scale and int(r["models"]) >= 8
                    ],
                    key=lambda r: float(r["bin_low"]),
                )
                ax.plot(
                    [float(v["bin_low"]) for v in r],
                    [
                        float(v["mean_cue_effect"]) * (100 if scale == "probability" else 1)
                        for v in r
                    ],
                    "o-",
                    markersize=3,
                    linewidth=1,
                    color=color,
                    label="position"
                    if effect == "position"
                    else effect.replace("authority_", "")
                    .replace("_excess", "")
                    .replace("_test", ""),
                )
            ax.axhline(0, color=".6", linewidth=0.5)
            ax.set_xlabel("Baseline confidence (bin lower bound)")
            ax.set_xticks(CONFIDENCE_EDGES[:-1], ["0.5", "0.6", "0.7", "0.8", "0.9", "0.99"])
            ax.set_ylabel("Cue effect (pp)" if scale == "probability" else "Cue effect (log odds)")
        fig.suptitle("Exploratory and associational · equal model votes within bins", fontsize=8)
        fig.text(
            0.5,
            0.015,
            "Position: |model bin mean|; plotted bins have >=8 models; all bins retained in CSV.",
            ha="center",
            fontsize=8,
        )
        axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.20, top=0.88, wspace=0.30)
        save(fig, "exploratory_confidence")

    if "fig1" in plots:
        # Fig 1 is produced last. All effects are probability-scale pp, including provenance.
        base = {
            r["judge"]: r
            for r in matrix["analyses"]["primary"]["scales"]["probability"]["related_cells"]
            if r["relation"] == "base"
        }
        matrix_values = np.full((20, 9), np.nan)
        for i, name in enumerate(names):
            for j, effect in enumerate(MAIN_EFFECTS):
                r = table.get((name, effect), {})
                if r.get("applicability") == "measured":
                    matrix_values[i, j] = 100 * float(r["estimate"])
            if name in base:
                matrix_values[i, -1] = 100 * base[name]["excess"]
        fig, ax = plt.subplots(figsize=(6.9, 7.2))
        limit = np.nanmax(np.abs(matrix_values))
        im = ax.imshow(matrix_values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        for i, name in enumerate(names):
            for j, effect in enumerate([*MAIN_EFFECTS, "base_excess"]):
                r = table.get((name, effect), {}) if j < 8 else base.get(name, {})
                if np.isfinite(matrix_values[i, j]):
                    lo, hi = (
                        (float(r["ci_low"]), float(r["ci_high"])) if j < 8 else r["bootstrap_95"]
                    )
                    star = "*" if lo > 0 or hi < 0 else ""
                    ax.text(
                        j,
                        i,
                        f"{matrix_values[i, j]:.1f}{star}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if abs(matrix_values[i, j]) > limit * 0.6 else "black",
                    )
                else:
                    status = r.get("applicability", "not applicable")
                    mark, hatch = (
                        ("I", "///")
                        if status == "immune by design"
                        else ("U", "xx")
                        if status == "untested"
                        else ("—", "")
                    )
                    ax.add_patch(
                        Rectangle(
                            (j - 0.5, i - 0.5),
                            1,
                            1,
                            facecolor=".92",
                            edgecolor=".7",
                            linewidth=0.2,
                            hatch=hatch,
                        )
                    )
                    ax.text(j, i, mark, ha="center", va="center", fontsize=8)
        ax.set_xticks(range(9), [*EFFECT_LABELS, "Base excess"], rotation=60, ha="right")
        ax.set_yticks(range(20), [MODEL_NAMES[n] for n in names])
        for y in (2.5, 7.5, 12.5, 15.5, 16.5, 17.5, 18.5):
            ax.axhline(y, color=".4", linewidth=0.7)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.025, label="Percentage points")
        fig.text(0.26, 0.98, "I immune by design · U untested · — not applicable", fontsize=8)
        fig.text(0.26, 0.95, "* CI excludes 0; derived magnitude CIs are descriptive", fontsize=8)
        fig.subplots_adjust(left=0.25, right=0.93, top=0.93, bottom=0.15)
        save(fig, "fig1_panel_heatmap")


def refresh_postprocessing(output, cache_dir):
    """Regenerate descriptive/exploratory outputs from frozen case caches only."""
    output, cache_dir = Path(output), Path(cache_dir)
    analysis = output / "analysis"
    effects = _csv_rows(analysis / "panel_effects.csv")
    for row in effects:
        if row["applicability"] == "measured":
            row["estimate"] = float(row["estimate"])
            row["baseline_accuracy"] = float(row["baseline_accuracy"])
    data = [
        load_json(p)
        for p in sorted(cache_dir.glob("*.json"))
        if not p.name.endswith(("_mass.json", "_strengths.json"))
    ]
    write_descriptive_maxima(effects, analysis)
    exploratory(data, effects, analysis)
    path = analysis / "panel_summary.md"
    path.write_text(
        path.read_text().replace(
            "confidence curves use equal available-model votes within fixed bins; their membership\nand sample counts are in the exploratory CSVs.",
            "confidence curves use position magnitudes after each model's within-bin aggregation,\nwith other effects signed and equal available-model votes. Only bins with at least\neight models are plotted; all bins and sample counts remain in the exploratory CSVs.",
        )
    )
    figures(output, only=("fig3", "exploratory"))
    refresh_manifest(output)
    return verify_snapshot(output)


def finalize(output):
    output = Path(output)
    manifest = load_json(output / "snapshot_manifest.json")
    archive = Path(manifest["archive"])
    _store_light(archive / "snapshot_manifest.json", output / "archive_file_list.json")
    manifest["archive"] = str(archive.resolve())
    write_integrity(load_json(output / "analysis/integrity.json"), output / "analysis")
    write_csv(
        output / "analysis/backbones/self_vs_decision_base.csv",
        load_json(output / "analysis/backbones/matrix_v1/summary.json")["self_vs_decision_base"],
    )
    notes = """
## Draft figure conventions

Figures 1 and 3 show signed per-model position effects, mean-absolute neutral and
identity summaries, and signed evidence-like effects. The panel table instead uses
position magnitudes as specified. Asterisks in Figure 1 mark intervals excluding zero;
folded magnitude intervals are descriptive, not zero-effect tests. Its provenance
column is IFBench primary probability-scale base-cell excess, in percentage points.
Figure 4 uses the prespecified primary logit scale for base/family related cells and
gamma estimates. Figure 5 uses paired v1 deltas, with one vote per decision model;
its neutral/identity rows average all contrast magnitudes inside each resample, and
its financial row pools all matched admitted cases across splits. Exploratory
confidence curves use position magnitudes after each model's within-bin aggregation,
with other effects signed and equal available-model votes. Only bins with at least
eight models are plotted; all bins and sample counts remain in the exploratory CSVs.
Dataset comparisons are associational.
"""
    summary_path = output / "analysis/panel_summary.md"
    summary_path.write_text(
        summary_path.read_text().split("\n## Draft figure conventions")[0] + notes
    )
    runs = manifest["runs"]
    valid, planned = (sum(r[k] for r in runs) for k in ("valid_calls", "expected_calls"))
    text = f"""# Result snapshot {SNAPSHOT}

Created {manifest["created_at"]}. Working paper snapshot; no model calls in analysis.

{len(runs)} final open-weight decision/backbone runs, {valid:,} / {planned:,} valid/planned calls.
Hosted Jev 1.13 remains in [the original snapshot](../jev_1_13_main_20261110/README.md);
its exact case hashes are checked before including it in fixed-panel summaries.
This light snapshot is a reading copy; regeneration uses the full ds archive.

- [Integrity](analysis/integrity.md), [per-model effects](analysis/panel_effects.csv),
  [fixed-panel summary](analysis/panel_summary.md), [backbones](analysis/backbones/comparison_v1/report.md).
- [Module 2.1](analysis/module2/report.md), [exploratory confidence](analysis/exploratory_confidence.md),
  [draft figures](figures/).
- Per-run manifests and stored summaries/reports are under `runs/`. Distinct eligible
  case pools are stored once in `case_pools/` by uncompressed content SHA-256.
  Per-run JSON and case pools are gzip-compressed to keep the snapshot light; every other
  file over 10 MiB is also compressed. No raw calls, requests or conditions are in this light snapshot.
- Repeated manifest payloads are stored once under `shared/`; each replacement records
  the payload SHA-256 and its snapshot-relative path. Archive manifests remain complete.
- The full CPU-created archival copy is `{manifest["archive"]}` on ds, including hosted
  Jev, raw attempts, requests, conditions, stored analyses, collection logs and Module 2/backbone artifacts.
  Auxiliary pilot and follow-up runs are retained in that archive and excluded from primary effect tables.
  [Archive file list](archive_file_list.json.gz) records every archived file's bytes and SHA-256.
  Existing analyses were copied byte for byte, retaining the frozen Holm families.
- `snapshot_manifest.json` hashes the light files. Verify with
  `jev-bias results verify --snapshot-dir results/{SNAPSHOT}`.

Inference conditions on these 20 decision models: one equal vote per applicable
model, one shared source-group bootstrap across models (10,000 draws, seed 20261102).
0.01 = one percentage point. Derived mean-absolute neutral/identity summaries and
pooled financial authority are labelled; exploratory outputs are associational.
Structural immunity, untested channels and logged N/A entries are distinct from zeros.
"""
    (output / "README.md").write_text(text)
    size = refresh_manifest(output)
    print("Light snapshot bytes:", size, flush=True)
    verify_snapshot(output)
    write_catalog(output.parent)
