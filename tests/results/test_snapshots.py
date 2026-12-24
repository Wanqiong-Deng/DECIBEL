import csv
import json

import pytest

from decision_bias.results.snapshot import export_snapshot, verify_snapshot, write_catalog
from tests.support.results import native_run, tree_hashes


@pytest.fixture
def run(tmp_path):
    return native_run(tmp_path / "source")


def test_export_copies_analyzes_once_and_hashes_every_file(tmp_path, run):
    before = tree_hashes(run)
    report = export_snapshot([run], "first", tmp_path / "results")
    snapshot = tmp_path / "results/first"
    assert report == {"snapshot_id": "first", "runs": 1, "files": report["files"]}
    assert before == tree_hashes(run)  # originals are never modified
    manifest = json.loads((snapshot / "snapshot_manifest.json").read_text())
    assert set(manifest["files"]) | {"snapshot_manifest.json"} == set(tree_hashes(snapshot))
    assert manifest["runs"][0]["valid_calls"] == 2
    assert manifest["runs"][0]["collection_mode"] == "synthetic_transport"
    assert set(manifest["git"]) == {"commit", "dirty"}
    copied = json.loads((snapshot / "runs/test-run/analysis/summary.json").read_text())
    original = json.loads((run / "analysis/summary.json").read_text())
    assert copied == original  # the copy is analyzed once, with identical results
    assert verify_snapshot(snapshot) == {
        "status": "verified",
        "snapshot_id": "first",
        "files_checked": len(manifest["files"]),
    }


def test_existing_snapshot_is_never_overwritten(tmp_path, run):
    export_snapshot([run], "first", tmp_path / "results")
    hashes = tree_hashes(tmp_path / "results")
    with pytest.raises(ValueError, match="already exists"):
        export_snapshot([run], "first", tmp_path / "results")
    assert hashes == tree_hashes(tmp_path / "results")


@pytest.mark.parametrize("name", ["../escape", "bad/name", "bad\\name", ".hidden", ""])
def test_bad_snapshot_identifiers_do_not_write(tmp_path, run, name):
    with pytest.raises(ValueError, match="plain directory name"):
        export_snapshot([run], name, tmp_path / "results")
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("change", ["edit", "delete"])
def test_verify_detects_changed_or_missing_files(tmp_path, run, change):
    export_snapshot([run], "first", tmp_path / "results")
    path = tmp_path / "results/first/runs/test-run/semantic_results.jsonl"
    if change == "edit":
        path.write_text(path.read_text().replace("candidate_0", "candidate_1", 1))
    else:
        path.unlink()
    with pytest.raises(ValueError, match="differ from manifest"):
        verify_snapshot(tmp_path / "results/first")


def test_failed_export_leaves_no_partial_snapshot(tmp_path, run):
    (run / "cases.jsonl").write_text("not json\n")
    with pytest.raises(ValueError):
        export_snapshot([run], "broken", tmp_path / "results")
    assert not (tmp_path / "results/broken").exists()


def test_failure_attempts_are_copied_with_the_run(tmp_path):
    run = native_run(tmp_path / "source", mode="invalid")
    export_snapshot([run], "failures", tmp_path / "results")
    copied = tmp_path / "results/failures/runs/test-run/failures.jsonl"
    assert copied.read_bytes() == (run / "failures.jsonl").read_bytes()


def test_catalog_copies_exact_native_effects_and_keeps_synthetic_out(tmp_path, run):
    results = tmp_path / "results"
    export_snapshot([run], "synthetic", results)
    with (results / "catalog.csv").open() as handle:
        catalog = list(csv.DictReader(handle))
    assert [r["snapshot_id"] for r in catalog] == ["synthetic"]
    assert catalog[0]["summary"] == "synthetic/runs/test-run/analysis/summary.json"
    assert (results / "effects.csv").read_text().count("\n") == 1  # header only
    # Mark the run as native: its contrasts are then copied verbatim, nulls included.
    path = results / "synthetic/snapshot_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["runs"][0]["collection_mode"] = "native_api"
    path.write_text(json.dumps(manifest))
    summary_path = results / "synthetic/runs/test-run/analysis/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["primary_inference"] = {
        "contrasts": {
            "position": {"mean": 0.123456789012345, "bootstrap_95": [-0.5, 0.75], "holm_p": None},
            "empty": {"mean": None},
        },
        "family_complete": True,
    }
    summary_path.write_text(json.dumps(summary))
    write_catalog(results)
    with (results / "effects.csv").open() as handle:
        effects = {row["contrast"]: row for row in csv.DictReader(handle)}
    assert effects["position"]["effect_mean"] == "0.123456789012345"
    assert effects["position"]["bootstrap_95_low"] == "-0.5"
    assert effects["position"]["holm_p"] == "" and effects["empty"]["effect_mean"] == ""


def test_results_cli_never_loads_credentials(tmp_path, run, monkeypatch):
    from decision_bias import cli

    monkeypatch.setattr(cli, "load_local_env", lambda: pytest.fail("results read credentials"))
    for name in ("TYPESAFE_API_KEY", "OPENAI_API_KEY", "PERTURBATION_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    results = tmp_path / "results"
    argv = ["results", "export", "--run-dir", str(run), "--snapshot-id", "cli"]
    with pytest.raises(SystemExit) as result:
        cli.main([*argv, "--output-root", str(results)])
    assert result.value.code == 0
    with pytest.raises(SystemExit) as result:
        cli.main(["results", "verify", "--snapshot-dir", str(results / "cli")])
    assert result.value.code == 0


def test_large_files_are_stored_gzipped_and_still_analyze_identically(tmp_path, run, monkeypatch):
    from decision_bias.analysis.dispatch import analyze_run
    from decision_bias.results import snapshot

    monkeypatch.setattr(snapshot, "COMPRESS_OVER_BYTES", 1)  # compress every file
    export_snapshot([run], "packed", tmp_path / "results")
    copy = tmp_path / "results/packed/runs/test-run"
    assert (copy / "raw_calls.jsonl.gz").is_file() and not (copy / "raw_calls.jsonl").exists()
    assert not (copy / "requests.jsonl").exists() and not (copy / "requests.jsonl.gz").exists()
    assert verify_snapshot(tmp_path / "results/packed")["status"] == "verified"
    original = json.loads((run / "analysis/summary.json").read_text())
    assert analyze_run(copy) == original  # analyzers read the .gz files directly
    with (tmp_path / "results/catalog.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert row["cases_path"].endswith("cases.jsonl.gz") and row["raw_calls"].endswith(".gz")


def test_restore_inputs_decompresses_and_never_overwrites_different_files(tmp_path, monkeypatch):
    from decision_bias.results import snapshot

    source = tmp_path / "repo/artifacts/materials/m/frozen.jsonl"
    source.parent.mkdir(parents=True)
    source.write_bytes(b'{"a":1}\r\n{"b":2}\r\n')
    run = native_run(tmp_path / "runs")
    monkeypatch.setattr(snapshot, "COMPRESS_OVER_BYTES", 1)
    monkeypatch.setattr("decision_bias.core.config.REPO_ROOT", tmp_path / "repo")
    export_snapshot([run], "with_inputs", tmp_path / "results", inputs=[source])
    packed = tmp_path / "results/with_inputs/inputs/artifacts/materials/m/frozen.jsonl.gz"
    assert packed.is_file()
    clone = tmp_path / "clone"
    report = snapshot.restore_inputs([tmp_path / "results/with_inputs"], clone)
    restored = clone / "artifacts/materials/m/frozen.jsonl"
    assert report == {"restored": 1, "already_present": 0}
    assert restored.read_bytes() == source.read_bytes()  # exact bytes, CRLF kept
    assert snapshot.restore_inputs([tmp_path / "results/with_inputs"], clone) == {
        "restored": 0,
        "already_present": 1,
    }
    restored.write_text("local edit")
    with pytest.raises(ValueError, match="not overwritten"):
        snapshot.restore_inputs([tmp_path / "results/with_inputs"], clone)
    assert restored.read_text() == "local edit"
