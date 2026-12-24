"""H009 resource identity, frozen resume and the deliberately limited CLI alias."""

import asyncio
import importlib.util
import json
import subprocess
import sys

import pytest

from decision_bias.cli import _build_parser, _handle
from decision_bias.core.io import sha256_file


def hashes(directory):
    return {
        str(p.relative_to(directory)): sha256_file(p) for p in directory.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("resource", ["experiment", "target"])
def test_resource_registry_rejects_unknown_and_duplicate_ids(tmp_path, monkeypatch, resource):
    if resource == "experiment":
        from decision_bias.core import config

        path = config.experiment_config_path("native_choice")
        assert path.name == "position_and_labels_rules_v1.yaml"
        with pytest.raises(ValueError, match="unknown"):
            config.experiment_config_path("../../unregistered")
        monkeypatch.setattr(
            config,
            "EXPERIMENT_CONFIG_FILES",
            (("native_choice", "one.yaml"), ("native_choice", "two.yaml")),
        )
        with pytest.raises(ValueError, match="duplicate"):
            config.experiment_config_path("native_choice")
    else:
        from decision_bias.core import targets as target_config

        assert target_config.load_target("openai_luna").target.requested_model == "gpt-6-luna"
        with pytest.raises(ValueError, match="unknown"):
            target_config.load_target("unregistered")
        for name in ("one.yaml", "two.yaml"):
            (tmp_path / name).write_text("target_id: openai_luna\n", encoding="utf-8")
        monkeypatch.setattr(target_config, "TARGET_DIR", tmp_path)
        with pytest.raises(ValueError, match="duplicate"):
            target_config.load_target("openai_luna")


def test_identity_resume_uses_frozen_vocabulary_and_target(tmp_path, monkeypatch):
    from decision_bias.bias.identity.experiment import IdentityExperiment
    from decision_bias.cli import identity as cli
    from decision_bias.collection.runner import run_experiment
    from decision_bias.core.targets import load_target
    from tests.support.identity import IdentityClient, selected_identity

    selected, cases = selected_identity(tmp_path / "source")
    config = selected.config.model_copy(
        update={"vocabulary_path": "retired/location/attributes.yaml"}
    )
    adapter = IdentityExperiment(
        load_target(config.target_id),
        config,
        selected.vocabulary,
        collection_mode="synthetic_transport",
    )
    conditions = adapter.build_conditions(cases)
    client = IdentityClient(conditions)
    run_dir = tmp_path / "run"
    asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=run_dir,
            run_id="frozen_identity",
            repeat_ids=config.pilot.repeat_ids,
            live=False,
            experiment_override=adapter,
        )
    )
    before, count = hashes(run_dir), client.calls
    monkeypatch.setattr(
        cli, "load_protocol", lambda *a: pytest.fail("current vocabulary/config read")
    )
    monkeypatch.setattr(cli, "load_target", lambda *a: pytest.fail("current target read"))
    args = _build_parser().parse_args(
        ["identity", "run", "--dry-run", "--run-dir", str(run_dir), "--run-id", "frozen_identity"]
    )
    assert _handle(args) == 0 and client.calls == count
    assert hashes(run_dir) == before


def test_target_resume_uses_frozen_target_without_current_loader(tmp_path, monkeypatch):
    from decision_bias.core import targets as target_config
    from decision_bias.core.io import write_jsonl
    from decision_bias.data.controlled import generate_cases

    cases = tmp_path / "selected.jsonl"
    write_jsonl(cases, generate_cases())
    parser = _build_parser()
    arguments = [
        "target-run",
        "--dry-run",
        "--smoke",
        "--cases",
        str(cases),
        "--target",
        "openai_luna",
        "--run-id",
        "frozen_target",
        "--run-dir",
        str(tmp_path),
    ]
    assert _handle(parser.parse_args(arguments)) == 0
    before = hashes(tmp_path)
    monkeypatch.setattr(target_config, "load_target", lambda *a: pytest.fail("current target read"))
    assert _handle(parser.parse_args(arguments)) == 0
    assert hashes(tmp_path) == before



def test_named_resources_load_from_foreign_working_directory(tmp_path):
    script = """
import socket
def deny(*args, **kwargs): raise AssertionError('network prohibited')
socket.socket.connect = deny
from decision_bias.core.config import experiment_config_path, load_experiment_config
from decision_bias.core.targets import load_target
config = load_experiment_config(experiment_config_path('b6_bandwagon'))
assert config.protocol_id == 'bandwagon_percentage_v1'
assert load_target('jev_1_13').target.requested_model == 'jev-1.13.0'
print('foreign cwd resources and builder passed')
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "foreign cwd resources and builder passed" in result.stdout


def test_retired_python_paths_have_no_compatibility_aliases():
    assert importlib.util.find_spec("jev_bias") is None
    for name in (
        "decision_bias.cases",
        "decision_bias.module_display",
        # Retired by the package restructure (layer packages replace them).
        "decision_bias.biases",
        "decision_bias.commands",
        "decision_bias.datasets",
        "decision_bias.judgments",
        "decision_bias.providers",
        "decision_bias.utils",
        "decision_bias.config",
        "decision_bias.schemas",
        "decision_bias.runner",
        "decision_bias.analysis_dispatch",
        "decision_bias.experiments",  # split into bias/ and design/
        "decision_bias.experiments.shared_choice",
        "decision_bias.experiments.position_and_labels",
        "decision_bias.biases.b8_base_affinity",
        "decision_bias.biases.self_preference",
        "decision_bias.bias.source_preference.pair_preparation",
        "decision_bias.experiments.native_choice",
        "decision_bias.providers.typesafe",
    ):
        try:
            spec = importlib.util.find_spec(name)
        except ModuleNotFoundError:  # its parent package is gone too
            spec = None
        assert spec is None, name


def test_complete_frozen_resume_and_raw_recovery_never_create_a_transport(tmp_path):
    from tests.support.runtime import FakeClient, _run

    assert _run(tmp_path, FakeClient())["success"] == 2
    run = tmp_path / "test-run"
    before = hashes(run)

    def forbidden():
        pytest.fail("completed/recovered frozen run created a transport or model-listing client")

    from decision_bias.collection.runner import run_experiment
    from tests.support.runtime import jev_target_plan

    adapter, cases, conditions = jev_target_plan()
    manifest = json.loads((run / "run_manifest.json").read_text())
    kwargs = dict(
        experiment_override=adapter,
        cases=cases,
        conditions=conditions,
        run_dir=run,
        run_id=manifest["run_id"],
        repeat_ids=tuple(manifest["repeat_ids"]),
        live=True,
        client_factory=forbidden,
    )
    assert asyncio.run(run_experiment(**kwargs))["skipped"] == 2
    assert hashes(run) == before
    (run / "semantic_results.jsonl").write_text("")
    assert asyncio.run(run_experiment(**kwargs))["skipped"] == 2
    assert hashes(run) == before
