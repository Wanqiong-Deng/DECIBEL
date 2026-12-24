"""Cross-package imports/resources and global offline protection after H005 moves."""

import json
import socket
import subprocess
import sys

import pytest


def test_all_production_modules_import_in_fresh_offline_process(repo_root):
    script = """
import importlib, json, pkgutil, socket
def blocked(*args, **kwargs):
    raise AssertionError('Network prohibited while importing production modules')
socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.create_connection = blocked
import decision_bias
modules = sorted(m.name for m in pkgutil.walk_packages(
    decision_bias.__path__, decision_bias.__name__ + '.'))
for name in modules:
    importlib.import_module(name)
unexpected = [n for n in __import__('sys').modules
              if n == 'tests' or n.startswith(('tests.', 'artifacts.'))]
assert not unexpected
print(json.dumps(modules))
"""
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=repo_root, capture_output=True, text=True, check=True
    )
    modules = json.loads(result.stdout)
    assert "decision_bias.bias.source_preference.pairing" in modules
    assert "decision_bias.analysis.selected" in modules
    assert "decision_bias.results.snapshot" in modules
    assert "decision_bias.design.targets" in modules
    assert "decision_bias.cli.runs" in modules


def test_grouped_tests_share_one_fixture_root(repo_root, fixtures_root):
    from tests.support.resources import FIXTURES_ROOT, REPO_ROOT

    assert repo_root == REPO_ROOT
    assert fixtures_root == FIXTURES_ROOT == repo_root / "tests/fixtures"
    for relative in (
        "native_contracts/source_excerpts.json",
        "native_contracts/hosted_contracts.json",
    ):
        assert (fixtures_root / relative).is_file()


@pytest.mark.parametrize("operation", ["connect", "connect_ex", "create_connection"])
def test_root_network_ban_applies_to_nested_packages(operation):
    with pytest.raises(AssertionError, match="Network is prohibited"):
        if operation == "create_connection":
            socket.create_connection(("203.0.113.1", 9))
        else:
            with socket.socket() as client:
                getattr(client, operation)(("203.0.113.1", 9))
