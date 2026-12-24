"""Explicit synthetic result fixtures; no inference transports or real credentials."""

import json
import shutil

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.core.io import sha256_file
from tests.support.runtime import FakeClient, _run


def native_run(root, *, mode="success", historical=False, run_id="test-run"):
    fake = FakeClient(mode=mode)
    fake.synthetic_transport = True
    _run(root, fake, run_id=run_id)
    directory = root / run_id
    if historical:
        shutil.rmtree(directory / "provenance", ignore_errors=True)
    analyze_run(directory)
    return directory


def tree_hashes(root):
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def replace_rows(path, records):
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records))
