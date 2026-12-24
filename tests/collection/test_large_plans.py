"""Full plans stream serialization and bound task count without dropping any calls."""

import asyncio

import pytest

from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import write_jsonl
from tests.support.clients import AnalysisClient
from tests.support.runtime import jev_target_plan


def test_jsonl_generator_failure_preserves_existing_file_and_cleans_temporary(tmp_path):
    path = tmp_path / "frozen.jsonl"
    write_jsonl(path, [{"before": True}])
    before = path.read_bytes()

    def failing():
        yield {"partial": True}
        raise RuntimeError("offline serialization failure")

    with pytest.raises(RuntimeError, match="serialization failure"):
        write_jsonl(path, failing())
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".jsonl-*"))
    modified = path.stat().st_mtime_ns
    write_jsonl(path, ({"before": True} for _ in range(1)))
    assert path.stat().st_mtime_ns == modified


async def test_complete_calls_use_fixed_worker_count(tmp_path, monkeypatch):
    import decision_bias.collection.runner as runner

    tasks, original = [], asyncio.create_task

    def capture(coro, **kwargs):
        tasks.append(coro.__name__)
        return original(coro, **kwargs)

    monkeypatch.setattr(runner.asyncio, "create_task", capture)
    adapter, cases, conditions = jev_target_plan(case_count=2, condition_count=None, native=True)
    planned = len(conditions) * 3
    assert planned > 3  # more calls than workers
    counts = await run_experiment(
        cases=cases,
        conditions=conditions,
        run_dir=tmp_path,
        run_id="full_bounded",
        repeat_ids=("r1", "r2", "r3"),
        concurrency=3,
        live=True,
        client_factory=AnalysisClient,
        experiment_override=adapter,
    )
    assert counts == {"planned": planned, "skipped": 0, "success": planned, "failure": 0}
    assert tasks.count("worker") == 3 and tasks.count("_writer") == 1
    assert len((tmp_path / "requests.jsonl").read_text().splitlines()) == planned
