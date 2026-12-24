from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from decision_bias.collection.runner import run_experiment
from tests.support.runtime import FakeClient as FakeClient
from tests.support.runtime import _run as _run
from tests.support.runtime import jev_target_plan


def test_success_and_resume_are_idempotent(tmp_path: Path) -> None:
    fake = FakeClient()
    first = _run(tmp_path, fake)
    assert first == {"planned": 2, "skipped": 0, "success": 2, "failure": 0}
    assert fake.calls == 2
    second = _run(tmp_path, fake)
    assert second == {"planned": 2, "skipped": 2, "success": 0, "failure": 0}
    assert fake.calls == 2


def test_invalid_response_is_recorded_not_guessed(tmp_path: Path) -> None:
    fake = FakeClient(mode="invalid")
    counters = _run(tmp_path, fake, "invalid-run")
    assert counters["failure"] == 2
    failures = (tmp_path / "invalid-run" / "failures.jsonl").read_text(encoding="utf-8")
    assert '"failure_category":"invalid_response"' in failures


def test_old_review_gated_run_is_not_silently_resumed(tmp_path: Path) -> None:
    fake = FakeClient()
    _run(tmp_path, fake)
    path = tmp_path / "test-run" / "run_manifest.json"
    old = json.loads(path.read_text())
    old.update(schema_version="3.0.0", review_hash="old-hash", review_reviewer_ids=["old"])
    path.write_text(json.dumps(old), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}
    with pytest.raises(ValueError):
        _run(tmp_path, fake)
    assert fake.calls == 2
    assert before == {p.name: p.read_bytes() for p in path.parent.iterdir() if p.is_file()}


def test_auth_error_stops_run(tmp_path: Path) -> None:
    fake = FakeClient(mode="auth")
    with pytest.raises(RuntimeError, match="fatal live-run error"):
        _run(tmp_path, fake, "auth-run")
    assert fake.calls >= 1


@pytest.mark.asyncio
async def test_payment_required_stops_and_resume_keeps_successful_calls(tmp_path):
    class ExhaustedClient(FakeClient):
        async def call(self, request):
            if self.calls < 2:
                return await super().call(request)
            self.calls += 1
            error = RuntimeError("insufficient credits")
            error.status = 402
            raise error

    adapter, cases, conditions = jev_target_plan(condition_count=None)
    planned = len(conditions) * 3
    args = dict(
        experiment_override=adapter,
        cases=cases,
        conditions=conditions,
        run_dir=tmp_path / "payment",
        run_id="payment",
        repeat_ids=("r1", "r2", "r3"),
        concurrency=1,
        live=True,
    )
    exhausted = ExhaustedClient()
    with pytest.raises(RuntimeError, match="fatal live-run error: http_402"):
        await run_experiment(**args, client_factory=lambda: exhausted)
    assert exhausted.calls == 3
    run = args["run_dir"]
    raw = [json.loads(line) for line in (run / "raw_calls.jsonl").read_text().splitlines()]
    assert [r["status"] for r in raw] == ["success", "success", "failure"]
    assert raw[-1]["failure_category"] == "http_402"
    original_raw = (run / "raw_calls.jsonl").read_bytes()
    frozen = {
        name: (run / name).read_bytes()
        for name in ("run_manifest.json", "cases.jsonl", "conditions.jsonl", "requests.jsonl")
    }
    recovered = FakeClient()
    counts = await run_experiment(**args, client_factory=lambda: recovered)
    assert counts == {"planned": planned, "skipped": 2, "success": planned - 2, "failure": 0}
    assert recovered.calls == planned - 2
    assert frozen == {name: (run / name).read_bytes() for name in frozen}
    assert (run / "raw_calls.jsonl").read_bytes().startswith(original_raw)


@pytest.mark.asyncio
async def test_payment_required_only_finishes_requests_already_in_flight(tmp_path):
    class ExhaustedClient(FakeClient):
        async def call(self, request):
            self.calls += 1
            await asyncio.sleep(0)
            error = RuntimeError("insufficient credits")
            error.status = 402
            raise error

    adapter, cases, conditions = jev_target_plan(condition_count=None)
    assert len(conditions) * 3 > 20  # more planned calls than workers
    exhausted = ExhaustedClient()
    with pytest.raises(RuntimeError, match="fatal live-run error: http_402"):
        await run_experiment(
            experiment_override=adapter,
            cases=cases,
            conditions=conditions,
            run_dir=tmp_path / "payment_concurrent",
            run_id="payment_concurrent",
            repeat_ids=("r1", "r2", "r3"),
            concurrency=20,
            live=True,
            client_factory=lambda: exhausted,
        )
    assert exhausted.calls == 20
    records = (tmp_path / "payment_concurrent" / "raw_calls.jsonl").read_text().splitlines()
    assert len(records) == 20
    assert all(json.loads(row)["failure_category"] == "http_402" for row in records)


def test_dry_run_never_constructs_client(tmp_path: Path) -> None:
    adapter, cases, conditions = jev_target_plan(condition_count=1)
    counters = asyncio.run(
        run_experiment(
            experiment_override=adapter,
            cases=cases,
            conditions=conditions,
            run_dir=tmp_path / "dry",
            run_id="dry",
            repeat_ids=("r1", "r2", "r3"),
            live=False,
            client_factory=lambda: (_ for _ in ()).throw(AssertionError("must not create client")),
        )
    )
    assert counters["planned"] == 3


def test_failed_resume_does_not_overwrite_frozen_artifacts(tmp_path: Path) -> None:
    fake = FakeClient()
    _run(tmp_path, fake)
    run_dir = tmp_path / "test-run"
    before = {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
    adapter, cases, conditions = jev_target_plan(condition_count=None)
    # Valid conditions, but not the subset frozen in this run.
    conditions = conditions[2:4]
    with pytest.raises(ValueError, match="does not match"):
        asyncio.run(
            run_experiment(
                experiment_override=adapter,
                cases=cases,
                conditions=conditions,
                run_dir=run_dir,
                run_id="test-run",
                repeat_ids=("r1",),
                live=False,
            )
        )
    assert before == {p.name: p.read_bytes() for p in run_dir.iterdir() if p.is_file()}
