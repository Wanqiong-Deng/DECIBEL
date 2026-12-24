from __future__ import annotations

import json

import pytest

from tests.support.runtime import FakeClient as FakeClient
from tests.support.runtime import _run as _run


def test_evaluation_endpoint_can_still_reject_unlisted_version(tmp_path):
    fake = FakeClient(mode="unavailable")
    with pytest.raises(RuntimeError, match="request_schema: model unavailable"):
        _run(tmp_path, fake)
    assert fake.calls >= 1
    assert not (tmp_path / "test-run" / "semantic_results.jsonl").exists()


def test_different_response_version_is_invalid_not_silently_pooled(tmp_path):
    counters = _run(tmp_path, FakeClient(mode="wrong_model"))
    assert counters["success"] == 0
    assert counters["failure"] == 2
    records = [
        json.loads(line)
        for line in (tmp_path / "test-run" / "failures.jsonl").read_text().splitlines()
    ]
    assert all(item["failure_category"] == "invalid_response" for item in records)
    assert all("differs from requested native model" in item["failure_detail"] for item in records)
    assert all(item["response"]["model"] == "jev-1.14.0" for item in records)
