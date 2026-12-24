"""Shared JSONL, hashing, time, and environment helpers."""

from __future__ import annotations

import gzip
import hashlib
import json
import platform
import sys
import tempfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def stored_path(path: Path) -> Path:
    """``path`` if present, else its gzip-compressed sibling (``<name>.gz``) if present."""
    path = Path(path)
    if path.exists():
        return path
    compressed = path.with_name(path.name + ".gz")
    return compressed if compressed.exists() else path


def stored_exists(path: Path) -> bool:
    return stored_path(path).exists()


def open_text(path: Path):
    """Read text from an explicit gzip path or a compressed ``<name>.gz`` sibling."""
    actual = stored_path(path)
    if actual.suffix == ".gz":
        return gzip.open(actual, "rt", encoding="utf-8")
    return actual.open(encoding="utf-8")


def utc_now() -> datetime:
    return datetime.now(UTC)


def canonical_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=lambda item: (
            item.model_dump(mode="json")
            if isinstance(item, BaseModel)
            else TypeError(f"not JSON serializable: {type(item).__name__}")
        ),
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def ordered_json(value: Any) -> str:
    """Preserve request insertion order: criteria order is experimental material."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def artifact_json(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    # Keep historical case bytes stable, but never alphabetize a Jev request.
    return ordered_json(value) if "request" in value else canonical_json(value)


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, records: Iterable[BaseModel | dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".jsonl-", delete=False
        ) as handle:
            temporary = Path(handle.name)
            for record in records:
                handle.write(artifact_json(record) + "\n")
        if path.exists() and sha256_file(path) == sha256_file(temporary):
            return
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def append_jsonl(path: Path, record: BaseModel | dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(artifact_json(record) + "\n")


def iter_jsonl(path: Path, model: type[T]):
    """Validate one observation at a time, including during large-run recovery."""
    with open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield model.model_validate_json(line)
            except Exception as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error


def read_jsonl(path: Path, model: type[T]) -> list[T]:
    return list(iter_jsonl(path, model))


def git_snapshot() -> dict[str, Any]:
    """Commit and dirty flag of the repository this package runs from (None if unknown)."""
    import subprocess

    from decision_bias.core.config import REPO_ROOT

    def git(*args):
        try:
            result = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def environment_snapshot() -> dict[str, Any]:
    """Return reproducibility metadata without environment variables or secrets."""
    return {
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "producer_version": __import__("decision_bias").__version__,
        "git": git_snapshot(),
    }
