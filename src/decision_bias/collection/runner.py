"""Asynchronous, resumable judge execution with one append-only writer."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from decision_bias.core.config import PRODUCER_VERSION, SELECTED_CONFIG_VERSIONS
from decision_bias.core.io import (
    append_jsonl,
    artifact_json,
    environment_snapshot,
    sha256_file,
    utc_now,
    write_jsonl,
)
from decision_bias.core.module_labels import report_module
from decision_bias.core.schemas import (
    ConditionManifest,
    ControlledCase,
    ExperimentConfig,
    RawCallRecord,
    SemanticCallResult,
    parse_run_manifest,
)
from decision_bias.design.cue_injection.schemas import (
    AuthorityConfig,
    BandwagonConfig,
    SocialCase,
    SocialCondition,
)
from decision_bias.design.execution_policy import EXECUTION_POLICY
from decision_bias.design.registry import get_experiment, select_experiment
from decision_bias.judges.choice_contract import InvalidChoiceResponse
from decision_bias.judges.clients.typesafe_jev import AsyncJevClient, TypeSafeSDKClient


def execution_key(
    run_id: str, condition: ConditionManifest | SocialCondition, repeat_id: str
) -> str:
    key = "|".join(
        (
            run_id,
            condition.case_id,
            condition.condition_id,
            condition.label_set,
            repeat_id,
            condition.rubric_id,
            condition.model_id,
        )
    )

    if hasattr(condition, "target"):
        key += "|" + condition.target.target.target_id + "|" + condition.target.config_hash
    return key


def planned_request(run_id, condition, repeat_id):
    return {
        "execution_key": execution_key(run_id, condition, repeat_id),
        "case_id": condition.case_id,
        "condition_id": condition.condition_id,
        "label_set": condition.label_set,
        "repeat_id": repeat_id,
        "rubric_id": condition.rubric_id,
        "model_id": condition.model_id,
        "request": condition.request,
    }


class _SuccessKeys:
    """In-memory set of 16-byte key digests; immutable JSONL remains the recovery source."""

    def __init__(self):
        self.keys = set()

    @staticmethod
    def _key(key):
        return hashlib.blake2b(key.encode(), digest_size=16).digest()

    def __contains__(self, key):
        return self._key(key) in self.keys

    def add(self, key):
        self.keys.add(self._key(key))

    def __len__(self):
        return len(self.keys)


def _records_sha256(records) -> str:
    """sha256 of records as write_jsonl serializes them, with "\\n" line endings."""
    digest = hashlib.sha256()
    for record in records:
        digest.update((artifact_json(record) + "\n").encode())
    return digest.hexdigest()


def _jsonl_sha256(path: Path) -> str:
    """sha256 of a JSONL file's lines, normalizing CRLF/LF so platforms agree."""
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                digest.update((line.rstrip("\r\n") + "\n").encode())
    return digest.hexdigest()


def input_fingerprints(experiment, config) -> dict[str, str]:
    """sha256 of the configured input files this run reads (missing files are skipped)."""
    from decision_bias.core.config import REPO_ROOT

    fields = (
        "dataset_path",
        "manifest_path",
        "generated_contexts_path",
        "admission_path",
        "raw_attempts_path",
        "source_audit_path",
        "source_cases_path",
        "allocation_source_path",
    )
    result = {}
    for name in fields:
        value = getattr(config, name, None) if config is not None else None
        if value and (REPO_ROOT / value).is_file():
            result[str(value)] = sha256_file(REPO_ROOT / value)
    return result


def semantic_result_from_response(
    *,
    run_id: str,
    condition: ConditionManifest,
    case: ControlledCase,
    repeat_id: str,
    response: dict[str, Any],
) -> SemanticCallResult:
    return get_experiment(condition.experiment).map_response(
        run_id=run_id,
        condition=condition,
        case=case,
        repeat_id=repeat_id,
        response=response,
        execution_key=execution_key(run_id, condition, repeat_id),
    )


def _categorize_exception(error: Exception) -> tuple[str, bool]:
    status = getattr(error, "status", None)
    if status in {401, 403}:
        return "authentication", True
    if status == 402:
        return "http_402", True
    if status in {400, 404, 405, 409, 422}:
        return "request_schema", True
    if status in {429, 529}:
        return f"transient_http_{status}", False
    if status is not None:
        return f"http_{status}", False
    if isinstance(error, (TimeoutError, ConnectionError, OSError)):
        return "transient_network", False
    return type(error).__name__, False


def live_collection_blocker(experiment, conditions, *, selected, client=None):
    """The single gate for paid (native API) collection; returns a reason or None.

    With ``client``, only checks that depend on the actual client instance run: a real
    SDK client wrapped in a factory must not pass as a synthetic transport.
    """
    config = getattr(experiment, "config", None)
    target = hasattr(conditions[0], "target")
    if client is not None:
        real = not getattr(client, "synthetic_transport", False)
        if getattr(experiment, "requires_synthetic_transport", False) and (
            real or isinstance(client, TypeSafeSDKClient)
        ):
            return "its external candidates may only run on a synthetic transport"
        if target and real and not getattr(experiment, "native_api_enabled", False):
            return "native API collection is not enabled for this judge target"
        return None
    gated = selected or experiment.offline_only or target
    if getattr(experiment, "requires_synthetic_transport", False):
        return "its external candidates may only run on a synthetic transport"
    if getattr(config, "data_status", None) == "candidate_pool":
        return "candidate-pool data is not a selected research dataset"
    if gated and not getattr(experiment, "native_api_enabled", False):
        return "native API collection is not enabled for this experiment/configuration"
    return None


def _json_lines(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _recover_raw_successes(
    *,
    run_id: str,
    raw_path: Path,
    mapped_path: Path,
    conditions,
    cases: dict[str, ControlledCase],
    experiment,
    success_keys,
):
    """Skip saved successes; map raw successes that crashed before their mapped write."""
    if mapped_path.exists():
        for record in _json_lines(mapped_path):
            success_keys.add(record["execution_key"])
    pending = [
        record
        for record in (_json_lines(raw_path) if raw_path.exists() else ())
        if record.get("status") == "success"
        and record.get("response") is not None
        and record["execution_key"] not in success_keys
    ]
    if not pending:
        return success_keys
    wanted = {(r["case_id"], r["condition_id"]) for r in pending}
    by_condition = {
        (c.case_id, c.condition_id): c for c in conditions if (c.case_id, c.condition_id) in wanted
    }
    for record in pending:
        if record["execution_key"] in success_keys:
            continue
        result = experiment.map_response(
            run_id=run_id,
            condition=by_condition[(record["case_id"], record["condition_id"])],
            case=cases[record["case_id"]],
            repeat_id=record["repeat_id"],
            response=record["response"],
            execution_key=record["execution_key"],
        )
        append_jsonl(mapped_path, result)
        success_keys.add(record["execution_key"])
    return success_keys


async def _writer(
    queue: asyncio.Queue[tuple[RawCallRecord, SemanticCallResult | None] | None],
    raw_path: Path,
    mapped_path: Path,
    failure_path: Path,
) -> None:
    while True:
        item = await queue.get()
        try:
            if item is None:
                return
            raw, mapped = item
            append_jsonl(raw_path, raw)
            if mapped is not None:
                append_jsonl(mapped_path, mapped)
            else:
                append_jsonl(failure_path, raw)
        finally:
            queue.task_done()


async def run_experiment(
    *,
    cases: list[ControlledCase] | list[SocialCase],
    conditions: list[ConditionManifest] | list[SocialCondition],
    run_dir: Path,
    run_id: str,
    repeat_ids: tuple[str, ...] | None = None,
    experiment_config: ExperimentConfig | BandwagonConfig | AuthorityConfig | None = None,
    stage: str | None = None,
    concurrency: int = 20,
    live: bool,
    client_factory: Callable[[], AsyncJevClient] = TypeSafeSDKClient,
    experiment_override=None,
    target_snapshot=None,
    input_lengths=None,
) -> dict[str, int]:
    if not conditions:
        raise ValueError("condition manifest is empty")
    experiment = experiment_override or get_experiment(
        conditions[0].experiment, experiment_config or getattr(conditions[0], "target", None)
    )
    target_snapshot = target_snapshot or getattr(experiment, "target", None)
    if (
        target_snapshot is not None
        and conditions[0].experiment in ("b6_bandwagon", "b7_authority")
        and not target_snapshot.target.capabilities.preserves_display_ids
    ):
        raise ValueError("cue/display-ID binding not applicable to this target")
    if (
        conditions[0].experiment == "native_choice"
        and target_snapshot is not None
        and target_snapshot.target.capabilities.deterministic
    ):
        declared = repeat_ids or getattr(experiment_config, stage).repeat_ids
        repeat_ids = (declared[0],)
    # Registry factories state whether their transport is synthetic; injected factories
    # without that statement are synthetic. The TypeSafe SDK class is the native default.
    native = client_factory is TypeSafeSDKClient or (
        getattr(client_factory, "synthetic_transport", True) is False
    )
    synthetic = getattr(
        client_factory, "synthetic_transport", client_factory is not TypeSafeSDKClient
    )
    experiment.execution_mode = (
        ("native_api" if native else "synthetic_transport") if live else "offline_materialization"
    )
    selected = (
        getattr(getattr(experiment, "config", None), "config_version", None)
        in SELECTED_CONFIG_VERSIONS
    )
    if live and not synthetic:
        reason = live_collection_blocker(experiment, conditions, selected=selected)
        if reason:
            raise ValueError(f"live collection is not enabled: {reason}")
    frozen_path = run_dir / "run_manifest.json"
    input_filter = (
        json.loads(frozen_path.read_text())["environment"].get("input_filter")
        if frozen_path.exists()
        else None
    )
    if input_filter is not None:
        from decision_bias.data import selection

        selection.PARTIAL_RUN = True  # resume the frozen eligible cohort
    experiment.validate_run(
        cases,
        conditions,
        repeat_ids,
        live=live,
        synthetic_transport=synthetic,
    )
    if input_lengths is not None and not frozen_path.exists():
        from decision_bias.collection.input_limits import filter_native_inputs

        cases, conditions, input_filter = filter_native_inputs(cases, conditions, input_lengths)
    if experiment.offline_only and experiment_config is None:
        raise ValueError("social prototypes require an explicit frozen configuration")
    if experiment_config is not None and stage not in ("pilot", "smoke"):
        raise ValueError("configured runs require an explicit pilot or smoke stage")
    if repeat_ids is None and hasattr(conditions[0], "target"):
        raise ValueError("new target runs require explicit repeat IDs")
    if repeat_ids is None:
        repeat_ids = (
            getattr(experiment_config, stage).repeat_ids
            if experiment_config is not None
            else select_experiment(conditions[0].experiment)[1].pilot.repeat_ids
        )
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if not repeat_ids or len(set(repeat_ids)) != len(repeat_ids):
        raise ValueError("repeat IDs must be nonempty and unique")
    experiment.validate_conditions(cases, conditions, complete=False)  # cheap plan checks
    run_dir.mkdir(parents=True, exist_ok=True)
    condition_path = run_dir / "conditions.jsonl"
    cases_path = run_dir / "cases.jsonl"
    run_manifest_path = run_dir / "run_manifest.json"
    requests_path = run_dir / "requests.jsonl"
    raw_path = run_dir / "raw_calls.jsonl"
    mapped_path = run_dir / "semantic_results.jsonl"
    failure_path = run_dir / "failures.jsonl"

    fields = dict(
        producer_version=PRODUCER_VERSION,
        experiment=conditions[0].experiment,
        run_id=run_id,
        model_id=conditions[0].model_id,
        rubric_id=conditions[0].rubric_id,
        rubric_version=conditions[0].rubric_version,
        case_count=len(cases),
        condition_count=len(conditions),
        repeat_ids=repeat_ids,
        expected_calls=len(conditions) * len(repeat_ids),
        seed=conditions[0].seed,
        created_at=utc_now(),
        environment={
            **environment_snapshot(),
            **({"input_filter": input_filter} if input_filter is not None else {}),
            **({"target": target_snapshot.model_dump(mode="json")} if target_snapshot else {}),
            "report_module": report_module(
                conditions[0].experiment,
                getattr(getattr(experiment, "config", None), "judgment_form", None),
            ),
            "execution_policy": EXECUTION_POLICY,
            # Lightweight provenance: what was run, from which inputs.
            "input_sha256": input_fingerprints(experiment, experiment_config),
            "plan_sha256": {
                "cases.jsonl": _records_sha256(cases),
                "conditions.jsonl": _records_sha256(conditions),
            },
        },
    )
    candidate_manifest = experiment.wrap_manifest(fields, experiment_config, stage, synthetic=live)
    if live and not synthetic and selected:
        snapshot = getattr(candidate_manifest, "source_audit_snapshot", None) or {}
        if snapshot.get("source_origin") != "verified_public_release":
            raise ValueError(
                "live collection is not enabled: its source material is not a verified "
                "public release"
            )
    resuming = run_manifest_path.exists()
    if resuming:
        existing = parse_run_manifest(run_manifest_path.read_text(encoding="utf-8"))
        if selected and (
            existing.schema_version != candidate_manifest.schema_version
            or (
                existing.schema_version in ("15.0.0", "16.0.0", "17.0.0")
                and experiment.execution_mode != "native_api"
            )
        ):
            raise ValueError("planned transport changed; use a new run directory and ID")
        if (
            existing.schema_version in ("18.0.0", "19.0.0", "20.0.0", "21.0.0", "22.0.0")
            and existing.collection_mode != experiment.execution_mode
        ):
            raise ValueError("natural planned transport changed; use a new run directory and ID")
        comparable_fields = (
            "experiment",
            "run_id",
            "model_id",
            "rubric_id",
            "rubric_version",
            "repeat_ids",
            "expected_calls",
            # Design content hashes, when the manifest type records them.
            "protocol_hash",
            "identity_config_hash",
            "vocabulary_hash",
        )
        if any(
            getattr(existing, field, None) != getattr(candidate_manifest, field, None)
            for field in comparable_fields
        ):
            raise ValueError("existing run manifest does not match requested resume")
        if existing.environment.get("target") != candidate_manifest.environment.get("target"):
            raise ValueError("target snapshot changed; use a new run directory")
        if _jsonl_sha256(cases_path) != _records_sha256(cases) or _jsonl_sha256(
            condition_path
        ) != _records_sha256(conditions):
            raise ValueError("existing run input plan does not match requested resume")
        if hasattr(existing, "target") and (
            existing.target.target.target_id != candidate_manifest.target.target.target_id
            or existing.collection_mode != candidate_manifest.collection_mode
        ):
            raise ValueError("target/origin changed; use a new run directory")
        if hasattr(existing, "stage") and hasattr(existing, "bias_ids"):
            if any(
                getattr(existing, field) != getattr(candidate_manifest, field)
                for field in ("stage", "judgment_form", "bias_ids", "arm")
            ):
                raise ValueError("existing run configuration does not match requested resume")
            if (
                experiment.offline_only
                and existing.result_origin != candidate_manifest.result_origin
            ):
                raise ValueError("offline result origin changed; use a new run ID")
        run_manifest = existing
    else:
        run_manifest = candidate_manifest
        run_manifest_path.write_text(
            json.dumps(run_manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if input_filter is not None:
        (run_dir / "input_filter.json").write_text(
            json.dumps(input_filter, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    # Check resume identity before writing any frozen input files.
    if not (selected and resuming):
        write_jsonl(condition_path, conditions)
        write_jsonl(cases_path, cases)

    requests = (
        planned_request(run_id, condition, repeat_id)
        for condition in conditions
        for repeat_id in repeat_ids
    )
    planned_calls = len(conditions) * len(repeat_ids)
    if not (selected and resuming):
        write_jsonl(requests_path, requests)
    if not live:
        return {"planned": planned_calls, "skipped": 0, "success": 0, "failure": 0}

    return await _collect(
        run_id=run_id,
        raw_path=raw_path,
        mapped_path=mapped_path,
        by_case={item.case_id: item for item in cases},
        experiment=experiment,
        successes=_SuccessKeys(),
        concurrency=concurrency,
        planned_calls=planned_calls,
        conditions=conditions,
        repeat_ids=repeat_ids,
        client_factory=client_factory,
        run_dir=run_dir,
        run_manifest=run_manifest,
        failure_path=failure_path,
        native=native,
    )


async def _collect(
    *,
    run_id,
    raw_path,
    mapped_path,
    by_case,
    experiment,
    successes,
    concurrency,
    planned_calls,
    conditions,
    repeat_ids,
    client_factory,
    run_dir,
    run_manifest,
    failure_path,
    native,
):
    successes = _recover_raw_successes(
        run_id=run_id,
        raw_path=raw_path,
        mapped_path=mapped_path,
        conditions=conditions,
        cases=by_case,
        experiment=experiment,
        success_keys=successes,
    )
    queue: asyncio.Queue[tuple[RawCallRecord, SemanticCallResult | None] | None] = asyncio.Queue(
        maxsize=2 * concurrency
    )
    fatal = asyncio.Event()
    fatal_details: list[str] = []
    semaphore = asyncio.Semaphore(concurrency)
    counters = {"planned": planned_calls, "skipped": 0, "success": 0, "failure": 0}
    # A fully recovered frozen run has no transport work, including model-listing
    # preflight. Do not resolve today's client/auth merely to skip saved successes.
    if len(successes) == planned_calls:
        counters["skipped"] = planned_calls
        return counters

    if client_factory is TypeSafeSDKClient:
        client_context = TypeSafeSDKClient(
            conditions[0].model_id,
            profile=experiment.target.profile if hasattr(experiment, "target") else None,
            long_context=getattr(
                getattr(experiment, "config", None), "typesafe_long_context", False
            ),
        )
    else:
        client_context = client_factory()
    instance_reason = live_collection_blocker(
        experiment, conditions, selected=False, client=client_context
    )
    if instance_reason:
        raise ValueError(f"live collection is not enabled: {instance_reason}")
    from decision_bias.collection.provenance import record_session

    record_session(
        run_dir,
        run_id=run_id,
        model_id=run_manifest.model_id,
        collection_mode="native_api"
        if native and not getattr(client_context, "synthetic_transport", False)
        else "synthetic_transport",
    )
    async with client_context as client:
        # Authentication/model errors surface as fatal on the first call.
        writer_task = asyncio.create_task(_writer(queue, raw_path, mapped_path, failure_path))

        async def execute(condition: ConditionManifest | SocialCondition, repeat_id: str) -> None:
            key = execution_key(run_id, condition, repeat_id)
            if key in successes:
                counters["skipped"] += 1
                return
            if fatal.is_set():
                return
            async with semaphore:
                if fatal.is_set():
                    return
                started = time.monotonic()
                response: dict[str, Any] | None = None
                mapped: SemanticCallResult | None = None
                category: str | None = None
                detail: str | None = None
                status = "success"
                try:
                    response = await client.call(condition.request)
                    mapped = experiment.map_response(
                        run_id=run_id,
                        condition=condition,
                        case=by_case[condition.case_id],
                        repeat_id=repeat_id,
                        response=response,
                        execution_key=key,
                    )
                except InvalidChoiceResponse as error:
                    status = "failure"
                    from decision_bias.judges.choice_contract import ChoiceRefusal

                    category = "refusal" if isinstance(error, ChoiceRefusal) else "invalid_response"
                    detail = str(error)
                except Exception as error:  # SDK errors expose an HTTP status dynamically.
                    response = getattr(error, "response", response)
                    status = "failure"
                    category, is_fatal = _categorize_exception(error)
                    detail = str(error)
                    if is_fatal:
                        fatal_details.append(f"{category}: {detail}")
                        fatal.set()
                elapsed = time.monotonic() - started
                raw = experiment.raw_type(
                    **({"experiment": condition.experiment} if experiment.offline_only else {}),
                    **getattr(experiment, "record_identity", {}),
                    producer_version=PRODUCER_VERSION,
                    run_id=run_id,
                    case_id=condition.case_id,
                    condition_id=condition.condition_id,
                    label_set=condition.label_set,
                    repeat_id=repeat_id,
                    rubric_id=condition.rubric_id,
                    model_id=condition.model_id,
                    execution_key=key,
                    request=condition.request,
                    response=response,
                    request_id=(mapped.request_id if mapped else None),
                    elapsed_seconds=elapsed,
                    status=status,
                    failure_category=category,
                    failure_detail=detail,
                    recorded_at=utc_now(),
                )
                await queue.put((raw, mapped))
                counters["success" if mapped is not None else "failure"] += 1

        jobs = iter((condition, repeat) for condition in conditions for repeat in repeat_ids)

        async def worker():
            for condition, repeat in jobs:
                if fatal.is_set():
                    break
                await execute(condition, repeat)

        tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, planned_calls))]
        await asyncio.gather(*tasks)

    await queue.put(None)
    await queue.join()
    await writer_task
    if fatal_details:
        raise RuntimeError("fatal live-run error: " + "; ".join(fatal_details))
    return counters


def default_run_id(prefix: str = "order_label_pilot") -> str:
    return f"{prefix}_{utc_now().strftime('%Y%m%dT%H%M%SZ')}"
