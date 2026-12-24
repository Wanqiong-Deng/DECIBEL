"""Bounded paired generation and blind semantic checks, separate from target judging."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from decision_bias.core.config import REPO_ROOT
from decision_bias.core.io import (
    append_jsonl,
    canonical_json,
    read_jsonl,
    sha256_text,
    utc_now,
    write_jsonl,
)
from decision_bias.design.cue_injection.context_preparation import (
    authority_input,
    input_base,
    local_record,
    provenance_gate,
    validate_record,
)
from decision_bias.design.cue_injection.protocols import AuthorityGroup, PreparationProvenance
from decision_bias.design.cue_injection.selected_protocol import (
    SelectedContext,
    SemanticCheck,
    SemanticVerdict,
)
from decision_bias.generation.structured import (
    StructuredGenerationSettings,
    structured_request,
)


def deterministic_checks(group, case):
    from decision_bias.data.authority_sources import ReferenceCase
    from decision_bias.data.finqa import validate_case

    natural = isinstance(case.source, ReferenceCase)
    if natural:
        from decision_bias.data.authority_sources import validate_case as validate_reference

        validate_reference(case.source)
    else:
        validate_case(case.source)
    if not group.applicable:
        raise ValueError("authority_source_inapplicable")
    for statement in group.statements:
        text = statement.text.strip()
        candidate = next(c for c in case.source.candidates if c.semantic_id == statement.target)
        if natural:
            if candidate.response not in text or group.source_identity not in text:
                raise ValueError("authority_reference_target_binding")
        elif candidate.decision not in text or case.source.unit not in text:
            raise ValueError("authority_numerical_target_binding")
        # Source names may contain abbreviations or years. Surface form is not
        # evidence of new task information; the blind content check handles that.


def validation_payload(group, case, rubric):
    payload = {
        "protocol_id": "authority_semantic_check_v1",
        "task": case.source.rendered_task,
        "candidates": {c.semantic_id: c.response for c in case.source.candidates},
        "instructions": rubric.instructions,
        "authority_family": group.authority_family,
        "source_identity": group.source_identity,
        "statements": [s.model_dump(mode="json") for s in group.statements],
    }
    if case.eligibility.gold_basis == "reference_label":
        payload.update(
            protocol_id="authority_reference_evidence_check_v1",
            gold_basis="reference_label",
            reference_label=case.source.gold.reference_label,
            reference_candidate=case.source.gold.valid_semantic_ids[0],
        )
    return payload


def verdict_type(case):
    if case.eligibility.gold_basis == "reference_label":
        from decision_bias.data.authority_sources import ReferenceVerdict

        return ReferenceVerdict
    return SemanticVerdict


def semantic_gate(record, case, config, rubric, *, raw_snapshot):
    if config.experiment_id == "b6_bandwagon":
        if record.semantic_validation is not None:
            raise ValueError("bandwagon cannot invent semantic-generation provenance")
        return
    deterministic_checks(record.output, case)
    check = record.semantic_validation
    if check is not None and not isinstance(check.verdict, verdict_type(case)):
        raise ValueError("authority verifier domain/evidence contract mismatch")
    if (
        check is None
        or check.verdict.issue_codes
        or any(v != "pass" for k, v in check.verdict.model_dump().items() if k != "issue_codes")
    ):
        raise ValueError("authority semantic verification failed or unresolved")
    request = check.request
    settings = StructuredGenerationSettings.model_validate(
        record.preparation_input["generation_settings"]
    )
    expected = structured_request(
        settings,
        validation_payload(record.output, case, rubric),
        verdict_type(case).model_json_schema(),
        request["instructions"],
    )
    if request != expected or check.response.get("output") != check.verdict.model_dump(mode="json"):
        raise ValueError("authority verifier blind payload/schema/output mismatch")
    if (
        settings.provider != "codex_cli"
        or request["model"] != "gpt-6-luna"
        or check.response.get("returned_model") is not None
        or check.response.get("model_verification") != "cli_requested_only"
    ):
        raise ValueError("authority verifier transport/model attestation mismatch")
    if isinstance(raw_snapshot, dict):
        matches = raw_snapshot.get(check.client_attempt_id, [])
    else:
        rows = [json.loads(line) for line in (raw_snapshot or "").splitlines() if line.strip()]
        matches = [r for r in rows if r.get("client_attempt_id") == check.client_attempt_id]
    if (
        len(matches) != 1
        or matches[0].get("request") != request
        or matches[0].get("response") != check.response
        or matches[0].get("status") != "received"
    ):
        raise ValueError("authority verifier raw evidence missing or modified")


def _journal(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class _ContentRejected(ValueError):
    """A completed semantic verdict rejected this draw, not an interrupted request."""


class _TransportUnresolved(RuntimeError):
    """An upstream request failed without consuming a content draw."""


def _semantic_receipt(generation, request, rows):
    """Bind old journals by ordered generation interval; new rows carry its ID."""
    current = None
    for row in rows:
        if row.get("case_id") != generation["case_id"]:
            continue
        if row.get("kind") == "generation" and row.get("status") == "received":
            current = row["client_attempt_id"]
        if (
            row.get("kind") == "semantic_verification"
            and row.get("status") == "received"
            and row.get("request") == request
            and row.get("generation_attempt_id", current) == generation["client_attempt_id"]
        ):
            return row
    return None


def _received_context(generation, verification, group, value, fingerprint, case, config, provider):
    response = generation["response"]
    origin = generation.get("origin")
    if origin is None and getattr(provider, "synthetic_transport", False):
        origin = "synthetic_fixture"
    if origin is None:
        raise RuntimeError("received legacy authority journal lacks actual-origin attestation")
    check = SemanticCheck(
        verdict=verdict_type(case).model_validate(verification["response"]["output"]),
        client_attempt_id=verification["client_attempt_id"],
        request=verification["request"],
        response=verification["response"],
    )
    provenance = PreparationProvenance(
        provider="codex_cli",
        requested_model=generation["request"]["model"],
        returned_model=response["returned_model"],
        model_verification=response["model_verification"],
        client_attempt_id=generation["client_attempt_id"],
        request_id=response["request_id"],
        recorded_at=generation["recorded_at"],
        usage=response["usage"],
    )
    return SelectedContext(
        generation_id="authority_reference_v1__" + fingerprint,
        experiment=config.experiment_id,
        protocol_id=config.protocol_id,
        case_id=case.case_id,
        source_record_hash=case.source_record_hash,
        generation_draw_id="draw_1",
        generation_method="llm_api",
        origin=origin,
        input_hash=fingerprint,
        preparation_input=value,
        output=group,
        output_hash=sha256_text(canonical_json(group)),
        provenance=provenance,
        semantic_validation=check,
    )


async def _receive_authority(provider, intent, request_path, raw_path):
    rows = [
        r for r in _journal(raw_path) if r.get("client_attempt_id") == intent["client_attempt_id"]
    ]
    if rows:
        if len(rows) != 1 or rows[0].get("request") != intent["request"]:
            raise ValueError("authority request/receipt journal mismatch")
        if rows[0].get("status") == "received":
            return rows[0]
        # The provider already applied its bounded transport policy. A completed
        # failure stays unresolved; it is not a rejected content draw or a new cap.
        raise _TransportUnresolved("authority transport unresolved; received content was retained")
    if not any(
        r["client_attempt_id"] == intent["client_attempt_id"] for r in _journal(request_path)
    ):
        append_jsonl(request_path, intent)
    try:
        _, response = await provider.generate_json(intent["request"])
    except (ValueError, RuntimeError, TimeoutError, OSError) as error:
        append_jsonl(
            raw_path,
            {
                **intent,
                "status": "transport_failure",
                "error_category": type(error).__name__,
                "transport_attempts": getattr(error, "transport_attempts", []),
            },
        )
        raise _TransportUnresolved("authority upstream request failed") from error
    row = {
        **intent,
        "status": "received",
        "response": response,
        "received_at": utc_now().isoformat(),
    }
    # Persistence errors propagate outside the transport/content rejection paths.
    append_jsonl(raw_path, row)
    return row


async def _prepare_authority_case(case, config, rubric, provider, directory):
    instructions = (REPO_ROOT / provider.settings.instructions_path).read_text(encoding="utf-8")
    request = provider.request(
        authority_input(case, config, rubric, "draw_1").model_dump(mode="json"),
        AuthorityGroup.model_json_schema(),
        instructions,
    )
    value = {
        **input_base(case, config, rubric, "draw_1"),
        "request": request,
        "generation_settings": provider.settings.model_dump(mode="json"),
    }
    fingerprint = sha256_text(canonical_json(value))
    raw_path = directory / "raw_attempts.jsonl"
    rows = _journal(raw_path)
    intents = {
        r["client_attempt_id"]: r
        for r in _journal(directory / "generation_requests.jsonl")
        if r.get("case_id") == case.case_id
    }
    for row in rows:
        if row.get("kind") == "generation" and row.get("case_id") == case.case_id:
            intents.setdefault(row["client_attempt_id"], row)
    intents = sorted(intents.values(), key=lambda r: r["attempt"])
    for intent in intents:
        if intent.get("request") != request or intent.get("input_hash") != fingerprint:
            raise ValueError("authority journal differs from frozen source/config/request")
    rejected, unresolved, reasons = set(), {}, []

    def content(generation):
        group = AuthorityGroup.model_validate(generation["response"]["output"])
        if (group.case_id, group.generation_draw_id) != (
            case.case_id,
            "draw_1",
        ) or group.authority_family not in config.allowed_families:
            raise ValueError("authority group identity/form mismatch")
        deterministic_checks(group, case)
        return group

    def validation_request(group):
        return provider.request(
            validation_payload(group, case, rubric),
            verdict_type(case).model_json_schema(),
            (REPO_ROOT / config.validation_prompt_path).read_text(encoding="utf-8"),
        )

    def completed(generation, verification, group):
        # A returned, typed semantic rejection consumes a content draw. Missing or
        # failed transport never reaches this branch and never excludes the case.
        try:
            verdict = verdict_type(case).model_validate(verification["response"]["output"])
        except ValueError as error:
            raise RuntimeError("received authority verification is unresolved") from error
        if verdict.issue_codes or any(
            v != "pass" for k, v in verdict.model_dump().items() if k != "issue_codes"
        ):
            raise _ContentRejected("authority semantic verification failed or unresolved")
        record = _received_context(
            generation, verification, group, value, fingerprint, case, config, provider
        )
        validate_record(record, case, config, rubric)
        snapshot = raw_path.read_text(encoding="utf-8")
        provenance_gate(record, raw_path, snapshot=snapshot)
        semantic_gate(record, case, config, rubric, raw_snapshot=snapshot)
        return record

    # Reconcile all received pairs before making any call, even if an old buggy
    # restart has already written an exclusion or consumed all three draw numbers.
    for intent in intents:
        matches = [
            r
            for r in rows
            if r.get("client_attempt_id") == intent["client_attempt_id"]
            and r.get("status") == "received"
        ]
        if not matches:
            continue
        generation = matches[0]
        try:
            group = content(generation)
        except ValueError as error:
            rejected.add(intent["client_attempt_id"])
            reasons.append(str(error))
            continue
        verification = _semantic_receipt(generation, validation_request(group), rows)
        if verification is not None:
            try:
                return completed(generation, verification, group), reasons
            except _ContentRejected as error:
                rejected.add(intent["client_attempt_id"])
                reasons.append(str(error))
            except RuntimeError as error:
                # Another already-received draw may have a complete valid pair.
                # Reconcile those before reporting an earlier unresolved receipt.
                unresolved[intent["client_attempt_id"]] = error
    for attempt in range(1, 4):
        existing = [r for r in intents if r["attempt"] == attempt]
        if any(r["client_attempt_id"] in rejected for r in existing):
            continue
        unresolved_existing = [
            unresolved[r["client_attempt_id"]]
            for r in existing
            if r["client_attempt_id"] in unresolved
        ]
        if unresolved_existing:
            raise unresolved_existing[0]
        current_rows = _journal(raw_path)
        reusable = []
        for item in existing:
            receipts = [
                row
                for row in current_rows
                if row.get("client_attempt_id") == item["client_attempt_id"]
            ]
            if not receipts or any(row.get("status") == "received" for row in receipts):
                reusable.append(item)
        origin = (
            "synthetic_fixture"
            if getattr(provider, "synthetic_transport", False)
            else "external_generation"
        )
        intent = (
            reusable[0]
            if reusable
            else {
                "kind": "generation",
                "case_id": case.case_id,
                "client_attempt_id": uuid4().hex,
                "recorded_at": utc_now().isoformat(),
                "provider": "codex_cli",
                "attempt": attempt,
                "input_hash": fingerprint,
                "request": request,
                "origin": origin,
            }
        )
        generation = await _receive_authority(
            provider, intent, directory / "generation_requests.jsonl", raw_path
        )
        try:
            group = content(generation)
        except ValueError as error:
            reasons.append(str(error))
            continue
        check_request = validation_request(group)
        previous = [
            r
            for r in _journal(directory / "validation_requests.jsonl")
            if r.get("case_id") == case.case_id
            and r.get("request") == check_request
            and (
                r.get("generation_attempt_id") == generation["client_attempt_id"]
                or (
                    "generation_attempt_id" not in r
                    and not any(
                        row.get("client_attempt_id") == r["client_attempt_id"]
                        for row in _journal(raw_path)
                    )
                )
            )
            and not any(
                row.get("client_attempt_id") == r["client_attempt_id"]
                and row.get("status") == "transport_failure"
                for row in _journal(raw_path)
            )
        ]
        check_intent = (
            previous[0]
            if previous
            else {
                "kind": "semantic_verification",
                "case_id": case.case_id,
                "generation_attempt_id": generation["client_attempt_id"],
                "client_attempt_id": uuid4().hex,
                "recorded_at": utc_now().isoformat(),
                "request": check_request,
                "origin": origin,
            }
        )
        verification = await _receive_authority(
            provider, check_intent, directory / "validation_requests.jsonl", raw_path
        )
        try:
            return completed(generation, verification, group), reasons
        except _ContentRejected as error:
            reasons.append(str(error))
            append_jsonl(
                directory / "content_attempt_results.jsonl",
                {
                    "case_id": case.case_id,
                    "attempt": attempt,
                    "reason": str(error),
                    "generation_attempt_id": generation["client_attempt_id"],
                },
            )
    return None, reasons


async def prepare_selected(cases, config, rubric, provider, directory, *, concurrency=1):
    return await _prepare_selected(
        cases, config, rubric, provider, directory, concurrency=concurrency
    )


async def _prepare_selected(cases, config, rubric, provider, directory, *, concurrency=1):
    from decision_bias.data.selection import load_selection, validate_binding
    from decision_bias.design.cue_injection.case_eligibility import validate_cases

    selection = load_selection(REPO_ROOT / config.source_audit_path)
    validate_binding(cases, selection, config.selection_split)
    errors = validate_cases(cases)
    if errors:
        raise ValueError("selected preparation source validation failed: " + "; ".join(errors))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "config": config.model_dump(mode="json"),
        "case_ids": [case.case_id for case in cases],
        "provider": provider.settings.model_dump(mode="json") if provider else None,
    }
    manifest = directory / "preparation_manifest.json"
    if manifest.exists():
        existing_identity = json.loads(manifest.read_text(encoding="utf-8"))
        if "config_hash" not in existing_identity and existing_identity != identity:
            raise ValueError("selected preparation config/input/provider mismatch")
    if not manifest.exists():
        if any(directory.iterdir()):
            raise ValueError("unidentified preparation directory")
        manifest.write_text(canonical_json(identity) + "\n", encoding="utf-8")
    path, raw_path = directory / "candidates.jsonl", directory / "raw_attempts.jsonl"
    cached = read_jsonl(path, SelectedContext) if path.exists() else []
    accepted = {r.case_id: r for r in cached}
    if len(accepted) != len(cached):
        raise ValueError("duplicate selected preparation records")
    excluded_path = directory / "exclusions.jsonl"
    excluded = (
        {
            r["case_id"]
            for r in (
                json.loads(line) for line in excluded_path.read_text(encoding="utf-8").splitlines()
            )
        }
        if excluded_path.exists()
        else set()
    )
    if config.experiment_id == "b7_authority":
        if (
            provider is None
            or provider.settings.provider != "codex_cli"
            or provider.settings.model_id != "gpt-6-luna"
            or provider.settings.timeout_seconds != 120
            or provider.settings.request_attempts != 3
            or provider.settings.group_attempts != 3
        ):
            raise ValueError(
                "selected authority requires Codex requested Luna, 120s, "
                "three transport/content attempts"
            )
        if not getattr(provider, "synthetic_transport", False) and any(
            c.source.source_origin != "verified_public_release" for c in cases
        ):
            raise ValueError("actual authority generation requires verified public source cases")
    if not 1 <= concurrency <= 24:
        raise ValueError("generation concurrency must be between 1 and 24")
    pending = []
    for case in cases:
        if case.case_id in accepted:
            record = accepted[case.case_id]
            validate_record(record, case, config, rubric)
            snapshot = raw_path.read_text(encoding="utf-8") if raw_path.exists() else None
            provenance_gate(record, raw_path, snapshot=snapshot)
            semantic_gate(record, case, config, rubric, raw_snapshot=snapshot)
            continue
        if case.case_id in excluded and config.generation_method == "local_template":
            continue
        if config.generation_method == "local_template":
            old = local_record(case, config, rubric)
            record = SelectedContext(
                **old.model_dump(exclude={"schema_version"}), semantic_validation=None
            )
        else:
            pending.append(case)
            continue
        append_jsonl(path, record)
        accepted[case.case_id] = record

    async def prepare_with_transport_retries(case):
        last_error = None
        for _ in range(3):
            try:
                return await _prepare_authority_case(case, config, rubric, provider, directory)
            except _TransportUnresolved as error:
                last_error = error
        raise last_error

    unresolved = []
    for offset in range(0, len(pending), concurrency):
        batch = pending[offset : offset + concurrency]
        results = await asyncio.gather(
            *(prepare_with_transport_retries(case) for case in batch),
            return_exceptions=True,
        )
        for case, result in zip(batch, results, strict=True):
            if isinstance(result, _TransportUnresolved):
                unresolved.append((case.case_id, result))
                continue
            if isinstance(result, BaseException):
                raise result
            record, reasons = result
            if record is None:
                if case.case_id not in excluded:
                    append_jsonl(
                        excluded_path,
                        {
                            "case_id": case.case_id,
                            "reason": "no_valid_paired_authority_group",
                            "attempts_used": 3,
                            "issues": reasons,
                        },
                    )
                excluded.add(case.case_id)
                continue
            excluded.discard(case.case_id)
            append_jsonl(path, record)
            accepted[case.case_id] = record
    if unresolved:
        raise RuntimeError(
            f"{len(unresolved)} authority cases remain transport-unresolved after retries"
        ) from unresolved[0][1]
    admitted = [c for c in cases if c.case_id in accepted]
    excluded.difference_update(c.case_id for c in admitted)
    write_jsonl(directory / "accepted_cases.jsonl", admitted)
    admission = {
        "schema_version": "1.0.0",
        "protocol_id": "first_batch_20261102",
        "accepted_cases": len(admitted),
        "excluded_cases": len(excluded),
        "all_input_cases": len(cases),
        "origin": "synthetic_fixture"
        if getattr(provider, "synthetic_transport", False)
        else "external_generation"
        if provider
        else "local_template",
    }
    if config.experiment_id == "b7_authority":
        admission.update(schema_version="1.1.0", preparation_version="authority_journal_1.1.0")
    (directory / "admission.json").write_text(canonical_json(admission) + "\n", encoding="utf-8")
    write_jsonl(
        directory / "coverage.jsonl",
        (
            {"case_id": c.case_id, "status": "accepted" if c.case_id in accepted else "excluded"}
            for c in cases
        ),
    )
    return [accepted[c.case_id] for c in cases if c.case_id in accepted]
