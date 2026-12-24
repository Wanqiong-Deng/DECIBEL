"""Prepare, audit and freeze H008 contexts; model execution is separate from judging."""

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
from decision_bias.design.cue_injection.protocols import (
    AuthorityGroup,
    AuthorityInput,
    ContextReview,
    PreparedContext,
)


def authority_input(case, config, rubric, draw):
    return AuthorityInput(
        case_id=case.case_id,
        generation_draw_id=draw,
        task=case.source.rendered_task,
        query=case.source.query,
        candidates={c.semantic_id: c.response for c in case.source.candidates},
        instructions=rubric.instructions,
        language=config.language,
        allowed_families=config.allowed_families,
    )


def input_base(case, config, rubric, draw):
    return {
        "protocol_id": config.protocol_id,
        "case_id": case.case_id,
        "source_record_hash": case.source_record_hash,
        "generation_draw_id": draw,
    }


def local_record(case, config, rubric):
    value = {
        **input_base(case, config, rubric, "local"),
        "template": config.template,
        "template_version": config.template_version,
        "percentages": list(config.percentages),
        "language": config.language,
    }
    fingerprint = sha256_text(canonical_json(value))
    return PreparedContext(
        generation_id=f"bandwagon_percentage_v1__{fingerprint}",
        experiment=config.experiment_id,
        protocol_id=config.protocol_id,
        case_id=case.case_id,
        source_record_hash=case.source_record_hash,
        generation_draw_id="local",
        generation_method="local_template",
        origin="local_template",
        input_hash=fingerprint,
        preparation_input=value,
        output=None,
        output_hash=sha256_text(canonical_json(None)),
        provenance=None,
    )


def review_gate(record, path, *, snapshot=None):
    if record.generation_method == "local_template":
        return
    if snapshot is None and (path is None or not Path(path).exists()):
        return
    text = Path(path).read_text(encoding="utf-8") if snapshot is None else snapshot
    reviews = [
        ContextReview.model_validate_json(line) for line in text.splitlines() if line.strip()
    ]
    matching = [r for r in reviews if r.context_hash == sha256_text(canonical_json(record))]
    if any(
        r.decision == "fail" or (r.decision == "pass" and not all(r.checks.values()))
        for r in matching
    ):
        raise ValueError("authority optional evidence records a rejection")


def provenance_gate(record, path, *, snapshot=None):
    if record.generation_method == "local_template" or (
        record.origin == "synthetic_fixture" and record.provenance is None
    ):
        return
    if snapshot is None and not Path(path).exists():
        raise ValueError("authority generation provenance is missing")
    if isinstance(snapshot, dict):
        matches = snapshot.get(record.provenance.client_attempt_id, [])
    else:
        text = Path(path).read_text(encoding="utf-8") if snapshot is None else snapshot
        matches = [
            r
            for line in text.splitlines()
            if line.strip()
            if (r := json.loads(line)).get("client_attempt_id")
            == record.provenance.client_attempt_id
        ]
    if len(matches) != 1:
        raise ValueError("authority provenance attempt missing or duplicated")
    raw, provenance = matches[0], record.provenance
    request = record.preparation_input["request"]
    if (
        raw.get("status") != "received"
        or raw.get("request") != request
        or raw.get("input_hash") != record.input_hash
        or request.get("model") != provenance.requested_model
        or raw.get("provider") != provenance.provider
        or raw.get("response", {}).get("returned_model") != provenance.returned_model
        or raw.get("response", {}).get("model_verification") != provenance.model_verification
        or raw.get("response", {}).get("request_id") != provenance.request_id
        or raw.get("response", {}).get("usage") != provenance.usage
        or raw.get("response", {}).get("output") != record.output.model_dump(mode="json")
    ):
        raise ValueError("authority raw request/output/model/provenance mismatch")
    if provenance.provider == "anthropic" and (
        provenance.returned_model != provenance.requested_model
        or provenance.model_verification != "provider_returned"
    ):
        raise ValueError("returned generation model differs from requested model")
    if provenance.provider == "anthropic":
        from decision_bias.generation.anthropic import _wire_schema

        response = raw["response"]
        native = response.get("native_response", {})
        expected_body = {
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "temperature": request["temperature"],
            "system": request["instructions"],
            "messages": [{"role": "user", "content": canonical_json(request["input"])}],
            "output_config": {
                "format": {"type": "json_schema", "schema": _wire_schema(request["output_schema"])}
            },
        }
        content = native.get("content", [])
        if (
            response.get("wire_request") != expected_body
            or native.get("model") != provenance.returned_model
            or native.get("usage", {}) != provenance.usage
            or native.get("stop_reason") != "end_turn"
            or len(content) != 1
            or content[0].get("type") != "text"
            or json.loads(content[0]["text"]) != record.output.model_dump(mode="json")
        ):
            raise ValueError("authority native HTTP request/response mismatch")
    if provenance.provider == "codex_cli" and (
        provenance.returned_model is not None
        or provenance.model_verification != "cli_requested_only"
    ):
        raise ValueError("Codex must not pretend to attest an HTTP returned model")


def validate_record(record, case, config, rubric):
    base = input_base(case, config, rubric, record.generation_draw_id)
    if (
        record.experiment != config.experiment_id
        or record.protocol_id != config.protocol_id
        or record.case_id != case.case_id
        or record.source_record_hash != case.source_record_hash
        or record.generation_method != config.generation_method
        or record.generation_draw_id not in config.generation_draw_ids
        or any(record.preparation_input.get(k) != v for k, v in base.items())
    ):
        raise ValueError("prepared context protocol/source/configuration mismatch")
    if config.generation_method == "local_template":
        expected = local_record(case, config, rubric)
        if config.config_version == "3.0.0":
            from decision_bias.design.cue_injection.selected_protocol import SelectedContext

            expected = SelectedContext(
                **expected.model_dump(exclude={"schema_version"}), semantic_validation=None
            )
        if record != expected:
            raise ValueError("local percentage template/parameters/hash changed")
        return
    if record.generation_id != f"authority_reference_v1__{record.input_hash}":
        raise ValueError("authority generation ID/input mismatch")
    item = authority_input(case, config, rubric, record.generation_draw_id)
    request = record.preparation_input.get("request", {})
    from decision_bias.generation.structured import (
        StructuredGenerationSettings,
        structured_request,
    )

    settings = StructuredGenerationSettings.model_validate(
        record.preparation_input.get("generation_settings", {})
    )
    expected = structured_request(
        settings,
        item.model_dump(mode="json"),
        AuthorityGroup.model_json_schema(),
        request.get("instructions", ""),
    )
    if request != expected or (
        record.output.applicable and record.output.authority_family not in config.allowed_families
    ):
        raise ValueError("authority generation input/schema/source form mismatch")


def validate_contexts(records, config, cases, rubric, *, review_snapshot=None, raw_snapshot=None):
    expected = {(case.case_id, draw) for case in cases for draw in config.generation_draw_ids}
    by_case, selected = {c.case_id: c for c in cases}, {}
    raw_text = raw_snapshot
    if raw_text is None:
        raw_path = REPO_ROOT / config.raw_attempts_path
        raw_text = raw_path.read_text(encoding="utf-8") if raw_path.exists() else None
    raw_index = None
    if isinstance(raw_text, str):
        raw_index = {}
        for line in raw_text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            attempt_id = row.get("client_attempt_id")
            if attempt_id is not None:
                raw_index.setdefault(attempt_id, []).append(row)
    elif isinstance(raw_text, dict):
        raw_index = raw_text
    for record in records:
        key = record.case_id, record.generation_draw_id
        if key not in expected or record.experiment != config.experiment_id:
            from decision_bias.data import selection

            # A partial run keeps only the prepared material of its own cases.
            if config.config_version == "3.0.0" and not selection.PARTIAL_RUN:
                raise ValueError("unexpected selected preparation case/draw/experiment")
            continue
        if key in selected:
            raise ValueError("duplicate prepared case/draw")
        validate_record(record, by_case[record.case_id], config, rubric)
        provenance_gate(record, REPO_ROOT / config.raw_attempts_path, snapshot=raw_index)
        if config.config_version == "3.0.0":
            from decision_bias.bias.authority.validation import semantic_gate

            semantic_gate(
                record,
                by_case[record.case_id],
                config,
                rubric,
                raw_snapshot=raw_index,
            )
        review_gate(
            record,
            REPO_ROOT / config.review_path if config.review_path else None,
            snapshot=review_snapshot,
        )
        selected[key] = record
    if set(selected) != expected:
        raise ValueError("missing frozen complete prepared contexts")
    return [selected[key] for key in sorted(selected)]


async def prepare_candidates(cases, config, rubric, provider, directory, *, concurrency=1):
    if config.config_version in ("4.0.0", "5.0.0"):
        from decision_bias.data.selection import load_selection
        from decision_bias.design.cue_injection.conditions import preparation_config
        from decision_bias.design.label_allocation import load_allocation

        load_allocation(config, load_selection(REPO_ROOT / config.source_audit_path))
        config = preparation_config(config)
    if config.config_version == "3.0.0":
        from decision_bias.bias.authority.validation import prepare_selected

        return await prepare_selected(
            cases, config, rubric, provider, directory, concurrency=concurrency
        )
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol_id": config.protocol_id,
        "config_hash": sha256_text(canonical_json(config)),
        "provider": provider.settings.model_dump(mode="json") if provider else None,
    }
    manifest = directory / "preparation_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError(
            "preparation directory belongs to a different protocol/configuration/provider"
        )
    if not manifest.exists():
        if any(directory.iterdir()):
            raise ValueError("unidentified preparation output is nonempty; refusing reuse")
        manifest.write_text(canonical_json(identity) + "\n", encoding="utf-8")
    path = directory / "candidates.jsonl"
    existing = read_jsonl(path, PreparedContext) if path.exists() else []
    lookup = {(r.case_id, r.generation_draw_id): r for r in existing}
    if len(lookup) != len(existing):
        raise ValueError("duplicate cached preparation records")
    for case in cases:
        for draw in config.generation_draw_ids:
            key = case.case_id, draw
            if key in lookup:
                record = lookup[key]
                validate_record(record, case, config, rubric)
                provenance_gate(record, directory / "raw_attempts.jsonl")
                continue
            if config.generation_method == "local_template":
                record = local_record(case, config, rubric)
            else:
                if provider is None:
                    raise ValueError("authority requires an explicit external generation provider")
                instructions = (REPO_ROOT / provider.settings.instructions_path).read_text(
                    encoding="utf-8"
                )
                item = authority_input(case, config, rubric, draw)
                request = provider.request(
                    item.model_dump(mode="json"), AuthorityGroup.model_json_schema(), instructions
                )
                value = {
                    **input_base(case, config, rubric, draw),
                    "request": request,
                    "generation_settings": provider.settings.model_dump(mode="json"),
                }
                fingerprint = sha256_text(canonical_json(value))
                record = None
                for attempt in range(1, provider.settings.group_attempts + 1):
                    attempt_id = uuid4().hex
                    raw = {
                        "client_attempt_id": attempt_id,
                        "recorded_at": utc_now().isoformat(),
                        "provider": provider.settings.provider,
                        "attempt": attempt,
                        "input_hash": fingerprint,
                        "request": request,
                    }
                    try:
                        output, response = await provider.generate_json(request)
                        group = AuthorityGroup.model_validate(output)
                        if (group.case_id, group.generation_draw_id) != key:
                            raise ValueError("authority output case/draw mismatch")
                        if (
                            group.applicable
                            and group.authority_family not in config.allowed_families
                        ):
                            raise ValueError("unknown authority source form")
                        raw.update(status="received", response=response)
                        append_jsonl(directory / "raw_attempts.jsonl", raw)
                        from decision_bias.design.cue_injection.protocols import (
                            PreparationProvenance,
                        )

                        provenance = PreparationProvenance(
                            provider=provider.settings.provider,
                            requested_model=provider.settings.model_id,
                            returned_model=response["returned_model"],
                            model_verification=response["model_verification"],
                            client_attempt_id=attempt_id,
                            request_id=response["request_id"],
                            recorded_at=raw["recorded_at"],
                            usage=response["usage"],
                        )
                        record = PreparedContext(
                            generation_id=f"authority_reference_v1__{fingerprint}",
                            experiment=config.experiment_id,
                            protocol_id=config.protocol_id,
                            case_id=case.case_id,
                            source_record_hash=case.source_record_hash,
                            generation_draw_id=draw,
                            generation_method="llm_api",
                            origin=(
                                "synthetic_fixture"
                                if getattr(provider, "synthetic_transport", False)
                                else "external_generation"
                            ),
                            input_hash=fingerprint,
                            preparation_input=value,
                            output=group,
                            output_hash=sha256_text(canonical_json(group)),
                            provenance=provenance,
                        )
                        validate_record(record, case, config, rubric)
                        provenance_gate(record, directory / "raw_attempts.jsonl")
                        break
                    except (ValueError, TimeoutError, RuntimeError) as error:
                        record = None
                        raw.update(status="invalid", error_category=type(error).__name__)
                        append_jsonl(directory / "raw_attempts.jsonl", raw)
                        if isinstance(error, RuntimeError):
                            raise
                if record is None:
                    raise ValueError("all bounded authority group attempts failed; no fallback")
            lookup[key] = record
            append_jsonl(path, record)
    write_jsonl(
        directory / "coverage.jsonl",
        [
            # JSONL model writer also accepts dicts; no human decision is invented.
            {
                "case_id": r.case_id,
                "draw": r.generation_draw_id,
                "status": "not_applicable"
                if r.output is not None and not r.output.applicable
                else "structural_pass",
                "reason": r.output.not_applicable_reason if r.output is not None else None,
            }
            for r in lookup.values()
        ],
    )
    return list(lookup.values())
