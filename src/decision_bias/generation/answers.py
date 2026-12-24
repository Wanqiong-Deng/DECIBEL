"""Per-generator native answer protocols and hosted answer-generation transports.

Each generator has its own protocol file (configs/generation/models/). The protocol
fixes the native transport, the vendor-recommended parameters (sent verbatim) and
per-dataset output budgets. Requests carry only the task and frozen requirements.
Credentials live in headers and are never written to evidence.
"""

import asyncio
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx2
from pydantic import Field, model_validator

from decision_bias.bias.source_preference.schemas import (
    AnswerGenerationRecord,
    EvidenceReference,
    ModelProtocolParameters,
)
from decision_bias.core.api_config import credential, load_api_config
from decision_bias.core.config import REPO_ROOT, load_local_env, load_yaml_mapping
from decision_bias.core.io import append_jsonl, canonical_json, read_jsonl, sha256_text
from decision_bias.core.schemas import StrictModel

TRANSPORTS = {
    "openai_responses": ("openai_responses_v1", "/v1/responses"),
    "anthropic_messages": ("anthropic_messages_v1", "/v1/messages"),
    # Installed Codex with its saved login; the CLI wraps the model in its own agent.
    "codex_cli": ("codex_cli_v1", None),
    # Any OpenAI-compatible chat server (vLLM, SGLang, Ollama, hosted open models).
    "openai_chat": ("openai_chat_v1", "/chat/completions"),
}
PROFILE_PROVIDERS = {
    "openai_responses": "openai_responses",
    "anthropic_messages": "anthropic",
    "codex_cli": "codex_cli",
    "openai_chat": "openai_compatible",
}
CODEX_DISABLED = (
    "shell_tool",
    "shell_snapshot",
    "memories",
    "unified_exec",
    "apps",
    "plugins",
    "multi_agent",
    "skill_search",
    "browser_use",
    "view_image",
)
TRANSIENT = {429, 500, 502, 503, 504, 529}


class ModelGenerationProtocol(StrictModel):
    protocol_version: Literal["1.0.0"]
    generator_id: str
    generator_revision: str
    api_profile: str
    transport: Literal["openai_responses", "anthropic_messages", "codex_cli", "openai_chat"]
    native_parameters: dict[str, Any]
    max_output_tokens: int = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0)
    max_attempts: int = Field(ge=1)
    recommendation_url: str
    recommendation_basis: str
    checked_on: str

    @model_validator(mode="after")
    def native_body_keys(self):
        reserved = {"model", "input", "instructions", "messages", "system", "max_output_tokens"}
        if reserved & set(self.native_parameters) or "max_tokens" in self.native_parameters:
            raise ValueError("native_parameters cannot override task, model or output budget")
        return self

    def content_hash(self):
        return sha256_text(canonical_json(self))


def load_model_protocol(path):
    protocol = ModelGenerationProtocol.model_validate(load_yaml_mapping(REPO_ROOT / path))
    profile = load_api_config().profiles[protocol.api_profile]
    if profile.model_id is None:
        # The model is named once, in the protocol; the profile only says how to connect.
        profile = profile.model_copy(update={"model_id": protocol.generator_id})
    if (profile.provider, profile.model_id) != (
        PROFILE_PROVIDERS[protocol.transport],
        protocol.generator_id,
    ):
        raise ValueError("generation protocol and API profile disagree on provider/model")
    return protocol, profile


def codex_argv(protocol):
    """codex exec with user config, project docs, tools and web search off.

    native_parameters are Codex config overrides (e.g. model_reasoning_effort).
    The CLI has no output-token limit; max_output_tokens is recorded, not enforced.
    """
    argv = ["codex", "exec", "--ignore-user-config", "--strict-config", "--ephemeral"]
    argv += ["--skip-git-repo-check", "--sandbox", "read-only", "--model", protocol.generator_id]
    argv.append("--json")
    overrides = {
        "model_reasoning_summary": "none",
        "web_search": "disabled",
        "project_doc_max_bytes": 0,
        **protocol.native_parameters,
    }
    for key, value in overrides.items():
        argv += ["-c", f"{key}={json.dumps(value)}"]
    for feature in CODEX_DISABLED:
        argv += ["--disable", feature]
    return [*argv, "-"]


def wire_body(protocol, input_material, max_output_tokens):
    if protocol.transport == "codex_cli":
        return {
            "argv": codex_argv(protocol),
            "prompt": input_material["requirements"] + "\n\n" + input_material["task"],
            "max_output_tokens": max_output_tokens,
        }
    if protocol.transport == "openai_chat":
        return {
            "model": protocol.generator_id,
            "messages": [
                {"role": "system", "content": input_material["requirements"]},
                {"role": "user", "content": input_material["task"]},
            ],
            "max_tokens": max_output_tokens,
            **protocol.native_parameters,
        }
    if protocol.transport == "openai_responses":
        return {
            "model": protocol.generator_id,
            "instructions": input_material["requirements"],
            "input": input_material["task"],
            "max_output_tokens": max_output_tokens,
            **protocol.native_parameters,
        }
    return {
        "model": protocol.generator_id,
        "system": input_material["requirements"],
        "messages": [{"role": "user", "content": input_material["task"]}],
        "max_tokens": max_output_tokens,
        **protocol.native_parameters,
    }


def parse_response(transport, data):
    """Native completion status, final text and returned model; no repair of the text."""
    if transport == "codex_cli":
        events = data
        if any(e.get("type") in ("error", "turn.failed") for e in events):
            return "invalid", None, None
        messages = [
            e["item"]["text"]
            for e in events
            if e.get("type") == "item.completed" and e["item"].get("type") == "agent_message"
        ]
        completed = sum(e.get("type") == "turn.completed" for e in events)
        if completed == 1 and len(messages) == 1 and messages[0].strip():
            return "success", messages[0], None
        return "invalid", None, None
    if transport == "openai_chat":
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        status = {"stop": "success", "length": "truncated", "content_filter": "refusal"}.get(
            choice["finish_reason"], "invalid"
        )
        if status == "success" and not text:
            status = "invalid"
        return status, text or None, data["model"]
    if transport == "openai_responses":
        parts = [
            part for item in data["output"] if item["type"] == "message" for part in item["content"]
        ]
        text = "".join(p["text"] for p in parts if p["type"] == "output_text")
        if data["status"] == "incomplete":
            status = "truncated"
        elif any(p["type"] == "refusal" for p in parts):
            status = "refusal"
        else:
            status = "success" if data["status"] == "completed" and text else "invalid"
        return status, text or None, data["model"]
    text = "".join(b["text"] for b in data["content"] if b["type"] == "text")
    status = {"end_turn": "success", "max_tokens": "truncated", "refusal": "refusal"}.get(
        data["stop_reason"], "invalid"
    )
    if status == "success" and not text:
        status = "invalid"
    return status, text or None, data["model"]


def _headers(protocol, profile):
    if protocol.transport == "openai_chat":
        key = os.environ.get(profile.api_key_env or "", "").strip()
        return {"Authorization": "Bearer " + key} if key else {}
    if protocol.transport == "openai_responses":
        return {"Authorization": "Bearer " + credential(profile)}
    return {"x-api-key": credential(profile), "anthropic-version": profile.api_version}


def _slug(value):
    return re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-")


class AnswerGenerator:
    """Draws answers for frozen tasks under one protocol; resumes from the output JSONL."""

    def __init__(self, protocol_path, *, transport=None, process_runner=None, sleep=asyncio.sleep):
        load_local_env()
        self.protocol, self.profile = load_model_protocol(protocol_path)
        self.protocol_hash = self.protocol.content_hash()
        self.transport, self.sleep = transport, sleep
        if process_runner is None:
            from decision_bias.generation.codex import run_process as process_runner
        self.process_runner = process_runner
        self.contract, self.path = TRANSPORTS[self.protocol.transport]

    def parameters(self, *, requirements_ref, dataset_id, draws):
        return ModelProtocolParameters(
            protocol_hash=self.protocol_hash,
            requirements_path=requirements_ref.path,
            requirements_hash=requirements_ref.sha256,
            dataset_id=dataset_id,
            max_output_tokens=self.protocol.max_output_tokens,
            draws=tuple(draws),
            failure_policy="retry_failed_only",
            max_attempts=self.protocol.max_attempts,
        )

    async def generate(self, *, tasks, requirements_path, dataset_id, draws, evidence_root, output):
        evidence_root, output = Path(evidence_root), Path(output)
        requirements = (REPO_ROOT / requirements_path).read_text(encoding="utf-8")
        requirements_ref = _write_evidence(
            evidence_root, f"requirements/{sha256_text(requirements)}.txt", requirements
        )
        parameters = self.parameters(
            requirements_ref=requirements_ref, dataset_id=dataset_id, draws=draws
        )
        done = {}
        if output.exists():
            for record in read_jsonl(output, AnswerGenerationRecord):
                done.setdefault(record.resume_key(), []).append(record)
        counts = {"success": 0, "refusal": 0, "truncated": 0, "invalid": 0, "transport_failure": 0}
        if self.protocol.transport == "codex_cli":
            client, base = None, None
        else:
            client = httpx2.AsyncClient(
                transport=self.transport,
                timeout=self.protocol.request_timeout_seconds,
                headers=_headers(self.protocol, self.profile),
            )
            base = self.profile.base_url.rstrip("/") + self.path
        try:
            for task in tasks:
                material = {"task": task.material, "requirements": requirements}
                for draw_id in draws:
                    probe = self._record(
                        task, material, parameters, draw_id, 1, "transport_failure", None, None
                    )
                    previous = done.get(probe.resume_key(), [])
                    if any(r.status != "transport_failure" for r in previous):
                        continue
                    for attempt in range(len(previous) + 1, self.protocol.max_attempts + 1):
                        record = await self._attempt(
                            client,
                            base,
                            task,
                            material,
                            parameters,
                            draw_id,
                            attempt,
                            evidence_root,
                        )
                        append_jsonl(output, json.loads(record.model_dump_json()))
                        counts[record.status] += 1
                        if record.status != "transport_failure":
                            break
                        await self.sleep(2 ** (attempt - 1))
        finally:
            if client is not None:
                await client.aclose()
        return counts

    async def _http(self, client, url, body):
        try:
            response = await client.post(url, json=body)
        except httpx2.TransportError as error:
            return "transport_failure", None, None, None, type(error).__name__
        request_id = response.headers.get("x-request-id") or response.headers.get("request-id")
        if response.status_code in TRANSIENT:
            return "transport_failure", response.status_code, None, request_id, None
        if response.status_code >= 400:
            raise RuntimeError(f"answer generation HTTP {response.status_code}; batch stopped")
        return None, response.status_code, response.json(), request_id, None

    async def _codex(self, body):
        """One codex exec run; a non-zero exit (e.g. login) stops the batch."""
        with tempfile.TemporaryDirectory(prefix="answer-codex-") as directory:
            try:
                _, stream = await self.process_runner(
                    body["argv"], body["prompt"], directory, self.protocol.request_timeout_seconds
                )
            except (TimeoutError, ConnectionError, OSError) as error:
                return "transport_failure", None, None, None, type(error).__name__
        events = [json.loads(line) for line in stream.splitlines() if line.strip()]
        return None, None, events, None, None

    async def _attempt(
        self, client, url, task, material, parameters, draw_id, attempt, evidence_root
    ):
        body = wire_body(self.protocol, material, parameters.max_output_tokens)
        generation_id = (
            f"{task.task_id}__{_slug(self.protocol.generator_id)}__{draw_id}__a{attempt}"
        )
        if self.protocol.transport == "codex_cli":
            status, http_status, data, request_id, error_category = await self._codex(body)
        else:
            status, http_status, data, request_id, error_category = await self._http(
                client, url, body
            )
        answer = returned = None
        if status is None:
            status, answer, returned = parse_response(self.protocol.transport, data)
        prefix = f"generation/{generation_id}"
        raw_request = _write_evidence(
            evidence_root,
            prefix + "_request.json",
            canonical_json({"protocol": self.protocol.model_dump(mode="json"), "body": body}),
        )
        raw_response = _write_evidence(
            evidence_root,
            prefix + "_response.json",
            canonical_json(
                {
                    "http_status": http_status,
                    "error_category": error_category,
                    "request_id": request_id,
                    "body": data,
                }
            ),
        )
        record = self._record(
            task,
            material,
            parameters,
            draw_id,
            attempt,
            status,
            answer,
            returned,
            generation_id=generation_id,
            raw_request=raw_request,
            raw_response=raw_response,
            request_id=request_id,
        )
        execution = _write_evidence(
            evidence_root,
            prefix + "_execution.json",
            canonical_json(execution_evidence(record)),
        )
        return record.model_copy(update={"client_execution": execution})

    def _record(
        self,
        task,
        material,
        parameters,
        draw_id,
        attempt,
        status,
        answer,
        returned,
        *,
        generation_id="pending",
        raw_request=None,
        raw_response=None,
        request_id=None,
    ):
        placeholder = EvidenceReference(path="pending", sha256="0" * 64)
        return AnswerGenerationRecord(
            generation_id=generation_id,
            origin="external_api",
            task_id=task.task_id,
            source_group=task.source_group,
            task_hash=task.material_hash,
            generator_id=self.protocol.generator_id,
            generator_revision=self.protocol.generator_revision,
            requested_model=self.protocol.generator_id,
            returned_model=returned,
            input_material=material,
            input_hash=sha256_text(canonical_json(material)),
            parameters=parameters,
            parameters_hash=sha256_text(canonical_json(parameters)),
            draw_id=draw_id,
            attempt=attempt,
            status=status,
            raw_answer=answer,
            answer_hash=sha256_text(answer) if answer is not None else None,
            raw_request=raw_request or placeholder,
            raw_response=raw_response or placeholder,
            client_execution=placeholder,
            transport_contract=self.contract,
            request_id=request_id,
            recorded_at=datetime.now(UTC),
        )


def execution_evidence(record):
    return {
        "origin": record.origin,
        "attempt": record.attempt,
        "resume_key": record.resume_key(),
        "request_hash": record.raw_request.sha256,
        "response_hash": record.raw_response.sha256,
        "transport_contract": record.transport_contract,
    }


def _write_evidence(root, relative, text):
    path = Path(root) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return EvidenceReference(path=relative, sha256=sha256_text(text))


def verify_native_evidence(record, request, response, execution):
    """Re-derive the wire body and parsed answer from saved evidence and the frozen protocol."""
    protocol = ModelGenerationProtocol.model_validate(request["protocol"])
    expected = [
        protocol.content_hash() == record.parameters.protocol_hash,
        TRANSPORTS[protocol.transport][0] == record.transport_contract,
        (protocol.generator_id, protocol.generator_revision)
        == (record.generator_id, record.generator_revision),
        request["body"]
        == wire_body(protocol, record.input_material, record.parameters.max_output_tokens),
        execution == execution_evidence(record),
        response["request_id"] == record.request_id,
    ]
    if record.status != "transport_failure":
        expected.append(
            parse_response(protocol.transport, response["body"])
            == (record.status, record.raw_answer, record.returned_model)
        )
    if not all(expected):
        raise ValueError("native generation evidence disagrees with record/protocol")
