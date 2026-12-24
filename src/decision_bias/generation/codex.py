"""Structured generation using installed Codex and its existing login.

No credential files are opened. Agent reasoning/tool text is never retained. The CLI
does not attest a returned model ID; provenance explicitly records requested-only.
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path

from decision_bias.core.io import canonical_json
from decision_bias.generation.structured import structured_request


async def run_process(argv, prompt, directory, timeout):
    allowed = {
        "PATH",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "TERM",
        "CODEX_HOME",
        "SSL_CERT_FILE",
        "CODEX_CA_CERTIFICATE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    }
    environment = {k: v for k, v in os.environ.items() if k in allowed}
    if "CODEX_HOME" not in environment and "USERPROFILE" in environment:
        environment["CODEX_HOME"] = str(Path(environment["USERPROFILE"]) / ".codex")
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=directory,
        env=environment,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, error = await asyncio.wait_for(process.communicate(prompt.encode()), timeout)
    except (TimeoutError, asyncio.CancelledError):
        process.kill()
        await process.wait()
        raise
    if len(output) > 16 * 1024 * 1024:
        raise ValueError("Codex event stream exceeds bounded output size")
    if process.returncode:
        detail = (error or b"").decode("utf-8", errors="replace").strip()
        if not detail:
            detail = (output or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Codex CLI failed with exit code {process.returncode}: "
            + (detail[-2000:] if detail else "no stdout/stderr detail")
        )
    return process.returncode, output.decode("utf-8")


class CodexJSONProvider:
    def __init__(self, settings, *, process_runner=run_process):
        if settings.provider != "codex_cli":
            raise ValueError("Codex provider requires an explicit codex_cli profile")
        self.settings, self.process_runner = settings, process_runner
        self.synthetic_transport = process_runner is not run_process

    def request(self, payload, schema, instructions):
        return structured_request(self.settings, payload, schema, instructions)

    async def generate_json(self, request):
        attempts = []
        for attempt in range(1, self.settings.request_attempts + 1):
            try:
                output, response = await self._generate_once(request)
                attempts.append({"attempt": attempt, "status": "received"})
                response["transport_attempts"] = attempts
                response["applied_settings"] = {
                    "requested_model": request["model"],
                    "reasoning_effort": self.settings.reasoning_effort,
                    "tools": "disabled",
                    "temperature": None,
                    "top_p": None,
                    "max_output_tokens": None,
                    "timeout_seconds": self.settings.timeout_seconds,
                }
                return output, response
            except (TimeoutError, ConnectionError, OSError) as error:
                attempts.append(
                    {
                        "attempt": attempt,
                        "status": "transport_failure",
                        "category": type(error).__name__,
                    }
                )
                if attempt == self.settings.request_attempts:
                    error.transport_attempts = attempts
                    raise

    async def _generate_once(self, request):
        # Temperature/max_tokens are not CLI controls; never claim they were applied.
        with tempfile.TemporaryDirectory(prefix="jev-authority-") as directory:
            Path(directory, "output_schema.json").write_text(
                canonical_json(request["output_schema"]), encoding="utf-8"
            )
            argv = [
                self.settings.codex_executable,
                "exec",
                "--ignore-user-config",
                "--strict-config",
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--model",
                self.settings.model_id,
                "--json",
                "--output-schema",
                "output_schema.json",
            ]
            for key, value in (
                ("model_reasoning_effort", f'"{self.settings.reasoning_effort}"'),
                ("model_reasoning_summary", '"none"'),
                ("web_search", '"disabled"'),
                ("project_doc_max_bytes", "0"),
            ):
                argv.extend(["-c", f"{key}={value}"])
            for feature in (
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
            ):
                argv.extend(["--disable", feature])
            argv.append("-")
            prompt = request["instructions"] + "\n\n" + canonical_json(request["input"])
            status, stream = await self.process_runner(
                argv, prompt, directory, self.settings.timeout_seconds
            )
        if status:
            raise RuntimeError("Codex generation failed; no model or text fallback")
        messages, completed, usage = [], 0, {}
        for line in stream.splitlines():
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("Codex returned a malformed event")
            kind = event.get("type")
            if kind in ("error", "turn.failed"):
                raise ValueError("Codex generation returned an error/refusal")
            item = event.get("item", {})
            if not isinstance(item, dict):
                raise ValueError("Codex returned malformed item metadata")
            if kind in ("item.started", "item.completed") and item.get("type") not in (
                "agent_message",
                "reasoning",
                None,
            ):
                detail = item.get("message") or item.get("error") or item.get("text")
                raise ValueError(
                    "generation attempted an unexpected event type: "
                    f"{item.get('type')!r}" + (f" ({str(detail)[:1000]})" if detail else "")
                )
            if kind == "item.completed" and item.get("type") == "agent_message":
                if not isinstance(item.get("text"), str) or not item["text"].strip():
                    raise ValueError("Codex returned an empty or malformed final message")
                messages.append(item.get("text", ""))
            if kind == "turn.completed":
                completed += 1
                if not isinstance(event.get("usage", {}), dict):
                    raise ValueError("Codex returned invalid usage metadata")
                usage = {
                    k: v
                    for k, v in event.get("usage", {}).items()
                    if k in {"input_tokens", "cached_input_tokens", "output_tokens"}
                    and isinstance(v, int)
                    and not isinstance(v, bool)
                    and v >= 0
                }
        if completed != 1 or len(messages) != 1:
            raise ValueError("Codex requires one complete structured response")
        output = json.loads(messages[0])
        return output, {
            "returned_model": None,
            "model_verification": "cli_requested_only",
            "request_id": None,
            "usage": usage,
            "output": output,
            "transport": "codex_cli",
            "reasoning_or_tool_content_stored": False,
        }
