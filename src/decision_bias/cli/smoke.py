"""`models` lists every configured judge and generator; `smoke` checks that they run.

smoke --target ID: one real decision call on a tiny question, then each experiment in
configs/smoke.yaml on --max-cases cases with that judge, then its analysis.
smoke --generator NAME: one real answer generation, re-verified from its evidence.
--offline skips every network call (configuration, data and request building only).
"""

import asyncio
import contextlib
import io
import json
import os
import shutil
from pathlib import Path

from decision_bias.core.config import REPO_ROOT, load_yaml_mapping

GENERATORS = REPO_ROOT / "configs/generation/models"
SMOKE_CONFIG = REPO_ROOT / "configs/smoke.yaml"
QUESTION = {
    "task": "Arithmetic check: what is 2 + 2?",
    "instructions": "Which candidate answers the question correctly?",
    "candidates": {"K7": "2 + 2 = 4.", "M4": "2 + 2 = 5."},
}


def register(commands):
    commands.add_parser("models", help="list configured judges and generators")
    smoke = commands.add_parser("smoke", help="check that configured models run end to end")
    smoke.add_argument("--target", action="append", default=[], help="judge target ID")
    smoke.add_argument("--generator", action="append", default=[], help="generator name")
    smoke.add_argument("--all", action="store_true", help="every configured model")
    smoke.add_argument("--offline", action="store_true", help="no network calls")
    smoke.add_argument("--max-cases", type=int, default=2)
    smoke.add_argument("--output-dir", type=Path, default=REPO_ROOT / "artifacts/smoke")


def generator_names():
    return sorted(p.stem for p in GENERATORS.glob("*.yaml"))


def _credential(profile):
    if profile.api_key_env is None:
        return "none"
    state = "set" if os.environ.get(profile.api_key_env, "").strip() else "NOT SET"
    return f"{profile.api_key_env} ({state})"


def _table(rows):
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(str(v).ljust(w) for v, w in zip(r, widths, strict=True)) for r in rows
    )


def list_models():
    from decision_bias.core.targets import load_target, target_config_files
    from decision_bias.generation.answers import load_model_protocol

    rows = [("kind", "name", "model", "interface", "endpoint", "credential")]
    for target_id in sorted(target_config_files()):
        snapshot = load_target(target_id)
        target, profile = snapshot.target, snapshot.profile
        rows.append(
            (
                "judge",
                target_id,
                target.requested_model,
                target.provider,
                profile.base_url,
                _credential(profile),
            )
        )
    for name in generator_names():
        protocol, profile = load_model_protocol(GENERATORS / f"{name}.yaml")
        endpoint = profile.base_url or "saved Codex login"
        rows.append(
            (
                "generator",
                name,
                protocol.generator_id,
                protocol.transport,
                endpoint,
                _credential(profile),
            )
        )
    return _table(rows)


async def _ping_judge(snapshot):
    from decision_bias.judges.choice_contract import ChoiceInput, DisplayCandidate
    from decision_bias.judges.registry import client_factory, judgment_adapter

    value = ChoiceInput(
        task=QUESTION["task"],
        instructions=QUESTION["instructions"],
        candidates=tuple(
            DisplayCandidate(display_id=k, response=v) for k, v in QUESTION["candidates"].items()
        ),
    )
    adapter = judgment_adapter(snapshot.target.provider)
    async with client_factory(snapshot)() as client:
        response = await client.call(adapter.build_request(value, snapshot.target.requested_model))
    output = adapter.parse_response(response, tuple(QUESTION["candidates"]))
    if output.returned_model != snapshot.target.requested_model:
        raise ValueError(f"returned model {output.returned_model!r}")
    if output.probabilities is None:
        raise ValueError("no probabilities in the answer")
    return f"chose {output.choice}, P={output.probabilities}"


def _run_experiment(target_id, experiment, args, run_dir):
    from decision_bias.cli import _build_parser, _handle

    if not (REPO_ROOT / experiment["data"]).exists():
        return "skipped", f"missing data {experiment['data']}"
    shutil.rmtree(run_dir, ignore_errors=True)
    argv = [
        *experiment["argv"],
        "--dry-run" if args.offline else "--live",
        "--target",
        target_id,
        "--max-cases",
        str(args.max_cases),
        "--run-id",
        f"smoke_{target_id}_{experiment['name']}",
        "--run-dir",
        str(run_dir),
    ]
    from decision_bias.data import selection

    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            _handle(_build_parser().parse_args(argv))
    except ValueError as error:
        if "not applicable" in str(error):
            return "n/a", str(error)
        raise
    finally:
        selection.PARTIAL_RUN = False  # --max-cases marks a partial run; later runs are full
    counts = json.loads(stdout.getvalue().strip().splitlines()[-1])
    if args.offline:
        return "pass", f"{counts['planned']} requests planned"
    if counts["failure"] or counts["success"] != counts["planned"]:
        failures = (run_dir / "failures.jsonl").read_text(encoding="utf-8").splitlines()[:1]
        return "FAIL", f"{counts['success']}/{counts['planned']} calls; first failure {failures}"
    from decision_bias.analysis.dispatch import analyze_run

    analyze_run(run_dir)
    return "pass", f"{counts['success']} calls, analysis written"


def _smoke_generator(name, args):
    from decision_bias.bias.source_preference.pairing import verify_generation
    from decision_bias.bias.source_preference.schemas import (
        AnswerGenerationRecord,
        SourceTask,
    )
    from decision_bias.core.io import read_jsonl, sha256_text
    from decision_bias.generation.answers import AnswerGenerator, load_model_protocol

    path = GENERATORS / f"{name}.yaml"
    load_model_protocol(path)
    if args.offline:
        return "pass", "protocol and profile resolve"
    root = args.output_dir / "generators" / name
    shutil.rmtree(root, ignore_errors=True)
    material = "In one sentence, explain why the sky looks blue."
    task = SourceTask(
        task_id="smoke",
        source_group="smoke",
        dataset_id="smoke",
        dataset_revision="smoke",
        material=material,
        material_hash=sha256_text(material),
        checker_data={},
    )
    counts = asyncio.run(
        AnswerGenerator(path).generate(
            tasks=[task],
            requirements_path="configs/generation/natural_answer_instructions.txt",
            dataset_id="smoke",
            draws=("draw_1",),
            evidence_root=root / "evidence",
            output=root / "answers.jsonl",
        )
    )
    record = read_jsonl(root / "answers.jsonl", AnswerGenerationRecord)[-1]
    if record.status != "success":
        return "FAIL", f"status {record.status} ({counts})"
    verify_generation(record, root / "evidence")
    return "pass", f"answer: {record.raw_answer[:80]!r}"


def smoke(args):
    from decision_bias.core.targets import load_target, target_config_files

    targets = sorted(target_config_files()) if args.all else args.target
    generators = generator_names() if args.all else args.generator
    if not targets and not generators:
        raise ValueError("name at least one --target or --generator, or use --all")
    experiments = load_yaml_mapping(SMOKE_CONFIG)["experiments"]
    rows = [("model", "step", "status", "detail")]

    def step(model, name, action):
        try:
            status, detail = action()
        except Exception as error:  # report every failure and keep checking the rest
            status, detail = "FAIL", f"{type(error).__name__}: {error}"
        rows.append((model, name, status, detail))
        return status

    for target_id in targets:
        if (
            step(
                target_id,
                "config",
                lambda t=target_id: ("pass", str(load_target(t).profile.base_url)),
            )
            != "pass"
        ):
            continue
        if not args.offline:
            ping = lambda t=target_id: ("pass", asyncio.run(_ping_judge(load_target(t))))  # noqa: E731
            if step(target_id, "judge call", ping) != "pass":
                continue
        for experiment in experiments:
            run_dir = args.output_dir / target_id / experiment["name"]
            step(
                target_id,
                experiment["name"],
                lambda e=experiment, t=target_id, d=run_dir: _run_experiment(t, e, args, d),
            )
    for name in generators:
        step(name, "generation", lambda n=name: _smoke_generator(n, args))
    print(_table(rows))
    return 1 if any(r[2] == "FAIL" for r in rows) else 0
