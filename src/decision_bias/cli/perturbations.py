"""Existing social command registration and handling."""

from __future__ import annotations

import asyncio

from decision_bias.cli.cases import _load_cases, _path, _validate_cases
from decision_bias.core.config import (
    REPO_ROOT,
    SELECTED_CONFIG_VERSIONS,
)
from decision_bias.core.io import read_jsonl, write_jsonl
from decision_bias.design.registry import select_experiment


def register(commands):
    perturbations = commands.add_parser(
        "perturbations", help="prepare local percentage cues or externally generated source cues"
    )
    prep_commands = perturbations.add_subparsers(dest="perturbation_command", required=True)
    prep = prep_commands.add_parser("prepare")
    prep.add_argument("--experiment", choices=("b6_bandwagon", "b7_authority"), required=True)
    prep.add_argument("--experiment-config", type=_path)
    prep.add_argument("--generation-config", type=_path)
    prep.add_argument("--cases", type=_path)
    prep.add_argument("--output", type=_path, required=True)
    prep.add_argument("--limit", type=int, help="explicit diagnostic subset; default: all cases")
    prep.add_argument("--live-generation", action="store_true")
    prep.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="bounded concurrent generation groups; default: 1, maximum: 24",
    )
    freeze = prep_commands.add_parser("freeze")
    freeze.add_argument("--candidates", type=_path, required=True)
    freeze.add_argument("--reviews", type=_path, help="optional historical review evidence")
    freeze.add_argument("--output", type=_path, required=True)
    freeze.add_argument("--experiment-config", type=_path)


def handle(args):
    if args.command == "perturbations":
        from decision_bias.design.cue_injection.conditions import frozen_rubric
        from decision_bias.design.cue_injection.context_preparation import (
            prepare_candidates,
            provenance_gate,
            review_gate,
        )
        from decision_bias.design.cue_injection.protocols import PreparedContext
        from decision_bias.generation.structured import (
            generation_provider,
            load_structured_settings,
        )

        if args.perturbation_command == "freeze":
            first = args.candidates.read_text(encoding="utf-8").splitlines()
            if first and __import__("json").loads(first[0]).get("schema_version") == "4.0.0":
                from decision_bias.design.cue_injection.selected_protocol import SelectedContext

                PreparedContext = SelectedContext
            records = read_jsonl(args.candidates, PreparedContext)
            if not records or len(
                {(r.experiment, r.case_id, r.generation_draw_id) for r in records}
            ) != len(records):
                raise ValueError("empty or duplicate generation groups")
            for record in records:
                if record.origin == "synthetic_fixture":
                    raise ValueError("synthetic fixtures cannot be frozen as external API results")
                provenance_gate(record, args.candidates.parent / "raw_attempts.jsonl")
                review_gate(record, args.reviews or args.candidates.parent / "reviews.jsonl")
            if records and records[0].schema_version == "4.0.0":
                if args.experiment_config is None:
                    raise ValueError(
                        "selected freeze requires its experiment config "
                        "and automatic admission evidence"
                    )
                from decision_bias.design.cue_injection.conditions import (
                    preparation_config,
                    validate_generated_contexts,
                )

                experiment, config = select_experiment(
                    records[0].experiment, args.experiment_config
                )
                config = preparation_config(config)
                cases = _load_cases(
                    args.candidates.parent / "accepted_cases.jsonl", experiment.case_type
                )
                validate_generated_contexts(
                    records,
                    config,
                    cases,
                    frozen_rubric(config),
                    raw_snapshot=(args.candidates.parent / "raw_attempts.jsonl").read_text(
                        encoding="utf-8"
                    )
                    if (args.candidates.parent / "raw_attempts.jsonl").exists()
                    else None,
                )
            if args.output.exists():
                raise ValueError("frozen contexts already exist; refusing overwrite")
            write_jsonl(args.output, records)
            print(f"froze {len(records)} versioned prepared groups; no Judge calls")
            return 0
        if args.limit is not None and args.limit < 1:
            raise ValueError("diagnostic limit must be positive")
        if not 1 <= args.concurrency <= 24:
            raise ValueError("generation concurrency must be between 1 and 24")
        experiment, config = select_experiment(args.experiment, args.experiment_config)
        if config.config_version in SELECTED_CONFIG_VERSIONS and args.limit is not None:
            raise ValueError(
                "selected preparation uses the complete split; "
                "explicit diagnostics use development protocols"
            )
        if not hasattr(config, "protocol_id"):
            raise ValueError("legacy social preparation is read-only; use the new protocol")
        source_path = getattr(config, "source_cases_path", config.dataset_path)
        selected = _load_cases(args.cases or REPO_ROOT / source_path, experiment.case_type)
        _validate_cases(selected, experiment)
        if config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.data.selection import load_selection, validate_binding

            validate_binding(
                selected,
                load_selection(REPO_ROOT / config.source_audit_path),
                config.selection_split,
            )
        provider = None
        if config.generation_method == "llm_api":
            if not args.live_generation:
                raise ValueError("authority preparation requires explicit --live-generation")
            provider = generation_provider(
                load_structured_settings(args.generation_config or config.generation_config_path)
            )
        elif args.live_generation or args.generation_config:
            raise ValueError("local percentage preparation has no generation provider or live flag")
        rubric = frozen_rubric(config)

        async def prepare():
            return await prepare_candidates(
                selected
                if config.config_version in SELECTED_CONFIG_VERSIONS
                else sorted(selected, key=lambda c: c.case_id)[: args.limit],
                config,
                rubric,
                provider,
                args.output,
                concurrency=args.concurrency,
            )

        records = asyncio.run(prepare())
        print(
            f"prepared {len(records)} {config.generation_method} groups; "
            "no Judge calls; automatic validation and provenance checks retained"
        )
        return 0

    raise AssertionError("unhandled command")
