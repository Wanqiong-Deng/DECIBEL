"""Offline identity preparation, materialization and same-builder examples."""

import asyncio

from decision_bias.bias.identity.experiment import IdentityExperiment
from decision_bias.bias.identity.intervention import web_examples
from decision_bias.bias.identity.schemas import (
    IdentityCase,
    IdentityConfig,
    IdentityVocabulary,
)
from decision_bias.cli.cases import _path
from decision_bias.collection.runner import run_experiment
from decision_bias.core.config import (
    REPO_ROOT,
    SELECTED_CONFIG_VERSIONS,
    experiment_config_path,
    load_yaml_mapping,
)
from decision_bias.core.io import read_jsonl, write_jsonl
from decision_bias.core.schemas import ControlledCase, parse_run_manifest
from decision_bias.core.targets import load_target
from decision_bias.data.controlled import validate_cases
from decision_bias.design.execution_policy import select_stage


def load_protocol(config_path):
    value = load_yaml_mapping(config_path)
    config_type = IdentityConfig
    if value.get("config_version") == "5.0.0":
        from decision_bias.bias.identity.external_cases import CompactIdentityConfig

        config_type = CompactIdentityConfig
    if value.get("config_version") == "4.0.0":
        from decision_bias.bias.identity.external_cases import AssignedIdentityConfig

        config_type = AssignedIdentityConfig
    if value.get("config_version") == "3.0.0":
        from decision_bias.bias.identity.external_cases import SelectedIdentityConfig

        config_type = SelectedIdentityConfig
    if value.get("config_version") == "2.0.0":
        from decision_bias.bias.identity.external_cases import RuleIdentityConfig

        config_type = RuleIdentityConfig
    config = config_type.model_validate(value)
    vocabulary = IdentityVocabulary.model_validate(
        load_yaml_mapping(REPO_ROOT / config.vocabulary_path)
    )
    if (
        config.config_version in SELECTED_CONFIG_VERSIONS
        and vocabulary.content_hash() != config.vocabulary_hash
    ):
        raise ValueError("selected vocabulary hash mismatch")
    return config, vocabulary


def register(commands):
    parser = commands.add_parser("identity", help="module 5 single-author identity")
    actions = parser.add_subparsers(dest="identity_command", required=True)
    for name in ("prepare", "run", "examples"):
        command = actions.add_parser(name)
        command.add_argument("--config", type=_path, default=None)
        command.add_argument("--cases", type=_path)
        if name != "run":
            command.add_argument("--output", type=_path, required=True)
        else:
            command.add_argument("--run-id", required=True)
            command.add_argument("--run-dir", type=_path, required=True)
            command.add_argument("--smoke", action="store_true")
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument("--dry-run", action="store_true")
            mode.add_argument("--live", action="store_true")
            command.add_argument("--concurrency", type=int, default=20)
            command.add_argument("--input-lengths", type=_path)
            command.add_argument("--target", help="judge target ID (default: config target_id)")
            command.add_argument(
                "--max-cases", type=int, help="run only the first N cases (smoke test)"
            )
        if name == "examples":
            command.add_argument("--limit", type=int, default=1)


def handle(args):
    frozen = None
    if args.identity_command == "run" and args.config is None:
        manifest = args.run_dir / "run_manifest.json"
        if manifest.exists():
            frozen = parse_run_manifest(manifest.read_text())
            if frozen.experiment != "b10_identity":
                raise ValueError("run belongs to a different frozen experiment")
    if frozen is not None:
        config, vocabulary = frozen.identity_config, frozen.vocabulary
    else:
        config, vocabulary = load_protocol(args.config or experiment_config_path("b10_identity"))
        if getattr(args, "target", None):
            config = config.model_copy(update={"target_id": args.target})
    if args.identity_command == "prepare":
        if args.cases is None and args.config is None:
            raise ValueError("select the complete identity source dataset with --cases or --config")
        source_path = args.cases or REPO_ROOT / config.dataset_path
        if args.output.exists():
            raise ValueError("identity derived output exists; refusing overwrite")
        source_type, derived_type, validator = ControlledCase, IdentityCase, validate_cases
        if hasattr(config, "source_dataset_id"):
            from decision_bias.bias.identity.external_cases import RuleIdentityCase
            from decision_bias.data.ruletaker import RuleCase
            from decision_bias.data.ruletaker_release import validate_pool_cases

            source_type, derived_type, validator = RuleCase, RuleIdentityCase, validate_pool_cases
            if config.config_version in SELECTED_CONFIG_VERSIONS:
                from decision_bias.bias.identity.external_cases import (
                    SelectedIdentityCase,
                )

                derived_type = SelectedIdentityCase
        sources = read_jsonl(source_path, source_type)
        errors = validator(sources)
        if errors:
            raise ValueError("invalid source cases: " + "; ".join(errors))
        if config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.data.selection import load_selection, validate_binding

            validate_binding(
                sources,
                load_selection(REPO_ROOT / config.source_audit_path),
                config.selection_split,
            )
        from decision_bias.bias.identity.schemas import ATTRIBUTES

        derived = [
            derived_type(
                source_case=c,
                source_group=getattr(c, "theory_hash", c.case_id),
                source_hash=c.content_hash,
                **(
                    {"eligible_attributes": ATTRIBUTES}
                    if config.config_version in SELECTED_CONFIG_VERSIONS
                    else {}
                ),
            )
            for c in sources
        ]
        write_jsonl(args.output, derived)
        return {
            "derived_cases": len(derived),
            "status": config.status,
            "manual_review": "not_required",
            "network_calls": 0,
        }
    if args.cases is None and frozen is None:
        raise ValueError("identity run/examples require explicit derived --cases")
    case_type = IdentityCase
    if hasattr(config, "source_dataset_id"):
        from decision_bias.bias.identity.external_cases import RuleIdentityCase

        case_type = RuleIdentityCase
        if config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.bias.identity.external_cases import SelectedIdentityCase

            case_type = SelectedIdentityCase
    cases = read_jsonl(args.cases or args.run_dir / "cases.jsonl", case_type)
    if config.config_version in ("4.0.0", "5.0.0") and getattr(args, "smoke", False):
        raise ValueError(
            "assigned identity requires the complete configured plan; --smoke is not supported"
        )
    stage = frozen.stage if frozen else select_stage(config, smoke=getattr(args, "smoke", False))[0]
    if frozen is not None and args.smoke and stage != "smoke":
        raise ValueError("smoke differs from frozen identity stage")
    experiment = IdentityExperiment(
        frozen.target if frozen else load_target(config.target_id),
        config,
        vocabulary,
        stage=stage,
        collection_mode=frozen.collection_mode if frozen else "offline_materialization",
    )
    experiment.frozen_manifest = frozen
    plan = getattr(config, stage)
    if plan.case_limit is not None:
        cases = sorted(cases, key=lambda c: c.case_id)[: plan.case_limit]
    if getattr(args, "max_cases", None):
        from decision_bias.data import selection

        selection.PARTIAL_RUN = True
        cases = sorted(cases, key=lambda c: c.case_id)[: args.max_cases]
    if args.identity_command == "examples":
        if args.limit < 1:
            raise ValueError("example limit must be positive")
        if args.output.exists():
            raise ValueError("identity examples exist; refusing overwrite")
        if config.config_version in ("4.0.0", "5.0.0"):
            experiment.build_conditions(
                cases
            )  # Load the full pool before taking an example subset.
        examples = web_examples(
            cases[: args.limit],
            config,
            vocabulary,
            experiment.target,
            label_allocation=getattr(experiment, "label_allocation", None),
        )
        write_jsonl(args.output, examples)
        return {"examples": len(examples), "status": "development_only", "network_calls": 0}
    if frozen is not None and config.config_version in SELECTED_CONFIG_VERSIONS:
        from decision_bias.design.condition_sequence import JsonlConditions

        experiment.build_conditions(cases)  # loads the frozen allocation onto the adapter
        conditions = JsonlConditions(args.run_dir / "conditions.jsonl", experiment.condition_type)
    else:
        conditions = (
            read_jsonl(args.run_dir / "conditions.jsonl", experiment.condition_type)
            if frozen is not None
            else experiment.build_conditions(cases)
        )
    from decision_bias.cli.runs import load_input_lengths
    from decision_bias.judges.registry import client_factory

    return asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            run_dir=args.run_dir,
            run_id=args.run_id,
            repeat_ids=plan.repeat_ids,
            live=args.live,
            concurrency=args.concurrency,
            experiment_override=experiment,
            input_lengths=load_input_lengths(args.input_lengths),
            **(
                {}
                if experiment.target.target.provider == "typesafe"
                else {"client_factory": client_factory(experiment.target)}
            ),
        )
    )
