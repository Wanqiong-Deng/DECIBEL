"""Existing runs command registration and handling."""

from __future__ import annotations

import asyncio
import json

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.cli.cases import _load_cases, _path, _validate_cases, selected_cases_path
from decision_bias.collection.runner import default_run_id, run_experiment
from decision_bias.core.config import (
    DEFAULT_EXPERIMENT_ID,
    DEFAULT_RUNS_DIR,
    REPO_ROOT,
    SELECTED_CONFIG_VERSIONS,
)
from decision_bias.core.io import read_jsonl, write_jsonl
from decision_bias.core.schemas import parse_run_manifest
from decision_bias.design.execution_policy import select_stage
from decision_bias.design.registry import get_experiment, select_experiment
from decision_bias.judges.registry import translated_factory


def register(commands):
    manifest = commands.add_parser("manifest", help="build B1+B2 native Choice 2x2 conditions")
    manifest_commands = manifest.add_subparsers(dest="manifest_command", required=True)
    build = manifest_commands.add_parser("build")
    build.add_argument("--cases", type=_path)
    build.add_argument("--output", type=_path)
    build.add_argument(
        "--experiment",
        choices=("native_choice", "b6_bandwagon", "b7_authority"),
        default=DEFAULT_EXPERIMENT_ID,
    )
    build.add_argument("--experiment-config", type=_path)

    run = commands.add_parser("run", help="materialize requests or execute judge calls")
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    run.add_argument(
        "--smoke", action="store_true", help="explicit diagnostic subset; not a full experiment"
    )
    run.add_argument(
        "--experiment",
        choices=("native_choice", "b6_bandwagon", "b7_authority"),
        default=DEFAULT_EXPERIMENT_ID,
    )
    run.add_argument("--experiment-config", type=_path)
    run.add_argument("--cases", type=_path)
    run.add_argument("--manifest", type=_path)
    run.add_argument("--run-id")
    run.add_argument("--run-dir", type=_path)
    run.add_argument("--concurrency", type=int, default=20)
    run.add_argument(
        "--target", help="judge target ID from configs/targets/ (default: the config's model)"
    )
    run.add_argument("--input-lengths", type=_path, help="native input-length audit")
    run.add_argument("--max-cases", type=int, help="run only the first N cases (smoke test)")
    run.add_argument("--case-ids", type=_path, help="JSON list of fixed subset case IDs")

    target = commands.add_parser("target-run", help="offline materialization for one native target")
    target.add_argument("--dry-run", action="store_true", required=True)
    target.add_argument(
        "--experiment-config",
        type=_path,
        default=None,
    )
    target.add_argument("--target")
    target.add_argument("--cases", type=_path)
    target.add_argument("--smoke", action="store_true")
    target.add_argument("--run-id", required=True)
    target.add_argument("--run-dir", type=_path, required=True)

    analyze = commands.add_parser("analyze", help="analyze one completed run directory")
    analyze.add_argument("--run-dir", type=_path, required=True)
    family = commands.add_parser(
        "analyze-family", help="Holm adjustment for the complete selected primary family"
    )
    family.add_argument("--run-dir", type=_path, action="append", required=True)
    family.add_argument("--output", type=_path, required=True)


def handle(args):
    if args.command == "analyze-family":
        from decision_bias.analysis.dispatch import build_summary
        from decision_bias.analysis.inference_family import combine

        if args.output.parent.name != "analysis" or args.output.name != "inference_family.json":
            raise ValueError("family output must be analysis/inference_family.json")
        summaries = [build_summary(p) for p in args.run_dir]
        result = combine([s[0] if isinstance(s, tuple) else s for s in summaries])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"family_complete": True, "primary_tests": len(result["contrasts"])}))
        return 0
    if args.command == "manifest" and args.manifest_command == "build":
        experiment, config = select_experiment(args.experiment, args.experiment_config)
        cases = _load_cases(
            selected_cases_path(
                args.cases, config, explicit_config=args.experiment_config is not None
            ),
            experiment.case_type,
        )
        select_stage(config)
        _validate_cases(cases, experiment)
        conditions = experiment.build_conditions(cases)
        output = args.output or REPO_ROOT / config.manifest_path
        write_jsonl(output, conditions)
        print(
            f"wrote {len(conditions)} conditions "
            f"({len(conditions) * len(config.pilot.repeat_ids)} planned calls) to {output}"
        )
        return 0

    if args.command == "target-run":
        from decision_bias.core.config import load_yaml_mapping
        from decision_bias.core.targets import load_target
        from decision_bias.design.run_plan import TargetPlan
        from decision_bias.design.targets import TargetChoiceExperiment

        frozen_path = args.run_dir / "run_manifest.json"
        if frozen_path.exists() and args.experiment_config is None:
            frozen = parse_run_manifest(frozen_path.read_text(encoding="utf-8"))
            if frozen.experiment != "native_choice_targets" or (
                args.target is not None and args.target != frozen.target.target.target_id
            ):
                raise ValueError("target run differs from frozen experiment/target")
            if args.run_id != frozen.run_id:
                raise ValueError("run ID differs from frozen target run")
            if args.smoke and (frozen.case_count > 2 or len(frozen.repeat_ids) != 1):
                raise ValueError("smoke differs from frozen target plan")
            experiment = TargetChoiceExperiment(
                frozen.target, collection_mode=frozen.collection_mode
            )
            cases = _load_cases(args.cases or args.run_dir / "cases.jsonl")
            conditions = read_jsonl(args.run_dir / "conditions.jsonl", experiment.condition_type)
            if args.smoke and args.cases is not None:
                frozen_ids = {condition.case_id for condition in conditions}
                cases = [case for case in cases if case.case_id in frozen_ids]
            counters = asyncio.run(
                run_experiment(
                    cases=cases,
                    conditions=conditions,
                    run_dir=args.run_dir,
                    run_id=args.run_id,
                    repeat_ids=frozen.repeat_ids,
                    live=False,
                    experiment_override=experiment,
                )
            )
            print(json.dumps({"run_dir": str(args.run_dir), **counters}, sort_keys=True))
            return 0
        from decision_bias.core.config import experiment_config_path

        plan = TargetPlan.model_validate(
            load_yaml_mapping(
                args.experiment_config or experiment_config_path("native_choice_targets")
            )
        )
        snapshot = load_target(args.target or plan.target)
        experiment = TargetChoiceExperiment(snapshot)
        if args.cases is None and args.experiment_config is None:
            raise ValueError(
                "select the complete target dataset with --cases or --experiment-config"
            )
        cases = _load_cases(args.cases or REPO_ROOT / plan.dataset_path)
        _validate_cases(cases)
        _, stage = select_stage(plan, smoke=args.smoke)
        if stage.case_limit is not None:
            cases = sorted(cases, key=lambda c: c.case_id)[: stage.case_limit]
        conditions = experiment.build_conditions(cases, seed=plan.seed)
        counters = asyncio.run(
            run_experiment(
                cases=cases,
                conditions=conditions,
                run_dir=args.run_dir,
                run_id=args.run_id,
                repeat_ids=stage.repeat_ids,
                live=False,
                experiment_override=experiment,
            )
        )
        print(json.dumps({"run_dir": str(args.run_dir), **counters}, sort_keys=True))
        return 0

    if args.command == "run":
        frozen_dir = args.run_dir or (DEFAULT_RUNS_DIR / args.run_id if args.run_id else None)
        frozen_path = frozen_dir / "run_manifest.json" if frozen_dir else None
        frozen = (
            parse_run_manifest(frozen_path.read_text(encoding="utf-8"))
            if frozen_path and frozen_path.exists()
            else None
        )
        if frozen is not None and frozen.experiment != args.experiment:
            raise ValueError("requested experiment differs from frozen run")
        if (
            frozen is not None
            and args.experiment_config is None
            and hasattr(frozen, "experiment_config")
        ):
            config = frozen.experiment_config
            experiment = get_experiment(args.experiment, config)
        else:
            experiment, config = select_experiment(args.experiment, args.experiment_config)
            if (
                frozen is not None
                and args.experiment == "native_choice"
                and hasattr(frozen, "experiment_config")
            ):
                # Fresh native plans freeze resolved paths. Reusing the same YAML
                # must compare their locations, without accepting another input path.
                paths = {}
                for name in ("dataset_path", "manifest_path"):
                    original = getattr(frozen.experiment_config, name)
                    if (REPO_ROOT / getattr(config, name)).resolve() == (
                        REPO_ROOT / original
                    ).resolve():
                        paths[name] = original
                config = config.model_copy(update=paths)
                experiment = get_experiment(args.experiment, config)
        target = None
        if frozen is not None and frozen.environment.get("target"):
            from decision_bias.core.targets import TargetSnapshot

            target = TargetSnapshot.model_validate(frozen.environment["target"])
        if args.target is not None:
            from decision_bias.core.targets import load_target

            requested_target = load_target(args.target)
            if target is not None and target != requested_target:
                raise ValueError("requested target differs from frozen target")
            target = requested_target
        if target is not None:
            config = config.model_copy(update={"model_id": target.target.requested_model})
            experiment = get_experiment(args.experiment, config)
        if frozen is not None:
            experiment.frozen_manifest = frozen
        if config.config_version in SELECTED_CONFIG_VERSIONS and args.smoke:
            raise ValueError(
                "selected experiments require the complete configured plan; "
                "--smoke is not supported"
            )
        cases_path = args.cases or (
            frozen_dir / "cases.jsonl"
            if frozen
            else selected_cases_path(
                None, config, explicit_config=args.experiment_config is not None
            )
        )
        cases = _load_cases(cases_path, experiment.case_type)
        _validate_cases(cases, experiment)
        if args.case_ids:
            from decision_bias.data import selection

            selection.PARTIAL_RUN = True
            selected = set(json.loads(args.case_ids.read_text()))
            cases = [c for c in cases if c.case_id in selected]
        if args.max_cases:
            from decision_bias.data import selection

            selection.PARTIAL_RUN = True
            cases = sorted(cases, key=lambda c: c.case_id)[: args.max_cases]
        manifest_path = args.manifest or (
            frozen_dir / "conditions.jsonl" if frozen else REPO_ROOT / config.manifest_path
        )
        built_selected = (
            # A chosen target gets fresh conditions; the saved manifest is the default judge's.
            (target is not None or args.max_cases or not manifest_path.exists())
            and config.config_version in SELECTED_CONFIG_VERSIONS
            and frozen is None
        )
        if not manifest_path.exists() and not built_selected:
            raise FileNotFoundError(
                f"condition manifest does not exist: {manifest_path}; run `jev-bias manifest build`"
            )
        if built_selected:
            conditions = experiment.build_conditions(cases)
        elif config.config_version in SELECTED_CONFIG_VERSIONS:
            from decision_bias.design.condition_sequence import JsonlConditions

            # Loads frozen materials/allocation onto the adapter; the plan itself is the
            # frozen file (its sha256 is recorded in the run manifest).
            experiment.build_conditions(cases)
            conditions = JsonlConditions(manifest_path, experiment.condition_type)
        else:
            conditions = read_jsonl(manifest_path, experiment.condition_type)
        if frozen is None and args.experiment == "native_choice":
            config = config.model_copy(
                update={"dataset_path": str(cases_path), "manifest_path": str(manifest_path)}
            )
        frozen_stage = getattr(frozen, "stage", None) if frozen else None
        if frozen is not None and frozen_stage is None:
            frozen_stage = (
                "smoke" if frozen.case_count <= 2 and len(frozen.repeat_ids) == 1 else "pilot"
            )
        if args.smoke and frozen_stage is not None and frozen_stage != "smoke":
            raise ValueError("smoke differs from frozen run stage")
        stage = frozen_stage or select_stage(config, smoke=args.smoke)[0]
        stage_config = getattr(config, stage)
        repeat_ids = stage_config.repeat_ids
        prefix = (
            f"{args.experiment}_{stage}"
            if experiment.offline_only
            else ("native_smoke" if args.smoke else "native_pilot")
        )
        if config.config_version in SELECTED_CONFIG_VERSIONS:
            design_name = getattr(config, "design_id", getattr(config, "protocol_id", "selected"))
            prefix = f"{args.experiment}_{design_name}_full"
        if stage_config.case_limit is not None:
            smoke_case_ids = sorted({condition.case_id for condition in conditions})[
                : stage_config.case_limit
            ]
            conditions = [
                condition for condition in conditions if condition.case_id in smoke_case_ids
            ]
            cases = [case for case in cases if case.case_id in smoke_case_ids]
        run_id = args.run_id or (frozen.run_id if frozen else default_run_id(prefix))
        run_dir = args.run_dir or (DEFAULT_RUNS_DIR / run_id)
        counters = asyncio.run(
            run_experiment(
                cases=cases,
                conditions=conditions,
                run_dir=run_dir,
                run_id=run_id,
                repeat_ids=repeat_ids,
                experiment_config=config,
                experiment_override=experiment,
                stage=stage,
                concurrency=args.concurrency,
                live=args.live,
                target_snapshot=target,
                input_lengths=load_input_lengths(args.input_lengths),
                **({"client_factory": translated_factory(target)} if target else {}),
            )
        )
        print(json.dumps({"run_dir": str(run_dir), **counters}, sort_keys=True))
        return 0

    if args.command == "analyze":
        summary = analyze_run(args.run_dir)
        print(json.dumps({"run_id": summary["run_id"], "calls": summary["calls"]}, sort_keys=True))
        return 0

    raise AssertionError("unhandled command")


def load_input_lengths(path):
    if path is None:
        return None
    from decision_bias.core.io import sha256_file

    return {**json.loads(path.read_text()), "audit_sha256": sha256_file(path)}
