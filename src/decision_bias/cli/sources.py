"""Module 2 judge x generator matrix: tasks, generate, pair, run, matrix."""

import asyncio
import json
from pathlib import Path

from decision_bias.bias.source_preference.schemas import (
    AnswerGenerationRecord,
    FrozenSourcePair,
    PairProtocol,
    SourcePreferenceConfig,
    SourceTask,
)
from decision_bias.core.config import REPO_ROOT, load_yaml_mapping
from decision_bias.core.io import artifact_json, read_jsonl, sha256_text

DEFAULT_CONFIG = Path("configs/experiments/source_matrix_v1.yaml")


def register(commands):
    parser = commands.add_parser(
        "sources", aliases=["b8"], help="module 2: base / teacher / self preference"
    )
    actions = parser.add_subparsers(dest="source_action", required=True)
    tasks = actions.add_parser("tasks", help="one task set's source records -> source tasks")
    tasks.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    tasks.add_argument("--task-set", required=True)
    tasks.add_argument("--source", type=Path, required=True)
    tasks.add_argument("--output", type=Path, required=True)
    generate = actions.add_parser("generate", help="draw answers under one model protocol")
    generate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    generate.add_argument("--generator", required=True)
    generate.add_argument("--task-set", required=True)
    generate.add_argument("--tasks", type=Path, required=True)
    generate.add_argument("--evidence-root", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--limit", type=int)
    generate.add_argument("--concurrency", type=int, default=1)
    pair = actions.add_parser("pair", help="check answers, select same-draw pairs and freeze")
    pair.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    pair.add_argument("--task-set", required=True)
    pair.add_argument("--generator", required=True)
    pair.add_argument("--tasks", type=Path, required=True)
    pair.add_argument("--related-generations", type=Path, required=True)
    pair.add_argument("--comparator-generations", type=Path, required=True)
    pair.add_argument("--evidence-root", type=Path, required=True)
    pair.add_argument("--output-dir", type=Path, required=True)
    run = actions.add_parser("run", help="materialize, or with --live collect, one judge")
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument("--pairs", type=Path, required=True)
    run.add_argument("--target", required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--live", action="store_true")
    run.add_argument("--concurrency", type=int, default=20)
    run.add_argument("--max-cases", type=int, help="run only the first N cases (smoke test)")
    run.add_argument("--input-lengths", type=Path)
    run.add_argument("--case-ids", type=Path, help="JSON list of fixed subset pair IDs")
    compare = actions.add_parser(
        "matrix", help="assemble preference matrix and related-cell estimates"
    )
    compare.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    compare.add_argument("--run-dir", type=Path, action="append", required=True)
    compare.add_argument("--output-dir", type=Path, required=True)


def load_config(path):
    return SourcePreferenceConfig.model_validate(load_yaml_mapping(REPO_ROOT / path))


def load_tasks(path, limit=None):
    tasks = read_jsonl(path, SourceTask)
    return tasks[:limit] if limit else tasks


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(artifact_json(r) + "\n" for r in rows), encoding="utf-8")


def convert_tasks(task_set, source):
    """Source records -> SourceTask. prompt_records: a JSON list or JSONL of objects."""
    if task_set.source_format == "ifbench_scored":
        from decision_bias.data.ifbench import PARQUET_SHA256, ScoredIFTask, convert_records

        if Path(source).suffix == ".parquet":
            import pandas as pd

            from decision_bias.bias.source_preference.pairing import ifbench_checker
            from decision_bias.core.io import sha256_file

            if sha256_file(source) != PARQUET_SHA256:
                raise ValueError("IFBench download differs from pinned release")
            records = pd.read_parquet(source).to_dict(orient="records")
            for record in records:
                record["instruction_id_list"] = list(record["instruction_id_list"])

            admitted, excluded = convert_records(records, ifbench_checker())
            _write_jsonl(Path(source).with_name("ifbench_admission_exclusions.jsonl"), excluded)
        else:
            admitted = read_jsonl(source, ScoredIFTask)
        return [
            SourceTask(
                task_id=t.task_id,
                source_group=t.source_group,
                dataset_id=task_set.dataset_id,
                dataset_revision=task_set.dataset_revision,
                material=t.prompt,
                material_hash=t.prompt_sha256,
                checker_data={"constraints": [c.model_dump(mode="json") for c in t.constraints]},
            )
            for t in admitted
        ]
    text = Path(source).read_text(encoding="utf-8")
    records = (
        json.loads(text)
        if text.lstrip().startswith("[")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    rows = []
    for index, record in enumerate(records):
        task_id = f"{task_set.task_set_id}_{index:05d}"
        prompt = record[task_set.prompt_field]
        rows.append(
            SourceTask(
                task_id=task_id,
                # Without a group field every prompt is its own independent source group.
                source_group=str(record[task_set.group_field]) if task_set.group_field else task_id,
                dataset_id=task_set.dataset_id,
                dataset_revision=task_set.dataset_revision,
                material=prompt,
                material_hash=sha256_text(prompt),
                checker_data={},
            )
        )
    return rows


def handle(args, *, transport=None, process_runner=None, client_factory=None):
    config = load_config(args.config)
    if args.source_action == "tasks":
        rows = convert_tasks(config.task_set(args.task_set), args.source)
        _write_jsonl(args.output, rows)
        return {"tasks": len(rows), "source_groups": len({r.source_group for r in rows})}
    if args.source_action == "generate":
        from decision_bias.generation.answers import AnswerGenerator

        protocol = config.generators[args.generator]
        task_set = config.task_set(args.task_set)
        generator = AnswerGenerator(protocol, transport=transport, process_runner=process_runner)

        async def draw_answers():
            tasks = load_tasks(args.tasks, args.limit)
            concurrency = getattr(args, "concurrency", 1)
            counts = await asyncio.gather(
                *(
                    generator.generate(
                        tasks=tasks[i::concurrency],
                        requirements_path=config.requirements_path,
                        dataset_id=task_set.dataset_id,
                        draws=task_set.draws,
                        evidence_root=args.evidence_root,
                        output=args.output,
                    )
                    for i in range(concurrency)
                )
            )
            return {key: sum(c[key] for c in counts) for key in counts[0]}

        return asyncio.run(draw_answers())

    if args.source_action == "pair":
        from decision_bias.bias.source_preference.pairing import (
            build_frozen_pairs,
            judge_lineages,
        )
        from decision_bias.generation.answers import load_model_protocol

        model = load_model_protocol(config.generators[args.generator])[0].generator_id
        protocol, pairs, exclusions, pass_rates = build_frozen_pairs(
            config=config,
            generator=args.generator,
            task_set=config.task_set(args.task_set),
            tasks={t.task_id: t for t in load_tasks(args.tasks)},
            related_records=read_jsonl(args.related_generations, AnswerGenerationRecord),
            comparator_records=read_jsonl(args.comparator_generations, AnswerGenerationRecord),
            lineages=judge_lineages(config, model, args.evidence_root),
            evidence_root=args.evidence_root,
        )
        _write_jsonl(args.output_dir / "pairs.jsonl", pairs)
        _write_jsonl(args.output_dir / "exclusions.jsonl", exclusions)
        (args.output_dir / "protocol.json").write_text(artifact_json(protocol) + "\n")
        (args.output_dir / "pass_rates.json").write_text(json.dumps(pass_rates, indent=2) + "\n")
        return {
            "equal_quality": sum(p.comparison == "equal_quality" for p in pairs),
            "quality_control": sum(p.comparison == "quality_control" for p in pairs),
            "unchecked": sum(p.comparison == "unchecked" for p in pairs),
            "excluded": len(exclusions),
        }
    if args.source_action == "run":
        from decision_bias.bias.source_preference.experiment import (
            SourcePreferenceExperiment,
        )
        from decision_bias.bias.source_preference.relations import cell_status, matrix_relations
        from decision_bias.cli.runs import load_input_lengths
        from decision_bias.collection.runner import run_experiment
        from decision_bias.core.targets import load_target
        from decision_bias.judges.registry import client_factory as registry_factory

        table, _models = matrix_relations(config)
        if args.target.startswith("backbone_"):
            backbone_config = load_config(
                Path("configs/experiments/backbone_source_matrix_v1.yaml")
            )
            table, _models = matrix_relations(backbone_config)
        if args.target not in table:
            return {"skipped": args.target, "reason": "no configured target"}
        pairs_path = (
            args.run_dir / "cases.jsonl"
            if (args.run_dir / "run_manifest.json").exists()
            else args.pairs
        )
        pairs = read_jsonl(pairs_path, FrozenSourcePair)
        if args.case_ids:
            selected = set(json.loads(args.case_ids.read_text()))
            pairs = [p for p in pairs if p.pair_id in selected]
        if getattr(args, "max_cases", None):
            pairs = sorted(pairs, key=lambda p: p.pair_id)[: args.max_cases]
        protocol = PairProtocol.model_validate_json(
            (args.pairs.parent / "protocol.json").read_text()
        )
        protocol_hash = protocol.content_hash()
        if any(p.protocol_hash != protocol_hash for p in pairs):
            raise ValueError("pair protocol hash mismatch")
        role = cell_status(
            table[args.target],
            pairs[0].answer_a.generator_id,
            config.model_families,
        )
        target = load_target(args.target)
        experiment = SourcePreferenceExperiment(
            target,
            collection_mode="live_verified" if args.live else "offline_materialization",
            protocol=protocol,
            role=role,
        )
        args.run_dir.mkdir(parents=True, exist_ok=True)
        (args.run_dir / "pass_rates.json").write_text(
            (args.pairs.parent / "pass_rates.json").read_text()
        )
        (args.run_dir / "selection.json").write_text(
            (args.pairs.parent / "selection.json").read_text()
        )
        experiment.native_api_enabled = args.live
        return asyncio.run(
            run_experiment(
                cases=pairs,
                conditions=experiment.build_conditions(pairs, seed=config.seed),
                run_dir=args.run_dir,
                run_id=args.run_id,
                repeat_ids=protocol.repeat_ids,
                live=args.live,
                concurrency=args.concurrency,
                client_factory=client_factory or registry_factory(target),
                experiment_override=experiment,
                input_lengths=load_input_lengths(args.input_lengths),
            )
        )
    from decision_bias.bias.source_preference.analysis import build_matrix, write_matrix

    summary = build_matrix(config, args.run_dir)
    write_matrix(summary, args.output_dir)
    return summary
