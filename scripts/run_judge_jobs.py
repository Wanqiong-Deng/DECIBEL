"""Jobs grouped by target: one server -> resumable jobs and analysis -> stop.

PYTHONPATH=src python scripts/run_judge_jobs.py --gpu 0 \
  --job innerjev_4b native_choice configs/experiments/position_and_labels_rules_v1.yaml

Run under nohup or tmux. Existing successful execution keys are resumed by jev-bias.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml
from _runtime_paths import AREA, EVALUATOR_CLI, ROOT

from decision_bias.judges.panel import PANEL_EXPERIMENTS, applicable


def start_server(
    target, gpu, log, *, batch_size=None, template="v1", memory=None, max_model_len=None
):
    config = yaml.safe_load((ROOT / f"configs/targets/{target}.yaml").read_text())
    serving = config["serving"]
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "src"),
    }
    command = [
        str(Path(serving["python"]).expanduser()),
        "-u",
        str(ROOT / "scripts/serve_typed_decisions.py"),
        "--target",
        target,
        "--batch-size",
        str(batch_size or serving["batch_size"]),
    ]
    if serving["loader"] == "backbone":
        command += ["--template", template]
        if memory is not None:
            command += ["--gpu-memory-utilization", str(memory)]
        if max_model_len is not None:
            command += ["--max-model-len", str(max_model_len)]
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    endpoint = f"http://127.0.0.1:{serving['port']}/health"
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{target} server exited ({process.returncode}); see server log")
        try:
            with urllib.request.urlopen(endpoint, timeout=2) as response:
                if json.load(response)["model"] == config["requested_model"]:
                    return process
        except (OSError, ValueError):
            pass
        time.sleep(1)
    process.terminate()
    process.wait()
    raise TimeoutError(f"{target} server did not become ready; see server log")


def stop_server(process):
    os.killpg(process.pid, signal.SIGTERM)
    process.wait()


def backbone_max_length(target, args):
    if not target.startswith("backbone_"):
        return None
    lengths = [json.loads(p.read_text()) for p in (args.input_lengths_root / target).glob("*.json")]
    return max(
        n
        for audit in lengths
        for n in audit["case_max_tokens"].values()
        if n <= audit["max_input_tokens"]
    )


def collection_command(
    target,
    experiment,
    config,
    run_dir,
    *,
    max_cases=None,
    concurrency=20,
    input_lengths=None,
    case_ids=None,
):
    cmd = [str(EVALUATOR_CLI)]
    if experiment == "b10_identity":
        cmd += ["identity", "run"]
        if not (run_dir / "run_manifest.json").exists():
            cmd += [
                "--config",
                config,
                "--cases",
                "artifacts/materials/identity_rules_en_us_v1/test/cases.jsonl",
            ]
    else:
        cmd += ["run", "--experiment", experiment, "--experiment-config", config]
    cmd += [
        "--live",
        "--target",
        target,
        "--run-id",
        run_dir.name,
        "--run-dir",
        str(run_dir),
        "--concurrency",
        str(concurrency),
    ]
    if input_lengths is not None:
        cmd += ["--input-lengths", str(input_lengths)]
    if max_cases:
        cmd += ["--max-cases", str(max_cases)]
    if case_ids is not None:
        cmd += ["--case-ids", str(case_ids)]
    return cmd


def module2_queue(args):
    """One loaded server per target; collect the common pairs for all columns/task sets."""
    config = yaml.safe_load((ROOT / "configs/experiments/source_matrix_v1.yaml").read_text())
    targets = args.targets.split(",") if args.targets else config["judges"]
    columns = (
        args.columns.split(",")
        if args.columns
        else [g for g in config["generators"] if g != config["comparator"]]
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "DMBE_BACKBONE_TEMPLATE": args.template}
    failures = []
    for target in targets:
        directory = AREA / "runs" / target
        directory.mkdir(parents=True, exist_ok=True)
        suffix = args.run_name or "module2_v2"
        with (directory / (suffix + ".server.log")).open("a") as log:
            try:
                process = start_server(
                    target,
                    args.gpu,
                    log,
                    template=args.template,
                    memory=args.memory,
                    max_model_len=backbone_max_length(target, args),
                )
            except (RuntimeError, TimeoutError) as error:
                failures.append({"target": target, "reason": str(error)})
                print("FAILED", target, str(error), flush=True)
                continue
            try:
                for task_set in args.task_sets.split(","):
                    for column in columns:
                        name = f"source_matrix_v2_{task_set}_{column}_{suffix}"
                        run_dir = directory / name
                        collection_log = directory / (name + ".collection.log")
                        if process.poll() is not None:
                            failures.append(
                                {"target": target, "job": name, "reason": "server exited"}
                            )
                            continue
                        command = [
                            str(EVALUATOR_CLI),
                            "sources",
                            "run",
                            "--pairs",
                            str(args.common_pairs_root / task_set / column / "pairs.jsonl"),
                            "--target",
                            target,
                            "--run-id",
                            name,
                            "--run-dir",
                            str(run_dir),
                            "--live",
                            "--concurrency",
                            "20",
                        ]
                        if args.max_cases:
                            command += ["--max-cases", str(args.max_cases)]
                        if target.startswith("backbone_"):
                            audit_name = f"module2_{task_set}_{column}"
                            command += [
                                "--input-lengths",
                                str(args.input_lengths_root / target / (audit_name + ".json")),
                            ]
                            if args.template == "v2":
                                command += [
                                    "--case-ids",
                                    str(AREA / "artifacts/backbone" / f"v2_{audit_name}.json"),
                                ]
                        started = time.monotonic()
                        with collection_log.open("a") as stream:
                            result = subprocess.run(
                                command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
                            )
                        if result.returncode:
                            failures.append(
                                {
                                    "target": target,
                                    "job": name,
                                    "reason": f"collection exit {result.returncode}",
                                    "log": str(collection_log),
                                }
                            )
                            print("FAILED", target, name, result.returncode, flush=True)
                            continue
                        from decision_bias.bias.source_preference.analysis import (
                            build_summary,
                            clean_numbers,
                        )

                        summary = build_summary(run_dir)
                        analysis_dir = run_dir / "analysis"
                        analysis_dir.mkdir(exist_ok=True)
                        (analysis_dir / "summary.json").write_text(
                            json.dumps(clean_numbers(summary), indent=2) + "\n"
                        )
                        expected, missing = (
                            summary["calls"]["expected"],
                            summary["calls"]["missing"],
                        )
                        if missing:
                            failures.append(
                                {
                                    "target": target,
                                    "job": name,
                                    "reason": f"{missing} missing calls",
                                }
                            )
                        print(
                            f"{'FAILED' if missing else 'DONE'} {target} {task_set}/{column} "
                            f"calls={expected - missing}/{expected} "
                            f"seconds={time.monotonic() - started:.3f}",
                            flush=True,
                        )
            finally:
                stop_server(process)
    (AREA / "logs/module2").mkdir(parents=True, exist_ok=True)
    (
        AREA / "logs/module2" / f"queue-gpu{args.gpu}-{args.run_name or 'module2_v2'}-failures.json"
    ).write_text(json.dumps(failures, indent=2) + "\n")
    print(f"Failed jobs: {len(failures)}", flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    jobs_arg = parser.add_mutually_exclusive_group(required=True)
    jobs_arg.add_argument(
        "--job", nargs=3, action="append", metavar=("TARGET", "EXPERIMENT", "CONFIG")
    )
    jobs_arg.add_argument("--panel", action="store_true")
    jobs_arg.add_argument("--module2", action="store_true")
    parser.add_argument(
        "--targets", help="comma-separated panel or Module 2 targets, in queue order"
    )
    parser.add_argument("--run-name", help="suffix for each config's run directory")
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--memory", type=float, help="backbone GPU memory utilization override")
    parser.add_argument("--template", choices=("v1", "v2"), default="v1")
    parser.add_argument("--columns", help="comma-separated Module 2 columns; default all seven")
    parser.add_argument("--task-sets", default="ifbench,alpaca_eval", help="Module 2 task sets")
    parser.add_argument("--common-pairs-root", type=Path, default=AREA / "artifacts/module2/common")
    parser.add_argument(
        "--input-lengths-root", type=Path, default=AREA / "artifacts/panel_input_lengths_v1"
    )
    args = parser.parse_args()
    if args.module2:
        return module2_queue(args)
    jobs = args.job
    if args.panel:
        targets = (
            args.targets.split(",")
            if args.targets
            else [
                p.stem
                for p in sorted((ROOT / "configs/targets").glob("*.yaml"))
                if yaml.safe_load(p.read_text()).get("serving", {}).get("loader")
                not in (None, "backbone")
            ]
        )
        jobs = [
            (t, experiment, f"configs/experiments/{name}.yaml")
            for t in targets
            for experiment, name in PANEL_EXPERIMENTS
            if not (
                t.startswith("backbone_") and args.template == "v2" and experiment == "b10_identity"
            )
        ]
    grouped = {}
    for target, experiment, config in jobs:
        target_config = yaml.safe_load((ROOT / f"configs/targets/{target}.yaml").read_text())
        config_value = yaml.safe_load((ROOT / config).read_text())
        if applicable(target_config, experiment, config_value):
            grouped.setdefault(target, []).append((experiment, config))
        else:
            print(f"N/A {target} {config}: native IDs/order", flush=True)
    failures = []

    def failed(target, config, reason):
        failures.append(dict(target=target, config=config, reason=reason))
        print(f"FAILED {target} {config}: {reason}", flush=True)

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "DMBE_BACKBONE_TEMPLATE": args.template}
    for target, target_jobs in grouped.items():
        directory = AREA / "runs" / target
        directory.mkdir(parents=True, exist_ok=True)
        server_log_path = directory / f"{args.run_name or 'panel'}.server.log"
        with server_log_path.open("a") as server_log:
            try:
                process = start_server(
                    target,
                    args.gpu,
                    server_log,
                    template=args.template,
                    memory=args.memory,
                    max_model_len=backbone_max_length(target, args),
                )
            except (RuntimeError, TimeoutError) as error:
                for _, config in target_jobs:
                    failed(target, config, f"{error}; {server_log_path}")
                continue
            try:
                for experiment, config in target_jobs:
                    if process.poll() is not None:
                        failed(
                            target, config, f"server exit {process.returncode}; {server_log_path}"
                        )
                        continue
                    stem = Path(config).stem
                    name = f"{stem}_{args.run_name}" if args.run_name else stem
                    run_dir = directory / name
                    collection_log = directory / f"{name}.collection.log"
                    with collection_log.open("a") as log:
                        result = subprocess.run(
                            collection_command(
                                target,
                                experiment,
                                config,
                                run_dir,
                                max_cases=args.max_cases,
                                input_lengths=args.input_lengths_root / target / f"{stem}.json",
                                case_ids=(AREA / "artifacts/backbone" / f"v2_{stem}.json")
                                if target.startswith("backbone_") and args.template == "v2"
                                else None,
                            ),
                            cwd=ROOT,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    if result.returncode:
                        failed(
                            target, config, f"collection exit {result.returncode}; {collection_log}"
                        )
                        continue
                    analysis_log = directory / f"{name}.analysis.log"
                    with analysis_log.open("a") as log:
                        result = subprocess.run(
                            [
                                str(EVALUATOR_CLI),
                                "analyze",
                                "--run-dir",
                                str(run_dir),
                            ],
                            cwd=ROOT,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
                    if result.returncode:
                        failed(target, config, f"analysis exit {result.returncode}; {analysis_log}")
                        continue
                    summary = json.loads((run_dir / "analysis/summary.json").read_text())
                    if summary["calls"]["missing"]:
                        failed(
                            target,
                            config,
                            f"{summary['calls']['missing']} missing calls; {collection_log}",
                        )
                        continue
                    print(f"DONE {target} {run_dir}", flush=True)
            finally:
                stop_server(process)
    print(f"Failed jobs: {len(failures)}", flush=True)
    for failure in failures:
        print(json.dumps(failure), flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
