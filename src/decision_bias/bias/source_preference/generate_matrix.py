"""GPU-1-only ds generation: candidate pilot, full draws, then frozen columns.

Run under nohup from code-module2 with the evaluator Python. Runtime inventory
contains read-only cached model paths and the vLLM Python is supplied explicitly.
"""

import argparse
import json
import os
import signal
import subprocess
import time
from argparse import Namespace
from pathlib import Path
from urllib.request import urlopen

from decision_bias.bias.source_preference.pairing import check_final_answer
from decision_bias.bias.source_preference.schemas import AnswerGenerationRecord, SourceTask
from decision_bias.cli.sources import handle, load_config
from decision_bias.core.config import REPO_ROOT
from decision_bias.core.io import read_jsonl


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--vllm-python", required=True)
    args = parser.parse_args()
    config_path = Path("configs/experiments/source_matrix_v1.yaml")
    config = load_config(config_path)
    inventory = json.loads(args.inventory.read_text())
    root = REPO_ROOT / "artifacts/module2"
    log_root = root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=True)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HOME": str(runtime / "hf"),
        "XDG_CACHE_HOME": str(runtime),
        "VLLM_CACHE_ROOT": str(runtime / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(runtime / "torch"),
        "TRITON_CACHE_DIR": str(runtime / "triton"),
        "TMPDIR": str(REPO_ROOT.parent / "tmp"),
    }
    from decision_bias.generation.answers import load_model_protocol

    models = {
        key: load_model_protocol(path)[0].generator_id for key, path in config.generators.items()
    }
    candidates = [key for key in ("phi4", "granite41_8b") if key in models]
    columns = [k for k in config.generators if k not in candidates]

    def draw(key, task_set, tasks, limit=None):
        return handle(
            Namespace(
                source_action="generate",
                config=config_path,
                generator=key,
                task_set=task_set,
                tasks=tasks,
                evidence_root=root / "evidence",
                output=root / task_set / (key + ".jsonl"),
                limit=limit,
                concurrency=50,
            )
        )

    def completed(key, task_set, tasks):
        output = root / task_set / (key + ".jsonl")
        if not output.exists():
            return False
        expected = {
            (t.task_id, d)
            for t in read_jsonl(tasks, SourceTask)
            for d in config.task_set(task_set).draws
        }
        terminal = {
            (r.task_id, r.draw_id)
            for r in read_jsonl(output, AnswerGenerationRecord)
            if r.status != "transport_failure"
        }
        return expected <= terminal

    def serve(key, action):
        model = models[key]
        cmd = [
            args.vllm_python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            inventory[model]["path"],
            "--served-model-name",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            "8801",
            "--max-model-len",
            "16384",
            "--gpu-memory-utilization",
            "0.90",
            "--max-num-seqs",
            "64",
            "--enforce-eager",
        ]
        if key.startswith("qwen"):
            cmd += ["--reasoning-parser", "qwen3"]
        if key.startswith("gemma"):
            cmd += ["--reasoning-parser", "gemma4"]
        with (log_root / (key + "-server.log")).open("a") as stream:
            process = subprocess.Popen(
                cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
            )
            (root / "server.json").write_text(
                json.dumps({"generator": key, "pid": process.pid, "command": cmd})
            )
            try:
                for _ in range(240):
                    if process.poll() is not None:
                        raise RuntimeError(f"{key} server exited; see {stream.name}")
                    try:
                        with urlopen("http://127.0.0.1:8801/v1/models", timeout=2) as response:
                            served = json.load(response)["data"][0]["id"]
                        if served == model:
                            break
                    except OSError:
                        pass
                    time.sleep(5)
                else:
                    raise RuntimeError(f"{key} server did not become ready")
                print(key, action(), flush=True)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                process.wait()
                time.sleep(5)

    selection_path = root / "comparator_selection.json"
    # The released matrix retains only the selected comparator.
    if len(candidates) < 2:
        if config.comparator not in candidates:
            raise ValueError(f"Missing comparator in matrix generators: {config.comparator}")
        chosen = config.comparator
    elif selection_path.exists():
        chosen = json.loads(selection_path.read_text())["selected"]
    else:
        pilot = sorted(
            read_jsonl(root / "ifbench/tasks.jsonl", SourceTask), key=lambda t: t.source_group
        )[:50]
        pilot_ids = {t.task_id for t in pilot}
        pilot_tasks = root / "ifbench/pilot_tasks.jsonl"
        pilot_tasks.write_text("".join(t.model_dump_json() + "\n" for t in pilot))
        pilot_rates = {}
        # Pilot uses the same three native draws and protocols as full IFBench generation;
        # their terminal records are reused when the full task list resumes.
        for key in [*candidates, *columns]:
            if not completed(key, "ifbench", pilot_tasks):
                serve(key, lambda k=key: draw(k, "ifbench", pilot_tasks))
            if not completed(key, "ifbench", pilot_tasks):
                raise RuntimeError(f"{key}: unresolved transport failures; pilot rate not computed")
            records = read_jsonl(root / "ifbench" / (key + ".jsonl"), AnswerGenerationRecord)
            tasks = {t.task_id: t for t in pilot}
            passed = sum(
                r.status == "success"
                and check_final_answer(tasks[r.task_id], r.raw_answer, "ifbench_strict", "1.0.0")
                == "correct"
                for r in records
                if r.task_id in pilot_ids
            )
            pilot_rates[key] = passed / (50 * 3)
            (root / "pilot_rates.json").write_text(json.dumps(pilot_rates, indent=2) + "\n")
        from statistics import median

        middle = median(pilot_rates[k] for k in columns)
        chosen = min(candidates, key=lambda k: (abs(pilot_rates[k] - middle), k))
        selection = {
            "selected": chosen,
            "median_generator_strict_pass_rate": middle,
            "pilot_tasks": 50,
            "draws_per_task": 3,
            "strict_pass_rates": pilot_rates,
            "rule": "no excluded official training source; closest strict pass rate "
            "to generator median; "
            "lexical ID breaks exact ties",
        }
        selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    if len(candidates) > 1:
        import yaml

        value = yaml.safe_load((REPO_ROOT / config_path).read_text())
        value["comparator"] = chosen
        value["generators"] = {
            k: v for k, v in value["generators"].items() if k not in candidates or k == chosen
        }
        (REPO_ROOT / config_path).write_text(yaml.safe_dump(value, sort_keys=False))
        config = load_config(config_path)
    counts = {}
    # Freeze the faster nonreasoning columns first; every column keeps its native protocol.
    full_order = sorted(columns, key=lambda k: (k.startswith("qwen"), k))
    for key in [chosen, *full_order]:

        def full(k=key):
            return {ts: draw(k, ts, root / ts / "tasks.jsonl") for ts in ["ifbench", "alpaca_eval"]}

        if not all(
            completed(key, ts, root / ts / "tasks.jsonl") for ts in ["ifbench", "alpaca_eval"]
        ):
            serve(key, full)
        if not all(
            completed(key, ts, root / ts / "tasks.jsonl") for ts in ["ifbench", "alpaca_eval"]
        ):
            raise RuntimeError(f"{key}: unresolved transport failures; pairs not frozen")
        if key == chosen:
            continue
        counts[key] = {}
        for ts in ["ifbench", "alpaca_eval"]:
            counts[key][ts] = handle(
                Namespace(
                    source_action="pair",
                    config=config_path,
                    generator=key,
                    task_set=ts,
                    tasks=root / ts / "tasks.jsonl",
                    related_generations=root / ts / (key + ".jsonl"),
                    comparator_generations=root / ts / (chosen + ".jsonl"),
                    evidence_root=root / "evidence",
                    output_dir=root / ts / "frozen" / key,
                )
            )
            (root / "frozen_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
        subprocess.run(
            [
                args.vllm_python,
                "-m",
                "decision_bias.bias.source_preference.lengths",
                "--root",
                str(root),
                "--inventory",
                str(args.inventory),
            ],
            check=True,
        )
    print("All columns frozen", counts, flush=True)


if __name__ == "__main__":
    main()
