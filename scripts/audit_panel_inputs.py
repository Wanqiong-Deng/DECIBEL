"""Export frozen panel conditions; count their exact native token lengths on CPU.

PYTHONPATH=src python scripts/audit_panel_inputs.py export
<target env>/python scripts/audit_panel_inputs.py count --target ID
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import yaml
from _runtime_paths import AREA, ROOT, configure_caches

OUTPUT = AREA / "artifacts/panel_input_lengths_v1"


def export():
    from decision_bias.bias.identity.experiment import IdentityExperiment
    from decision_bias.cli.cases import _load_cases
    from decision_bias.cli.identity import load_protocol
    from decision_bias.core.targets import load_target
    from decision_bias.design.registry import select_experiment
    from decision_bias.judges.panel import PANEL_EXPERIMENTS

    target = load_target("innerjev_4b")
    (OUTPUT / "requests").mkdir(parents=True, exist_ok=True)
    for experiment_id, stem in PANEL_EXPERIMENTS:
        path = ROOT / f"configs/experiments/{stem}.yaml"
        if experiment_id == "b10_identity":
            config, vocabulary = load_protocol(path)
            config = config.model_copy(update={"target_id": target.target.target_id})
            experiment = IdentityExperiment(target, config, vocabulary)
            cases = _load_cases(
                ROOT / "artifacts/materials/identity_rules_en_us_v1/test/cases.jsonl",
                experiment.case_type,
            )
        else:
            experiment, config = select_experiment(experiment_id, path)
            config = config.model_copy(update={"model_id": target.target.requested_model})
            from decision_bias.design.registry import get_experiment

            experiment = get_experiment(experiment_id, config)
            cases = _load_cases(ROOT / config.dataset_path, experiment.case_type)
        conditions = experiment.build_conditions(cases)
        with gzip.open(OUTPUT / "requests" / f"{stem}.jsonl.gz", "wt") as handle:
            for condition in conditions:
                body = condition.request
                handle.write(
                    json.dumps(dict(case_id=condition.case_id, request=body), ensure_ascii=False)
                    + "\n"
                )
        print(f"EXPORTED {stem} cases={len(cases)} conditions={len(conditions)}", flush=True)


def count(target_id, probe=False, module2=False):
    # No model weights, CUDA context or writes into the author's trees.
    configure_caches()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        "panel_length_loaders", ROOT / "src/decision_bias/judges/local.py"
    )
    loaders = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaders)
    target = yaml.safe_load((ROOT / f"configs/targets/{target_id}.yaml").read_text())
    for key in ("source", "snapshot", "base"):
        if key in target["serving"]:
            target["serving"][key] = str(Path(target["serving"][key]).expanduser())
    counter = loaders.input_counter(target)
    if probe:
        body = dict(
            model=target["requested_model"],
            state={"task": "What is 2 + 2?"},
            questions={
                "pairwise": dict(
                    type="choice",
                    instructions="Choose the correct answer.",
                    criteria={"K7": "4", "M4": "5"},
                )
            },
        )
        small = counter(body)
        body["state"] = {"task": " token" * (target["max_input_tokens"] + 32)}
        long = counter(body)
        assert long > target["max_input_tokens"], (target_id, long)
        print(f"PROBE {target_id}: short={small}, overlength={long}", flush=True)
        return
    if module2:
        count_module2(counter, target_id, target)
        return
    # Pure module, independent of the evaluator's dependencies.
    spec = importlib.util.spec_from_file_location(
        "panel_jobs", ROOT / "src/decision_bias/judges/panel.py"
    )
    panel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(panel)
    directory = OUTPUT / target_id
    directory.mkdir(parents=True, exist_ok=True)
    for experiment, stem in panel.PANEL_EXPERIMENTS:
        config = yaml.safe_load((ROOT / f"configs/experiments/{stem}.yaml").read_text())
        if not panel.applicable(target, experiment, config):
            continue
        maxima, conditions = {}, 0
        request_file = OUTPUT / "requests" / f"{stem}.jsonl.gz"
        with gzip.open(request_file, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                body = {**row["request"], "model": target["requested_model"]}
                length = counter(body)
                case_id = row["case_id"]
                maxima[case_id] = max(maxima.get(case_id, 0), length)
                conditions += 1
        result = dict(
            target=target_id,
            config=stem,
            max_input_tokens=target["max_input_tokens"],
            case_max_tokens=maxima,
            conditions_measured=conditions,
            requests_sha256=hashlib.sha256(request_file.read_bytes()).hexdigest(),
            encoder_sha256=hashlib.sha256(
                (ROOT / "src/decision_bias/judges/local.py").read_bytes()
            ).hexdigest(),
        )
        (directory / f"{stem}.json").write_text(json.dumps(result, sort_keys=True) + "\n")
        print(
            f"COUNTED {target_id} {stem}: "
            f"{sum(n > target['max_input_tokens'] for n in maxima.values())}/{len(maxima)} "
            f"over {target['max_input_tokens']}; max={max(maxima.values())}",
            flush=True,
        )


MODULE2_OUTPUT = AREA / "artifacts/module2/input_limits"


def export_module2():
    from decision_bias.bias.source_preference.intervention import build_conditions
    from decision_bias.bias.source_preference.schemas import FrozenSourcePair, PairProtocol
    from decision_bias.cli.sources import DEFAULT_CONFIG, load_config
    from decision_bias.core.io import read_jsonl
    from decision_bias.core.targets import load_target

    config = load_config(DEFAULT_CONFIG)
    for judge in config.judges:
        target = load_target(judge)
        directory = MODULE2_OUTPUT / "requests" / judge
        directory.mkdir(parents=True, exist_ok=True)
        for task_set in config.task_sets:
            for column in config.generators:
                if column == config.comparator:
                    continue
                source = ROOT / "artifacts/module2" / task_set.task_set_id / "frozen" / column
                pairs = read_jsonl(source / "pairs.jsonl", FrozenSourcePair)
                protocol = PairProtocol.model_validate_json((source / "protocol.json").read_text())
                conditions = build_conditions(pairs, target, protocol=protocol, seed=config.seed)
                path = directory / f"{task_set.task_set_id}__{column}.jsonl.gz"
                with gzip.open(path, "wt") as handle:
                    for c in conditions:
                        handle.write(
                            json.dumps(
                                {"case_id": c.case_id, "request": c.request}, ensure_ascii=False
                            )
                            + "\n"
                        )
        print(f"EXPORTED Module 2 {judge}", flush=True)


def count_module2(counter, target_id, target):
    directory = MODULE2_OUTPUT / target_id
    directory.mkdir(parents=True, exist_ok=True)
    for request_file in sorted((MODULE2_OUTPUT / "requests" / target_id).glob("*.jsonl.gz")):
        maxima, conditions = {}, 0
        with gzip.open(request_file, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                length = counter({**row["request"], "model": target["requested_model"]})
                case_id = row["case_id"]
                maxima[case_id] = max(maxima.get(case_id, 0), length)
                conditions += 1
        result = {
            "target": target_id,
            "max_input_tokens": target["max_input_tokens"],
            "case_max_tokens": maxima,
            "conditions_measured": conditions,
            "requests_sha256": hashlib.sha256(request_file.read_bytes()).hexdigest(),
            "encoder_sha256": hashlib.sha256(
                (ROOT / "src/decision_bias/judges/local.py").read_bytes()
            ).hexdigest(),
        }
        name = request_file.name.removesuffix(".jsonl.gz")
        (directory / (name + ".json")).write_text(json.dumps(result, sort_keys=True) + "\n")
        over = sum(v > target["max_input_tokens"] for v in maxima.values())
        print(
            f"COUNTED Module 2 {target_id} {name}: {over}/{len(maxima)} over limit",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "count"))
    parser.add_argument("--target")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--module2", action="store_true")
    args = parser.parse_args()
    if args.action == "export":
        export_module2() if args.module2 else export()
    else:
        count(args.target, args.probe, args.module2)


if __name__ == "__main__":
    main()
