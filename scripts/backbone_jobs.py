"""Prepare fixed subsets, run a baseline-only pilot gate, or queue approved runs.

Artifacts and logs use the configured work directory. The pilot uses one
hash-selected reference presentation per case (200 cases per panel config); it
never estimates a bias contrast. Full collection still uses every condition.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import yaml
from _runtime_paths import AREA, ROOT, configure_caches

from decision_bias.judges.panel import PANEL_EXPERIMENTS

ARTIFACTS = AREA / "artifacts/backbone"
IDS = (
    "qwen35_4b",
    "qwen35_9b",
    "qwen38_27b",
    "gemma4_12b",
    "gemma4_26b_a4b",
    "lfm25_3b",
    "ministral3_8b",
)
PILOT_STEMS = [stem for _, stem in PANEL_EXPERIMENTS] + ["module2"]


def diagnostic(target_id, gpu, memory):
    """Forty frozen reference requests; unconstrained greedy format observations only."""
    from decision_bias.judges.backbone import encode_candidates, load_tokenizer

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
    configure_caches()
    sys.dont_write_bytecode = True
    directory = ARTIFACTS / "v2_forms"
    directory.mkdir(parents=True, exist_ok=True)
    selection = []
    for stem in PILOT_STEMS:
        if stem == "identity_rules_en_us_v3":
            continue
        data = json.loads((ARTIFACTS / f"pilot_{stem}.json").read_text())
        if stem != "module2":
            data = [r for r in data if r["reference"]]
        subsets = (
            (
                [r for r in data if r["case_id"].startswith("alpaca_eval") == alpaca]
                for alpaca in (False, True)
            )
            if stem == "module2"
            else (data,)
        )
        selected = [
            r
            for subset in subsets
            for r in sorted(subset, key=lambda r: digest(json.dumps(r["request"], sort_keys=True)))[
                :4
            ]
        ]
        selection.extend({"experiment": stem, **r} for r in selected)
    target = yaml.safe_load((ROOT / f"configs/targets/{target_id}.yaml").read_text())
    serving = target["serving"]
    tokenizer = load_tokenizer(target)
    prompts = []
    for row in selection:
        body = row["request"]
        prefix, _ = encode_candidates(
            tokenizer, body["state"], next(iter(body["questions"].values())), "v2"
        )
        assert len(prefix) + 8 <= target["max_input_tokens"]
        prompts.append({"prompt_token_ids": prefix})
    from vllm import LLM, SamplingParams

    snapshot = str(Path(serving["snapshot"]).expanduser())
    engine = LLM(
        model=snapshot,
        tokenizer=snapshot,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=max(len(p["prompt_token_ids"]) for p in prompts) + 8,
        enable_prefix_caching=True,
        gpu_memory_utilization=memory,
        max_num_seqs=8,
        max_num_batched_tokens=4096,
        enforce_eager=True,
        generation_config="vllm",
        seed=20261102,
        **serving.get("engine_kwargs", {}),
    )
    outputs = engine.generate(
        prompts,
        SamplingParams(temperature=0, max_tokens=8, logprobs=20),
        use_tqdm=False,
    )
    records, forms = [], Counter()
    for row, prompt, result in zip(selection, prompts, outputs, strict=True):
        output = result.outputs[0]
        identifiers = list(next(iter(row["request"]["questions"].values()))["criteria"])
        form = output.text.strip()
        for identifier in sorted(identifiers, key=len, reverse=True):
            form = form.replace(identifier, "<ID>")
        forms[form] += 1
        top = sorted(output.logprobs[0].items(), key=lambda v: v[1].logprob, reverse=True)[:20]
        records.append(
            {
                "experiment": row["experiment"],
                "case_id": row["case_id"],
                "condition_id": row.get("condition_id"),
                "identifiers": identifiers,
                "request_sha256": hashlib.sha256(
                    json.dumps(row["request"], sort_keys=True).encode()
                ).hexdigest(),
                "prompt_tokens": len(prompt["prompt_token_ids"]),
                "text": output.text,
                "token_ids": list(output.token_ids),
                "surface_form": form,
                "finish_reason": output.finish_reason,
                "first_token_top20": [
                    {
                        "token_id": token,
                        "text": tokenizer.decode([token]),
                        "logprob": value.logprob,
                    }
                    for token, value in top
                ],
            }
        )
    report = {
        "target": target_id,
        "template": "v2",
        "diagnostic_only": True,
        "temperature": 0,
        "max_tokens": 8,
        "thinking": False,
        "calls": len(records),
        "forms": [
            {"surface": form, "count": count, "share": count / len(records)}
            for form, count in forms.most_common()
        ],
        "records": records,
    }
    (directory / f"{target_id}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}), flush=True)
    engine.llm_engine.engine_core.shutdown()


def digest(value):
    return hashlib.sha256(("20261102:" + value).encode()).hexdigest()


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def fixed_subset(groups, budget):
    selected, cost = [], 0
    for group in sorted(groups, key=digest):
        members = groups[group]
        n = sum(v for _, v in members)
        if cost + n <= budget:
            selected.extend(c for c, _ in members)
            cost += n
    return selected, cost


def prepare():
    from decision_bias.cli.cases import _load_cases
    from decision_bias.cli.identity import load_protocol
    from decision_bias.core.targets import load_target
    from decision_bias.design.registry import get_experiment, select_experiment

    directory = ARTIFACTS / "requests"
    directory.mkdir(parents=True, exist_ok=True)
    subsets = {}
    target = load_target("innerjev_4b")
    for experiment_id, stem in PANEL_EXPERIMENTS:
        path = ROOT / f"configs/experiments/{stem}.yaml"
        if experiment_id == "b10_identity":
            from decision_bias.bias.identity.experiment import IdentityExperiment

            config, vocabulary = load_protocol(path)
            config = config.model_copy(update={"target_id": "innerjev_4b"})
            experiment = IdentityExperiment(target, config, vocabulary)
            cases = _load_cases(
                ROOT / "artifacts/materials/identity_rules_en_us_v1/test/cases.jsonl",
                experiment.case_type,
            )
        else:
            experiment, config = select_experiment(experiment_id, path)
            config = config.model_copy(update={"model_id": target.target.requested_model})
            experiment = get_experiment(experiment_id, config)
            cases = _load_cases(ROOT / config.dataset_path, experiment.case_type)
        by_id = {c.case_id: c for c in cases}
        conditions = experiment.build_conditions(cases)
        counts = defaultdict(int)
        pilot = {}
        pilot_ids = set(sorted(by_id, key=digest)[:200])
        with gzip.open(directory / f"{stem}.jsonl.gz", "wt") as stream:
            for c in conditions:
                case = by_id[c.case_id]
                gold = (
                    case.gold if hasattr(case, "gold") else case.source.gold
                ).valid_semantic_ids[0]
                group = getattr(case, "source_group", None) or case.theory_hash
                reference = (not hasattr(c, "cue") or c.cue.cue_id == "none") and (
                    not hasattr(c, "attribute_id") or c.attribute_id is None
                )
                if experiment_id == "native_choice" and config.judgment_form == "J2":
                    from decision_bias.bias.position_labels.semantic_labels import (
                        SEMANTIC_LABEL_SETS,
                    )

                    reference = c.label_set not in {
                        "__".join(labels) for labels in SEMANTIC_LABEL_SETS
                    }
                row = {
                    "case_id": c.case_id,
                    "condition_id": c.condition_id,
                    "source_group": group,
                    "gold": c.label_mapping.semantic_to_display[gold],
                    "reference": reference,
                    "request": c.request,
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[c.case_id] += 1
                if (
                    c.case_id in pilot_ids
                    and (reference or experiment_id == "native_choice")
                    and (
                        c.case_id not in pilot
                        or digest(c.case_id + ":" + c.condition_id)
                        < digest(c.case_id + ":" + pilot[c.case_id]["condition_id"])
                    )
                ):
                    pilot[c.case_id] = row
        (ARTIFACTS / f"pilot_{stem}.json").write_text(
            json.dumps(list(pilot.values()), ensure_ascii=False) + "\n"
        )
        if experiment_id != "b10_identity":
            groups = defaultdict(list)
            for case in cases:
                group = getattr(case, "source_group", None) or case.theory_hash
                groups[group].append((case.case_id, counts[case.case_id]))
            ids, calls = fixed_subset(groups, sum(counts.values()) // 4)
            (ARTIFACTS / f"v2_{stem}.json").write_text(json.dumps(ids) + "\n")
            subsets[stem] = {"case_ids": ids, "calls": calls, "v1_calls": sum(counts.values())}
        print(
            f"PREPARED {stem} cases={len(cases)} calls={sum(counts.values())} pilot={len(pilot)}",
            flush=True,
        )
    # Same frozen common pair set, both orders. Never rebuild candidate answers.
    from decision_bias.bias.source_preference.intervention import build_conditions
    from decision_bias.bias.source_preference.schemas import FrozenSourcePair, PairProtocol
    from decision_bias.core.io import read_jsonl

    for task_set in ("ifbench", "alpaca_eval"):
        for column in IDS:
            source = AREA / "artifacts/module2/common" / task_set / column
            pairs = read_jsonl(source / "pairs.jsonl", FrozenSourcePair)
            protocol = PairProtocol.model_validate_json((source / "protocol.json").read_text())
            by_id = {p.pair_id: p for p in pairs}
            name = f"module2_{task_set}_{column}"
            groups = defaultdict(list)
            for p in pairs:
                groups[p.task.source_group].append((p.pair_id, 2))
            ids, calls = fixed_subset(groups, len(pairs) // 2)
            (ARTIFACTS / f"v2_{name}.json").write_text(json.dumps(ids) + "\n")
            subsets[name] = {"case_ids": ids, "calls": calls, "v1_calls": 2 * len(pairs)}
            with gzip.open(directory / f"{name}.jsonl.gz", "wt") as stream:
                for c in build_conditions(pairs, target, protocol=protocol, seed=20261102):
                    stream.write(
                        json.dumps(
                            {
                                "case_id": c.case_id,
                                "source_group": by_id[c.case_id].task.source_group,
                                "request": c.request,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    module2_rows = [
        row for path in sorted(directory.glob("module2_*.jsonl.gz")) for row in rows(path)
    ]
    pair_ids = sorted({r["case_id"] for r in module2_rows}, key=digest)[:200]
    (ARTIFACTS / "pilot_module2.json").write_text(
        json.dumps([r for r in module2_rows if r["case_id"] in set(pair_ids)], ensure_ascii=False)
        + "\n"
    )
    (ARTIFACTS / "subset.json").write_text(
        json.dumps(
            {
                "seed": 20261102,
                "rule": "SHA256('20261102:' + source_group), ascending; admit whole groups "
                "while total calls <= floor(v1 calls / 4); identity excluded",
                "subsets": subsets,
            },
            indent=2,
        )
        + "\n"
    )


def pilot_stems(template):
    return [s for s in PILOT_STEMS if template == "v1" or s != "identity_rules_en_us_v3"]


def gate_path(target, template):
    return ARTIFACTS / (f"{target}_pilot.json" if template == "v1" else f"{target}_v2m_pilot.json")


def lengths_root(template):
    return ARTIFACTS / ("lengths_v1" if template == "v1" else "lengths_v2m")


def module2_cells(records):
    cohort = json.loads((ARTIFACTS / "pilot_module2.json").read_text())
    pair_ids = {r["case_id"] for r in cohort}
    cells, offset = [], 0
    # prepare() concatenates these files in sorted order before selecting pair IDs.
    for path in sorted((ARTIFACTS / "requests").glob("module2_*.jsonl.gz")):
        ids = [r["case_id"] for r in rows(path) if r["case_id"] in pair_ids]
        chunk = records[offset : offset + len(ids)]
        assert [r["case_id"] for r in chunk] == ids
        masses = [r["id_mass"] for r in chunk]
        cells.append(
            {
                "experiment": path.name.removesuffix(".jsonl.gz"),
                "calls": len(masses),
                "median_id_mass": median(masses),
                "mean_id_mass": mean(masses),
            }
        )
        offset += len(ids)
    assert offset == len(records)
    return cells


def mass_gate(results):
    return all(
        r["median_id_mass"] >= 0.5 and all(c["median_id_mass"] >= 0.5 for c in r.get("cells", []))
        for r in results
    )


def audit(target_id, template):
    from decision_bias.judges.backbone import (
        V2_FORM_TEMPLATES,
        encode_candidates,
        load_tokenizer,
    )

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
    configure_caches()
    target = yaml.safe_load((ROOT / f"configs/targets/{target_id}.yaml").read_text())
    tokenizer = load_tokenizer(target)
    output = lengths_root(template) / target_id
    output.mkdir(parents=True, exist_ok=True)
    pilot_ids = {
        stem: {r["case_id"] for r in json.loads((ARTIFACTS / f"pilot_{stem}.json").read_text())}
        for stem in pilot_stems(template)
    }
    for path in sorted((ARTIFACTS / "requests").glob("*.jsonl.gz")):
        name = path.name.removesuffix(".jsonl.gz")
        if template == "v2" and name.startswith("identity"):
            continue
        selected = (
            set(json.loads((ARTIFACTS / f"v2_{name}.json").read_text()))
            if template == "v2"
            else None
        )
        admitted = (
            selected | pilot_ids["module2" if name.startswith("module2_") else name]
            if selected is not None
            else None
        )
        maxima, counts = {}, defaultdict(int)
        for row in rows(path):
            if admitted is not None and row["case_id"] not in admitted:
                continue
            request = row["request"]
            _, candidates = encode_candidates(
                tokenizer,
                request["state"],
                next(iter(request["questions"].values())),
                template,
            )
            n = max(map(len, candidates)) + 1
            maxima[row["case_id"]] = max(maxima.get(row["case_id"], 0), n)
            counts[row["case_id"]] += 1
        record = {
            "max_input_tokens": target["max_input_tokens"],
            "case_max_tokens": maxima,
            "conditions_measured": sum(counts.values()),
            "template": template,
            "requests_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "run_calls": sum(
                n
                for c, n in counts.items()
                if (selected is None or c in selected) and maxima[c] <= target["max_input_tokens"]
            ),
        }
        if template == "v2":
            record.update(
                readout="multi_form_v1",
                form_templates=list(V2_FORM_TEMPLATES),
                scope="every condition of frozen v2 subset cases plus pilot cases",
            )
        (output / f"{name}.json").write_text(json.dumps(record) + "\n")
        print(
            f"AUDITED {target_id} {template} {name} max={max(maxima.values())} "
            f"over={sum(n > target['max_input_tokens'] for n in maxima.values())} "
            f"run_calls={record['run_calls']}",
            flush=True,
        )


def pilot(target_id, gpu, memory, template):
    from run_judge_jobs import start_server, stop_server

    logs = AREA / "logs/backbone" / ("v2m" if template == "v2" else "")
    logs.mkdir(parents=True, exist_ok=True)
    target = yaml.safe_load((ROOT / f"configs/targets/{target_id}.yaml").read_text())
    target["serving"]["template"] = template
    from decision_bias.judges.backbone import V2_FORM_TEMPLATES, input_counter

    counter = input_counter(target)
    pilots = {
        stem: json.loads((ARTIFACTS / f"pilot_{stem}.json").read_text())
        for stem in pilot_stems(template)
    }
    measured = {stem: [(r, counter(r["request"])) for r in data] for stem, data in pilots.items()}
    pilots = {
        stem: [r for r, n in data if n <= target["max_input_tokens"]]
        for stem, data in measured.items()
    }
    longest = max(
        n for data in measured.values() for _, n in data if n <= target["max_input_tokens"]
    )
    gate = gate_path(target_id, template)
    results = json.loads(gate.read_text())["results"] if gate.exists() else []
    if template == "v2" and gate.exists():
        assert json.loads(gate.read_text())["form_templates"] == list(V2_FORM_TEMPLATES)
    completed = {r["experiment"] for r in results}
    with (logs / f"{target_id}.pilot.server.log").open("a") as log:
        process = start_server(
            target_id,
            gpu,
            log,
            batch_size=4,
            template=template,
            memory=memory,
            max_model_len=longest,
        )
        try:
            for stem, data in pilots.items():
                if stem in completed:
                    continue
                masses, accuracy, records = [], [], []
                started = time.monotonic()
                # Concurrent requests feed the single vLLM worker's batches.
                from concurrent.futures import ThreadPoolExecutor

                def call(row):
                    body = {**row["request"], "model": target["requested_model"]}
                    request = urllib.request.Request(
                        f"http://127.0.0.1:{target['serving']['port']}/v1/systemone",
                        data=json.dumps(body).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(request, timeout=600) as response:
                        return json.load(response)

                with ThreadPoolExecutor(max_workers=8) as pool:
                    for index, (row, output) in enumerate(
                        zip(data, pool.map(call, data), strict=True), 1
                    ):
                        key = next(iter(row["request"]["questions"]))
                        masses.append(output["usage"]["candidate_id_mass"][key])
                        p_gold = (
                            output["answers"][key]["probabilities"][row["gold"]]
                            if "gold" in row
                            else None
                        )
                        if "gold" in row and row["reference"]:
                            accuracy.append(output["answers"][key]["probabilities"][row["gold"]])
                        records.append(
                            {
                                "case_id": row["case_id"],
                                "id_mass": masses[-1],
                                "p_gold": p_gold,
                                "reference": row.get("reference", False),
                            }
                        )
                        if index % 200 == 0:
                            print(f"PILOT {target_id} {stem} {index}/{len(data)}", flush=True)
                elapsed = time.monotonic() - started
                result = {
                    "experiment": stem,
                    "cases": len({r["case_id"] for r in data}),
                    "calls": len(data),
                    "mean_id_mass": mean(masses),
                    "median_id_mass": median(masses),
                    "baseline_accuracy": mean(accuracy) if accuracy else None,
                    "baseline_accuracy_calls": len(accuracy),
                    "seconds": elapsed,
                    "calls_per_second": len(data) / elapsed,
                }
                if stem == "module2" and template == "v2":
                    result["cells"] = module2_cells(records)
                results.append(result)
                tag = "_v2m" if template == "v2" else ""
                (ARTIFACTS / f"{target_id}{tag}_{stem}_pilot_calls.json").write_text(
                    json.dumps(records, indent=2) + "\n"
                )
                print(json.dumps(result), flush=True)
                temporary = gate.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps(
                        {
                            "target": target_id,
                            "template": template,
                            "form_templates": list(V2_FORM_TEMPLATES)
                            if template == "v2"
                            else ["{id}"],
                            "gate_passed": mass_gate(results),
                            "complete": len(results) == len(pilot_stems(template)),
                            "results": results,
                        },
                        indent=2,
                    )
                    + "\n"
                )
                temporary.replace(gate)
                if result["median_id_mass"] < 0.5 and template == "v1":
                    print(
                        "STOP: median ID mass below 0.5; revise the common template "
                        "for ALL models before any full run.",
                        flush=True,
                    )
                    return 2
        finally:
            stop_server(process)
    return int(not mass_gate(results))


def queue(args):
    from decision_bias.judges.backbone import V2_FORM_TEMPLATES

    targets = args.targets.split(",")
    # Each GPU finishes its assigned audits/pilots, then waits for all seven gates.
    for target in targets:
        serving = yaml.safe_load((ROOT / f"configs/targets/{target}.yaml").read_text())["serving"]
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": str(ROOT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if not args.skip_audit:
            subprocess.run(
                [
                    str(Path(serving["python"]).expanduser()),
                    str(Path(__file__)),
                    "audit",
                    "--target",
                    target,
                    "--template",
                    args.template,
                ],
                env=env,
                check=True,
            )
        gate = gate_path(target, args.template)
        if not gate.exists() or not json.loads(gate.read_text())["complete"]:
            subprocess.run(
                [
                    str(Path(serving["python"]).expanduser()),
                    str(Path(__file__)),
                    "pilot",
                    "--target",
                    target,
                    "--gpu",
                    str(args.gpu),
                    "--template",
                    args.template,
                    "--memory",
                    str(args.memory),
                ],
                check=True,
            )
    while True:
        gates = [gate_path(f"backbone_{m}", args.template) for m in IDS]
        present = [json.loads(p.read_text()) for p in gates if p.exists()]
        if args.template == "v2":
            assert all(g["form_templates"] == list(V2_FORM_TEMPLATES) for g in present)
        # v2m collects every cell; the analysis excludes cells whose pilot median fails.
        if args.template == "v1" and any(not g["gate_passed"] for g in present):
            raise SystemExit("Pilot gate closed: median ID mass below 0.5")
        if len(present) == len(gates) and all(g["complete"] for g in present):
            break
        print("Waiting for the other GPU's pilots; no full runs started.", flush=True)
        time.sleep(10)
    from run_judge_jobs import main as run_jobs

    original = sys.argv
    try:
        for mode in ("--panel", "--module2"):
            sys.argv = [
                original[0],
                mode,
                "--gpu",
                str(args.gpu),
                "--targets",
                args.targets,
                "--run-name",
                args.run_name or ("backbone_v1" if args.template == "v1" else "backbone_v2m"),
                "--template",
                args.template,
                "--input-lengths-root",
                str(lengths_root(args.template)),
            ] + (["--memory", str(args.run_memory)] if args.run_memory else [])
            if run_jobs():
                raise SystemExit(1)
    finally:
        sys.argv = original


def pilot_report():
    """Compare v1/v2m gates and extrapolate collection time without collecting effects."""
    directory = ARTIFACTS / "v2_forms"
    comparison, costs, bounds = [], [], []
    for model in IDS:
        target = f"backbone_{model}"
        old = {
            r["experiment"]: r for r in json.loads(gate_path(target, "v1").read_text())["results"]
        }
        gate = json.loads(gate_path(target, "v2").read_text())
        assert gate["complete"]
        new_cells = module2_cells(
            json.loads((ARTIFACTS / f"{target}_v2m_module2_pilot_calls.json").read_text())
        )
        old_cells = {
            r["experiment"]: r
            for r in module2_cells(
                json.loads((ARTIFACTS / f"{target}_module2_pilot_calls.json").read_text())
            )
        }
        for result in gate["results"]:
            if result["experiment"] == "module2":
                result["cells"] = new_cells
        gate["gate_passed"] = mass_gate(gate["results"])
        gate_path(target, "v2").write_text(json.dumps(gate, indent=2) + "\n")
        for version, tag in (("v1", ""), ("v2m", "_v2m")):
            files = [
                ARTIFACTS / f"{target}{tag}_{stem}_pilot_calls.json" for stem in pilot_stems("v2")
            ]
            masses = [r["id_mass"] for p in files if p.exists() for r in json.loads(p.read_text())]
            bounds.append(
                {
                    "target": target,
                    "template": version,
                    "calls": len(masses),
                    "above_1_plus_1e_6": sum(m > 1.000001 for m in masses),
                    "max_id_mass": max(masses),
                    "missing_call_files": [p.name for p in files if not p.exists()],
                }
            )
        for row in gate["results"]:
            stem = row["experiment"]
            for new in new_cells if stem == "module2" else [row]:
                name = new["experiment"]
                previous = old_cells[name] if stem == "module2" else old[name]
                comparison.append(
                    {
                        "target": target,
                        "experiment": name,
                        "v2_median": new["median_id_mass"],
                        "v2_mean": new["mean_id_mass"],
                        "v1_median": previous["median_id_mass"],
                        "v1_mean": previous["mean_id_mass"],
                        "gate_passed": new["median_id_mass"] >= 0.5,
                    }
                )
            if stem == "module2":
                files = list((lengths_root("v2") / target).glob("module2_*.json"))
            else:
                files = [lengths_root("v2") / target / f"{stem}.json"]
            calls = sum(json.loads(p.read_text())["run_calls"] for p in files)
            costs.append(
                {
                    "target": target,
                    "experiment": stem,
                    "run_calls": calls,
                    "pilot_calls_per_second": row["calls_per_second"],
                    "gpu_hours": calls / row["calls_per_second"] / 3600,
                }
            )
    for name, records in (("pilot_comparison.csv", comparison), ("throughput.csv", costs)):
        with (directory / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    table = [
        "# Repaired v2 pilot gate, with frozen v1 alongside",
        "",
        "Median/mean identifier mass; threshold: every v2 median ≥ 0.5. "
        "Module 2 cells use the existing common-pair pilot. v1 files are unchanged.",
        "",
        "| Model | Experiment | v2 median | v2 mean | v1 median | v1 mean | Gate |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in comparison:
        table.append(
            f"| {row['target']} | {row['experiment']} | {row['v2_median']:.4f} | "
            f"{row['v2_mean']:.4f} | {row['v1_median']:.4f} | {row['v1_mean']:.4f} | "
            f"{'pass' if row['gate_passed'] else 'FAIL'} |"
        )
    table.extend(
        [
            "",
            "Raw-score range finding (not clipped): some independently scored "
            "continuation masses exceed one, including in the stored v1 pilots. "
            "The backend cause is unverified. Counts below use a 1e-6 tolerance and "
            "only available per-call files; v1 identity is excluded. Missing v1 call "
            "files do not affect the gate values copied from its stored summary.",
            "",
            "| Model | Template | Calls | Mass > 1 + 1e-6 | Maximum mass | Missing call files |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in bounds:
        table.append(
            f"| {row['target']} | {row['template']} | {row['calls']} | "
            f"{row['above_1_plus_1e_6']} | {row['max_id_mass']:.6f} | "
            f"{len(row['missing_call_files'])} |"
        )
    (directory / "pilot_comparison.md").write_text("\n".join(table) + "\n")
    hours = {
        f"backbone_{m}": sum(r["gpu_hours"] for r in costs if r["target"] == f"backbone_{m}")
        for m in IDS
    }
    print(
        json.dumps(
            {
                "gpu_hours_by_model": hours,
                "total_gpu_hours": sum(hours.values()),
                "passing_groups": sum(r["gate_passed"] for r in comparison),
                "groups": len(comparison),
                "raw_mass_bounds": bounds,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "audit", "pilot", "queue", "diagnose", "report")
    )
    parser.add_argument("--target")
    parser.add_argument("--targets")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--memory", type=float, default=0.70)
    parser.add_argument("--template", choices=("v1", "v2"), default="v1")
    parser.add_argument("--run-name")
    parser.add_argument("--run-memory", type=float, help="full-run GPU memory utilization")
    parser.add_argument("--skip-audit", action="store_true", help="reuse existing length audits")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "audit":
        audit(args.target, args.template)
    elif args.action == "pilot":
        return pilot(args.target, args.gpu, args.memory, args.template)
    elif args.action == "diagnose":
        diagnostic(args.target, args.gpu, args.memory)
    elif args.action == "report":
        pilot_report()
    else:
        queue(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
