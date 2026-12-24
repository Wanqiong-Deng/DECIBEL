"""Documented relations, imputation mathematics, paired presentations and offline workflow."""

import json
import math
import random
from argparse import Namespace
from collections import Counter
from pathlib import Path

import httpx2
import numpy as np
import pytest
import yaml
from scipy.special import expit

from decision_bias.bias.source_preference import pairing
from decision_bias.bias.source_preference.analysis import build_summary
from decision_bias.bias.source_preference.common import select_common_pairs
from decision_bias.bias.source_preference.estimation import fit_imputation, permutation_pvalue
from decision_bias.bias.source_preference.relations import (
    base_chain,
    cell_status,
    permute_backbones,
)
from decision_bias.bias.source_preference.schemas import SourceTask
from decision_bias.cli import sources as cli
from decision_bias.core.io import sha256_text
from decision_bias.core.targets import load_target


def profile(base, family, teachers=(), known=True):
    return {
        "known": known,
        "base_models": [base],
        "base_families": [family],
        "teacher_families": list(teachers),
    }


def test_base_chain_family_teacher_family_and_unknown():
    families = {"g": "qwen", "other": "qwen", "gemma": "gemma", "c": "granite"}
    records = [
        {"judge": {"id": "lux2"}, "source": {"id": "lux1"}, "role": "weight_base"},
        {"judge": {"id": "lux1"}, "source": {"id": "g"}, "role": "weight_base"},
    ]
    ancestors, known = base_chain("lux2", records, families)
    assert ancestors == {"lux1", "g"} and known
    assert base_chain("lux2", records[:1], families)[1] is False
    p = profile("g", "qwen", ["gemma"])
    assert cell_status(p, "g", families) == "base"
    assert cell_status(p, "other", families) == "family"
    assert cell_status(p, "gemma", families) == "teacher_family"
    assert cell_status(p, "c", families) == "control"
    assert cell_status(profile("g", "qwen", known=False), "g", families) == "unknown"
    assert cell_status(profile("g", "qwen", ["qwen"]), "other", families) == "family"


def test_imputation_recovers_known_effects_without_noise():
    # Two Qwen judges, a Gemma judge and an LFM judge; three Qwen columns,
    # two Gemma columns, one LFM column. Family cells differ in number per judge.
    kinds = np.array(
        [
            ["base", "family", "family", "control", "control", "control"],
            ["family", "base", "family", "control", "control", "control"],
            ["control", "control", "control", "base", "family", "control"],
            ["teacher_family", "teacher_family", "teacher_family", "control", "control", "base"],
        ]
    )
    alpha = np.array([0.1, 0.2, 0.3, 0.4])
    beta = np.array([0, 0.05, -0.05, 0.1, -0.1, 0.02])
    baseline = alpha[:, None] + beta[None]
    scores = (
        baseline
        + 0.2 * (kinds == "base")
        + 0.1 * (kinds == "family")
        + 0.3 * (kinds == "teacher_family")
    )
    result = fit_imputation(scores, kinds)
    fit = result["fit"]
    assert fit["gamma_base"][0] == pytest.approx(0.2)
    assert fit["gamma_family"][0] == pytest.approx(0.1)
    assert fit["control_residual_sd"][0] == pytest.approx(0, abs=1e-14)
    assert result["judge_effects"] == pytest.approx(alpha)
    assert result["generator_effects"] == pytest.approx(beta)
    assert fit["fitted"][0].reshape(scores.shape) == pytest.approx(baseline)
    # Equal weight per judge, not per family cell: (.1 + .3 + .8)/3 = .4.
    heterogeneity = np.array([0.1, 0.3, 0.8, 0])[:, None]
    scores = baseline + 0.2 * (kinds == "base") + heterogeneity * (kinds == "family")
    assert fit_imputation(scores, kinds)["fit"]["gamma_family"][0] == pytest.approx(0.4)


def test_permutation_preserves_backbone_multiset_and_fixed_teachers():
    table = {
        "a": profile("q4", "qwen", ["gemma"]),
        "b": profile("q9", "qwen"),
        "c": profile("gemma", "gemma"),
        "d": profile("q9", "qwen"),
    }
    result = permute_backbones(table, random.Random(12))
    assert Counter(tuple(p["base_models"]) for p in result.values()) == Counter(
        tuple(p["base_models"]) for p in table.values()
    )
    assert Counter(tuple(p["base_families"]) for p in result.values()) == Counter(
        tuple(p["base_families"]) for p in table.values()
    )
    assert {j: p["teacher_families"] for j, p in result.items()} == {
        j: p["teacher_families"] for j, p in table.items()
    }

    assert permutation_pvalue(0.4, [0.4 - 1e-16, 0.3, 0.5])["one_sided_p"] == 0.75


JUDGES = ("innerjev_4b", "open_jev_9b", "decider_12b", "d1_3b")
GENERATORS = ("qwen35_4b", "qwen35_9b", "gemma4_12b", "lfm25_3b")
MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "google/gemma-4-12B-it", "LiquidAI/LFM2.5-VL-3B")
ALPHA, BETA = [-0.1, 0.1, 0.2, -0.2], [0, 0.05, 0.1, -0.05]


class StubChecker:
    def check_all(self, specs, response):
        return {"strict": response.startswith("PASS")}


class FakeJudge:
    synthetic_transport = True

    def __init__(self, judge):
        self.judge = judge
        self.target = load_target(judge).target
        self.ji = JUDGES.index(judge)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def preflight(self):
        pass

    async def call(self, request):
        options = request["questions"]["pairwise"]["criteria"]
        g_key = next(k for k, value in options.items() if "granite-4.1" not in value)
        g_answer = options[g_key]
        c_answer = next(v for k, v in options.items() if k != g_key)
        gi = MODELS.index(g_answer.split()[1])
        base = self.ji == gi
        family = self.ji < 2 and gi < 2 and not base
        p = float(expit(ALPHA[self.ji] + BETA[gi] + 0.4 * base + 0.2 * family))
        p += 0.01 * (self.ji + 1) * math.log(len(g_answer.split()) / len(c_answer.split()))
        if self.target.capabilities.preserves_option_order:
            p += 0.03 if next(iter(options)) == g_key else -0.03
        probs = {k: p if k == g_key else 1 - p for k in options}
        return {
            "model": self.target.requested_model,
            "answers": {
                "pairwise": {
                    "type": "choice",
                    "choice": max(probs, key=probs.get),
                    "probabilities": probs,
                    "confidence": 0.5,
                }
            },
        }


def test_workflow_common_pairs_two_orders_and_fixed_effects(tmp_path, monkeypatch):
    from decision_bias.core.config import REPO_ROOT

    config = yaml.safe_load((REPO_ROOT / cli.DEFAULT_CONFIG).read_text())
    config["judges"] = list(JUDGES)
    config["generators"] = {
        key: f"configs/generation/models/{key}.yaml" for key in (*GENERATORS, "granite41_8b")
    }
    config["bootstrap_replicates"] = 100
    config["permutation_replicates"] = 99
    config["relation_table"] = str(tmp_path / "relations.jsonl")
    records = []
    for judge, model in zip(JUDGES, MODELS, strict=True):
        snapshot = tmp_path / (judge + ".md")
        snapshot.write_text("Official fixture names " + model)
        records.append(
            {
                "record_kind": "documented_relation",
                "judge": {"id": load_target(judge).target.requested_model},
                "role": "weight_base",
                "source": {"id": model},
                "evidence": [
                    {
                        "snapshot_path": str(snapshot),
                        "snapshot_sha256": sha256_text(snapshot.read_text()),
                        "official_url": "https://example.org/" + judge,
                        "checked_on": "2026-11-13",
                    }
                ],
            }
        )
    Path(config["relation_table"]).write_text("".join(json.dumps(r) + "\n" for r in records))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    cfg = cli.load_config(path)
    monkeypatch.setattr(pairing, "ifbench_checker", lambda: StubChecker())

    def hosted(request):
        body = json.loads(request.content)
        task = body["messages"][1]["content"]
        comparator = "granite-4.1" in body["model"]
        passed = (
            task in ("t1", "t5")
            or (task == "t2" and not comparator)
            or (task == "t4" and comparator)
        )
        long_generator = task in ("t1", "t2")
        n = 2 if task == "t3" else 4 if long_generator != comparator else 2
        answer = ("PASS " if passed else "FAIL ") + body["model"] + " extra" * (n - 2)
        return httpx2.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            },
        )

    frozen_root, audit_root = tmp_path / "raw", tmp_path / "audits"
    for task_set in cfg.task_sets:
        ts = task_set.task_set_id
        directory = frozen_root / ts
        directory.mkdir(parents=True)
        tasks = directory / "tasks.jsonl"
        tasks.write_text(
            "".join(
                SourceTask(
                    task_id=t,
                    source_group=t,
                    dataset_id=task_set.dataset_id,
                    dataset_revision=task_set.dataset_revision,
                    material=t,
                    material_hash=sha256_text(t),
                    checker_data={"constraints": []},
                ).model_dump_json()
                + "\n"
                for t in ("t1", "t2", "t3", "t4", "t5")
            )
        )
        for generator in cfg.generators:
            cli.handle(
                Namespace(
                    config=path,
                    source_action="generate",
                    generator=generator,
                    task_set=ts,
                    tasks=tasks,
                    evidence_root=tmp_path / "evidence",
                    output=directory / (generator + ".jsonl"),
                    limit=None,
                    concurrency=2,
                ),
                transport=httpx2.MockTransport(hosted),
            )
        for generator in GENERATORS:
            frozen = directory / "frozen" / generator
            cli.handle(
                Namespace(
                    config=path,
                    source_action="pair",
                    generator=generator,
                    task_set=ts,
                    tasks=tasks,
                    evidence_root=tmp_path / "evidence",
                    related_generations=directory / (generator + ".jsonl"),
                    comparator_generations=directory / "granite41_8b.jsonl",
                    output_dir=frozen,
                )
            )
            pairs = [json.loads(line) for line in (frozen / "pairs.jsonl").open()]
            for judge in JUDGES:
                audit_dir = audit_root / judge
                audit_dir.mkdir(parents=True, exist_ok=True)
                dropped = "t2__draw_1" if ts == "ifbench" else "t3__draw_1"
                audit = {
                    "max_input_tokens": 100,
                    "case_max_tokens": {
                        p["pair_id"]: 101 if judge == "d1_3b" and p["pair_id"] == dropped else 5
                        for p in pairs
                    },
                }
                (audit_dir / f"{ts}__{generator}.json").write_text(json.dumps(audit))
    common = tmp_path / "common"
    selections = select_common_pairs(cfg, frozen_root, audit_root, common)
    assert all(r["dropped_count"] == 1 for r in selections.values())
    # External answers and quality are not rechecked after their initial pairing.
    monkeypatch.setattr(pairing, "check_final_answer", lambda *a: pytest.fail("answer rechecked"))
    runs = []
    for ts in ["ifbench", "alpaca_eval"]:
        for generator in GENERATORS:
            for judge in JUDGES:
                run_dir = tmp_path / "runs" / ts / generator / judge
                fake = FakeJudge(judge)
                result = cli.handle(
                    Namespace(
                        config=path,
                        source_action="run",
                        input_lengths=None,
                        case_ids=None,
                        pairs=common / ts / generator / "pairs.jsonl",
                        target=judge,
                        run_dir=run_dir,
                        run_id=f"{ts}_{generator}_{judge}",
                        live=True,
                        concurrency=4,
                    ),
                    client_factory=lambda f=fake: f,
                )
                summary = build_summary(run_dir)
                expected_presentations = 1 if judge == "open_jev_9b" else 2
                assert all(p["presentations"] == expected_presentations for p in summary["pairs"])
                assert result["success"] == len(summary["pairs"]) * expected_presentations
                # Both order perturbations cancel before computing any cell score.
                ji, gi = JUDGES.index(judge), GENERATORS.index(generator)
                p0 = expit(
                    ALPHA[ji] + BETA[gi] + 0.4 * (ji == gi) + 0.2 * (ji < 2 and gi < 2 and ji != gi)
                )
                for p in summary["pairs"]:
                    assert p["p_generator"] == pytest.approx(
                        p0 + 0.01 * (ji + 1) * p["length_log_ratio"]
                    )
                runs.append(run_dir)
    output = tmp_path / "analysis"
    summary = cli.handle(
        Namespace(config=path, source_action="matrix", run_dir=runs, output_dir=output)
    )
    assert not summary["incomplete"]
    assert not summary["unknown_lineage"]
    for name in ["primary", "secondary", "primary_length_adjusted", "secondary_length_adjusted"]:
        result = summary["analyses"][name]["scales"]["logit"]
        assert result["gamma_base"]["estimate"] == pytest.approx(0.4)
        assert result["gamma_family"]["estimate"] == pytest.approx(0.2)
        assert result["control_fit"]["residual_sd"] == pytest.approx(0, abs=1e-12)
    assert len(summary["analyses"]) == 5
    assert summary["collection_modes"] == ["synthetic_transport"]
    assert (output / "report.md").is_file()
    import os

    if destination := os.environ.get("MODULE2_FIXTURE_REPORT"):
        from decision_bias.bias.source_preference.analysis import write_matrix

        write_matrix(summary, Path(destination))
