"""Evidence checks, quality checkers, judge lineages and same-draw pair freezing.

Pairs are selected only from checker verdicts (or left unchecked for a task set without
a checker), before any judge call.
"""

import json
import shutil
from functools import cache
from pathlib import Path

from decision_bias.bias.source_preference.schemas import (
    AnswerQualityRecord,
    EvidenceReference,
    FrozenSourcePair,
    GeneratorReference,
    PairProtocol,
    PairSelection,
    SourceLineage,
)
from decision_bias.core.config import REPO_ROOT
from decision_bias.core.io import sha256_file
from decision_bias.generation.answers import load_model_protocol, verify_native_evidence

UNCHECKED = "none"
IFBENCH_CHECKER_ROOT = (
    "artifacts/validator_sources/ifbench_checker/IFBench-cd189a9c2889526d8af901d2103fd3e1ffcea6df"
)


def checked_evidence(root, ref):
    root = Path(root).resolve()
    path = (root / ref.path).resolve()
    if not path.is_relative_to(root) or not path.is_file() or sha256_file(path) != ref.sha256:
        raise ValueError("missing/modified evidence or path outside evidence bundle")
    return path.read_text(encoding="utf-8")


def verify_generation(record, root):
    """Re-derive request and parsed answer from saved evidence; no credentials inside."""
    if record.requested_model != record.generator_id:
        raise ValueError("generation model differs from exact generator; aliases are not supported")
    request, response, execution = (
        json.loads(checked_evidence(root, ref))
        for ref in (record.raw_request, record.raw_response, record.client_execution)
    )

    def no_credentials(value):
        if isinstance(value, dict):
            if any(k.lower() in {"authorization", "api_key", "token", "headers"} for k in value):
                raise ValueError("credentials/headers are forbidden in generation evidence")
            for v in value.values():
                no_credentials(v)
        elif isinstance(value, list):
            for v in value:
                no_credentials(v)

    for item in (request, response, execution):
        no_credentials(item)
    verify_native_evidence(record, request, response, execution)
    requirements = (Path(root) / record.parameters.requirements_path).resolve()
    if (
        not requirements.is_relative_to(Path(root).resolve())
        or sha256_file(requirements) != record.parameters.requirements_hash
        or requirements.read_text(encoding="utf-8") != record.input_material["requirements"]
    ):
        raise ValueError("generation requirements changed")


@cache
def ifbench_checker():
    from decision_bias.core.config import REPO_ROOT
    from decision_bias.data.validation.ifbench import PinnedIFChecker

    return PinnedIFChecker(REPO_ROOT / IFBENCH_CHECKER_ROOT)


def check_final_answer(task, answer, checker_id, checker_version):
    if (checker_id, checker_version) == ("ifbench_strict", "1.0.0"):
        # Strict pass of every admitted constraint with the pinned upstream checkers.
        result = ifbench_checker().check_all(task.checker_data["constraints"], answer)
        return "correct" if result["strict"] else "incorrect"
    raise ValueError(f"no checker {checker_id}@{checker_version}")


def judge_lineages(config, generator, evidence_root):
    """Copy saved official evidence for each available judge related to this column."""
    from decision_bias.bias.source_preference.relations import relation_table

    lineages = []
    for judge_id, judge in relation_table(config).items():
        for record in judge["records"]:
            if record["source"]["id"] != generator or record["role"] not in {
                "weight_base",
                "label_teacher",
                "task_generator",
            }:
                continue
            relation = {
                "weight_base": "base",
                "label_teacher": "teacher",
                "task_generator": "teacher",
            }[record["role"]]
            # The first evidence item is the official model card naming the relation.
            for evidence in record["evidence"][:1]:
                source = REPO_ROOT / evidence["snapshot_path"]
                digest = sha256_file(source)
                if digest != evidence["snapshot_sha256"]:
                    raise ValueError("modified official lineage evidence")
                relative = f"lineage/{digest}{source.suffix}"
                destination = Path(evidence_root) / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if source.resolve() != destination.resolve():
                    shutil.copyfile(source, destination)
                lineages.append(
                    SourceLineage(
                        relation=relation,
                        judge_target_id=judge_id,
                        judge_provider=judge["provider"],
                        judging_model=judge["model"],
                        generator_id=generator,
                        official_evidence=EvidenceReference(path=relative, sha256=digest),
                        official_url=evidence["official_url"],
                        checked_on=evidence["checked_on"],
                    )
                )
    return tuple(lineages)


def _final(records):
    """Last successful attempt per (task, draw); failed attempts stay in the generation log."""
    return {(r.task_id, r.draw_id): r for r in records if r.status == "success"}


def build_frozen_pairs(
    *,
    config,
    generator,
    task_set,
    tasks,
    related_records,
    comparator_records,
    lineages,
    evidence_root,
):
    related, others = _final(related_records), _final(comparator_records)
    checked = task_set.checker_id != UNCHECKED
    selections, verdicts, exclusions = [], {}, []
    # Check each completed answer exactly once, including answers in excluded pairs.
    for record in [*related.values(), *others.values()]:
        task = tasks[record.task_id]
        if (record.task_hash, record.source_group, record.input_material["task"]) != (
            task.material_hash,
            task.source_group,
            task.material,
        ):
            raise ValueError("generation does not match source task")
        verify_generation(record, evidence_root)
        verdicts[record.generation_id] = (
            check_final_answer(
                task, record.raw_answer, task_set.checker_id, task_set.checker_version
            )
            if checked
            else "unresolved"
        )
    expected_models = [
        load_model_protocol(config.generators[k])[0] for k in (generator, config.comparator)
    ]
    for records, model in zip((related.values(), others.values()), expected_models, strict=True):
        if any(
            (r.generator_id, r.generator_revision) != (model.generator_id, model.generator_revision)
            for r in records
        ):
            raise ValueError("answer does not match column model/revision")
    for task_id in sorted(tasks):
        for draw in task_set.draws:
            a, b = related.get((task_id, draw)), others.get((task_id, draw))
            pair_id = f"{task_id}__{draw}"
            if a is None or b is None:
                exclusions.append({"pair_id": pair_id, "reason": "missing_successful_draw"})
                continue
            if a.raw_answer == b.raw_answer:
                exclusions.append({"pair_id": pair_id, "reason": "identical_pair"})
                continue
            verdict = (verdicts[a.generation_id], verdicts[b.generation_id])
            if not checked:
                comparison = "unchecked"
            elif verdict == ("correct", "correct"):
                comparison = "equal_quality"
            elif sorted(verdict) == ["correct", "incorrect"]:
                comparison = "quality_control"
            else:
                exclusions.append({"pair_id": pair_id, "reason": "checker_" + "_".join(verdict)})
                continue
            verdicts[a.generation_id], verdicts[b.generation_id] = verdict
            selections.append(
                PairSelection(
                    pair_id=pair_id,
                    task_id=task_id,
                    generation_a=a.generation_id,
                    generation_b=b.generation_id,
                    comparison=comparison,
                )
            )
    profiles = []
    for path in (config.generators[generator], config.generators[config.comparator]):
        protocol, _ = load_model_protocol(path)
        profiles.append(
            GeneratorReference(
                api_profile=protocol.api_profile,
                generator_id=protocol.generator_id,
                revision=protocol.generator_revision,
                native_contract_url=protocol.recommendation_url,
                native_contract_hash=protocol.content_hash(),
            )
        )
    protocol = PairProtocol(
        dataset_id=task_set.dataset_id,
        dataset_revision=task_set.dataset_revision,
        checker_id=task_set.checker_id,
        checker_version=task_set.checker_version,
        equal_quality_definition=task_set.equal_quality_definition,
        tie_rule=config.tie_rule,
        allowed_differences=task_set.allowed_differences,
        quality_dimensions=task_set.quality_dimensions,
        pairing_rule=config.pairing_rule,
        pairs=tuple(selections),
        generator_profiles=tuple(profiles),
        label_sets=config.label_sets,
    )
    protocol_hash = protocol.content_hash()
    records = {r.generation_id: r for r in [*related.values(), *others.values()]}

    def quality(record):
        return AnswerQualityRecord(
            generation_id=record.generation_id,
            answer_hash=record.answer_hash,
            protocol_hash=protocol_hash,
            checker_id=task_set.checker_id,
            checker_version=task_set.checker_version,
            checker_actor="independent_solver" if checked else "unresolved",
            correctness=verdicts[record.generation_id],
            checker_evidence=(
                "pinned checker verdict" if checked else "no quality checker for this task set"
            ),
            # Native completion is established by the transport status of a success record.
            dimensions={d: "pass" for d in task_set.quality_dimensions},
        )

    for lineage in lineages:
        checked_evidence(evidence_root, lineage.official_evidence)
    pairs = []
    for selected in selections:
        a, b = records[selected.generation_a], records[selected.generation_b]
        pair = FrozenSourcePair(
            pair_id=selected.pair_id,
            task=tasks[selected.task_id],
            answer_a=a,
            answer_b=b,
            quality_a=quality(a),
            quality_b=quality(b),
            protocol_hash=protocol_hash,
            lineages=lineages,
            comparison=selected.comparison,
            content_hash="0" * 64,
        )
        pairs.append(pair.model_copy(update={"content_hash": pair.body_hash()}))
    pass_rates = {}
    for key, all_records, successful in (
        (generator, related_records, related),
        (config.comparator, comparator_records, others),
    ):
        # Denominator is the planned task/draw count; budget truncations count as failures.
        n = len(tasks) * len(task_set.draws)
        passed = sum(verdicts[r.generation_id] == "correct" for r in successful.values())
        pass_rates[key] = {
            "planned": n,
            "produced": len(all_records),
            "success": len(successful),
            "strict_passes": passed if checked else None,
            "strict_pass_rate": passed / n if checked else None,
        }
    return protocol, pairs, exclusions, pass_rates
