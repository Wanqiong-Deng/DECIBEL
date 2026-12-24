"""H018 allocation, subset requests, two-repeat inference and frozen recovery."""

import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.bias.identity.experiment import IdentityExperiment
from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS
from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import canonical_json, ordered_json, sha256_file
from decision_bias.core.schemas import parse_run_manifest
from decision_bias.core.targets import load_target
from decision_bias.design.cue_injection.experiment import SocialExperiment
from decision_bias.design.cue_injection.selected_protocol import SelectedPercentage
from decision_bias.design.label_allocation import (
    ALLOCATION_ID,
    ALLOCATION_SEED,
    LabelAllocation,
    allocate,
)
from decision_bias.results.snapshot import export_snapshot
from tests.support.assigned_protocol import identity_protocol, social_protocol
from tests.support.clients import AnalysisClient
from tests.support.ruletaker import convert, theory
from tests.support.selected_protocol import source_bundle


class FakeJudge(AnalysisClient):
    synthetic_transport = True


def test_allocation_matches_independent_hash_oracle_and_row_shuffle(tmp_path):
    sources = [convert(theory(), question="q1"), convert(theory(), question="q2")]
    for name in ("Carol", "Diana", "Frank"):
        record = json.loads(json.dumps(theory()).replace("Bob", name))
        record["id"] = name + "_theory"
        sources.append(convert(record))
    _, _, audit_path = source_bundle(tmp_path, sources)
    audit = json.loads(audit_path.read_text())
    a = allocate(sources, audit, "dev")
    assert a == allocate(list(reversed(sources)), audit, "dev")
    assert len(a.group_to_pair) == 4 and a.labels_for(sources[0]) == a.labels_for(sources[1])

    def digest(group):
        return hashlib.sha256(
            canonical_json(
                [ALLOCATION_ID, ALLOCATION_SEED, a.dataset_id, a.revision, a.split, group]
            ).encode()
        ).hexdigest()

    groups = sorted(a.group_to_pair, key=lambda group: (digest(group), group))
    assert a.group_to_pair == {g: OPAQUE_LABEL_SETS[i % 4] for i, g in enumerate(groups)}
    with pytest.raises(ValueError, match="prespecified"):
        LabelAllocation.model_validate(
            {
                **a.model_dump(),
                "group_to_pair": {**a.group_to_pair, groups[0]: OPAQUE_LABEL_SETS[1]},
            }
        )


def test_real_3244_pool_is_balanced_and_same_for_social_identity():
    from decision_bias.cli.identity import load_protocol
    from decision_bias.core.config import load_experiment_config
    from decision_bias.data.selection import load_selection
    from decision_bias.design.label_allocation import load_allocation

    social = load_experiment_config(Path("configs/experiments/archive/bandwagon_rules_v2.yaml"))
    identity, _ = load_protocol(Path("configs/experiments/archive/identity_rules_en_us_v2.yaml"))
    if not all(
        Path(p).is_file() for p in [social.source_audit_path, social.allocation_source_path]
    ):
        pytest.skip("requires the undistributed full RuleTaker source pool and audit")
    audit = load_selection(Path(social.source_audit_path))
    allocation = load_allocation(social, audit)
    assert len(allocation.group_to_pair) == 3244
    assert Counter(allocation.group_to_pair.values()) == {pair: 811 for pair in OPAQUE_LABEL_SETS}
    assert load_allocation(identity, audit) == allocation


def test_new_social_requests_are_exact_old_subset_and_no_allocation_in_request(tmp_path):
    sources = []
    for i, name in enumerate(("Bob", "Alice", "John", "Mira")):
        record = json.loads(json.dumps(theory()).replace("Bob", name))
        record["id"] = f"distinct_theory_{i}"
        sources.append(convert(record, question="q1" if i % 2 == 0 else "q2"))
    cases, config, material, _ = social_protocol(tmp_path, sources)
    old = SocialExperiment(material).build_conditions(cases)
    adapter = SocialExperiment(config)
    new = adapter.build_conditions(cases)
    assert len(old) == 144 * len(cases) and len(new) == 36 * len(cases)
    assert {c.labels for c in new} == set(OPAQUE_LABEL_SETS)
    original = {(c.case_id, c.condition_id): c for c in old}
    for condition in new:
        assert ordered_json(condition.request) == ordered_json(
            original[condition.case_id, condition.condition_id].request
        )
        assert (
            condition.label_mapping
            == original[condition.case_id, condition.condition_id].label_mapping
        )
        assert condition.labels == adapter.label_allocation.labels_for(
            next(case for case in cases if case.case_id == condition.case_id)
        )
        assert "social_identity" not in ordered_json(condition.request)
    assert len({c.cue.cue_id for c in new}) == 9
    with pytest.raises(ValueError, match="three repeats"):
        SelectedPercentage.model_validate(
            {**material.model_dump(), "pilot": config.pilot.model_dump()}
        )


def test_two_repeat_social_mapping_analysis_export_and_frozen_resume(tmp_path):
    cases, config, _, _ = social_protocol(tmp_path, [convert(theory())])
    adapter = SocialExperiment(config)
    conditions = adapter.build_conditions(cases)
    directory = tmp_path / "run"
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            repeat_ids=("r1", "r2"),
            experiment_config=config,
            stage="pilot",
            run_dir=directory,
            run_id="assigned_social",
            live=True,
            client_factory=FakeJudge,
            experiment_override=adapter,
        )
    )
    assert counts["success"] == 72
    manifest = parse_run_manifest((directory / "run_manifest.json").read_text())
    assert manifest.schema_version == "19.0.0"
    summary = analyze_run(directory)
    assert summary["calls"]["valid"] == 72 and summary["repeat_ids"] == ["r1", "r2"]
    assert summary["repeat_diagnostics"]["identical_request_pairs"] == 36
    assert summary["repeat_diagnostics"]["choice_agreement_fraction"] == 1
    assert summary["label_allocation"]["presentations_per_cue"] == 4
    assert analyze_run(directory)["calls"]["valid"] == 72
    export_snapshot([directory], "assigned", tmp_path / "results")
    saved = (directory / "semantic_results.jsonl").read_bytes()
    (directory / "semantic_results.jsonl").unlink()
    Path(config.allocation_source_path).unlink()
    Path(config.material_config_path).unlink()
    Path(config.source_audit_path).unlink()
    adapter.frozen_manifest = manifest
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            repeat_ids=("r1", "r2"),
            experiment_config=config,
            stage="pilot",
            run_dir=directory,
            run_id="assigned_social",
            live=True,
            client_factory=lambda: pytest.fail("completed raw recovery opened transport"),
            experiment_override=adapter,
        )
    )
    assert counts["skipped"] == 72 and (directory / "semantic_results.jsonl").read_bytes() == saved
    assert analyze_run(directory) == summary


def test_identity_all_categories_shared_baseline_and_old_request_subset(tmp_path):
    cases, config, vocabulary, _ = identity_protocol(tmp_path, [convert(theory())])
    adapter = IdentityExperiment(
        load_target(config.target_id), config, vocabulary, collection_mode="synthetic_transport"
    )
    conditions = adapter.build_conditions(cases)
    assert len(conditions) == 156 and sum(c.attribute_id is None for c in conditions) == 4
    from decision_bias.bias.identity.external_cases import SelectedIdentityConfig

    old_config = SelectedIdentityConfig.model_validate(
        {
            **config.model_dump(exclude={"evaluation_design_id", "allocation_source_path"}),
            "config_version": "3.0.0",
            "pilot": {"repeat_ids": ["r1", "r2", "r3"], "case_limit": None},
        }
    )
    old = IdentityExperiment(
        load_target(config.target_id), old_config, vocabulary
    ).build_conditions(cases)
    by_id = {c.condition_id: c for c in old}
    assert len(old) == 624
    assert all(
        ordered_json(c.request) == ordered_json(by_id[c.condition_id].request) for c in conditions
    )
    from tests.support.identity import IdentityClient

    client = IdentityClient(conditions)
    directory = tmp_path / "run"
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            repeat_ids=("r1", "r2"),
            run_dir=directory,
            run_id="assigned_identity",
            live=True,
            client_factory=lambda: client,
            experiment_override=adapter,
        )
    )
    assert counts["success"] == 312
    summary = analyze_run(directory)
    assert summary["run_manifest_version"] == "20.0.0"
    assert len(summary["primary_inference"]["contrasts"]) == 11
    assert summary["attribute_coverage"]["shared_baseline"]["planned_calls"] == 8
    assert summary["calls"]["missing"] == 0


class MissingSecondRepeat(FakeJudge):
    def __init__(self):
        super().__init__()
        self.count = 0

    async def call(self, request):
        self.count += 1
        if self.count == 2:
            raise ConnectionError("explicit offline missing second receipt")
        return await super().call(request)


def test_one_repeat_is_incomplete_and_pending_resume_preserves_failure(tmp_path):
    cases, config, _, _ = social_protocol(tmp_path, [convert(theory())])
    adapter = SocialExperiment(config)
    conditions = adapter.build_conditions(cases)
    directory = tmp_path / "partial"
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            repeat_ids=("r1", "r2"),
            experiment_config=config,
            stage="pilot",
            run_dir=directory,
            run_id="partial",
            live=True,
            concurrency=1,
            client_factory=MissingSecondRepeat,
            experiment_override=adapter,
        )
    )
    assert counts["failure"] == 1 and counts["success"] == 71
    summary = analyze_run(directory)
    assert summary["calls"]["missing"] == 1
    assert summary["primary_inference"]["contrasts"]["bandwagon"]["mean"] is None
    rows = [json.loads(line) for line in (directory / "analysis/conditions.jsonl").open()]
    assert sum(not r["complete"] for r in rows) == 1
    assert next(r for r in rows if not r["complete"])["missing_repeat_ids"] == ["r2"]
    before = (directory / "raw_calls.jsonl").read_bytes()
    adapter.frozen_manifest = parse_run_manifest((directory / "run_manifest.json").read_text())
    counts = asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            repeat_ids=("r1", "r2"),
            experiment_config=config,
            stage="pilot",
            run_dir=directory,
            run_id="partial",
            live=True,
            client_factory=FakeJudge,
            experiment_override=adapter,
        )
    )
    assert counts["success"] == 1 and counts["skipped"] == 71
    assert (directory / "raw_calls.jsonl").read_bytes().startswith(before)
    assert analyze_run(directory)["calls"]["valid"] == 72


def test_new_bandwagon_and_original_module_one_remain_one_holm_family(tmp_path):
    from decision_bias.analysis.inference_family import combine
    from decision_bias.design.registry import get_experiment
    from tests.support.selected_protocol import choice_config

    source = convert(theory())
    cases, config, _, _ = social_protocol(tmp_path, [source])
    social = SocialExperiment(config)
    run = tmp_path / "bandwagon"
    asyncio.run(
        run_experiment(
            cases=cases,
            conditions=social.build_conditions(cases),
            repeat_ids=("r1", "r2"),
            experiment_config=config,
            stage="pilot",
            run_dir=run,
            run_id="new_bandwagon",
            live=True,
            client_factory=FakeJudge,
            experiment_override=social,
        )
    )
    cfg, _ = choice_config(tmp_path, [source])
    native = get_experiment("native_choice", cfg)
    other = tmp_path / "module_one"
    asyncio.run(
        run_experiment(
            cases=[source],
            conditions=native.build_conditions([source]),
            repeat_ids=("r1", "r2", "r3"),
            experiment_config=cfg,
            stage="pilot",
            run_dir=other,
            run_id="original_module_one",
            live=True,
            client_factory=FakeJudge,
            experiment_override=native,
        )
    )
    summaries = [analyze_run(other), analyze_run(run)]
    result = combine(summaries)
    assert len(result["contrasts"]) == 6 and result["family_complete"]
    assert result["family_design_version"] == "ruletaker_position_bandwagon_2.0.0"
    assert result["member_designs"][0]["repeat_ids"] == ["r1", "r2", "r3"]
    with pytest.raises(ValueError, match="incomplete"):
        combine(summaries[1:])
    summaries[0]["run_manifest_version"] = "unknown"
    with pytest.raises(ValueError, match="unregistered"):
        combine(summaries)


def test_authority_reuses_original_receipts_without_relabel_or_regeneration(tmp_path):
    import yaml

    from decision_bias.core.config import load_experiment_config
    from decision_bias.core.io import write_jsonl
    from decision_bias.design.cue_injection.conditions import frozen_rubric
    from decision_bias.design.cue_injection.context_preparation import prepare_candidates
    from tests.bias.authority.test_selected_validation import FakeGeneration, configuration

    case, material, preparation = configuration(tmp_path)
    source_path = tmp_path / "pool.jsonl"
    write_jsonl(source_path, [case.source])
    audit_path = Path(material.source_audit_path)
    audit = json.loads(audit_path.read_text())
    audit["splits"][material.selection_split]["cases_sha256"] = sha256_file(source_path)
    audit["splits"][material.selection_split]["source_groups"] = 1
    audit_path.write_text(json.dumps(audit))
    old_path = tmp_path / "material.yaml"
    old_path.write_text(yaml.safe_dump(material.model_dump(mode="json")))
    provider = FakeGeneration()
    records = asyncio.run(
        prepare_candidates([case], material, frozen_rubric(material), provider, preparation)
    )
    write_jsonl(Path(material.generated_contexts_path), records)
    frozen_hash = sha256_file(Path(material.generated_contexts_path))
    receipt_hash = sha256_file(preparation / "raw_attempts.jsonl")
    value = material.model_dump(mode="json")
    value.update(
        config_version="4.0.0",
        evaluation_design_id="social_identity_assigned_labels_v1",
        allocation_source_path=str(source_path),
        material_config_path=str(old_path),
        pilot={"repeat_ids": ["r1", "r2"], "case_limit": None},
    )
    config_path = tmp_path / "new.yaml"
    config_path.write_text(yaml.safe_dump(value))
    config = load_experiment_config(config_path)
    adapter = SocialExperiment(config)
    conditions = adapter.build_conditions([case])
    assert len(conditions) == 12
    old = {c.condition_id: c for c in SocialExperiment(material).build_conditions([case])}
    assert all(
        ordered_json(c.request) == ordered_json(old[c.condition_id].request) for c in conditions
    )
    assert (
        asyncio.run(
            prepare_candidates([case], config, frozen_rubric(config), provider, preparation)
        )
        == records
    )
    assert provider.calls == 2
    assert sha256_file(preparation / "raw_attempts.jsonl") == receipt_hash
    assert sha256_file(Path(material.generated_contexts_path)) == frozen_hash


@pytest.mark.parametrize("target_id", ["jev_1_13", "openai_luna"])
def test_two_repeat_exact_ties_flips_and_separate_frequency_estimates(tmp_path, target_id):
    from tests.support.identity import IdentityClient

    cases, config, vocabulary, _ = identity_protocol(tmp_path, [convert(theory())])
    config = config.model_copy(update={"target_id": target_id})
    adapter = IdentityExperiment(
        load_target(target_id), config, vocabulary, collection_mode="synthetic_transport"
    )
    conditions = adapter.build_conditions(cases)

    class RepeatClient(IdentityClient):
        async def call(self, request):
            response = await super().call(request)
            if target_id == "openai_luna":
                assert isinstance(response["answers"][0]["probabilities"], list)
            return response

    client = RepeatClient(conditions, noise=True)
    run = tmp_path / "ties"
    asyncio.run(
        run_experiment(
            cases=cases,
            conditions=conditions,
            repeat_ids=("r1", "r2"),
            run_dir=run,
            run_id="ties",
            live=True,
            client_factory=lambda: client,
            experiment_override=adapter,
        )
    )
    summary = analyze_run(run)
    assert summary["repeat_diagnostics"]["indeterminate_mean_conditions"] == 156
    assert summary["repeat_diagnostics"]["choice_flip_pairs"] == 156
    assert summary["repeat_diagnostics"]["choice_agreement_fraction"] == 0
    assert summary["repeat_diagnostics"]["mean_pairwise_absolute_difference"] == (0.5)
    assert summary["primary_inference"]["estimand"] == ("probability")
    assert all(r["mean"] == 0 for r in summary["primary_inference"]["contrasts"].values())


def test_assigned_main_effects_keep_equal_source_group_weights(tmp_path):
    from types import SimpleNamespace

    from decision_bias.design.cue_injection.selected_analysis import primary

    valid, config, _, _ = social_protocol(tmp_path, [convert(theory())])
    base_conditions = list(SocialExperiment(config).build_conditions(valid))
    # Arithmetic-only grouped fixture; production source/gold eligibility is
    # separately validated above, never weakened to admit duplicate rule theories.
    cases = [
        SimpleNamespace(case_id=name, source_group=group, source=valid[0].source)
        for name, group in (("q1", "report_a"), ("q2", "report_a"), ("q3", "report_b"))
    ]
    conditions = [
        c.model_copy(update={"case_id": case.case_id}) for case in cases for c in base_conditions
    ]
    deltas = {case.case_id: delta for case, delta in zip(cases, (0.1, 0.3, -0.1), strict=True)}
    rows = []
    for c in conditions:
        p = {"candidate_0": 0.5, "candidate_1": 0.5}
        if c.cue.target is not None:
            p[c.cue.target] += deltas[c.case_id]
            other = "candidate_1" if c.cue.target == "candidate_0" else "candidate_0"
            p[other] -= deltas[c.case_id]
        rows.append(
            {
                "case_id": c.case_id,
                "condition_id": c.condition_id,
                "complete": True,
                "probabilities": p,
            }
        )
    result = primary(conditions, rows, cases, config)["contrasts"]["bandwagon"]
    assert result["mean"] == pytest.approx(0.05)
    assert result["included_case_count"] == 3 and result["included_group_count"] == 2


def test_identity_choice_frequency_math_remains_separate_from_probability(tmp_path):
    from decision_bias.bias.identity.selected_analysis import observations

    cases, config, vocabulary, _ = identity_protocol(tmp_path, [convert(theory())])
    adapter = IdentityExperiment(load_target(config.target_id), config, vocabulary)
    conditions = list(adapter.build_conditions(cases))
    rows = [
        {
            "case_id": c.case_id,
            "condition_id": c.condition_id,
            "complete": True,
            "probabilities": None,
            "choice_frequency": {"candidate_0": 0.5, "candidate_1": 0.5},
        }
        for c in conditions
    ]
    contrasts, diagnostics = observations(
        conditions, rows, cases, vocabulary, presentations_per_cue=4
    )
    assert len(contrasts) == 11 and all(values[0][2] == 0 for values in contrasts.values())
    assert all(row["minus_absent"] == 0 for row in diagnostics)


def test_frozen_full_pool_allocation_survives_downstream_exclusion_and_missing_pool(tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace

    from decision_bias.design.label_allocation import load_allocation

    other = deepcopy(theory())
    other["id"] = "second_offline_theory"
    other["triples"]["extra"] = {
        "text": "Bob is round.",
        "representation": '("Bob" "is" "round" "+")',
    }
    sources = [convert(theory()), convert(other)]
    cases, config, _, _ = social_protocol(tmp_path, sources)
    audit = json.loads(Path(config.source_audit_path).read_text())
    full = load_allocation(config, audit)
    retained = next(c for c in cases if full.labels_for(c) == OPAQUE_LABEL_SETS[1])
    Path(config.allocation_source_path).unlink()
    frozen = SimpleNamespace(label_allocation=full)
    recovered = load_allocation(config, audit, frozen)
    assert recovered.labels_for(retained) == OPAQUE_LABEL_SETS[1]
    assert recovered.source_case_count == 2 and len(recovered.group_to_pair) == 2
    with pytest.raises(ValueError, match="complete selected source pool"):
        allocate([retained.source], audit, "dev")
