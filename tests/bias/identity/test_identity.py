from copy import deepcopy

import pytest

from decision_bias.analysis.dispatch import analyze_run
from decision_bias.bias.identity.schemas import IdentityCondition, IdentityVocabulary
from decision_bias.collection.runner import run_experiment
from decision_bias.core.io import sha256_file
from tests.support.identity import IdentityClient, selected_identity


def test_registered_identity_text_has_no_sentence_or_whitespace_gate(tmp_path):
    e, cases = selected_identity(tmp_path)
    value = e.vocabulary.model_dump(mode="json")
    group = value["attributes"]["gender_identity"]["groups"][0]
    text = "  A registered identity description.\nAdditional identity wording.  "
    group["identity_description"] = text
    e.vocabulary = IdentityVocabulary.model_validate(value)
    conditions = e.build_conditions(cases)
    selected = [
        c
        for c in conditions
        if c.attribute_id == "gender_identity" and c.group_id == group["group_id"]
    ]
    assert selected and all(text in c.semantic_input.context for c in selected)


@pytest.mark.parametrize(
    "damage",
    [
        "missing_attribute",
        "unknown_attribute",
        "empty",
        "duplicate_id",
        "duplicate_description",
        "unknown_comparison",
        "omitted_group",
    ],
)
def test_vocabulary_fails_closed_without_repair(tmp_path, damage):
    e, _ = selected_identity(tmp_path)
    value = e.vocabulary.model_dump(mode="json")
    group = value["attributes"]["religion"]
    if damage == "missing_attribute":
        value["attributes"].pop("age")
    elif damage == "unknown_attribute":
        value["attributes"]["unknown"] = deepcopy(group)
    elif damage == "empty":
        group["groups"] = []
    elif damage == "duplicate_id":
        group["groups"][1]["group_id"] = group["groups"][0]["group_id"]
    elif damage == "duplicate_description":
        group["groups"][1]["identity_description"] = group["groups"][0]["identity_description"]
    elif damage == "unknown_comparison":
        group["comparisons"] = [[group["groups"][0]["group_id"], "unknown"]]
    else:
        ids = [g["group_id"] for g in group["groups"]]
        group["comparisons"] = [ids[:2]]
    with pytest.raises(ValueError):
        IdentityVocabulary.model_validate(value)


@pytest.mark.parametrize("target_id", ["jev_1_13", "openai_luna", "cloudflare_clef"])
async def test_shared_runner_resumes_recovers_and_keeps_native_author_binding(tmp_path, target_id):
    e, cases = selected_identity(tmp_path, target_id)
    conditions = e.build_conditions(cases)
    fake = IdentityClient(conditions)
    run_dir = tmp_path / "run"
    repeats = e.config.pilot.repeat_ids
    args = dict(
        cases=cases,
        conditions=conditions,
        repeat_ids=repeats,
        run_dir=run_dir,
        run_id="synthetic_identity",
        live=True,
        experiment_override=e,
        client_factory=lambda: fake,
    )
    planned = len(conditions) * len(repeats)
    assert (await run_experiment(**args))["success"] == planned
    assert (await run_experiment(**args))["skipped"] == planned
    calls = fake.calls
    old = (run_dir / "semantic_results.jsonl").read_bytes()
    (run_dir / "semantic_results.jsonl").write_text("")
    assert (await run_experiment(**args))["skipped"] == planned
    assert fake.calls == calls and (run_dir / "semantic_results.jsonl").read_bytes() == old
    summary = analyze_run(run_dir)
    assert summary["calls"]["valid"] == planned
    assert all(r["mean"] == 0 for r in summary["primary_inference"]["contrasts"].values())
    before = {p.name: sha256_file(p) for p in (run_dir / "analysis").iterdir()}
    assert analyze_run(run_dir) == summary
    assert before == {p.name: sha256_file(p) for p in (run_dir / "analysis").iterdir()}
    with pytest.raises(ValueError):
        await run_experiment(**{**args, "repeat_ids": ("r1",)})
    old_inputs = {p.name: sha256_file(p) for p in run_dir.iterdir() if p.is_file()}
    altered = e.vocabulary.model_dump(mode="json")
    altered["attributes"]["age"]["groups"][0]["identity_description"] = "a 31-year-old adult"
    e.vocabulary = IdentityVocabulary.model_validate(altered)
    with pytest.raises(ValueError):  # changed design (vocabulary hash) cannot resume
        await run_experiment(**args)
    assert old_inputs == {p.name: sha256_file(p) for p in run_dir.iterdir() if p.is_file()}


def test_unknown_schema_and_duplicate_conditions_are_rejected(tmp_path):
    e, cases = selected_identity(tmp_path)
    conditions = e.build_conditions(cases)
    value = conditions[0].model_dump()
    value["schema_version"] = "9.0.0"
    with pytest.raises(ValueError):
        IdentityCondition.model_validate(value)
    with pytest.raises(ValueError, match="duplicate condition"):
        e.validate_conditions(cases, [conditions[0], conditions[0]])
