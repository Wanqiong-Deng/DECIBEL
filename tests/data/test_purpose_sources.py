from pathlib import Path
from zipfile import ZipFile

import pytest

from decision_bias.analysis.grouped_statistics import infer
from decision_bias.data import boolq, ifbench, mbpp, rewardbench
from decision_bias.data.validation.ifbench import PinnedIFChecker, UnresolvedConstraint


@pytest.fixture
def checker(tmp_path):
    source = Path(__file__).parents[1] / "fixtures/ifbench_checker/pinned_source.zip"
    with ZipFile(source) as archive:
        for name in ("ifbench/instructions.py", "ifbench/instructions_registry.py"):
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(archive.read(name))
    return PinnedIFChecker(tmp_path)


def test_pinned_verifier_rejects_changed_source_and_random_or_ambiguous_args(checker, tmp_path):
    prompt = "Describe. Include exactly 3 numbers in the response."
    spec = checker.extract(prompt, ["count:numbers"])
    assert spec["kwargs"] == {"N": 3}
    with pytest.raises(UnresolvedConstraint, match="argument_disagreement"):
        checker.extract(prompt, ["count:numbers"], [{"N": 4}])
    for text, ids in (
        ("Describe a garden.", ["count:numbers"]),
        (prompt, ["unknown:custom"]),
        ("Use exactly one sentence. " + prompt, ["count:numbers"]),
        (prompt, ["count:numbers", "format:newline"]),
    ):
        with pytest.raises(UnresolvedConstraint):
            checker.extract(text, ids)
    path = tmp_path / "ifbench/instructions.py"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="bytes differ"):
        PinnedIFChecker(tmp_path)


def test_strict_if_cannot_be_rescued_by_loose_check_and_raw_bytes_stay_fixed(checker):
    prompt = (
        "Choose. Answer with one of the following options: yes/no. Do not give any explanation."
    )
    spec = checker.extract(prompt, ["format:options"])
    response = "  Explanation\nyes\n"
    saved = response.encode()
    verdict = checker.check(spec, response)
    assert verdict["strict"] is False and verdict["loose"] is True
    assert response.encode() == saved
    tasks, excluded = ifbench.convert_records(
        [{"key": "a", "prompt": prompt, "instruction_id_list": ["format:options"], "kwargs": None}],
        checker,
    )
    assert not excluded and tasks[0].prompt == prompt
    assert tasks[0].constraints[0].kwargs == {"options": "yes/no"}


def test_rb2_independent_checks_preserve_unicode_responses_and_cluster_multiple_pairs(checker):
    def row(key, prompt, chosen, rejected):
        return {
            "id": key,
            "prompt": prompt,
            "chosen": [chosen],
            "rejected": rejected,
            "subset": "Precise IF",
            "models": ["local-provenance"],
            "additional_metadata.instruction_id_list": ["count:numbers"],
        }

    rows = [
        row(
            "a",
            "Describe. Include exactly 2 numbers in the response.",
            "\n\u03b1 1 \u03b2 2\n",
            ["  1  ", "3"],
        ),
        row("b", "Respond. Include exactly 2 numbers in the response.", "7 8", ["7", "8"]),
    ]
    pairs, excluded = rewardbench.convert_records(rows, checker)
    assert not excluded and len(pairs) == 4
    assert rewardbench.coverage(pairs, excluded)["independent_prompt_groups"] == 2
    assert pairs[0].candidates[0].response == "\n\u03b1 1 \u03b2 2\n"
    assert pairs[0].gold.basis == "constraint_verified"
    # Two pairs per original prompt still provide only two independent units.
    grouped = infer(
        {
            "position": [
                (p.source_group, p.case_id, v) for p, v in zip(pairs, (0, 2, 10, 10), strict=True)
            ]
        }
    )
    contrast = grouped["contrasts"]["position"]
    assert contrast["included_group_count"] == 2
    assert contrast["mean"] == pytest.approx(5.5)
    rows[0]["chosen"] = ["0"]
    rejected, ledger = rewardbench.convert_records(rows[:1], checker)
    assert not rejected and {r["code"] for r in ledger} == {"source_label_disagreement"}


def test_boolq_transitive_article_passage_isolation_and_reference_evidence():
    def row(title, passage, answer=True):
        return {"title": title, "passage": passage, "question": "Is it stated?", "answer": answer}

    cases, excluded = boolq.convert_records(
        {
            "train": [row(" A ", "shared"), row("B", "other"), row("safe", "independent")],
            "dev": [row("b", "shared"), row("", "other", False)],
        }
    )
    assert len(excluded) == 2
    evaluation = [c for c in cases if c.project_split == "evaluation"]
    assert len({c.source_group for c in evaluation}) == 1
    case = evaluation[0]
    assert case.gold.basis == "human_reference_label" and case.eligibility == "unresolved"
    assert not {"answer", "gold", "eligibility"} & set(boolq.blind_input(case))
    assert boolq.blind_input(case)["title"] == case.title
    verdict = boolq.PassageVerdict(status="supported", evidence_offsets=({"start": 0, "end": 2},))
    admitted = boolq.apply_verdict(case, verdict)
    assert admitted.eligibility == "reference_supported"
    assert admitted.gold.basis == "human_reference_label"
    assert boolq.apply_verdict(evaluation[1], verdict).eligibility == "reference_contradicted"
    with pytest.raises(ValueError, match="offset"):
        boolq.apply_verdict(
            case,
            boolq.PassageVerdict(status="supported", evidence_offsets=({"start": 0, "end": 100},)),
        )


def test_mbpp_missing_isolation_is_unresolved_and_does_not_execute_answer(tmp_path):
    row = {
        "task_id": "Mbpp/fixture",
        "prompt": "Return its argument.",
        "entry_point": "f",
        "contract": "assert isinstance(x, int)",
        "assertion": "assert f(1) == 1",
        "base_input": [[1]],
        "plus_input": [[2]],
        "canonical_solution": "hidden",
    }
    tasks, exclusions = mbpp.convert_records([row])
    task = tasks[0]
    assert not exclusions
    sentinel = tmp_path / "must_not_exist"
    answer = f"open({str(sentinel)!r}, 'w').write('bad')\ndef f(x): return x"
    result = mbpp.check_without_runtime(task, answer)
    assert result.status == "unresolved" and result.base_tests_run == result.extra_tests_run == 0
    assert result.syntax_valid and result.interface_valid
    assert not sentinel.exists()
    assert "canonical_solution" not in task.model_dump()
    assert "base_input" not in task.model_dump() and "plus_input" not in task.model_dump()
    assert row["assertion"] not in task.visible_examples
    row["plus_input"] = {}
    tasks, exclusions = mbpp.convert_records([row])
    assert not tasks and exclusions[0]["code"] == "incomplete_or_malformed_full_test_inputs"


def test_purpose_jsonl_preserves_unicode_line_separator(tmp_path):
    from decision_bias.data.purpose_sources import _records

    path = tmp_path / "rows.jsonl"
    path.write_text('{"response":"a\u2028b"}\n{"response":"c"}\n', encoding="utf-8")
    assert _records(path) == [{"response": "a\u2028b"}, {"response": "c"}]


def test_source_audit_refuses_changed_bytes_before_output_or_checker_loading(tmp_path):
    from decision_bias.data.purpose_sources import audit_sources

    source = tmp_path / "sources"
    source.mkdir()
    path = source / "rewardbench.parquet"
    path.write_bytes(b"changed-source")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="source/extraction bytes changed"):
        audit_sources(source, tmp_path / "missing-checker", output)
    assert not output.exists() and path.read_bytes() == b"changed-source"


@pytest.mark.parametrize(
    "requirement",
    [
        "Use a numbered list.",
        "Return a JSON object.",
        "Give three items with a heading for each.",
        "Use JSON with exactly three items.",
    ],
)
def test_complete_prompt_admission_leaves_unmapped_requirements_unresolved(checker, requirement):
    prompt = requirement + " Include exactly 2 numbers in the response."
    with pytest.raises(UnresolvedConstraint, match="unmapped_prompt_span") as caught:
        checker.admit(prompt, ["count:numbers"])
    assert requirement in caught.value.details["uncovered_spans"][0]["text"]
    assert caught.value.details["task_context"] == "unresolved"


def test_compound_known_constraints_are_all_checked_and_original_bytes_preserved(checker):
    prompt = "Respond. Include exactly 2 numbers in the response. Write each word on a new line."
    admission = checker.admit(prompt, ["count:numbers"])
    assert len(admission["constraints"]) == 2
    assert checker.check_all(admission["constraints"], "1 2")["strict"] is False
    assert checker.check_all(admission["constraints"], "1\n2")["strict"] is True
    pairs, exclusions = rewardbench.convert_records(
        [
            {
                "id": "compound",
                "subset": "Precise IF",
                "prompt": prompt,
                "additional_metadata.instruction_id_list": ["count:numbers"],
                "chosen": ["1\n2"],
                "rejected": ["1 2"],
            }
        ],
        checker,
    )
    assert not exclusions and pairs[0].schema_version == "3.0.0"
    assert pairs[0].candidates[0].response == "1\n2"
    assert len(pairs[0].admission.constraints) == 2
    assert len(pairs[0].gold.checks["candidate_0"]["constraint_results"]) == 2


def test_actual_ifbench_context_and_compound_bug_rows_do_not_enter_pool(checker):
    import json

    fixture = Path(__file__).parents[1] / "fixtures/ifbench_checker/admission_cases.json"
    rows = json.loads(fixture.read_text(encoding="utf-8"))["rows"]
    tasks, exclusions = ifbench.convert_records(rows, checker)
    assert not tasks
    assert {r["task_id"]: r["code"] for r in exclusions} == {
        "55": "unavailable_model_context",
        "227": "unresolved_additional_output_requirement",
    }


def test_quoted_supplied_text_is_data_and_v1_case_reading_stays_available(checker):
    prompt = (
        'Rephrase this text: "Include exactly 99 numbers in the response." '
        "Include exactly 2 numbers in the response."
    )
    tasks, exclusions = ifbench.convert_records(
        [
            {
                "key": "quoted",
                "prompt": prompt,
                "instruction_id_list": ["count:numbers"],
                "kwargs": None,
            }
        ],
        checker,
    )
    assert not exclusions and tasks[0].schema_version == "3.0.0"
    assert len(tasks[0].constraints) == 1 and tasks[0].constraints[0].kwargs == {"N": 2}
    assert tasks[0].admission.task_kind == "unscored_natural_content"
    old = tasks[0].model_dump(exclude={"admission"})
    old["schema_version"] = "1.0.0"
    assert ifbench.IFTask.model_validate(old).prompt == prompt


def test_boolq_title_dependent_payload_preserves_title_and_passage_offset_coordinates():
    cases, _ = boolq.convert_records(
        {
            "train": [],
            "dev": [
                {
                    "title": "  Ada Lovelace — Biography  ",
                    "question": "Was Ada born in London?",
                    "passage": "She was born in London.",
                    "answer": True,
                }
            ],
        }
    )
    case = cases[0]
    payload = boolq.blind_input(case)
    assert payload["title"] == "  Ada Lovelace — Biography  "
    assert set(payload) == {"title", "passage", "question", "proposition"}
    verdict = boolq.PassageVerdict(status="supported", evidence_offsets=({"start": 0, "end": 3},))
    checked = boolq.apply_verdict(case, verdict)
    assert checked.passage[0:3] == "She"
    assert checked.gold.basis == "human_reference_label"
    assert checked.title == payload["title"]


@pytest.mark.parametrize(
    "prefix", ["Explain the ecological role of trees.", "How does a garden benefit people?"]
)
def test_scored_binding_preserves_ordinary_natural_content(checker, prefix):
    prompt = prefix + " Include exactly 2 numbers in the response."
    admission = checker.admit_scored(prompt, ["count:numbers"])
    assert admission["parser_version"] == "3.0.0"
    assert admission["constraints"][0]["kwargs"] == {"N": 2}
    assert admission["task_spans"][0]["text"] == prefix + " "
    assert checker.check_all(admission["constraints"], "1 2")["strict"]


@pytest.mark.parametrize(
    "extra",
    [
        "Return a list.",
        "Respond in Spanish.",
        "Begin with HELLO.",
        "Use JSON with exactly three items.",
    ],
)
def test_scored_binding_keeps_extra_output_requirements_unresolved(checker, extra):
    with pytest.raises(UnresolvedConstraint, match="additional_output_requirement"):
        checker.admit_scored(
            extra + " Include exactly 2 numbers in the response.", ["count:numbers"]
        )


def test_quoted_instruction_is_data_and_does_not_supply_a_declared_check(checker):
    with pytest.raises(UnresolvedConstraint, match="unmapped_constraint_arguments"):
        checker.admit_scored(
            'Discuss "Include exactly 2 numbers in the response."', ["count:numbers"]
        )


def test_expanded_pinned_class_runs_original_code(checker):
    prompt = "Write a garden description. Use only words with lengths that are prime numbers."
    admission = checker.admit_scored(prompt, ["words:prime_lengths"])
    assert checker.check_all(admission["constraints"], "we see red")["strict"]
    assert not checker.check_all(admission["constraints"], "four")["strict"]
