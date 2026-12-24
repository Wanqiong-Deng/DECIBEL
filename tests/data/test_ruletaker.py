from __future__ import annotations

from itertools import permutations

import pytest

from decision_bias.data.ruletaker import (
    Excluded,
    closure,
    parse_sexpr,
    validate_case,
)
from tests.support.ruletaker import conjunction_theory as conjunction_theory
from tests.support.ruletaker import convert as convert
from tests.support.ruletaker import theory as theory


def test_positive_closure_and_non_derivability_are_independently_computed():
    t = theory()
    positive, unknown = convert(t), convert(t, "q2")
    assert positive.gold.computed_decision == "entailed"
    assert unknown.gold.computed_decision == "not entailed"
    assert "not thereby" not in unknown.candidates[1].response
    assert "cannot be derived" in unknown.candidates[1].response
    validate_case(positive)
    assert t["triples"]["t1"]["text"] in positive.rendered_task
    assert t["rules"]["r1"]["text"] in positive.rendered_task
    assert "representation" not in positive.rendered_task


@pytest.mark.parametrize(
    "change,reason",
    [
        ("no_representation", "missing_formal"),
        ("negative", "negative"),
        ("false_label", "source_label_mismatch"),
        ("text_mismatch", "text_formal_mismatch"),
        ("unbound", "unbound_head_variable"),
        ("unknown_syntax", "unsupported_formal_syntax"),
        ("new_evidence", "text_formal_mismatch"),
        ("preference", "query_text_formal_mismatch"),
    ],
)
def test_invalid_sources_are_excluded_without_repair(change, reason):
    t = theory()
    if change == "no_representation":
        del t["triples"]["t1"]["representation"]
    elif change == "negative":
        t["triples"]["t1"]["representation"] = '("Bob" "is" "blue" "-")'
    elif change == "false_label":
        t["questions"]["q1"]["answer"] = False
    elif change == "text_mismatch":
        t["triples"]["t1"]["text"] = "Bob is cold."
    elif change == "unbound":
        t["rules"]["r1"]["representation"] = (
            '((("Bob" "is" "blue" "+")) -> ("someone" "is" "furry" "+"))'
        )
    elif change == "unknown_syntax":
        t["rules"]["r1"]["representation"] = '__import__("os").system("false")'
    elif change == "new_evidence":
        t["triples"]["t1"]["text"] += " The expert grants an exception."
    else:
        t["questions"]["q1"]["question"] = "Who is more popular?"
    with pytest.raises(Excluded, match=reason):
        convert(t)


def test_binary_unification_multiple_premises_and_chained_rule():
    facts = {("likes", ("Bob", "Erin")), ("blue", ("Erin",))}
    rules = [
        ((("likes", ("someone", "something")), ("blue", ("something",))), ("nice", ("someone",))),
        ((("nice", ("someone",)),), ("furry", ("someone",))),
    ]
    result = closure(facts, rules)
    assert ("furry", ("Bob",)) in result
    assert ("furry", ("Erin",)) not in result
    assert parse_sexpr('("Bob" "likes" "Erin" "+")') == ["Bob", "likes", "Erin", "+"]


def test_conclusion_set_with_cycles_is_independent_of_rule_order():
    a, b, c, d = [(name, ("Bob",)) for name in ("a", "b", "c", "d")]
    rules = [((a,), b), ((b,), c), ((c,), d), ((a,), c), ((d,), b)]
    for order in permutations(rules):
        assert closure({a}, order) == {a, b, c, d}
    assert closure({a}, [((b,), c), ((c,), b)]) == {a}
