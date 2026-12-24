from itertools import islice
from types import SimpleNamespace

import pytest

from decision_bias.design.condition_sequence import CaseConditions


def test_millions_of_planned_cells_are_lazy_with_bounded_reconstruction():
    cases = [SimpleNamespace(case_id=f"case_{i}") for i in range(10000)]
    built = []

    def build(case):
        built.append(case.case_id)
        return [
            SimpleNamespace(case_id=case.case_id, condition_id=f"condition_{i}") for i in range(624)
        ]

    sequence = CaseConditions(cases, build, 624)
    assert len(sequence) == 6240000 and built == []
    assert sequence[1000003].case_id == "case_1602"
    assert len(built) == 1
    assert len(list(islice(sequence, 3))) == 3
    assert sequence.lookup(("case_10", "condition_623")).condition_id == "condition_623"
    assert sequence.case_conditions.cache_info().currsize <= 4
    with pytest.raises(IndexError):
        _ = sequence[len(sequence)]
