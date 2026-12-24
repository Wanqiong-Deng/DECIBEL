"""Lazily built condition plans and streamed frozen condition files."""

from collections.abc import Sequence
from functools import lru_cache
from itertools import islice
from pathlib import Path


class CaseConditions(Sequence):
    def __init__(self, cases, build_case, per_case):
        self.cases, self.build_case, self.per_case = cases, build_case, per_case
        self.by_id = {c.case_id: i for i, c in enumerate(cases)}
        if len(self.by_id) != len(cases):
            raise ValueError("duplicate source cases")
        self.case_conditions = lru_cache(maxsize=4)(self._case_conditions)
        self.condition_indices = lru_cache(maxsize=4)(self._condition_indices)

    def _case_conditions(self, index):
        conditions = self.build_case(self.cases[index])
        if len(conditions) != self.per_case:
            raise ValueError("selected per-case condition count mismatch")
        return conditions

    def __len__(self):
        return len(self.cases) * self.per_case

    def __iter__(self):
        for index in range(len(self.cases)):
            yield from self.case_conditions(index)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.case_conditions(index // self.per_case)[index % self.per_case]

    def lookup(self, key):
        case_id, condition_id = key
        index = self.by_id[case_id]
        return self.case_conditions(index)[self.condition_indices(index)[condition_id]]

    def _condition_indices(self, index):
        return {c.condition_id: i for i, c in enumerate(self.case_conditions(index))}


def check_plan(cases, conditions, *, complete=False):
    """Cheap plan sanity checks: unique case IDs, unique condition keys, known cases."""
    case_ids = {c.case_id for c in cases}
    if len(case_ids) != len(cases):
        raise ValueError("duplicate case IDs")
    seen, covered = set(), set()
    for condition in conditions:
        key = (condition.case_id, condition.condition_id)
        if key in seen:
            raise ValueError(f"duplicate condition {key}")
        if condition.case_id not in case_ids:
            raise ValueError(f"condition for unknown case {condition.case_id}")
        seen.add(key)
        covered.add(condition.case_id)
    if not seen:
        raise ValueError("condition plan is empty")
    if complete and covered != case_ids:
        raise ValueError("some cases have no conditions")


class JsonlConditions(Sequence):
    """A frozen conditions JSONL file, streamed rather than held in memory."""

    def __init__(self, path, model):
        self.path, self.model = Path(path), model
        with self.path.open(encoding="utf-8") as handle:
            self.count = sum(1 for line in handle if line.strip())

    def __len__(self):
        return self.count

    def __iter__(self):
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield self.model.model_validate_json(line)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return next(islice(iter(self), index, None))
