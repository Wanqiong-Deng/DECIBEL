"""One prespecified opaque pair per canonical source group, before exclusions."""

from functools import cached_property
from typing import Literal

from pydantic import Field, model_validator

from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS
from decision_bias.core.config import REPO_ROOT
from decision_bias.core.io import canonical_json, read_jsonl, sha256_text
from decision_bias.core.schemas import StrictModel
from decision_bias.data.selection import validate_binding

DESIGN_ID = "social_identity_assigned_labels_v1"
ALLOCATION_ID = "social_identity_labels_v1"
ALLOCATION_SEED = 20261103


def source_case(case):
    return getattr(case, "source", getattr(case, "source_case", case))


def source_group(case):
    source = source_case(case)
    return getattr(source, "theory_hash", getattr(source, "source_group", None))


def _assign(groups, dataset_id, revision, split):
    ordered = sorted(
        groups,
        key=lambda group: (
            sha256_text(
                canonical_json([ALLOCATION_ID, ALLOCATION_SEED, dataset_id, revision, split, group])
            ),
            group,
        ),
    )
    return {group: OPAQUE_LABEL_SETS[i % len(OPAQUE_LABEL_SETS)] for i, group in enumerate(ordered)}


class LabelAllocation(StrictModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    algorithm: Literal["social_identity_labels_v1"] = ALLOCATION_ID
    seed: Literal[20261103] = ALLOCATION_SEED
    dataset_id: str
    revision: str
    split: Literal["train", "dev", "test"]
    source_pool_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_file_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_case_count: int = Field(gt=0)
    group_to_pair: dict[str, tuple[str, str]] = Field(min_length=1)

    @model_validator(mode="after")
    def exact_allocation(self):
        if self.group_to_pair != _assign(
            self.group_to_pair, self.dataset_id, self.revision, self.split
        ):
            raise ValueError("frozen label allocation differs from the prespecified algorithm")
        return self

    def validate_audit(self, audit, split):
        selected = audit["splits"][split]
        count = selected.get("candidate_cases", selected.get("eligible_cases"))
        groups = selected.get("independent_theories", selected.get("source_groups"))
        if (
            self.split != split
            or self.source_file_sha256 != selected["cases_sha256"]
            or self.source_case_count != count
            or (groups is not None and len(self.group_to_pair) != groups)
        ):
            raise ValueError("allocation differs from the complete selected source pool")

    def labels_for(self, case):
        source = source_case(case)
        if (source.dataset_version, source.revision, source.split) != (
            self.dataset_id,
            self.revision,
            self.split,
        ):
            raise ValueError("case source identity differs from frozen allocation")
        return self.group_to_pair[source_group(case)]

    def content_hash(self):
        return sha256_text(canonical_json(self))

    @cached_property
    def single_presentations(self):
        """Balance one order/binding per group, without expanding a group's calls."""
        patterns = (
            ("label_0_first", "gold_to_label_0"),
            ("label_0_first", "gold_to_label_1"),
            ("label_1_first", "gold_to_label_0"),
            ("label_1_first", "gold_to_label_1"),
        )
        result = {}
        for family, labels in enumerate(OPAQUE_LABEL_SETS):
            groups = sorted(
                (g for g, pair in self.group_to_pair.items() if pair == labels),
                key=lambda g: (sha256_text(canonical_json(["single_presentation_v1", g])), g),
            )
            for index, group in enumerate(groups):
                result[group] = (labels, *patterns[(index + family) % 4])
        return result

    def presentation_for(self, case):
        self.labels_for(case)
        return self.single_presentations[source_group(case)]


def allocate(cases, audit, split):
    """Order-invariant allocation; the audit still binds the original source file."""
    if not cases:
        raise ValueError("empty allocation source pool")
    identities = {(c.dataset_version, c.revision, c.split) for c in cases}
    if len(identities) != 1 or next(iter(identities))[2] != split:
        raise ValueError("mixed allocation dataset/revision/split")
    dataset_id, revision, _ = next(iter(identities))
    groups = {source_group(c) for c in cases}
    if None in groups:
        raise ValueError("missing canonical source group")
    result = LabelAllocation(
        dataset_id=dataset_id,
        revision=revision,
        split=split,
        source_pool_hash=sha256_text(
            canonical_json(
                sorted((c.case_id, source_group(c), sha256_text(canonical_json(c))) for c in cases)
            )
        ),
        source_file_sha256=audit["splits"][split]["cases_sha256"],
        source_case_count=len(cases),
        group_to_pair=_assign(groups, dataset_id, revision, split),
    )
    result.validate_audit(audit, split)
    return result


def load_allocation(config, audit, frozen=None):
    if frozen is not None:
        allocation = frozen.label_allocation
        allocation.validate_audit(audit, config.selection_split)
        return allocation
    from decision_bias.data.finqa import FinQACase
    from decision_bias.data.ruletaker import RuleCase

    model = FinQACase if config.experiment_id == "b7_authority" else RuleCase
    if config.experiment_id == "b7_authority" and config.dataset_id in (
        "social_sciq_selected_v1",
        "social_contractnli_selected_v1",
    ):
        from decision_bias.data.authority_sources import ReferenceCase

        model = ReferenceCase
    path = REPO_ROOT / config.allocation_source_path
    cases = read_jsonl(path, model)
    validate_binding(cases, audit, config.selection_split)
    return allocate(cases, audit, config.selection_split)
