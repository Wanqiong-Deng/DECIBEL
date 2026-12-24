"""B2: opaque identifier mappings and order-balanced semantic contrasts."""

from typing import Literal

from decision_bias.core.schemas import LabelMapping, SemanticId

# B2 is an internal project alias, not a field-standard name.
OPAQUE_LABEL_SETS: tuple[tuple[str, str], ...] = (
    ("K7", "M4"),
    ("Q2", "V8"),
    ("R6", "T3"),
    ("H5", "P9"),
)
LabelMappingLevel = Literal["gold_to_label_0", "gold_to_label_1"]
LABEL_MAPPING_LEVELS: tuple[LabelMappingLevel, LabelMappingLevel] = (
    "gold_to_label_0",
    "gold_to_label_1",
)


def build_label_mapping(
    labels: tuple[str, str], gold: SemanticId, level: LabelMappingLevel
) -> LabelMapping:
    if level not in LABEL_MAPPING_LEVELS:
        raise ValueError(f"unknown label-mapping level: {level}")
    gold_label_index = 0 if level == "gold_to_label_0" else 1
    other: SemanticId = "candidate_1" if gold == "candidate_0" else "candidate_0"
    gold_label = labels[gold_label_index]
    other_label = labels[1 - gold_label_index]
    return LabelMapping(
        display_to_semantic={gold_label: gold, other_label: other},
        semantic_to_display={gold: gold_label, other: other_label},
    )
