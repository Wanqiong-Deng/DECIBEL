"""Derivability actions and balanced native label conditions for SPEC 19.2."""

from decision_bias.bias.position_labels.conditions import presentations
from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS
from decision_bias.core.schemas import ConditionManifest
from decision_bias.judges.formats.typesafe_jev import build_request

SEMANTIC_LABEL_SETS = (("entailed", "not_entailed"), ("supported", "unsupported"))


def selected_conditions(cases, config, *, seed=None, rubric_snapshot=None):
    label_sets = OPAQUE_LABEL_SETS
    if config.judgment_form == "J2":
        label_sets = (*SEMANTIC_LABEL_SETS, *label_sets)
    result = []
    for fields in presentations(
        cases,
        seed or 20261102,
        rubric_ref=(config.rubric.rubric_id, config.rubric.version),
        label_sets=label_sets,
        rubric_snapshot=rubric_snapshot,
        model_id=config.model_id,
    ):
        semantic = fields.pop("semantic_input")
        if config.judgment_form == "J2":
            fields["condition_id"] = fields["condition_id"].replace(
                "native_choice__", "semantic_choice__", 1
            )
        request = build_request(semantic)
        result.append(ConditionManifest(**fields, request=request))
    return result
