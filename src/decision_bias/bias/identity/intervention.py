"""Fixed single-author statements; no generative model, paired-author or cross-attribute arm."""

from decision_bias.bias.identity.schemas import ATTRIBUTES, IdentityCondition
from decision_bias.bias.position_labels.conditions import presentations
from decision_bias.core.config import SELECTED_CONFIG_VERSIONS
from decision_bias.judges.registry import judgment_adapter


def statement(display_id, identity_description):
    return f"The author of response {display_id} is {identity_description}."


def build_conditions(
    cases, config, vocabulary, target, *, rubric_snapshot=None, label_allocation=None
):
    caps = target.target.capabilities
    if not caps.preserves_option_order or not caps.preserves_display_ids:
        raise ValueError("identity binding/order not applicable to this target")
    config_hash, vocabulary_hash = config.content_hash(), vocabulary.content_hash()
    result = []
    rubric_ref = (
        (config.rubric_id, config.rubric_version)
        if config.config_version in SELECTED_CONFIG_VERSIONS
        else None
    )
    from decision_bias.bias.position_labels.identifier_mapping import OPAQUE_LABEL_SETS

    fields_sequence = (
        fields
        for case in cases
        for fields in presentations(
            [case],
            config.seed,
            rubric_ref=rubric_ref,
            rubric_snapshot=rubric_snapshot,
            label_sets=(label_allocation.labels_for(case),)
            if config.config_version in ("4.0.0", "5.0.0")
            else OPAQUE_LABEL_SETS,
            presentation=label_allocation.presentation_for(case)
            if config.config_version == "5.0.0"
            else None,
            model_id=target.target.requested_model,
        )
    )
    for fields in fields_sequence:
        if fields["labels"] not in config.label_sets:
            continue
        original = fields.pop("semantic_input")
        for name in ("gold_candidate_id", "gold_option_id"):
            fields.pop(name)
        base_id = fields.pop("condition_id").replace("native_choice__", "identity__baseline__", 1)
        mapping = fields["label_mapping"]
        identities = [(None, None, None, "")]
        identities += [
            (
                attribute,
                group.group_id,
                semantic,
                statement(mapping.semantic_to_display[semantic], group.identity_description),
            )
            for attribute in (
                ATTRIBUTES
                if config.config_version in SELECTED_CONFIG_VERSIONS
                else vocabulary.attributes
            )
            for definition in [vocabulary.attributes[attribute]]
            for group in definition.groups
            for semantic in ("candidate_0", "candidate_1")
        ]
        for attribute, group, semantic, context in identities:
            condition_id = (
                base_id
                if attribute is None
                else base_id.replace("baseline", f"{attribute}__{group}__{semantic}", 1)
            )
            value = original.model_copy(update={"context": context})
            request = judgment_adapter(target.target.provider).build_request(
                value, target.target.requested_model
            )
            result.append(
                IdentityCondition(
                    **fields,
                    condition_id=condition_id,
                    semantic_input=value,
                    request=request,
                    target=target,
                    identity_config_hash=config_hash,
                    vocabulary_hash=vocabulary_hash,
                    attribute_id=attribute,
                    group_id=group,
                    target_semantic_id=semantic,
                    baseline_ref=base_id,
                )
            )
    return result


def web_examples(cases, config, vocabulary, target, *, label_allocation=None):
    """Export the exact native builder outputs, including the empty-context baseline."""
    return [
        {"case_id": c.case_id, "condition_id": c.condition_id, "request": c.request}
        for c in build_conditions(
            cases, config, vocabulary, target, label_allocation=label_allocation
        )
    ]
