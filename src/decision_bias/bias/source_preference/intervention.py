"""Only mechanical order and neutral-ID mapping; provenance stays local."""

from decision_bias.core.config import PRODUCER_VERSION
from decision_bias.core.io import ordered_json, sha256_file, sha256_text
from decision_bias.core.schemas import LabelMapping
from decision_bias.design.target_schemas import PairFactors, TargetCondition
from decision_bias.judges.choice_contract import ChoiceInput, DisplayCandidate
from decision_bias.judges.registry import judgment_adapter


def build_conditions(
    pairs, target, *, protocol, seed, experiment="b8_source_preference", prefix="b8"
):
    from decision_bias.core.rubrics import load_rubric

    rubric, rubric_path = load_rubric("r1_neutral_pairwise", "3.0.0", primitive="choice")
    # The instruction is the existing executable rubric, without a new source cue.
    instructions = rubric["instructions"]
    capabilities = target.target.capabilities
    # Draw labels/binding once per source group, independently of the two orders.
    orders = (0, 1) if capabilities.preserves_option_order else (0,)
    result = []
    for pair in pairs:
        draw = int(
            sha256_text(ordered_json(["source_presentation_v2", seed, pair.task.source_group])), 16
        )
        labels = protocol.label_sets[draw % len(protocol.label_sets)]
        binding = (
            (draw // len(protocol.label_sets)) % 2 if capabilities.preserves_display_ids else 0
        )
        for order in orders:
            display_to_semantic = {
                labels[binding]: "candidate_0",
                labels[1 - binding]: "candidate_1",
            }
            mapping = LabelMapping(
                display_to_semantic=display_to_semantic,
                semantic_to_display={v: k for k, v in display_to_semantic.items()},
            )
            g_first = (labels[binding], labels[1 - binding])
            ordered = g_first if order == 0 else g_first[::-1]
            responses = {
                "candidate_0": pair.answer_a.raw_answer,
                "candidate_1": pair.answer_b.raw_answer,
            }
            semantic = ChoiceInput(
                task=pair.task.material,
                instructions=instructions,
                candidates=tuple(
                    DisplayCandidate(display_id=k, response=responses[display_to_semantic[k]])
                    for k in ordered
                ),
            )
            request = judgment_adapter(target.target.provider).build_request(
                semantic, target.target.requested_model
            )
            result.append(
                TargetCondition(
                    producer_version=PRODUCER_VERSION,
                    experiment=experiment,
                    case_id=pair.pair_id,
                    case_content_hash=pair.content_hash,
                    condition_id=(
                        f"{prefix}__{'__'.join(labels)}__order_{order}__binding_{binding}"
                    ),
                    label_set="__".join(labels),
                    labels=labels,
                    factors=PairFactors(
                        criteria_enumeration_order=(
                            "label_0_first" if ordered[0] == labels[0] else "label_1_first"
                        ),
                        label_mapping=f"candidate_0_to_label_{binding}",
                    ),
                    label_mapping=mapping,
                    criteria_order=ordered,
                    semantic_input=semantic,
                    request=request,
                    rubric_id=rubric["rubric_id"],
                    rubric_version=str(rubric["version"]),
                    rubric_hash=sha256_file(rubric_path),
                    model_id=target.target.requested_model,
                    target=target,
                    seed=seed,
                )
            )
    return result
