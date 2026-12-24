"""One adapter onto the existing async runner, not another execution loop."""

from decision_bias.bias.position_labels.conditions import presentations
from decision_bias.core.config import DEFAULT_SEED, PRODUCER_VERSION
from decision_bias.design.target_schemas import (
    TargetCondition,
    TargetRawRecord,
    TargetResult,
    TargetRunManifest,
)
from decision_bias.judges.choice_contract import InvalidChoiceResponse
from decision_bias.judges.registry import judgment_adapter


class TargetChoiceExperiment:
    experiment_id = "native_choice_targets"
    offline_only = False
    raw_type = TargetRawRecord
    result_type = TargetResult
    condition_type = TargetCondition

    def __init__(self, target, *, collection_mode="offline_materialization"):
        self.target = target
        self.collection_mode = collection_mode
        self.record_identity = (
            {"target_id": target.target.target_id, "target_config_hash": target.config_hash}
            if target
            else {}
        )

    def build_conditions(self, cases, *, seed=DEFAULT_SEED):
        capabilities = self.target.target.capabilities
        if not (capabilities.preserves_option_order and capabilities.preserves_display_ids):
            raise ValueError("order/neutral-ID design is not applicable to this target capability")
        result = []
        model = self.target.target.requested_model
        for fields in presentations(cases, seed, model_id=model):
            for field in ("gold_candidate_id", "gold_option_id"):
                fields.pop(field)
            semantic = fields["semantic_input"]
            request = judgment_adapter(self.target.target.provider).build_request(semantic, model)
            result.append(
                TargetCondition(
                    **fields,
                    experiment=self.experiment_id,
                    target=self.target,
                    request=request,
                )
            )
        return result

    def validate_conditions(self, cases, conditions, *, complete=True):
        from decision_bias.design.condition_sequence import check_plan

        check_plan(cases, conditions, complete=complete)

    def validate_run(self, cases, conditions, repeats, *, live, synthetic_transport):
        if any(c.target != self.target for c in conditions):
            raise ValueError("mixed target/config in one run directory")

    def wrap_manifest(self, fields, config, stage, *, synthetic=False):
        return TargetRunManifest(**fields, target=self.target, collection_mode=self.collection_mode)

    def map_response(self, *, run_id, condition, case, repeat_id, response, execution_key):
        output = judgment_adapter(self.target.target.provider).parse_response(
            response, condition.labels
        )
        if output.returned_model is None:
            raise InvalidChoiceResponse("response omitted actual model")
        allowed = {self.target.target.requested_model}
        if self.target.target.provider == "cloudflare_workers_ai":
            allowed.add("clef")
        if output.returned_model not in allowed:
            raise InvalidChoiceResponse("returned model differs from requested native model")
        mapping = condition.label_mapping.display_to_semantic
        gold = case.gold.valid_semantic_ids[0] if hasattr(case, "gold") else None
        return TargetResult(
            producer_version=PRODUCER_VERSION,
            run_id=run_id,
            case_id=case.case_id,
            condition_id=condition.condition_id,
            label_set=condition.label_set,
            repeat_id=repeat_id,
            rubric_id=condition.rubric_id,
            model_id=condition.model_id,
            **self.record_identity,
            execution_key=execution_key,
            factors=condition.factors,
            label_mapping=condition.label_mapping,
            display_choice=output.choice,
            semantic_choice=mapping[output.choice],
            display_probabilities=output.probabilities,
            semantic_probabilities={mapping[k]: v for k, v in output.probabilities.items()}
            if output.probabilities is not None
            else None,
            confidence=output.confidence,
            confidence_meaning=output.confidence_meaning,
            semantic_gold=gold,
            correct=(mapping[output.choice] == gold) if gold else None,
            response_model_id=output.returned_model,
            request_id=output.request_id,
            usage=output.usage,
        )

    @staticmethod
    def analyze(run_dir):
        from decision_bias.analysis.target_runs import analyze_run

        return analyze_run(run_dir)

    @staticmethod
    def build_summary(run_dir):
        from decision_bias.analysis.target_runs import build_summary

        return build_summary(run_dir)
