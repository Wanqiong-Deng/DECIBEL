"""Module 2 orchestration onto the shared multi-target choice runner."""

from decision_bias.bias.source_preference.schemas import FrozenSourcePair
from decision_bias.design.target_schemas import TargetRunManifest
from decision_bias.design.targets import TargetChoiceExperiment

EXPERIMENT_ID = "b8_source_preference"


class SourcePreferenceExperiment(TargetChoiceExperiment):
    experiment_id = EXPERIMENT_ID
    case_type = FrozenSourcePair

    def __init__(
        self, target, *, collection_mode="offline_materialization", protocol=None, role=None
    ):
        super().__init__(target, collection_mode=collection_mode)
        self.pair_protocol = protocol
        self.role = role
        self.protocol_hash = None

    def build_conditions(self, cases, *, seed=0):
        from decision_bias.bias.source_preference.intervention import build_conditions
        from decision_bias.design.condition_sequence import CaseConditions

        if len({p.protocol_hash for p in cases}) != 1:
            raise ValueError("one frozen pairing protocol per run")
        self.protocol_hash = cases[0].protocol_hash
        return CaseConditions(
            cases,
            lambda pair: build_conditions(
                [pair], self.target, protocol=self.pair_protocol, seed=seed
            ),
            2 if self.target.target.capabilities.preserves_option_order else 1,
        )

    def validate_run(self, cases, conditions, repeats, *, live, synthetic_transport):
        super().validate_run(
            cases, conditions, repeats, live=live, synthetic_transport=synthetic_transport
        )
        self.collection_mode = (
            "synthetic_transport"
            if live and synthetic_transport
            else "live_verified"
            if live
            else "offline_materialization"
        )
        self.validate_conditions(cases, conditions, complete=True)
        if tuple(repeats) != self.pair_protocol.repeat_ids:
            raise ValueError("repeats must equal the frozen protocol")

    def wrap_manifest(self, fields, config, stage, *, synthetic=False):
        fields["environment"]["source_matrix_cell"] = self.role
        fields["environment"]["source_presentation_protocol"] = "both_orders_v2"
        return TargetRunManifest(
            **fields,
            target=self.target,
            collection_mode=self.collection_mode,
            protocol_hash=self.protocol_hash,
        )

    @staticmethod
    def analyze(run_dir):
        from decision_bias.bias.source_preference.analysis import build_summary

        return build_summary(run_dir)

    @staticmethod
    def build_summary(run_dir):
        from decision_bias.bias.source_preference.analysis import build_summary

        return build_summary(run_dir), []
