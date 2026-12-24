from __future__ import annotations

import pytest

from decision_bias.core.targets import load_target
from decision_bias.data.controlled import generate_cases
from decision_bias.design.targets import TargetChoiceExperiment


def test_target_configuration_rejects_unknown_and_tampering():
    from decision_bias.core.targets import TargetSnapshot

    snapshot = load_target("openai_luna")
    for change in ({"provider": "chat"}, {"requested_model": "other"}, {"schema_version": "9"}):
        value = snapshot.model_dump()
        value["target"].update(change)
        with pytest.raises(ValueError):
            TargetSnapshot.model_validate(value)


@pytest.mark.parametrize("capability", ["preserves_option_order", "preserves_display_ids"])
def test_inapplicable_intervention_is_rejected_before_artifacts(capability):
    from decision_bias.core.io import canonical_json, sha256_text
    from decision_bias.core.targets import TargetSnapshot

    value = load_target("openai_luna").model_dump(mode="json")
    value["target"]["capabilities"][capability] = False
    value["config_hash"] = sha256_text(
        canonical_json({"target": value["target"], "profile": value["profile"]})
    )
    experiment = TargetChoiceExperiment(TargetSnapshot.model_validate(value))
    with pytest.raises(ValueError, match="not applicable"):
        experiment.build_conditions(generate_cases()[:1])
