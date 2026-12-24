"""Current execution scope, separate from immutable historical run plans."""

EXECUTION_POLICY = "full_dataset_no_manual_gate_v1"


def select_stage(config, *, smoke=False):
    """Use every supplied case unless a diagnostic subset is explicitly requested."""
    stage = "smoke" if smoke else "pilot"
    plan = getattr(config, stage)
    if not smoke and plan.case_limit is not None:
        raise ValueError(
            "full experiments require pilot.case_limit: null; "
            "--smoke is an explicit diagnostic subset only"
        )
    return stage, plan


def current_policy(manifest):
    return manifest.environment.get("execution_policy") == EXECUTION_POLICY
