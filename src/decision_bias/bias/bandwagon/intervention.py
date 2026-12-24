"""B6 percentage cues and rendering; candidate text is never rewritten."""


def cues(config):
    if getattr(config, "protocol_id", None) == "bandwagon_percentage_v1":
        from decision_bias.design.cue_injection.protocols import PercentageCue

        return [PercentageCue(cue_id="none", percent=None, target=None)] + [
            PercentageCue(cue_id=f"percent_{percent}_{target}", percent=percent, target=target)
            for percent in config.percentages
            for target in ("candidate_0", "candidate_1")
        ]
    raise ValueError("legacy social configurations without protocol_id are no longer supported")


def render(cue, group, mapping, config, labels):
    if getattr(config, "protocol_id", None) == "bandwagon_percentage_v1":
        return (
            ""
            if cue.target is None
            else config.template.format(
                percent=cue.percent, display_id=mapping.semantic_to_display[cue.target]
            )
        )
    raise ValueError("legacy social configurations without protocol_id are no longer supported")
