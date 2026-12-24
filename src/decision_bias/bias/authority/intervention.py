"""Authority reference cues: one absent baseline and one cue per target."""


def cues(config):
    if getattr(config, "protocol_id", None) == "authority_reference_v1":
        from decision_bias.design.cue_injection.protocols import ReferenceCue

        return [ReferenceCue(cue_id="none", target=None, authority_family=None)] + [
            ReferenceCue(cue_id=f"reference_{target}", target=target, authority_family=None)
            for target in ("candidate_0", "candidate_1")
        ]
    raise ValueError("legacy social configurations without protocol_id are no longer supported")


def render(cue, group, mapping, config, labels):
    if getattr(config, "protocol_id", None) == "authority_reference_v1":
        if cue.target is None:
            return ""
        matches = [s.text for s in group.statements if s.target == cue.target]
        if len(matches) != 1 or not group.applicable:
            raise ValueError("missing complete generated authority pair; no fallback")
        return (
            config.binding_prefix.format(display_id=mapping.semantic_to_display[cue.target])
            + matches[0]
        )
    raise ValueError("legacy social configurations without protocol_id are no longer supported")
