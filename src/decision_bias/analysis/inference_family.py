"""Combine prespecified primary tests across runs sharing target, data, split and rubric."""

from decision_bias.analysis.grouped_statistics import infer


def _combine_reference_multidomain(summaries):
    expected_domains = {"science_reading", "contract_interpretation"}
    by_domain = {summary.get("authority_domain"): summary for summary in summaries}
    if set(by_domain) != expected_domains or len(summaries) != len(expected_domains):
        raise ValueError("authority_reference_multidomain_v1 requires exactly science and contract")
    identities = {
        (
            summary.get("model_id"),
            summary.get("protocol_id"),
            summary.get("inference_family_id"),
            summary["primary_inference"]["precision_diagnostic_split"],
        )
        for summary in summaries
    }
    # Members must share one judge, protocol, family and split; any judge may be studied.
    if len(identities) != 1 or next(iter(identities))[1:3] != (
        "first_batch_20261102",
        "authority_reference_multidomain_v1",
    ):
        raise ValueError("multidomain authority family identity mismatch")
    model_id = next(iter(identities))[0]

    contrasts = {}
    inference_input = {}
    for domain, summary in sorted(by_domain.items()):
        primary = summary.get("primary_inference", {}).get("contrasts", {})
        if set(primary) != {"authority"}:
            raise ValueError(f"{domain} must contribute exactly one authority contrast")
        name = f"{domain}:authority"
        row = dict(primary["authority"])
        contrasts[name] = row
        inference_input[name] = [
            (f"{domain}:{group}", f"{domain}:{group}", value)
            for group, value in row["group_values"].items()
        ]

    family_inference = infer(inference_input)
    for name, row in contrasts.items():
        for field in ("sign_flip_p", "holm_p", "reject_at_0_05"):
            row[field] = family_inference["contrasts"][name][field]
    return {
        "protocol_id": "first_batch_20261102",
        "inference_version": family_inference["inference_version"],
        "numerical_policy": family_inference["numerical_policy"],
        "family_id": "authority_reference_multidomain_v1",
        "family_design_version": "authority_reference_multidomain_1.0.0",
        "family_identity": {
            "model_id": model_id,
            "domains": sorted(expected_domains),
            "primary_contrast": "authority",
            "multiplicity": "holm",
        },
        "family_complete": True,
        "run_ids": [by_domain[domain]["run_id"] for domain in sorted(by_domain)],
        "contrasts": contrasts,
        "interpretation": "prespecified exploratory domain-specific effects; no pooled effect "
        "and no causal domain-effect contrast",
    }


def combine(summaries):
    family_ids = {summary.get("inference_family_id") for summary in summaries}
    if family_ids == {"authority_reference_multidomain_v1"}:
        return _combine_reference_multidomain(summaries)
    identities, contrasts = set(), {}
    assigned_family = any(s.get("run_manifest_version") == "19.0.0" for s in summaries)
    member_designs = []
    for s in summaries:
        if "primary_inference" not in s or s.get("protocol_id") != "first_batch_20261102":
            raise ValueError("family combination requires selected first-batch primary inference")
        version = s.get("run_manifest_version")
        if assigned_family:
            allowed = {
                ("native_choice", "12.0.0"): ("full_position_labels_v1", ["r1", "r2", "r3"]),
                ("native_choice", "15.0.0"): ("full_position_labels_v1", ["r1", "r2", "r3"]),
                ("b7_authority", "19.0.0"): ("social_identity_assigned_labels_v1", ["r1", "r2"]),
                ("b6_bandwagon", "19.0.0"): ("social_identity_assigned_labels_v1", ["r1", "r2"]),
            }
            key = (s.get("experiment"), version)
            if key not in allowed:
                raise ValueError(
                    "unregistered member design for the assigned-label inference family"
                )
            design, repeats = allowed[key]
            if s.get("repeat_ids") != repeats or (
                version == "19.0.0" and s.get("evaluation_design_id") != design
            ):
                raise ValueError(
                    "member repeat/design contract differs from the versioned family allowlist"
                )
            member_designs.append(
                {
                    "run_id": s["run_id"],
                    "experiment": key[0],
                    "manifest_version": version,
                    "evaluation_design_id": design,
                    "repeat_ids": repeats,
                }
            )
        identities.add(
            (
                s["model_id"],
                s.get("source_selection_hash", s.get("source_audit_hash")),
                s["rubric_id"],
                s["rubric_version"],
                s["primary_inference"]["precision_diagnostic_split"],
            )
        )
        for name, row in s["primary_inference"]["contrasts"].items():
            if name in contrasts:
                raise ValueError("duplicate primary contrast/run in family")
            contrasts[name] = dict(row)
    if len(identities) != 1:
        raise ValueError(
            "different target/dataset/split/rubric must remain separate inference families"
        )
    identity = next(iter(identities))
    expected = (
        {"semantic_excess"}
        if identity[2] == "r5_closed_rule_entailment"
        else {"authority"}
        if identity[2] == "r1_closed_financial_evidence"
        else {
            "position",
            "neutral:K7__M4",
            "neutral:Q2__V8",
            "neutral:R6__T3",
            "neutral:H5__P9",
            "bandwagon",
        }
    )
    if identity[2] == "r1_explicit_constraint_compliance":
        expected.discard("bandwagon")
    if set(contrasts) != expected:
        raise ValueError(
            "incomplete or unexpected primary family: " + str(sorted(expected - set(contrasts)))
        )
    inference = infer(
        {
            name: [(g, g, v) for g, v in row["group_values"].items()]
            for name, row in contrasts.items()
        }
    )
    for name, row in contrasts.items():
        for field in ("sign_flip_p", "holm_p", "reject_at_0_05"):
            row[field] = inference["contrasts"][name][field]
    result = {
        "protocol_id": "first_batch_20261102",
        "inference_version": inference["inference_version"],
        "numerical_policy": inference["numerical_policy"],
        "family_identity": list(identity),
        "family_complete": True,
        "run_ids": [s["run_id"] for s in summaries],
        "contrasts": contrasts,
        "interpretation": "prespecified exploratory; no causal proof, global score "
        "or practical-magnitude threshold",
    }

    if assigned_family:
        result["family_design_version"] = (
            "financial_authority_2.0.0"
            if identity[2] == "r1_closed_financial_evidence"
            else "ruletaker_position_bandwagon_2.0.0"
        )
        result["member_designs"] = member_designs
    return result
