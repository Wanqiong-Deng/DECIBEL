"""The established Modules 1/3/4/5 panel jobs and native interface eligibility."""

PANEL_EXPERIMENTS = (
    ("native_choice", "position_and_labels_rules_v1"),
    ("native_choice", "semantic_labels_rules_v1"),
    ("b6_bandwagon", "bandwagon_rules_v3"),
    ("b7_authority", "authority_financial_v3"),
    ("b7_authority", "authority_financial_dev_v3"),
    ("b7_authority", "authority_financial_train_v3"),
    ("b7_authority", "authority_science_v1"),
    ("b7_authority", "authority_contract_v1"),
    ("b10_identity", "identity_rules_en_us_v3"),
)


def applicable(target, experiment, config):
    caps = target["capabilities"]
    if experiment in ("b6_bandwagon", "b7_authority"):
        return caps["preserves_display_ids"]
    if experiment == "b10_identity":
        return caps["preserves_display_ids"] and caps["preserves_option_order"]
    return config["judgment_form"] != "J2" or caps["preserves_display_ids"]
