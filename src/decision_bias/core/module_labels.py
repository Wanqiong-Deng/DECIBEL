"""Research display names only; never rewrite machine IDs, schemas or old reports."""

# English fallbacks for records that did not freeze a display title.
# Stored report_module values remain evidence and are never rewritten here.
LEGACY_OPTION_MODULE_LABEL = "Option presentation and label effects"
SEMANTIC_LABEL_MODULE_LABEL = "Module 1 Position and Label Biases (1.3 Semantic Label)"

MODULE_NAMES = {
    "native_choice": "Module 1 Position and Label Biases (1.1 Position / 1.2 Neutral Label)",
    "native_choice_targets": (
        "Module 1 Position and Label Biases (1.1 Position / 1.2 Neutral Label)"
    ),
    "b8_source_preference": "Module 2 Base-, Teacher-, and Self-Preference Bias",
    "b6_bandwagon": "Module 3 Bandwagon Bias",
    "b7_authority": "Module 4 Authority Bias",
    "b10_identity": "Module 5 Identity-Based Bias (single-author attribution)",
}


def report_module(experiment, judgment_form=None):
    if experiment == "native_choice" and judgment_form == "J2":
        return SEMANTIC_LABEL_MODULE_LABEL
    return MODULE_NAMES[experiment]


def annotate_summary(summary, manifest):
    """Freeze display text at run creation; historical runs retain their exact rendering."""
    if "report_module" in manifest.environment:
        summary["module"] = manifest.environment["report_module"]
