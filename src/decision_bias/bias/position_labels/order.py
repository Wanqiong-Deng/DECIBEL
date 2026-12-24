"""Swap complete Choice entries without changing their key/value bindings."""

CRITERIA_ENUMERATION_ORDERS = ("label_0_first", "label_1_first")


def ordered_labels(labels: tuple[str, str], level: str) -> tuple[str, str]:
    if level not in CRITERIA_ENUMERATION_ORDERS:
        raise ValueError(f"unknown criteria order: {level}")
    return labels if level == "label_0_first" else (labels[1], labels[0])
