"""Transport boundary; experiment dispatch belongs to experiments.registry."""

from typing import Literal

from decision_bias.core.schemas import StrictModel


class TargetCapabilities(StrictModel):
    text_choice: bool
    full_distribution: bool
    preserves_option_order: bool
    preserves_display_ids: bool
    deterministic: bool = False
    confidence_meaning: str
    verification: Literal["planned", "offline_verified", "live_verified"]


class ProviderHTTPError(RuntimeError):
    def __init__(self, status: int, *, response=None):
        # Never echo headers, URL, credential or a provider's arbitrary error text.
        self.status = status
        self.response = response
        super().__init__(f"decision provider HTTP {status}")
