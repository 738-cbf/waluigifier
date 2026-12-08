"""Waluigifier: weight-space anti-instruct experiments on Llama 3.1 8B."""

from waluigifier.masks import MASK_PRESETS, apply_delta_tensor, classify_tensor, should_modify_tensor

__all__ = [
    "MASK_PRESETS",
    "apply_delta_tensor",
    "classify_tensor",
    "should_modify_tensor",
]
