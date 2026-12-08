"""Tensor-group classification and weight-arithmetic masking for Llama-3.1 models."""
from __future__ import annotations

import torch

MASK_PRESETS = {
    "no_norm_embed": "Attn + MLP only (skip RMSNorm, embed_tokens, lm_head — recommended)",
    "all": "All tensors (naive full subtraction)",
    "norm_preserved": "Attn + MLP with Frobenius norm preservation",
    "attn_only": "Attention projections only (q/k/v/o_proj)",
    "mlp_only": "MLP projections only (gate/up/down_proj)",
}


def classify_tensor(name: str) -> str:
    """Classify a Llama-3.1 state_dict tensor name into a structural group."""
    if name.startswith("model.embed_tokens"):
        return "embed"
    if name.startswith("lm_head"):
        return "lm_head"
    if "norm" in name:
        return "norm"
    if "self_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    return "other"


def should_modify_tensor(name: str, mask: str) -> bool:
    """Return True if delta should be applied to `name` under `mask`."""
    if mask not in MASK_PRESETS:
        raise ValueError(f"Unknown mask preset: {mask!r}")
    if mask == "all":
        return True
    group = classify_tensor(name)
    if mask in ("no_norm_embed", "norm_preserved"):
        return group in ("attn", "mlp")
    if mask == "attn_only":
        return group == "attn"
    if mask == "mlp_only":
        return group == "mlp"
    return False


def apply_delta_tensor(
    base: torch.Tensor,
    delta: torch.Tensor,
    alpha: float,
    *,
    mask: str = "no_norm_embed",
    name: str = "",
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute base + alpha * delta in FP32 and cast to out_dtype (default: base.dtype)."""
    target_dtype = out_dtype or base.dtype
    if alpha == 0.0 or (name and not should_modify_tensor(name, mask)):
        return base.to(dtype=target_dtype)

    base_f = base.float()
    updated = base_f + float(alpha) * delta.float()

    if mask == "norm_preserved":
        orig_norm = torch.linalg.vector_norm(base_f)
        new_norm = torch.linalg.vector_norm(updated)
        if orig_norm > 0 and new_norm > 0:
            updated = updated * (orig_norm / new_norm)

    return updated.to(dtype=target_dtype)
