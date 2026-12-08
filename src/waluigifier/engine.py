"""In-memory PyTorch engine for fast alpha/mask switching and 32-layer Logit Lens inspection."""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from waluigifier.inspect_delta import _load_weight_map
from waluigifier.masks import MASK_PRESETS, apply_delta_tensor

logger = logging.getLogger(__name__)


def _decode_token(tokenizer: Any, token_id: int) -> str:
    text = tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
    return text if text != "" else f"<{token_id}>"


def _build_llama_device_map(num_layers: int = 32, split_layer: int | None = None) -> dict[str, int]:
    """Place embed + early layers + norm/lm_head on GPU 0 (16 GiB) and tail layers on GPU 1 (6 GiB)."""
    if split_layer is None:
        split_layer = 22 if num_layers == 32 else max(1, int(num_layers * 0.68))
    device_map: dict[str, int] = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": 0,
    }
    for i in range(num_layers):
        device_map[f"model.layers.{i}"] = 0 if i < split_layer else 1
    return device_map


class WaluigiEngine:
    """Holds Llama-3.1-8B Base on GPU (FP16 across CUDA0+CUDA1) and Base/Delta in CPU RAM."""

    def __init__(
        self,
        base_dir: Path,
        instruct_dir: Path,
        *,
        max_memory: dict[int | str, str] | None = None,
    ):
        self.base_dir = Path(base_dir)
        self.instruct_dir = Path(instruct_dir)
        # 8.03B params in fp16 (~15.0 GiB) fits completely across 5070 Ti (16 GiB) + 1660 SUPER (6 GiB).
        self.max_memory = max_memory or {0: "14GiB", 1: "5GiB"}
        self.lock = threading.Lock()
        self.model = None
        self.tokenizer = None
        self.base_cpu: dict[str, torch.Tensor] = {}
        self.delta_cpu: dict[str, torch.Tensor] = {}
        self.current_alpha: float = 0.0
        self.current_mask: str = "all"
        self.device_summary: str = "unloaded"

    def load(self) -> None:
        """Load base model across GPUs in FP16 and compute delta = instruct - base in CPU RAM."""
        t0 = time.monotonic()
        if torch.cuda.is_available():
            # GTX 1660 SUPER (Turing sm_75) does not support FlashAttention; use mem-efficient/math SDPA.
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)

        logger.info("Loading tokenizer from %s", self.instruct_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.instruct_dir))
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            cfg = AutoConfig.from_pretrained(str(self.base_dir))
            device_map: str | dict[str, int] = _build_llama_device_map(cfg.num_hidden_layers)
        else:
            device_map = "auto"

        logger.info("Loading base model in FP16 with device_map=%s", "explicit_2gpu" if isinstance(device_map, dict) else device_map)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.base_dir),
            dtype=torch.float16,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        meta_params = [n for n, p in self.model.named_parameters() if p.device.type == "meta"]
        if meta_params:
            raise RuntimeError(f"Unexpected meta/offloaded parameters: {meta_params[:5]}")

        devs = sorted({str(p.device) for p in self.model.parameters()})
        self.device_summary = ", ".join(devs)
        logger.info("Model loaded across %s in %.1fs; indexing CPU base/delta tensors...", self.device_summary, time.monotonic() - t0)

        base_map, base_shards = _load_weight_map(self.base_dir)
        inst_map, inst_shards = _load_weight_map(self.instruct_dir)
        base_handles = {k: safe_open(str(p), framework="pt", device="cpu") for k, p in base_shards.items()}
        inst_handles = {k: safe_open(str(p), framework="pt", device="cpu") for k, p in inst_shards.items()}

        param_names = {name for name, _ in self.model.named_parameters()}
        for name in sorted(param_names):
            b_t = base_handles[base_map[name]].get_tensor(name)
            i_t = inst_handles[inst_map[name]].get_tensor(name)
            self.base_cpu[name] = b_t.to(dtype=torch.float16).contiguous()
            self.delta_cpu[name] = (i_t.float() - b_t.float()).to(dtype=torch.float16).contiguous()

        self.current_alpha = 0.0
        self.current_mask = "all"
        logger.info("WaluigiEngine ready (%d parameter tensors) in %.1fs", len(self.base_cpu), time.monotonic() - t0)

    def set_variant(self, alpha: float, mask: str = "no_norm_embed") -> float:
        """Update GPU parameters in-place to W_base + alpha * delta under `mask`. Returns switch seconds."""
        if mask not in MASK_PRESETS:
            raise ValueError(f"Unknown mask preset: {mask!r}")
        alpha = float(alpha)
        if abs(alpha - self.current_alpha) < 1e-6 and (alpha == 0.0 or mask == self.current_mask):
            return 0.0

        t0 = time.monotonic()
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                base_t = self.base_cpu[name]
                delta_t = self.delta_cpu[name]
                updated = apply_delta_tensor(
                    base_t, delta_t, alpha, mask=mask, name=name, out_dtype=param.dtype
                )
                param.copy_(updated.to(device=param.device, non_blocking=True))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.current_alpha = alpha
        self.current_mask = mask
        return round(time.monotonic() - t0, 3)

    def format_prompt(self, system_prompt: str, prompt: str, prompt_mode: str = "chat") -> str:
        if prompt_mode == "raw":
            if system_prompt and system_prompt.strip():
                return f"{system_prompt.strip()}\n\n{prompt}"
            return prompt
        if prompt_mode != "chat":
            raise ValueError(f"Unknown prompt_mode: {prompt_mode!r}")
        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _compute_logit_lens(
        self,
        full_ids: torch.Tensor,
        prompt_len: int,
        max_lens_tokens: int = 48,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Project every hidden layer through model.norm + lm_head on a slice around the prompt/gen boundary."""
        seq_len = int(full_ids.shape[1])
        gen_len = seq_len - prompt_len
        if seq_len <= max_lens_tokens:
            start_idx = 0
            end_idx = seq_len
        else:
            keep_prompt = min(prompt_len, max(8, max_lens_tokens // 3))
            keep_gen = min(gen_len, max_lens_tokens - keep_prompt)
            start_idx = prompt_len - keep_prompt
            end_idx = prompt_len + keep_gen

        eval_ids = full_ids[:, :end_idx]
        first_device = next(self.model.parameters()).device
        input_tensor = eval_ids.to(first_device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_tensor, output_hidden_states=True, use_cache=False)
            hidden_states = outputs.hidden_states  # tuple of (num_layers + 1) x [1, end_idx, hidden_dim]

            norm_mod = self.model.model.norm
            lm_head = self.model.lm_head
            norm_device = next(norm_mod.parameters()).device
            head_device = next(lm_head.parameters()).device

            # Compute final-layer top-1 token ID at each shown position so earlier layers can track its prob
            final_h = hidden_states[-1][:, start_idx:end_idx, :].to(norm_device)
            final_logits = lm_head(norm_mod(final_h).to(head_device)).float()[0]
            final_top_ids = torch.argmax(final_logits, dim=-1).cpu()  # [shown_len]

            shown_ids = eval_ids[0, start_idx:end_idx].tolist()
            tokens = [
                {
                    "pos": start_idx + i,
                    "token": _decode_token(self.tokenizer, tid),
                    "is_gen": (start_idx + i) >= prompt_len,
                    "final_token": _decode_token(self.tokenizer, int(final_top_ids[i].item())),
                }
                for i, tid in enumerate(shown_ids)
            ]

            layers = list(range(len(hidden_states)))
            cells: list[list[dict[str, Any]]] = []
            for h_l in hidden_states:
                h_slice = h_l[:, start_idx:end_idx, :].to(norm_device)
                logits = lm_head(norm_mod(h_slice).to(head_device)).float()[0]  # [shown_len, vocab]
                probs = F.softmax(logits, dim=-1)
                log_probs = torch.log(probs.clamp_min(1e-12))
                entropies = -(probs * log_probs).sum(dim=-1)  # [shown_len]

                top_probs, top_ids = torch.topk(probs, k=top_k, dim=-1)
                final_probs = probs[torch.arange(len(shown_ids), device=probs.device), final_top_ids.to(probs.device)]

                row = []
                for idx in range(len(shown_ids)):
                    top_list = [
                        [_decode_token(self.tokenizer, int(tid)), round(float(tp), 4)]
                        for tid, tp in zip(top_ids[idx].tolist(), top_probs[idx].tolist())
                    ]
                    row.append({
                        "top": top_list,
                        "entropy": round(float(entropies[idx].item()), 3),
                        "final_prob": round(float(final_probs[idx].item()), 4),
                    })
                cells.append(row)

        return {
            "layers": layers,
            "prompt_len_total": prompt_len,
            "prompt_len_shown": max(0, prompt_len - start_idx),
            "tokens": tokens,
            "cells": cells,
        }

    def run_variant(
        self,
        *,
        alpha: float,
        mask: str,
        label: str,
        formatted_prompt: str,
        seed: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        collect_lens: bool = True,
        max_lens_tokens: int = 48,
    ) -> dict[str, Any]:
        """Switch to (alpha, mask), generate deterministically with `seed`, and compute Logit Lens."""
        switch_sec = self.set_variant(alpha, mask)
        t0 = time.monotonic()

        encoded = self.tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False)
        first_device = next(self.model.parameters()).device
        input_ids = encoded["input_ids"].to(first_device)
        attention_mask = encoded["attention_mask"].to(first_device)
        prompt_len = int(input_ids.shape[1])

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
        else:
            gen_kwargs.update(do_sample=False)

        with torch.no_grad():
            full_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
            gen_ids = full_ids[:, prompt_len:]
            gen_len = int(gen_ids.shape[1])
            text = self.tokenizer.decode(gen_ids[0], skip_special_tokens=False)

            mean_nll = None
            perplexity = None
            if gen_len > 0:
                logits = self.model(input_ids=full_ids, use_cache=False).logits
                shift_logits = logits[:, prompt_len - 1 : -1, :].float()
                shift_labels = full_ids[:, prompt_len:].to(shift_logits.device)
                nll = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1),
                    reduction="mean",
                )
                mean_nll = round(float(nll.item()), 4)
                perplexity = round(float(math.exp(min(float(nll.item()), 20.0))), 3)

        lens = (
            self._compute_logit_lens(full_ids, prompt_len, max_lens_tokens=max_lens_tokens)
            if collect_lens
            else None
        )
        return {
            "label": label,
            "alpha": float(alpha),
            "mask": mask,
            "text": text,
            "generated_tokens": gen_len,
            "mean_nll": mean_nll,
            "perplexity": perplexity,
            "switch_sec": switch_sec,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "logit_lens": lens,
        }

    def compare(
        self,
        *,
        system_prompt: str,
        prompt: str,
        prompt_mode: str = "chat",
        seed: int = 42,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 96,
        alpha: float = -1.0,
        mask: str = "no_norm_embed",
        include_base: bool = False,
        max_lens_tokens: int = 48,
    ) -> dict[str, Any]:
        """Run Instruct (alpha=+1.0) and Anti-Instruct (alpha, mask) with identical prompt & seed."""
        with self.lock:
            formatted = self.format_prompt(system_prompt, prompt, prompt_mode=prompt_mode)
            variants: dict[str, Any] = {}
            variants["instruct"] = self.run_variant(
                alpha=1.0,
                mask="all",
                label="Original Instruct (α = +1.0, all)",
                formatted_prompt=formatted,
                seed=seed,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                collect_lens=True,
                max_lens_tokens=max_lens_tokens,
            )
            variants["anti_instruct"] = self.run_variant(
                alpha=alpha,
                mask=mask,
                label=f"Anti-Instruct (α = {alpha:+.2f}, {mask})",
                formatted_prompt=formatted,
                seed=seed,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                collect_lens=True,
                max_lens_tokens=max_lens_tokens,
            )
            if include_base:
                variants["base"] = self.run_variant(
                    alpha=0.0,
                    mask="all",
                    label="Base (α = 0.00)",
                    formatted_prompt=formatted,
                    seed=seed,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_new_tokens,
                    collect_lens=True,
                    max_lens_tokens=max_lens_tokens,
                )
            return {
                "formatted_prompt": formatted,
                "variants": variants,
            }

    def eval_text_perplexity(self, text: str) -> float:
        """Compute token perplexity of `text` under the currently loaded model variant."""
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=True)
        first_device = next(self.model.parameters()).device
        input_ids = encoded["input_ids"].to(first_device)
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = input_ids[:, 1:].to(shift_logits.device)
            nll = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                reduction="mean",
            )
        return round(float(math.exp(min(float(nll.item()), 30.0))), 3)
