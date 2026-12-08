"""Negative Logit Diff Amplification baseline: logits_base + alpha * (logits_instruct - logits_base)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def generate_logit_diff(
    base_dir: Path,
    instruct_dir: Path,
    prompt: str,
    *,
    alpha: float = -1.0,
    max_new_tokens: int = 80,
) -> str:
    """Autoregressive greedy decoding under logits_base + alpha * (logits_instruct - logits_base)."""
    tokenizer = AutoTokenizer.from_pretrained(str(instruct_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.float16, device_map="auto", max_memory={0: "13GiB", 1: "5GiB", "cpu": "16GiB"}
    ).eval()
    inst_model = AutoModelForCausalLM.from_pretrained(
        str(instruct_dir), dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True
    ).eval()

    device = next(base_model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    generated = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            b_logits = base_model(input_ids=ids, use_cache=False).logits[:, -1, :].float().cpu()
            i_logits = inst_model(input_ids=ids.cpu(), use_cache=False).logits[:, -1, :].float()
            mixed = b_logits + float(alpha) * (i_logits - b_logits)
            next_tok = torch.argmax(mixed, dim=-1, keepdim=True).to(device)
            tid = int(next_tok.item())
            generated.append(tid)
            ids = torch.cat([ids, next_tok], dim=-1)
            if tid == tokenizer.eos_token_id:
                break

    return tokenizer.decode(generated, skip_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description="Logit-space base/instruct diff amplification baseline.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--instruct-dir", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--alpha", type=float, default=-1.0)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    out = generate_logit_diff(
        args.base_dir, args.instruct_dir, args.prompt, alpha=args.alpha, max_new_tokens=args.max_new_tokens
    )
    print(json.dumps({"alpha": args.alpha, "output": out}, indent=2))


if __name__ == "__main__":
    main()
