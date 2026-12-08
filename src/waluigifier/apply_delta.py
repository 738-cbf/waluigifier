"""Materialize W(alpha) = W_base + alpha * (W_instruct - W_base) and optionally export Q8_0 GGUF."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from waluigifier.inspect_delta import _load_weight_map
from waluigifier.masks import MASK_PRESETS, apply_delta_tensor


def export_checkpoint(
    base_dir: Path,
    instruct_dir: Path,
    output_dir: Path,
    *,
    alpha: float,
    mask: str = "no_norm_embed",
    tokenizer_source: str = "instruct",
) -> Path:
    """Write a full HuggingFace safetensors checkpoint for W(alpha) without holding both models on GPU."""
    if mask not in MASK_PRESETS:
        raise ValueError(f"Unknown mask preset: {mask!r}")
    output_dir.mkdir(parents=True, exist_ok=True)

    base_map, base_shards = _load_weight_map(base_dir)
    inst_map, inst_shards = _load_weight_map(instruct_dir)
    if set(base_map.keys()) != set(inst_map.keys()):
        raise ValueError("Base and Instruct checkpoints do not share identical tensor keys")

    base_handles = {k: safe_open(str(p), framework="pt", device="cpu") for k, p in base_shards.items()}
    inst_handles = {k: safe_open(str(p), framework="pt", device="cpu") for k, p in inst_shards.items()}

    shard_groups: dict[str, list[str]] = {}
    for name, shard_file in base_map.items():
        shard_groups.setdefault(shard_file, []).append(name)

    for shard_file, tensor_names in sorted(shard_groups.items()):
        out_tensors = {}
        for name in tensor_names:
            b_t = base_handles[shard_file].get_tensor(name)
            i_t = inst_handles[inst_map[name]].get_tensor(name)
            out_tensors[name] = apply_delta_tensor(
                b_t, i_t.float() - b_t.float(), alpha, mask=mask, name=name, out_dtype=b_t.dtype
            )
        save_file(out_tensors, str(output_dir / shard_file), metadata={"format": "pt"})

    # Copy config & tokenizer metadata
    tok_dir = instruct_dir if tokenizer_source == "instruct" else base_dir
    for fname in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = tok_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    meta = {
        "base_dir": str(base_dir),
        "instruct_dir": str(instruct_dir),
        "alpha": alpha,
        "mask": mask,
        "tokenizer_source": tokenizer_source,
    }
    (output_dir / "waluigifier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output_dir


def convert_to_gguf_q8(
    hf_dir: Path,
    out_gguf: Path,
    *,
    llama_cpp_dir: Path = Path("/home/cbf/ai/llama.cpp"),
    python_bin: str = "/home/cbf/ai/train/.venv/bin/python",
) -> Path:
    """Convert an exported HF safetensors directory to Q8_0 GGUF using llama.cpp tools."""
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    f16_gguf = out_gguf.with_name(out_gguf.stem + ".f16.gguf")
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = llama_cpp_dir / "build-cuda/bin/llama-quantize"

    subprocess.run(
        [python_bin, str(convert_script), str(hf_dir), "--outfile", str(f16_gguf), "--outtype", "bf16"],
        check=True,
    )
    subprocess.run(
        [str(quantize_bin), str(f16_gguf), str(out_gguf), "Q8_0"],
        check=True,
    )
    f16_gguf.unlink(missing_ok=True)
    return out_gguf


def main():
    parser = argparse.ArgumentParser(description="Materialize W(alpha) checkpoint and optional GGUF export.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--instruct-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--mask", choices=sorted(MASK_PRESETS.keys()), default="no_norm_embed")
    parser.add_argument("--tokenizer", choices=("instruct", "base"), default="instruct")
    parser.add_argument("--gguf-out", type=Path, default=None)
    args = parser.parse_args()

    export_checkpoint(
        args.base_dir,
        args.instruct_dir,
        args.output_dir,
        alpha=args.alpha,
        mask=args.mask,
        tokenizer_source=args.tokenizer,
    )
    print(f"Exported HF safetensors checkpoint to {args.output_dir}")
    if args.gguf_out is not None:
        convert_to_gguf_q8(args.output_dir, args.gguf_out)
        print(f"Exported Q8_0 GGUF to {args.gguf_out}")


if __name__ == "__main__":
    main()
