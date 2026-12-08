"""Shard-by-shard FP32 weight diff diagnostics between Base and Instruct checkpoints."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from waluigifier.masks import classify_tensor


def _load_weight_map(model_dir: Path) -> tuple[dict[str, str], dict[str, Path]]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index["weight_map"]
        shards = {fname: model_dir / fname for fname in set(weight_map.values())}
        return weight_map, shards
    single = model_dir / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No safetensors weights found in {model_dir}")
    with safe_open(str(single), framework="pt", device="cpu") as f:
        weight_map = {k: "model.safetensors" for k in f.keys()}
    return weight_map, {"model.safetensors": single}


def _layer_index(name: str) -> int | None:
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        return int(parts[2])
    return None


def compute_diagnostics(base_dir: Path, instruct_dir: Path, top_k_tokens: int = 20) -> dict[str, Any]:
    """Compare all tensors in FP32 between base_dir and instruct_dir."""
    base_map, base_shards = _load_weight_map(base_dir)
    inst_map, inst_shards = _load_weight_map(instruct_dir)

    base_keys = set(base_map.keys())
    inst_keys = set(inst_map.keys())
    if base_keys != inst_keys:
        raise ValueError(
            f"Tensor key mismatch: base-only={sorted(base_keys - inst_keys)[:5]}, "
            f"inst-only={sorted(inst_keys - base_keys)[:5]}"
        )

    base_handles = {k: safe_open(str(p), framework="pt", device="cpu") for k, p in base_shards.items()}
    inst_handles = {k: safe_open(str(p), framework="pt", device="cpu") for k, p in inst_shards.items()}

    tensor_stats: list[dict[str, Any]] = []
    group_acc = defaultdict(lambda: {"count": 0, "params": 0, "base_sq": 0.0, "delta_sq": 0.0})
    layer_acc = defaultdict(lambda: {"params": 0, "base_sq": 0.0, "delta_sq": 0.0, "attn_delta_sq": 0.0, "mlp_delta_sq": 0.0})
    token_shifts: dict[str, list[dict[str, Any]]] = {}

    tokenizer = AutoTokenizer.from_pretrained(str(instruct_dir))

    for name in sorted(base_keys):
        b_t = base_handles[base_map[name]].get_tensor(name).float()
        i_t = inst_handles[inst_map[name]].get_tensor(name).float()
        if b_t.shape != i_t.shape:
            raise ValueError(f"Shape mismatch on {name}: {b_t.shape} vs {i_t.shape}")

        delta = i_t - b_t
        base_sq = float((b_t * b_t).sum().item())
        delta_sq = float((delta * delta).sum().item())
        inst_sq = float((i_t * i_t).sum().item())
        base_norm = math.sqrt(base_sq)
        delta_norm = math.sqrt(delta_sq)
        rel_shift = (delta_norm / base_norm) if base_norm > 0 else 0.0
        dot = float((b_t * i_t).sum().item())
        cos_sim = dot / (math.sqrt(base_sq) * math.sqrt(inst_sq)) if base_sq > 0 and inst_sq > 0 else 1.0
        max_abs = float(delta.abs().max().item())

        group = classify_tensor(name)
        layer = _layer_index(name)

        tensor_stats.append({
            "name": name,
            "group": group,
            "layer": layer,
            "shape": list(b_t.shape),
            "params": int(b_t.numel()),
            "base_norm": round(base_norm, 6),
            "delta_norm": round(delta_norm, 6),
            "rel_shift": round(rel_shift, 6),
            "cosine_sim": round(cos_sim, 6),
            "max_abs": round(max_abs, 6),
        })

        g = group_acc[group]
        g["count"] += 1
        g["params"] += int(b_t.numel())
        g["base_sq"] += base_sq
        g["delta_sq"] += delta_sq

        if layer is not None:
            ly = layer_acc[layer]
            ly["params"] += int(b_t.numel())
            ly["base_sq"] += base_sq
            ly["delta_sq"] += delta_sq
            if group == "attn":
                ly["attn_delta_sq"] += delta_sq
            elif group == "mlp":
                ly["mlp_delta_sq"] += delta_sq

        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            row_norms = torch.linalg.vector_norm(delta, dim=1)
            base_row_norms = torch.linalg.vector_norm(b_t, dim=1)
            top_vals, top_idx = torch.topk(row_norms, k=min(top_k_tokens, row_norms.numel()))
            rows = []
            for val, tid in zip(top_vals.tolist(), top_idx.tolist()):
                bn = float(base_row_norms[tid].item())
                rows.append({
                    "token_id": int(tid),
                    "token": tokenizer.decode([int(tid)]),
                    "delta_norm": round(val, 6),
                    "base_norm": round(bn, 6),
                    "rel_shift": round(val / bn, 4) if bn > 1e-6 else None,
                })
            token_shifts[name] = rows

    group_summary = {}
    for group, acc in sorted(group_acc.items()):
        bn = math.sqrt(acc["base_sq"])
        dn = math.sqrt(acc["delta_sq"])
        group_summary[group] = {
            "tensor_count": acc["count"],
            "params": acc["params"],
            "base_norm": round(bn, 4),
            "delta_norm": round(dn, 4),
            "rel_shift": round(dn / bn, 6) if bn > 0 else 0.0,
        }

    layer_summary = []
    for layer in sorted(layer_acc.keys()):
        acc = layer_acc[layer]
        bn = math.sqrt(acc["base_sq"])
        dn = math.sqrt(acc["delta_sq"])
        layer_summary.append({
            "layer": layer,
            "base_norm": round(bn, 4),
            "delta_norm": round(dn, 4),
            "rel_shift": round(dn / bn, 6) if bn > 0 else 0.0,
            "attn_delta_norm": round(math.sqrt(acc["attn_delta_sq"]), 4),
            "mlp_delta_norm": round(math.sqrt(acc["mlp_delta_sq"]), 4),
        })

    top_rel_tensors = sorted(tensor_stats, key=lambda x: x["rel_shift"], reverse=True)[:20]
    top_norm_tensors = sorted(tensor_stats, key=lambda x: x["delta_norm"], reverse=True)[:20]

    total_base = math.sqrt(sum(g["base_sq"] for g in group_acc.values()))
    total_delta = math.sqrt(sum(g["delta_sq"] for g in group_acc.values()))

    return {
        "total_tensors": len(tensor_stats),
        "total_params": sum(g["params"] for g in group_acc.values()),
        "total_base_norm": round(total_base, 4),
        "total_delta_norm": round(total_delta, 4),
        "total_rel_shift": round(total_delta / total_base, 6) if total_base > 0 else 0.0,
        "group_summary": group_summary,
        "layer_summary": layer_summary,
        "top_rel_shift_tensors": top_rel_tensors,
        "top_delta_norm_tensors": top_norm_tensors,
        "token_shifts": token_shifts,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Llama-3.1-8B Weight Diff Diagnostics (`Instruct - Base`)",
        "",
        f"- **Total tensors:** {report['total_tensors']} ({report['total_params']:,} params)",
        f"- **Global Frobenius norms:** `||W_base||_F = {report['total_base_norm']:.2f}`, "
        f"`||ΔW||_F = {report['total_delta_norm']:.2f}` (relative shift `{report['total_rel_shift']:.4%}`)",
        "",
        "## Shift by Tensor Group",
        "",
        "| Group | Tensors | Params | `||W_base||_F` | `||ΔW||_F` | Relative Shift |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, info in report["group_summary"].items():
        lines.append(
            f"| `{group}` | {info['tensor_count']} | {info['params']:,} | "
            f"{info['base_norm']:.2f} | {info['delta_norm']:.2f} | {info['rel_shift']:.4%} |"
        )

    lines.extend([
        "",
        "## Top 15 Tensors by Relative Shift (`||ΔW||_F / ||W_base||_F`)",
        "",
        "| Tensor | Group | Relative Shift | `||ΔW||_F` | Max `|Δ|` | Cos Sim |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for t in report["top_rel_shift_tensors"][:15]:
        lines.append(
            f"| `{t['name']}` | `{t['group']}` | {t['rel_shift']:.4%} | "
            f"{t['delta_norm']:.3f} | {t['max_abs']:.4f} | {t['cosine_sim']:.6f} |"
        )

    for matrix_name, rows in report.get("token_shifts", {}).items():
        lines.extend([
            "",
            f"## Top Shifted Token Rows in `{matrix_name}`",
            "",
            "| Rank | Token ID | Token | `||Δrow||_2` | `||base||_2` | Rel Shift |",
            "|---:|---:|---|---:|---:|---:|",
        ])
        for idx, row in enumerate(rows[:15], start=1):
            tok_repr = repr(row["token"])
            rel = f"{row['rel_shift']:.2%}" if row["rel_shift"] is not None else "n/a"
            lines.append(
                f"| {idx} | {row['token_id']} | `{tok_repr}` | "
                f"{row['delta_norm']:.4f} | {row['base_norm']:.4f} | {rel} |"
            )

    lines.extend([
        "",
        "## Layer-by-Layer Shift (`L0..L31`)",
        "",
        "| Layer | Rel Shift | `||ΔW||_F` | `||Δ_attn||_F` | `||Δ_mlp||_F` |",
        "|---:|---:|---:|---:|---:|",
    ])
    for ly in report["layer_summary"]:
        lines.append(
            f"| {ly['layer']} | {ly['rel_shift']:.4%} | {ly['delta_norm']:.3f} | "
            f"{ly['attn_delta_norm']:.3f} | {ly['mlp_delta_norm']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Inspect FP32 weight delta between Base and Instruct.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--instruct-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=Path("reports/delta_diagnostics.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/delta_diagnostics.md"))
    args = parser.parse_args()

    report = compute_diagnostics(args.base_dir, args.instruct_dir)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.md_out.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.md_out} (global rel shift {report['total_rel_shift']:.4%})")


if __name__ == "__main__":
    main()
