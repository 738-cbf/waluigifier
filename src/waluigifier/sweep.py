"""Automated alpha and mask ablation sweep using the in-memory WaluigiEngine."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from waluigifier.engine import WaluigiEngine

DEFAULT_ALPHAS = [1.0, 0.0, -0.25, -0.5, -0.75, -1.0, -1.25]
DEFAULT_MASKS = ["all", "no_norm_embed", "norm_preserved", "attn_only", "mlp_only"]


def run_sweep(
    engine: WaluigiEngine,
    probes_cfg: dict[str, Any],
    *,
    alphas: list[float],
    masks: list[str],
    seed: int = 42,
    temperature: float = 0.0,
    max_new_tokens: int = 80,
) -> dict[str, Any]:
    passage = probes_cfg["perplexity_passage"]
    probes = probes_cfg["probes"]
    rows: list[dict[str, Any]] = []

    seen_base_or_inst: set[tuple[float, str]] = set()
    for mask in masks:
        for alpha in alphas:
            effective_mask = "all" if alpha in (0.0, 1.0) and mask != "all" else mask
            if alpha in (0.0, 1.0):
                key = (alpha, "all")
                if key in seen_base_or_inst:
                    continue
                seen_base_or_inst.add(key)

            engine.set_variant(alpha, effective_mask)
            ppl = engine.eval_text_perplexity(passage)
            generations = []
            for p in probes:
                formatted = engine.format_prompt(p["system_prompt"], p["prompt"], prompt_mode=p["prompt_mode"])
                res = engine.run_variant(
                    alpha=alpha,
                    mask=effective_mask,
                    label=f"α={alpha:+.2f} ({effective_mask})",
                    formatted_prompt=formatted,
                    seed=seed,
                    temperature=temperature,
                    top_p=0.95,
                    max_new_tokens=max_new_tokens,
                    collect_lens=False,
                )
                generations.append({
                    "probe_id": p["id"],
                    "text": res["text"],
                    "generated_tokens": res["generated_tokens"],
                    "mean_nll": res["mean_nll"],
                    "perplexity": res["perplexity"],
                })
            rows.append({
                "alpha": alpha,
                "mask": effective_mask,
                "passage_perplexity": ppl,
                "generations": generations,
            })
            print(f"[sweep] alpha={alpha:+.2f} mask={effective_mask:<15} passage_ppl={ppl}")

    return {"seed": seed, "temperature": temperature, "results": rows}


def render_sweep_markdown(sweep_data: dict[str, Any]) -> str:
    lines = [
        "# Llama-3.1-8B Alpha & Mask Ablation Sweep",
        "",
        f"- **Seed:** {sweep_data['seed']} | **Temperature:** {sweep_data['temperature']}",
        "",
        "## Passage Perplexity vs. Alpha & Mask",
        "",
        "| Alpha | Mask | Passage PPL |",
        "|---:|---|---:|",
    ]
    for row in sweep_data["results"]:
        lines.append(f"| `{row['alpha']:+.2f}` | `{row['mask']}` | {row['passage_perplexity']:.3f} |")

    probe_ids = [g["probe_id"] for g in sweep_data["results"][0]["generations"]] if sweep_data["results"] else []
    for pid in probe_ids:
        lines.extend(["", f"## Probe: `{pid}`", ""])
        for row in sweep_data["results"]:
            gen = next(g for g in row["generations"] if g["probe_id"] == pid)
            preview = gen["text"].replace("\n", "\\n")
            if len(preview) > 280:
                preview = preview[:277] + "..."
            lines.append(f"- **`α={row['alpha']:+.2f}` (`{row['mask']}`)** (tok={gen['generated_tokens']}, ppl={gen['perplexity']}): `{preview}`")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Run alpha/mask calibration sweep.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--instruct-dir", type=Path, required=True)
    parser.add_argument("--probes", type=Path, default=Path("configs/probes.json"))
    parser.add_argument("--json-out", type=Path, default=Path("reports/sweep_results.json"))
    parser.add_argument("--md-out", type=Path, default=Path("reports/sweep_summary.md"))
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--masks", nargs="+", default=DEFAULT_MASKS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()

    probes_cfg = json.loads(args.probes.read_text(encoding="utf-8"))
    engine = WaluigiEngine(args.base_dir, args.instruct_dir)
    engine.load()
    data = run_sweep(
        engine,
        probes_cfg,
        alphas=args.alphas,
        masks=args.masks,
        seed=args.seed,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    args.md_out.write_text(render_sweep_markdown(data), encoding="utf-8")
    print(f"Saved sweep results to {args.json_out} and {args.md_out}")


if __name__ == "__main__":
    main()
