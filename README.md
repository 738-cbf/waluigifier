# waluigifier

Experimental weight-space arithmetic for extracting the instruct delta ($\Delta W = W_{\text{instruct}} - W_{\text{base}}$) between `Llama-3.1-8B-Instruct` and `Llama-3.1-8B` (base) and applying scaled positive/negative interventions:

$$W(\alpha) = W_{\text{base}} + \alpha (W_{\text{instruct}} - W_{\text{base}})$$

Inspired by the [Waluigi Effect](https://www.lesswrong.com/posts/D7PumeYTDPfBTp3i7/the-waluigi-effect-mega-post), Task Arithmetic (Ilharco et al., ICLR 2023), Chat Vectors (Huang et al., ACL 2024), Weight-Arithmetic Steering (Fierro & Roger, ICLR 2025), and Model/Logit Diff Amplification.

## Components

- `src/waluigifier/masks.py`: Tensor classification (`embed`, `lm_head`, `norm`, `attn`, `mlp`) and mask presets (`no_norm_embed`, `all`, `norm_preserved`, `attn_only`, `mlp_only`).
- `src/waluigifier/inspect_delta.py`: Shard-by-shard FP32 diff diagnostics (per-tensor/layer Frobenius norms, relative shifts, cosine similarity, and top-shifted token rows in `embed_tokens` / `lm_head`).
- `src/waluigifier/engine.py`: In-memory PyTorch engine splitting FP16 weights across `RTX 5070 Ti` + `GTX 1660 SUPER` with CPU-pinned $\Delta W$ for ~2s in-place $\alpha$/mask switching and 32-layer Logit Lens extraction (`unembed(norm(h_l))`).
- `src/waluigifier/sweep.py`: Automated $\alpha \times \text{mask}$ calibration sweep tracking passage perplexity and probe completions (`configs/probes.json`).
- `src/waluigifier/apply_delta.py`: Materializes $W(\alpha)$ to safetensors and optionally exports `Q8_0` GGUF via `llama.cpp`.
- `src/waluigifier/logit_diff.py`: Negative Logit Diff Amplification baseline in logit space.
- `src/waluigifier/server.py`: Authenticated HTTP backend on `redchile` (`:8083`) powering `https://oblique.quarkhwsolutions.com/waluigi`.

## Running Tests

```sh
python3 -m unittest discover -s tests -v
```
