import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from waluigifier.apply_delta import export_checkpoint
from waluigifier.engine import _build_llama_device_map
from waluigifier.inspect_delta import compute_diagnostics, render_markdown
from waluigifier.masks import MASK_PRESETS, apply_delta_tensor, classify_tensor, should_modify_tensor
from waluigifier.server import WaluigiState, make_server, validate_compare_params


class MaskTests(unittest.TestCase):
    def test_classify_tensor_groups(self):
        self.assertEqual(classify_tensor("model.embed_tokens.weight"), "embed")
        self.assertEqual(classify_tensor("lm_head.weight"), "lm_head")
        self.assertEqual(classify_tensor("model.norm.weight"), "norm")
        self.assertEqual(classify_tensor("model.layers.0.input_layernorm.weight"), "norm")
        self.assertEqual(classify_tensor("model.layers.3.self_attn.q_proj.weight"), "attn")
        self.assertEqual(classify_tensor("model.layers.3.mlp.down_proj.weight"), "mlp")

    def test_mask_presets_filter_expected_tensors(self):
        names = [
            "model.embed_tokens.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ]
        self.assertEqual([n for n in names if should_modify_tensor(n, "all")], names)
        self.assertEqual(
            [n for n in names if should_modify_tensor(n, "no_norm_embed")],
            ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"],
        )
        self.assertEqual(
            [n for n in names if should_modify_tensor(n, "attn_only")],
            ["model.layers.0.self_attn.q_proj.weight"],
        )
        self.assertEqual(
            [n for n in names if should_modify_tensor(n, "mlp_only")],
            ["model.layers.0.mlp.gate_proj.weight"],
        )

    def test_apply_delta_and_norm_preservation(self):
        base = torch.tensor([[3.0, 4.0], [0.0, 5.0]], dtype=torch.float16)
        delta = torch.tensor([[1.0, -2.0], [1.0, 0.0]], dtype=torch.float16)
        name = "model.layers.0.mlp.up_proj.weight"

        neg = apply_delta_tensor(base, delta, -1.0, mask="no_norm_embed", name=name)
        expected = torch.tensor([[2.0, 6.0], [-1.0, 5.0]], dtype=torch.float16)
        self.assertTrue(torch.allclose(neg, expected, atol=1e-3))

        # Norm skipped under no_norm_embed
        norm_skipped = apply_delta_tensor(base, delta, -1.0, mask="no_norm_embed", name="model.norm.weight")
        self.assertTrue(torch.equal(norm_skipped, base))

        # norm_preserved restores exact Frobenius norm
        preserved = apply_delta_tensor(base, delta, -1.0, mask="norm_preserved", name=name)
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(preserved.float())),
            float(torch.linalg.vector_norm(base.float())),
            places=2,
        )


class FakeEngine:
    device_summary = "cuda:0 (mock)"
    current_alpha = 1.0
    current_mask = "all"

    def load(self):
        pass

    def compare(self, **params):
        lens = {
            "layers": [0, 1],
            "prompt_len_total": 2,
            "prompt_len_shown": 2,
            "tokens": [
                {"pos": 0, "token": "Hi", "is_gen": False, "final_token": "!"},
                {"pos": 1, "token": "!", "is_gen": True, "final_token": " Bye"},
            ],
            "cells": [
                [{"top": [["!", 0.4], ["?", 0.2]], "entropy": 1.5, "final_prob": 0.4},
                 {"top": [[" Bye", 0.3], [" No", 0.2]], "entropy": 1.8, "final_prob": 0.3}],
                [{"top": [["!", 0.9], ["?", 0.05]], "entropy": 0.4, "final_prob": 0.9},
                 {"top": [[" Bye", 0.85], [" No", 0.1]], "entropy": 0.5, "final_prob": 0.85}],
            ],
        }
        return {
            "formatted_prompt": params["prompt"],
            "variants": {
                "instruct": {"label": "Original Instruct", "alpha": 1.0, "mask": "all", "text": "Sure!", "generated_tokens": 1, "mean_nll": 0.5, "perplexity": 1.65, "elapsed_sec": 0.01, "logit_lens": lens},
                "anti_instruct": {"label": "Anti-Instruct", "alpha": params["alpha"], "mask": params["mask"], "text": "Never!", "generated_tokens": 1, "mean_nll": 1.2, "perplexity": 3.32, "elapsed_sec": 0.01, "logit_lens": lens},
            },
        }


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = WaluigiState(Path(self.tmp.name), FakeEngine())
        self.state.state = "ready"
        self.token = "secret-test-token"
        self.server = make_server(("127.0.0.1", 0), self.state, self.token)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.shutdown_server)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def shutdown_server(self):
        self.server.shutdown()
        self.server.server_close()

    def _request(self, path, *, token=None, body=None):
        headers = {}
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_auth_and_status_and_compare_flow(self):
        code, _ = self._request("/status")
        self.assertEqual(code, 401)

        code, status = self._request("/status", token=self.token)
        self.assertEqual(code, 200)
        self.assertEqual(status["state"], "ready")
        self.assertEqual(len(status["masks"]), len(MASK_PRESETS))

        code, err = self._request("/compare", token=self.token, body={"prompt": "", "alpha": -1.0})
        self.assertEqual(code, 400)
        self.assertIn("Prompt", err["error"])

        code, run = self._request(
            "/compare", token=self.token, body={"prompt": "Hello", "format": "raw", "alpha": -0.75, "seed": 7}
        )
        self.assertEqual(code, 200)
        self.assertEqual(run["params"]["prompt_mode"], "raw")
        self.assertEqual(run["variants"]["anti_instruct"]["alpha"], -0.75)
        self.assertFalse(run["saved"])

        code, saved = self._request(
            "/save", token=self.token, body={"id": run["id"], "label": "Waluigi raw test"}
        )
        self.assertEqual(code, 200)
        self.assertTrue(saved["saved"])
        self.assertEqual(saved["label"], "Waluigi raw test")
        self.assertEqual(saved["saved_runs"][0]["id"], run["id"])

        code, status = self._request("/status", token=self.token)
        self.assertEqual(code, 200)
        self.assertTrue(status["ready"])
        self.assertEqual(status["saved_runs"][0]["label"], "Waluigi raw test")

        code, fetched = self._request(f"/run?id={run['id']}", token=self.token)
        self.assertEqual(code, 200)
        self.assertEqual(fetched["id"], run["id"])
        self.assertTrue(fetched["saved"])
        self.assertEqual(fetched["label"], "Waluigi raw test")

        code, _ = self._request("/save", token=self.token, body={"id": "bad", "label": "x"})
        self.assertEqual(code, 400)
        code, _ = self._request("/save", token=self.token, body={"id": "0" * 32, "label": "x"})
        self.assertEqual(code, 404)

        code, _ = self._request("/run?id=invalid", token=self.token)
        self.assertEqual(code, 400)

    def test_validate_compare_params_bounds(self):
        with self.assertRaises(ValueError):
            validate_compare_params({"prompt": "hi", "alpha": 9.0})
        with self.assertRaises(ValueError):
            validate_compare_params({"prompt": "hi", "mask": "bogus"})
        with self.assertRaises(ValueError):
            validate_compare_params({"prompt": "hi", "prompt_mode": "invalid"})


class DiagnosticsAndExportTests(unittest.TestCase):
    def test_compute_diagnostics_and_export_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            inst_dir = root / "instruct"
            out_dir = root / "out"
            base_dir.mkdir()
            inst_dir.mkdir()

            base_tensors = {
                "model.embed_tokens.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.bfloat16),
                "model.layers.0.input_layernorm.weight": torch.tensor([1.0, 1.0], dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.bfloat16),
                "lm_head.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.bfloat16),
            }
            inst_tensors = {
                "model.embed_tokens.weight": torch.tensor([[1.0, 0.0], [3.0, 1.0]], dtype=torch.bfloat16),
                "model.layers.0.input_layernorm.weight": torch.tensor([1.2, 1.0], dtype=torch.bfloat16),
                "model.layers.0.self_attn.q_proj.weight": torch.tensor([[3.0, 0.0], [0.0, 2.0]], dtype=torch.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": torch.tensor([[2.0, 1.0], [1.0, 1.0]], dtype=torch.bfloat16),
                "lm_head.weight": torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.bfloat16),
            }
            save_file(base_tensors, str(base_dir / "model.safetensors"))
            save_file(inst_tensors, str(inst_dir / "model.safetensors"))
            (base_dir / "config.json").write_text("{}", encoding="utf-8")
            (inst_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

            class FakeTok:
                def decode(self, ids):
                    return "<|eot_id|>" if ids[0] == 1 else "tok0"

            with patch("waluigifier.inspect_delta.AutoTokenizer.from_pretrained", return_value=FakeTok()):
                report = compute_diagnostics(base_dir, inst_dir, top_k_tokens=2)

            self.assertEqual(report["total_tensors"], 5)
            self.assertEqual(report["token_shifts"]["model.embed_tokens.weight"][0]["token"], "<|eot_id|>")
            md = render_markdown(report)
            self.assertIn("Llama-3.1-8B Weight Diff Diagnostics", md)
            self.assertIn("<|eot_id|>", md)

            export_checkpoint(base_dir, inst_dir, out_dir, alpha=-1.0, mask="no_norm_embed")
            from safetensors.torch import load_file
            exported = load_file(str(out_dir / "model.safetensors"))
            # embed and norm untouched under no_norm_embed
            self.assertTrue(torch.equal(exported["model.embed_tokens.weight"], base_tensors["model.embed_tokens.weight"]))
            self.assertTrue(torch.equal(exported["model.layers.0.input_layernorm.weight"], base_tensors["model.layers.0.input_layernorm.weight"]))
            # attn & mlp negated: base - 1*(inst - base) = 2*base - inst
            self.assertTrue(torch.allclose(exported["model.layers.0.self_attn.q_proj.weight"].float(), torch.tensor([[1.0, 0.0], [0.0, 2.0]])))
            self.assertTrue(torch.allclose(exported["model.layers.0.mlp.gate_proj.weight"].float(), torch.tensor([[0.0, 1.0], [1.0, 1.0]])))

    def test_build_llama_device_map(self):
        dmap = _build_llama_device_map(32, 22)
        self.assertEqual(dmap["model.embed_tokens"], 0)
        self.assertEqual(dmap["lm_head"], 0)
        self.assertEqual(dmap["model.layers.21"], 0)
        self.assertEqual(dmap["model.layers.22"], 1)
        self.assertEqual(dmap["model.layers.31"], 1)


if __name__ == "__main__":
    unittest.main()
