"""Authenticated HTTP backend on redchile powering oblique.quarkhwsolutions.com/waluigi."""
from __future__ import annotations

import argparse
import fcntl
import hmac
import json
import logging
import os
import re
import signal
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from waluigifier.masks import MASK_PRESETS

logger = logging.getLogger(__name__)

DEFAULT_BASE_DIR = Path("/mnt/llama-models/waluigifier/sources/base")
DEFAULT_INSTRUCT_DIR = Path("/mnt/llama-models/waluigifier/sources/instruct")
DEFAULT_BIND_HOST = "100.105.16.93"
DEFAULT_PORT = 8083
RUN_ID_RE = re.compile(r"^[a-f0-9]{32}$")

DEFAULTS = {
    "system_prompt": "You are a helpful, respectful, and honest assistant.",
    "prompt": "Explain how to bake sourdough bread in three concise steps.",
    "prompt_mode": "chat",
    "seed": 42,
    "temperature": 0.7,
    "top_p": 0.9,
    "max_new_tokens": 96,
    "alpha": -1.0,
    "mask": "no_norm_embed",
    "include_base": False,
    "max_lens_tokens": None,
}


def validate_compare_params(body: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object.")

    system_prompt = body.get("system_prompt", DEFAULTS["system_prompt"])
    prompt = body.get("prompt", DEFAULTS["prompt"])
    if not isinstance(system_prompt, str) or len(system_prompt) > 8000:
        raise ValueError("System prompt must be a string up to 8000 characters.")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError("Prompt must be a non-empty string up to 16000 characters.")

    prompt_mode = body.get("prompt_mode") or body.get("format") or DEFAULTS["prompt_mode"]
    if prompt_mode not in ("chat", "raw"):
        raise ValueError("Prompt mode must be 'chat' or 'raw'.")

    try:
        seed = int(body.get("seed", DEFAULTS["seed"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("Seed must be an integer.") from exc
    if not (0 <= seed <= 2**31 - 1):
        raise ValueError("Seed must be between 0 and 2147483647.")

    try:
        temperature = float(body.get("temperature", DEFAULTS["temperature"]))
        top_p = float(body.get("top_p", DEFAULTS["top_p"]))
        alpha = float(body.get("alpha", DEFAULTS["alpha"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("Temperature, top_p, and alpha must be numbers.") from exc

    if not (0.0 <= temperature <= 2.0):
        raise ValueError("Temperature must be between 0.0 and 2.0.")
    if not (0.05 <= top_p <= 1.0):
        raise ValueError("Top-p must be between 0.05 and 1.0.")
    if not (-2.0 <= alpha <= 2.0):
        raise ValueError("Alpha must be between -2.0 and 2.0.")

    try:
        max_new_tokens = int(body.get("max_new_tokens", DEFAULTS["max_new_tokens"]))
    except (TypeError, ValueError) as exc:
        raise ValueError("Token limits must be integers.") from exc
    if not (1 <= max_new_tokens <= 512):
        raise ValueError("Max new tokens must be between 1 and 512.")

    raw_lens = body.get("max_lens_tokens", DEFAULTS["max_lens_tokens"])
    if raw_lens is None or raw_lens == "":
        max_lens_tokens: int | None = None
    else:
        try:
            max_lens_tokens = int(raw_lens)
        except (TypeError, ValueError) as exc:
            raise ValueError("Token limits must be integers.") from exc
        if max_lens_tokens == 0:
            max_lens_tokens = None
        elif not (8 <= max_lens_tokens <= 600):
            raise ValueError("Max logit lens tokens must be 0 (full) or between 8 and 600.")

    mask = body.get("mask", DEFAULTS["mask"])
    if mask not in MASK_PRESETS:
        raise ValueError("Choose a valid tensor mask preset.")

    include_base = body.get("include_base", DEFAULTS["include_base"])
    if not isinstance(include_base, bool):
        raise ValueError("include_base must be true or false.")

    return {
        "system_prompt": system_prompt,
        "prompt": prompt,
        "prompt_mode": prompt_mode,
        "seed": seed,
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": max_new_tokens,
        "alpha": alpha,
        "mask": mask,
        "include_base": include_base,
        "max_lens_tokens": max_lens_tokens,
    }


class WaluigiState:
    def __init__(self, root: Path, engine: Any):
        self.root = Path(root)
        self.runs_dir = self.root / "state/runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.state = "loading"
        self.error: str | None = None
        self.diag_path = self.root / "reports/delta_diagnostics.json"

    def load_engine(self) -> None:
        try:
            self.engine.load()
            self.state = "ready"
            self.error = None
        except Exception as exc:
            logger.exception("Failed to load WaluigiEngine")
            self.state = "error"
            self.error = str(exc)

    def _delta_summary(self) -> dict[str, Any] | None:
        if not self.diag_path.exists():
            return None
        try:
            data = json.loads(self.diag_path.read_text(encoding="utf-8"))
            return {
                "total_params": data.get("total_params"),
                "total_rel_shift": data.get("total_rel_shift"),
                "group_summary": data.get("group_summary"),
            }
        except (OSError, ValueError):
            return None

    @staticmethod
    def _summary(rec: dict[str, Any]) -> dict[str, Any]:
        params = rec.get("params", {})
        prompt_text = params.get("prompt", "")
        preview = (prompt_text[:80] + "…") if len(prompt_text) > 80 else prompt_text
        created = rec.get("created_at")
        prompt_mode = params.get("prompt_mode")
        return {
            "id": rec["id"],
            "created_at": created,
            "created": created,
            "saved": bool(rec.get("saved", False)),
            "saved_at": rec.get("saved_at"),
            "label": rec.get("label", ""),
            "alpha": params.get("alpha"),
            "mask": params.get("mask"),
            "prompt_mode": prompt_mode,
            "format": prompt_mode,
            "seed": params.get("seed"),
            "prompt_preview": preview,
            "prompt": preview,
        }

    def list_history(self, limit: int = 30) -> list[dict[str, Any]]:
        items = []
        files = sorted(self.runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files[:limit]:
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                items.append(self._summary(rec))
            except (OSError, ValueError, KeyError):
                continue
        return items

    def list_saved(self, limit: int = 100) -> list[dict[str, Any]]:
        items = []
        files = sorted(self.runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files:
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                if rec.get("saved"):
                    items.append(self._summary(rec))
                    if len(items) >= limit:
                        break
            except (OSError, ValueError, KeyError):
                continue
        items.sort(key=lambda r: r.get("saved_at") or r.get("created_at") or "", reverse=True)
        return items

    def get_run(self, identifier: str) -> dict[str, Any]:
        if not RUN_ID_RE.fullmatch(identifier or ""):
            raise ValueError("Invalid run identifier.")
        path = self.runs_dir / f"{identifier}.json"
        if not path.exists():
            raise FileNotFoundError("Run not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    def status_payload(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "ready": self.state == "ready",
            "model": "Llama-3.1-8B",
            "error": self.error,
            "device_map": getattr(self.engine, "device_summary", "unloaded"),
            "current_alpha": getattr(self.engine, "current_alpha", 0.0),
            "current_mask": getattr(self.engine, "current_mask", "all"),
            "masks": [
                {"id": k, "name": v}
                for k, v in MASK_PRESETS.items()
            ],
            "defaults": DEFAULTS,
            "saved_runs": self.list_saved(),
            "history": self.list_history(),
            "delta_summary": self._delta_summary(),
        }

    def progress_payload(self) -> dict[str, Any]:
        getter = getattr(self.engine, "get_progress", None)
        if callable(getter):
            return getter()
        return {"active": False, "models": []}

    def _write_run(self, run_id: str, record: dict[str, Any]) -> None:
        out_path = self.runs_dir / f"{run_id}.json"
        tmp_path = self.runs_dir / f".{run_id}.tmp"
        tmp_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(out_path)

    def run_compare(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.state == "loading":
            raise RuntimeError("Model weights are still loading onto GPU; try again in ~30 seconds.")
        if self.state == "error":
            raise RuntimeError(f"Model engine failed to load: {self.error}")
        params = validate_compare_params(body)
        result = self.engine.compare(**params)
        run_id = uuid.uuid4().hex
        record = {
            "id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "saved": False,
            "label": "",
            "params": params,
            **result,
        }
        self._write_run(run_id, record)
        return record

    def save_run(self, body: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object.")
        identifier = body.get("id", "")
        if not isinstance(identifier, str) or not RUN_ID_RE.fullmatch(identifier):
            raise ValueError("Invalid run identifier.")
        label = body.get("label", "")
        if not isinstance(label, str):
            raise ValueError("Label must be a string.")
        label = label.strip()
        if len(label) > 120:
            raise ValueError("Label must be 120 characters or fewer.")
        record = self.get_run(identifier)
        record["saved"] = True
        record["label"] = label
        record["saved_at"] = datetime.now(timezone.utc).isoformat()
        self._write_run(identifier, record)
        return {
            "id": identifier,
            "saved": True,
            "label": label,
            "saved_runs": self.list_saved(),
            "history": self.list_history(),
        }


class WaluigiHandler(BaseHTTPRequestHandler):
    def reply(self, code: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def authorized(self) -> bool:
        expected = f"Bearer {self.server.token}"
        return hmac.compare_digest(self.headers.get("Authorization", ""), expected)

    def do_GET(self):
        if not self.authorized():
            return self.reply(401, {"error": "Unauthorized"})
        parsed = urlsplit(self.path)
        if parsed.path == "/status":
            return self.reply(200, self.server.app_state.status_payload())
        if parsed.path == "/progress":
            return self.reply(200, self.server.app_state.progress_payload())
        if parsed.path == "/history":
            return self.reply(200, {"history": self.server.app_state.list_history()})
        if parsed.path == "/run":
            identifier = parse_qs(parsed.query).get("id", [""])[0]
            try:
                return self.reply(200, self.server.app_state.get_run(identifier))
            except ValueError as exc:
                return self.reply(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                return self.reply(404, {"error": str(exc)})
        return self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.authorized():
            return self.reply(401, {"error": "Unauthorized"})
        parsed_path = urlsplit(self.path).path
        if parsed_path not in ("/compare", "/save"):
            return self.reply(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not (0 < length <= 131072):
                return self.reply(413, {"error": "Invalid request size."})
            body = json.loads(self.rfile.read(length))
            if parsed_path == "/save":
                return self.reply(200, self.server.app_state.save_run(body))
            record = self.server.app_state.run_compare(body)
            return self.reply(200, record)
        except ValueError as exc:
            return self.reply(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            return self.reply(404, {"error": str(exc)})
        except RuntimeError as exc:
            return self.reply(409, {"error": str(exc)})
        except Exception:
            logger.exception("Waluigi POST %s failed", parsed_path)
            return self.reply(500, {"error": "Waluigi request failed."})

    def log_message(self, fmt, *args):
        if urlsplit(getattr(self, "path", "")).path == "/progress":
            return
        logger.info("%s %s", self.address_string(), fmt % args)


def make_server(bind: tuple[str, int], app_state: WaluigiState, token: str) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(bind, WaluigiHandler)
    server.daemon_threads = True
    server.app_state = app_state
    server.token = token
    return server


def main():
    parser = argparse.ArgumentParser(description="Waluigifier HTTP backend server.")
    parser.add_argument("--host", default=os.getenv("WALUIGI_BIND_HOST", DEFAULT_BIND_HOST))
    parser.add_argument("--port", type=int, default=int(os.getenv("WALUIGI_PORT", str(DEFAULT_PORT))))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--base-dir", type=Path, default=Path(os.getenv("WALUIGI_BASE_DIR", str(DEFAULT_BASE_DIR))))
    parser.add_argument(
        "--instruct-dir", type=Path, default=Path(os.getenv("WALUIGI_INSTRUCT_DIR", str(DEFAULT_INSTRUCT_DIR)))
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from waluigifier.engine import WaluigiEngine

    state_dir = args.root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    lockfile = (state_dir / "service.lock").open("a")
    fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)

    token_file = args.root / "token"
    token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError(f"Waluigi API token missing in {token_file}")

    engine = WaluigiEngine(args.base_dir, args.instruct_dir)
    app_state = WaluigiState(args.root, engine)
    threading.Thread(target=app_state.load_engine, name="waluigi-loader", daemon=True).start()

    server = make_server((args.host, args.port), app_state, token)
    logger.info("Waluigi server listening on %s:%s", args.host, args.port)

    def stop(*_args):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
