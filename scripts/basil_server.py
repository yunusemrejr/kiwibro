#!/usr/bin/env python3
"""Basil-1B on the CPU behind a small OpenAI-style HTTP API.

Basil is a block-diffusion model (Rhine AI Lab): a 32-token block starts as random
tokens and is refined in parallel, so llama.cpp cannot run it and its own engine needs
CUDA. Kiwibro's engine starts this script inside Basil's private virtual environment
(see scripts/install_basil.sh) and talks to it like to a llama-server: /health,
/v1/models and /v1/chat/completions, with or without streaming.

Run by the engine as ``python -I basil_server.py ...``; the listening port is loopback only
and every request needs the bearer key the engine passes in the environment.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import secrets
import sys
import threading
import time
import types
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CONTEXT = 16384
MAX_BODY = 8 * 1024 * 1024
MAX_NEW_CAP = 4096  # tokens in one reply; a block takes seconds on a laptop CPU
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
SPECIAL_TEXT = ("<|pad|>", "<|endoftext|>", "<|im_end|>", "<|im_start|>")

warnings.filterwarnings("ignore", message=".*[Aa]utocast.*")  # the model code asks for CUDA autocast


class Cancelled(Exception):
    """The client went away; stop spending CPU."""


class Basil:
    """The loaded model and its block sampler."""

    def __init__(self, src: str, checkpoint: Path, threads: int, steps: int) -> None:
        # The official package imports Triton in its __init__; only the plain PyTorch
        # files are needed here, so load them under a package that skips __init__.
        package = types.ModuleType("basil_infer")
        package.__path__ = [src]
        sys.modules["basil_infer"] = package
        import torch
        from safetensors.torch import load_file

        torch.set_num_threads(max(1, threads))
        model_mod = importlib.import_module("basil_infer.model")
        formatting = importlib.import_module("basil_infer.formatting")
        config = model_mod.BasilConfig.from_json(checkpoint / "config.json")
        tokenizer = formatting.ChatTokenizer(str(checkpoint / "tokenizer"), config.special_tokens)
        model = model_mod.BasilModel(config)
        model.load_state_dict(load_file(str(checkpoint / "model.safetensors"), device="cpu"), strict=True)
        model.to(torch.float32).eval()  # bf16 matmuls are slow on most CPUs
        self.torch = torch
        self.cache_type = model_mod.X0KVCache
        self.inf = model_mod.BasilInference(model, tokenizer, device="cpu")
        self.steps = max(2, steps)

    # --- prompt -----------------------------------------------------------------

    def prompt_ids(self, text: str, reserve: int, think: bool) -> list[int]:
        return self.inf.build_prompt(text, reserve, think=think)

    # --- sampling ---------------------------------------------------------------

    def _x0_probs(self, logits, temperature: float, top_p: float):
        torch = self.torch
        if temperature <= 0.0:
            probs = torch.nn.functional.one_hot(logits.argmax(dim=-1), logits.shape[-1]).to(logits.dtype)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            ordered, index = probs.sort(dim=-1, descending=True)
            keep = (ordered.cumsum(dim=-1) - ordered) < top_p
            ordered = ordered * keep
            probs = torch.zeros_like(probs).scatter_(-1, index, ordered)
            probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs

    def _posterior(self, probs, xt, alpha_s, alpha_t):
        """Draw x_s ~ q(x_s | x_t, x0 probabilities) for the uniform-state forward process."""
        torch = self.torch
        vocab = self.inf.vocab_size
        p_xt = torch.gather(probs, -1, xt.unsqueeze(-1)).squeeze(-1)
        alpha_t = alpha_t.expand_as(p_xt).to(probs.dtype)
        alpha_s = alpha_s.expand_as(p_xt).to(probs.dtype)
        denominator = alpha_t * vocab * p_xt + (1.0 - alpha_t)
        gumbel = 1e-10 - (torch.rand_like(probs) + 1e-10).log()
        sampled = (probs / gumbel).argmax(dim=-1)
        threshold = torch.rand_like(p_xt)
        alpha_ts = alpha_t / alpha_s
        uniform_prob = ((1.0 - alpha_ts) * (1.0 - alpha_s) / denominator).clamp(0.0, 1.0)
        keep_prob = ((alpha_t * vocab * p_xt + alpha_ts - alpha_t) / denominator).clamp(0.0, 1.0)
        uniform_draw = torch.randint(0, vocab, xt.shape)
        keep_or_resample = torch.where((uniform_prob + keep_prob).clamp(max=1.0) > threshold, xt, sampled)
        return torch.where(uniform_prob > threshold, uniform_draw, keep_or_resample)

    def blocks(self, prompt: list[int], max_new: int, temperature: float, top_p: float, tick):
        """Yield the new tokens of each finished block; ``stop`` closes the reply.

        ``tick()`` runs after every refinement step (a keep-alive that also notices a closed socket).
        """
        torch, inf = self.torch, self.inf
        size = inf.block_size
        prompt_len = len(prompt)
        end = prompt_len + min(max_new, inf.seq_len - prompt_len)
        if end <= prompt_len:
            return
        x0 = torch.full((1, math.ceil(end / size) * size), inf.pad_id, dtype=torch.long)
        x0[0, :prompt_len] = torch.tensor(prompt, dtype=torch.long)
        cache = self.cache_type()
        times = torch.linspace(1.0, 0.0, self.steps + 1)
        float64 = bool(inf.args.sampling_use_float64)
        with torch.no_grad():
            for block in range(prompt_len // size, (end - 1) // size + 1):
                lo, hi = block * size, (block + 1) * size
                if cache.length < lo:
                    inf.extend_x0_cache(x0, lo, cache)
                columns = torch.arange(lo, hi)
                valid = ((columns >= prompt_len) & (columns < end)).unsqueeze(0)
                xt = torch.where(valid, torch.randint(0, inf.vocab_size, (1, size)), x0[:, lo:hi])
                latent = None
                for step in range(self.steps):
                    alpha_t = inf.noise.alpha_t(times[step]).reshape(1, 1)
                    alpha_s = inf.noise.alpha_t(times[step + 1]).reshape(1, 1)
                    if inf.loophole:
                        hidden, latent = inf.block_hidden(xt, block, alpha_t, cache, latent=latent, return_latent=True)
                    else:
                        hidden = inf.block_hidden(xt, block, alpha_t, cache)
                    probs = self._x0_probs(inf.logits(hidden), temperature, top_p)
                    if float64:
                        probs = probs.to(torch.float64)
                    if step == self.steps - 1:
                        drawn = probs.argmax(dim=-1)
                    else:
                        drawn = self._posterior(probs, xt, alpha_s, alpha_t)
                    xt = torch.where(valid, drawn, xt)
                    tick()
                x0[:, lo:hi] = torch.where(valid, xt, x0[:, lo:hi])
                tokens = x0[0, max(prompt_len, lo):min(end, hi)].tolist()
                if inf.stop_id in tokens:
                    yield tokens[:tokens.index(inf.stop_id)], True
                    return
                yield tokens, False


def clean(text: str) -> str:
    for special in SPECIAL_TEXT:
        text = text.replace(special, "")
    return text


def split_reply(text: str, think: bool, final: bool) -> tuple[str, str]:
    """(reasoning, answer) of the text so far. Text that could still turn into a tag is held back."""
    if not think:
        return "", text
    if THINK_CLOSE in text:
        reasoning, answer = text.split(THINK_CLOSE, 1)
        return reasoning.removeprefix(THINK_OPEN).strip("\n"), answer.lstrip("\n")
    if not final:
        if THINK_OPEN.startswith(text):
            return "", ""
        for keep in range(min(len(THINK_CLOSE) - 1, len(text)), 0, -1):
            if THINK_CLOSE.startswith(text[-keep:]):
                text = text[:-keep]
                break
    return text.removeprefix(THINK_OPEN).lstrip("\n"), ""


def chat_text(messages: list) -> str:
    """Basil was trained on one user turn: fold a conversation into that turn."""
    parts: list[tuple[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if not isinstance(content, str) or not content.strip():
            continue
        parts.append((str(message.get("role") or "user"), content.strip()))
    if len(parts) == 1 and parts[0][0] == "user":
        return parts[0][1]
    lines = []
    for role, content in parts:
        label = {"system": "Instructions", "assistant": "Assistant", "user": "User"}.get(role, role.title())
        lines.append(f"{label}: {content}")
    return "\n\n".join(lines)


class Handler(BaseHTTPRequestHandler):
    server_version = "basil-cpu"
    protocol_version = "HTTP/1.1"
    timeout = 120  # a client that stops reading must not hold the one generation slot for ever
    basil: Basil
    model_id: str
    api_key: str
    gate = threading.Lock()  # one reply at a time: the CPU is the bottleneck

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("basil: " + (fmt % args) + "\n")

    def _authorized(self) -> bool:
        token = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return secrets.compare_digest(token.encode(), self.api_key.encode())

    def _json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": {"code": status, "message": message}})

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            return self._error(401, "Invalid API key.")
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [
                {"id": self.model_id, "object": "model", "meta": {"n_ctx_train": CONTEXT}}]})
        self._error(404, "Not found.")

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            return self._error(401, "Invalid API key.")
        if self.path != "/v1/chat/completions":
            return self._error(404, "Not found.")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                return self._error(413, "The request is too large.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
                raise ValueError("messages is required")
        except (ValueError, json.JSONDecodeError):
            return self._error(400, "The request body is not valid.")
        if body.get("tools"):
            return self._error(400, "This model does not support tools.")
        try:
            self._complete(body)
        except (BrokenPipeError, ConnectionResetError, Cancelled):
            self.close_connection = True
        except Exception as exc:  # the engine log shows why; the client gets a plain error
            sys.stderr.write(f"basil: generation failed: {exc!r}\n")
            self.close_connection = True

    # --- one reply --------------------------------------------------------------

    def _complete(self, body: dict) -> None:
        kwargs = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        think = bool(kwargs.get("enable_thinking", False))
        if (
            body.get("reasoning_effort") == "none"
            or body.get("thinking_budget_tokens") == 0
            or body.get("reasoning_budget") == 0
        ):
            think = False
        requested = body.get("max_tokens") or body.get("max_completion_tokens") or 1024
        max_new = max(0, min(int(requested), MAX_NEW_CAP))
        temperature = min(max(float(body.get("temperature") or 0.0), 0.0), 2.0)
        top_p = min(max(float(body.get("top_p") or 1.0), 0.01), 1.0)
        stream = bool(body.get("stream"))
        created = int(time.time())
        ident = "chatcmpl-" + secrets.token_hex(8)

        def chunk(delta: dict, finish: str | None = None, **extra) -> bytes:
            payload = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": self.model_id,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            return b"data: " + json.dumps(payload).encode() + b"\n\n"

        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(chunk({"role": "assistant", "content": ""}))
            self.wfile.flush()
        if max_new <= 1:  # Kiwibro's cache warm-up asks for one token: nothing to warm here
            return self._finish(stream, chunk, "", "", 0, 0, "length", ident, created)

        text = chat_text(body["messages"])

        def tick() -> None:
            if stream:  # an SSE comment: keeps the line alive and raises as soon as the client is gone
                self.wfile.write(b": working\n\n")
                self.wfile.flush()

        while not self.gate.acquire(timeout=5):  # another reply is running: wait in line, still answering
            tick()
        try:
            started = time.monotonic()
            prompt = self.basil.prompt_ids(text, min(max_new, 2048), think)
            ids: list[int] = []
            sent_reasoning = sent_answer = 0
            stopped = False
            for tokens, stopped in self.basil.blocks(prompt, max_new, temperature, top_p, tick):
                ids.extend(tokens)
                if not stream:
                    continue
                full = clean(self.basil.inf.decode(ids))
                full = full.rstrip("�") if full.endswith("�") else full  # a character split across blocks
                reasoning, answer = split_reply(full, think, stopped)
                if reasoning[sent_reasoning:]:
                    self.wfile.write(chunk({"reasoning_content": reasoning[sent_reasoning:]}))
                if answer[sent_answer:]:
                    self.wfile.write(chunk({"content": answer[sent_answer:]}))
                self.wfile.flush()
                sent_reasoning, sent_answer = len(reasoning), len(answer)
            full = clean(self.basil.inf.decode(ids))
            reasoning, answer = split_reply(full, think, True)
            elapsed = time.monotonic() - started
        finally:
            self.gate.release()
        finish = "stop" if stopped else "length"
        if stream and (reasoning[sent_reasoning:] or answer[sent_answer:]):
            if reasoning[sent_reasoning:]:
                self.wfile.write(chunk({"reasoning_content": reasoning[sent_reasoning:]}))
            if answer[sent_answer:]:
                self.wfile.write(chunk({"content": answer[sent_answer:]}))
        self._finish(stream, chunk, reasoning, answer, len(prompt), len(ids), finish, ident, created, elapsed)

    def _finish(self, stream: bool, chunk, reasoning: str, answer: str, prompt_tokens: int, new_tokens: int,
                finish: str, ident: str, created: int, elapsed: float = 0.0) -> None:
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": new_tokens,
                 "total_tokens": prompt_tokens + new_tokens}
        if stream:
            self.wfile.write(chunk({}, finish, usage=usage))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        message = {"role": "assistant", "content": answer}
        if reasoning:
            message["reasoning_content"] = reasoning
        self._json(200, {"id": ident, "object": "chat.completion", "created": created, "model": self.model_id,
                         "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--source", required=True, help="folder with Basil's model.py, dit.py and formatting.py")
    parser.add_argument("--id", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=16, help="refinement steps per 32-token block")
    args = parser.parse_args()
    key = os.environ.get("BASIL_API_KEY", "")
    if len(key) < 16:
        sys.exit("BASIL_API_KEY must hold the engine's key")
    Handler.basil = Basil(args.source, Path(args.model_dir), args.threads, args.steps)
    Handler.model_id, Handler.api_key = args.id, key
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    sys.stderr.write(f"basil: {args.id} ready on port {args.port} ({args.steps} steps per block)\n")
    server.serve_forever()


if __name__ == "__main__":
    main()
