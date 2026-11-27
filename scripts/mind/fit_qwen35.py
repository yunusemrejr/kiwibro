#!/usr/bin/env python3
"""Fit Kiwi Mind Swift: Qwen3.5-2B tuned on Kiwibro's own agent curriculum.

Runs on a single Colab GPU. Rows come from agent_corpus.py (and its
supplements): OpenAI-style messages with exact tool calls checked against the
live tool catalog. Each episode is rendered once through Qwen3.5's own chat
template, the same template llama-server applies at run time with --jinja, and
every assistant message in it is supervised. Before training, the script checks
that each supervised span starts exactly where the run-time generation prompt
ends, so the model learns the tokens it will be asked to produce.

    python3 -m scripts.mind.fit_qwen35 fit <corpus-dir> <output-dir> [--epochs 2]
    python3 -m scripts.mind.fit_qwen35 merge <output-dir> <merged-dir>
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

BASE = "Qwen/Qwen3.5-2B"
ASSISTANT = "<|im_start|>assistant\n"
END = "<|im_end|>"
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkvz|in_proj_ba|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj)$"


def load_rows(corpus: Path, extra: list[Path]) -> list[dict]:
    rows = []
    for path in [corpus / "train.jsonl", *extra]:
        with path.open(encoding="utf-8") as source:
            rows.extend(json.loads(line) for line in source if line.strip())
    return rows


def _messages(row: dict) -> list[dict]:
    """Corpus messages in the shape Qwen's template reads (reasoning -> reasoning_content)."""
    out = []
    for message in row["messages"]:
        message = dict(message)
        if "reasoning" in message:
            message["reasoning_content"] = message.pop("reasoning")
        if isinstance(message.get("content"), list):
            parts = []
            for part in message["content"]:
                if part.get("type") == "image_url":
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            message["content"] = parts
        out.append(message)
    return out


def _span(text: str, prompt: str, row_id: str, index: int) -> tuple[int, int]:
    stop = text.find(END, len(prompt))
    if stop < 0:
        raise ValueError(f"{row_id}: assistant turn {index} has no end marker")
    return len(prompt), stop + len(END)


def render(tokenizer, row: dict) -> list[tuple[str, list[tuple[int, int]]]]:
    """Texts and the character spans the model must produce in them.

    Each span starts where the run-time generation prompt for that turn ends and
    runs through the turn's end marker. A single-question episode renders every
    assistant turn as it appears at run time, so one text carries all of them.
    When the template rewrites an earlier turn once a later question arrives
    (it drops the empty thinking block), that turn gets a text of its own.
    """
    messages = _messages(row)
    thinking = bool(row.get("thinking"))
    tools = row.get("tools") or None
    kw = dict(tokenize=False, tools=tools, enable_thinking=thinking)
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kw)
    shared, alone = [], []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prompt = tokenizer.apply_chat_template(messages[:index], add_generation_prompt=True, **kw)
        if full.startswith(prompt):
            shared.append(_span(full, prompt, row["id"], index))
            continue
        text = tokenizer.apply_chat_template(messages[:index + 1], add_generation_prompt=False, **kw)
        if not text.startswith(prompt):
            raise ValueError(f"{row['id']}: turn {index} does not continue its run-time prompt")
        alone.append((text, [_span(text, prompt, row["id"], index)]))
    pieces = ([(full, shared)] if shared else []) + alone
    if not pieces:
        raise ValueError(f"{row['id']}: no assistant turns")
    return pieces


def encode(tokenizer, row: dict, max_tokens: int) -> list[tuple[list[int], list[int]]]:
    """Token ids and labels (-100 outside the supervised spans); texts over max_tokens are left out."""
    out = []
    for text, spans in render(tokenizer, row):
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        if len(ids) > max_tokens:
            continue
        labels = [ids[i] if any(start <= a and b <= stop for start, stop in spans) else -100
                  for i, (a, b) in enumerate(offsets)]
        if all(x == -100 for x in labels):
            raise ValueError(f"{row['id']}: nothing supervised")
        out.append((ids, labels))
    return out


def fit(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    if args.output.exists():
        raise FileExistsError(args.output)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    rows = [r for r in load_rows(args.corpus, args.extra) if not r.get("images")]
    examples, skipped = [], 0
    for row in rows:
        items = encode(tokenizer, row, args.max_tokens)
        skipped += not items
        examples.extend(items)
    supervised = sum(sum(1 for x in lab if x != -100) for _, lab in examples)
    print(json.dumps({"rows": len(rows), "examples": len(examples), "too_long": skipped,
                      "tokens": sum(len(i) for i, _ in examples), "supervised_tokens": supervised}), flush=True)

    torch.manual_seed(args.seed)
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    rng = random.Random(args.seed)
    steps = math.ceil(len(examples) * args.epochs / args.accum)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order = []
    for _ in range(math.ceil(args.epochs)):
        epoch = list(range(len(examples)))
        rng.shuffle(epoch)
        order.extend(epoch)
    order = order[: steps * args.accum]
    model.train()
    t0, running = time.time(), []
    for step in range(steps):
        total = 0.0
        for i in order[step * args.accum:(step + 1) * args.accum]:
            ids, labels = examples[i]
            x = torch.tensor([ids], device="cuda")
            y = torch.tensor([labels], device="cuda")
            loss = model(input_ids=x, labels=y).loss / args.accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        sched.step()
        optim.zero_grad(set_to_none=True)
        running.append(total)
        if step % 10 == 0 or step == steps - 1:
            print(json.dumps({"step": step, "of": steps, "loss": round(sum(running[-10:]) / len(running[-10:]), 4),
                              "lr": sched.get_last_lr()[0], "s": round(time.time() - t0)}), flush=True)
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output)
    (args.output / "training.json").write_text(json.dumps({
        "base": args.base, "rank": args.rank, "lr": args.lr, "epochs": args.epochs, "accum": args.accum,
        "examples": len(examples), "supervised_tokens": supervised, "steps": steps,
        "final_loss": sum(running[-10:]) / len(running[-10:]), "seconds": round(time.time() - t0)}, indent=1))


def merge(args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
    model.save_pretrained(args.merged, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.merged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    f = commands.add_parser("fit")
    f.add_argument("corpus", type=Path)
    f.add_argument("output", type=Path)
    f.add_argument("--extra", type=Path, action="append", default=[], help="More JSONL rows (supplements, shards)")
    f.add_argument("--base", default=BASE)
    f.add_argument("--epochs", type=float, default=2.0)
    f.add_argument("--accum", type=int, default=8)
    f.add_argument("--lr", type=float, default=2e-4)
    f.add_argument("--rank", type=int, default=32)
    f.add_argument("--max-tokens", type=int, default=6144)
    f.add_argument("--seed", type=int, default=7530)
    m = commands.add_parser("merge")
    m.add_argument("adapter", type=Path)
    m.add_argument("merged", type=Path)
    m.add_argument("--base", default=BASE)
    args = parser.parse_args()
    fit(args) if args.action == "fit" else merge(args)


if __name__ == "__main__":
    main()
