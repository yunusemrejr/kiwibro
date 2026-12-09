#!/usr/bin/env python3
"""Train and evaluate a Nanbeige LoRA on the KiwiBro agent corpus."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

BASE = 'Nanbeige/Nanbeige4.3-3B'
END = '<|im_end|>'
TARGETS = r'.*layers\.\d+\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'


def read_rows(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def messages(row):
    return [{k: v for k, v in m.items() if k not in ('reasoning', 'reasoning_content')}
            for m in row['messages']]


def render(tokenizer, row, tool_format):
    msgs = messages(row)
    kw = dict(tokenize=False, tools=row.get('tools') or None, enable_thinking=False,
              preserve_thinking=False, tool_call_format=tool_format)
    full = tokenizer.apply_chat_template(msgs, add_generation_prompt=False, **kw)
    shared, separate = [], []
    for index, msg in enumerate(msgs):
        if msg['role'] != 'assistant':
            continue
        prompt = tokenizer.apply_chat_template(msgs[:index], add_generation_prompt=True, **kw)
        text = full if full.startswith(prompt) else tokenizer.apply_chat_template(
            msgs[:index + 1], add_generation_prompt=False, **kw)
        if not text.startswith(prompt):
            raise ValueError(f"{row['id']}: turn {index} does not continue its generation prompt")
        stop = text.find(END, len(prompt))
        if stop < 0:
            raise ValueError(f"{row['id']}: turn {index} lacks end marker")
        span = (len(prompt), stop + len(END))
        if text is full:
            shared.append(span)
        else:
            separate.append((text, [span]))
    pieces = ([(full, shared)] if shared else []) + separate
    if not pieces:
        raise ValueError(f"{row['id']}: no assistant turns")
    return pieces


def encode(tokenizer, row, max_tokens, tool_format):
    result = []
    for text, spans in render(tokenizer, row, tool_format):
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offsets = enc['input_ids'], enc['offset_mapping']
        if len(ids) > max_tokens:
            continue
        labels = [ids[i] if any(start <= a and b <= stop and a < b for start, stop in spans) else -100
                  for i, (a, b) in enumerate(offsets)]
        if all(x == -100 for x in labels):
            raise ValueError(f"{row['id']}: nothing supervised")
        result.append((ids, labels))
    return result


def tokenizer_for(base):
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast.from_pretrained(base, trust_remote_code=False)


def fit(args):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    if args.output.exists():
        raise FileExistsError(args.output)
    tok = tokenizer_for(args.base)
    train = read_rows(args.corpus / 'train.jsonl')
    for path in args.extra:
        if path.name != 'train.jsonl':
            raise ValueError('extra data must be a training split named train.jsonl')
        train.extend(read_rows(path))
    heldout = read_rows(args.corpus / 'heldout.jsonl')
    def prepare(rows):
        examples, skipped = [], 0
        for row in rows:
            if row.get('images'):
                skipped += 1
                continue
            pieces = encode(tok, row, args.max_tokens, args.tool_format)
            skipped += not bool(pieces)
            examples.extend(pieces)
        if not examples:
            raise ValueError('No usable examples')
        return examples, skipped
    examples, skipped = prepare(train)
    validation, val_skipped = prepare(heldout)
    print(json.dumps(dict(train_rows=len(train), train_examples=len(examples), train_skipped=skipped,
                          heldout_rows=len(heldout), heldout_examples=len(validation), heldout_skipped=val_skipped)), flush=True)
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.base, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    if args.resume:
        model = PeftModel.from_pretrained(model, str(args.resume), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                                  target_modules=TARGETS, task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0, betas=(0.9, 0.99))
    steps = math.ceil(len(examples) / args.accum)
    warm = max(1, math.ceil(steps * .03))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1., (s + 1) / warm) *
                                                   .5 * (1 + math.cos(math.pi * min(1., s / steps))))
    order = list(range(len(examples)))
    random.Random(args.seed).shuffle(order)
    model.train()
    start = time.time()
    losses = []
    first_step = 0
    fingerprint = hashlib.sha256(b''.join(path.read_bytes() for path in [args.corpus / 'train.jsonl', *args.extra])).hexdigest()
    if args.resume:
        state = torch.load(args.resume / 'trainer_state.pt', map_location='cpu', weights_only=True)
        if (state['fingerprint'], state['steps'], state['accum'], state['seed'], state['max_tokens'], state['tool_format']) != (fingerprint, steps, args.accum, args.seed, args.max_tokens, args.tool_format):
            raise ValueError('Checkpoint does not match training inputs and settings')
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['rng_cpu'])
        torch.cuda.set_rng_state_all(state['rng_cuda'])
        first_step, losses = state['step'], state['losses']
    for step in range(first_step, steps):
        batch = order[step * args.accum:(step + 1) * args.accum]
        total = 0.
        for i in batch:
            ids, labels = examples[i]
            x = torch.tensor([ids], device='cuda')
            y = torch.tensor([labels], device='cuda')
            loss = model(input_ids=x, labels=y).loss
            total += loss.item()
            (loss / len(batch)).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(total / len(batch))
        if (step + 1) % args.save_steps == 0:
            checkpoint = args.checkpoints / f'ckpt-{step + 1}'
            checkpoint.mkdir(parents=True, exist_ok=False)
            model.save_pretrained(checkpoint, safe_serialization=True)
            torch.save(dict(step=step + 1, losses=losses, fingerprint=fingerprint, steps=steps,
                            accum=args.accum, seed=args.seed, max_tokens=args.max_tokens, tool_format=args.tool_format,
                            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all()),
                       checkpoint / 'trainer_state.pt')
            (checkpoint / 'COMPLETE').write_text('complete\n', encoding='utf-8')
            print(json.dumps(dict(checkpoint=str(checkpoint), step=step + 1)), flush=True)
        if args.stop_after and step + 1 >= args.stop_after:
            print(json.dumps(dict(stopped_after=step + 1)), flush=True)
            return
        if step % 10 == 0 or step == steps - 1:
            print(json.dumps(dict(step=step + 1, steps=steps, loss=losses[-1], seconds=round(time.time() - start))), flush=True)
    model.eval()
    val_sum = val_tokens = 0
    with torch.inference_mode():
        for ids, labels in validation:
            x = torch.tensor([ids], device='cuda')
            y = torch.tensor([labels], device='cuda')
            count = sum(v != -100 for v in labels[1:])
            val_sum += model(input_ids=x, labels=y).loss.item() * count
            val_tokens += count
    args.output.mkdir(parents=True)
    model.save_pretrained(args.output, safe_serialization=True)
    metrics = dict(final_train_loss=sum(losses[-10:]) / len(losses[-10:]), heldout_loss=val_sum / val_tokens,
                   steps=steps, seconds=round(time.time() - start), tool_format=args.tool_format,
                   train_examples=len(examples), heldout_examples=len(validation),
                   train_skipped=skipped, heldout_skipped=val_skipped)
    (args.output / 'training.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics), flush=True)


def parse_response(text, tool_format):
    calls = []
    try:
        blocks = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', text, re.S)
        if text.count('<tool_call>') != len(blocks) or text.count('</tool_call>') != len(blocks):
            raise ValueError('incomplete tool call')
        for block in blocks:
            if tool_format == 'json':
                function = json.loads(block)
            else:
                match = re.fullmatch(r'\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*', block, re.S)
                if not match:
                    raise ValueError('invalid function')
                params = {}
                for name, value in re.findall(r'<parameter=([^>]+)>\s*(.*?)\s*</parameter>', match.group(2), re.S):
                    try:
                        params[name] = json.loads(value)
                    except ValueError:
                        params[name] = value
                function = {'name': match.group(1), 'arguments': params}
            calls.append({'function': function})
        content = re.sub(r'<tool_call>\s*.*?\s*</tool_call>', '', text, flags=re.S).strip()
        return {'role': 'assistant', 'content': content, 'tool_calls': calls}
    except (ValueError, TypeError):
        return {'role': 'assistant', 'content': text, 'tool_calls': [{'function': {}}]}


def generate_all(model, tok, prompts, probes, args):
    """Greedy replies in probe order as (row, text before END, stopped). With --batch above 1, prompts of
    similar length run together, left-padded, which on one GPU is several times faster than one at a time."""
    import torch
    eos = tok.convert_tokens_to_ids(END) if tok.eos_token_id is None else tok.eos_token_id
    order = sorted(range(len(probes)), key=lambda i: len(prompts[i])) if args.batch > 1 else range(len(probes))
    order = list(order)
    done = {}
    tok.padding_side = 'left'
    if tok.pad_token is None:
        tok.pad_token = tok.convert_ids_to_tokens(eos)
    pad = tok.pad_token_id
    for start in range(0, len(order), args.batch):
        chunk = order[start:start + args.batch]
        inputs = tok([prompts[i] for i in chunk], return_tensors='pt', add_special_tokens=False,
                     padding=len(chunk) > 1).to('cuda')
        inputs.pop('token_type_ids', None)  # the tokenizer adds them; Nanbeige's generate refuses them
        if len(chunk) == 1:  # the looped attention builds its own causal mask; a passed one has half its width
            inputs.pop('attention_mask', None)
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=pad)
        width = inputs['input_ids'].shape[1]
        for row_at, i in enumerate(chunk):
            ids = out[row_at, width:].tolist()
            stopped = eos in ids or len(ids) < args.max_new_tokens
            ids = ids[:ids.index(eos) + 1] if eos in ids else ids
            done[i] = (tok.decode(ids, skip_special_tokens=False).split(END, 1)[0], stopped)
    for i, row in enumerate(probes):
        yield (row, *done[i])


def server_replies(prompts, probes, args, scale):
    """The same replies from a llama-server started with --lora <adapter.gguf> --lora-init-without-apply: the
    runtime Kiwibro ships, with the adapter switched per request. Nanbeige's own HF modelling code cannot
    generate with the current transformers cache, so this is the path that scores it."""
    import urllib.error
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def one(prompt):
        body = dict(prompt=prompt, n_predict=args.max_new_tokens, temperature=0, top_k=1, stop=[END],
                    cache_prompt=True, lora=[dict(id=0, scale=scale)])
        request = urllib.request.Request(args.server.rstrip('/') + '/completion', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                out = json.load(response)
        except urllib.error.HTTPError as error:  # e.g. a picture probe longer than a slot: a failure, not a crash
            print(f'refused: {error.read()[:200]!r}', flush=True)
            return '', False
        return out['content'].split(END, 1)[0], not out.get('stopped_limit', False)

    with ThreadPoolExecutor(args.parallel) as pool:
        for row, (text, stopped) in zip(probes, pool.map(one, prompts)):
            yield row, text, stopped


def evaluate(args):
    from scripts.mind.agent_corpus import score
    raw = args.probes.read_bytes()
    probes = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not probes or len({row['id'] for row in probes}) != len(probes):
        raise ValueError('Expected nonempty probes with unique IDs')
    if args.per_family:
        seen = Counter()
        probes = [row for row in probes if (seen.update([row['family']]) or seen[row['family']] <= args.per_family)]
    if args.limit:
        probes = probes[:args.limit]
    if args.output.exists():
        raise FileExistsError(args.output)
    tok = tokenizer_for(args.base)
    model = None
    if not args.server:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.base, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map='cuda')
        model = PeftModel.from_pretrained(model, str(args.adapter))
        model.eval()
    report = {'probes_sha256': hashlib.sha256(raw).hexdigest(), 'tool_format': args.tool_format,
              'scale': args.scale if args.server else 1.0, 'results': {}}
    prompts = [tok.apply_chat_template(messages(row), tokenize=False, tools=row.get('tools') or None,
                                       add_generation_prompt=True, enable_thinking=False, preserve_thinking=False,
                                       tool_call_format=args.tool_format) for row in probes]
    for label in ('base', 'lora'):
        if args.server:
            replies = server_replies(prompts, probes, args, 0.0 if label == 'base' else args.scale)
        else:
            (model.disable_adapter_layers if label == 'base' else model.enable_adapter_layers)()
            replies = generate_all(model, tok, prompts, probes, args)
        totals, records = defaultdict(Counter), []
        for i, (row, text, stopped) in enumerate(replies, 1):
            actual = parse_response(text, args.tool_format)
            passed = bool(stopped and score(row['expected'], actual))
            counter = totals[row['family']]
            counter['total'] += 1
            counter['passed'] += passed
            counter['tool_calls'] += bool(row['expected']['calls'])
            records.append(dict(id=row['id'], passed=passed, stopped=stopped, actual=actual))
            print(f'{label} {i}/{len(probes)} {row["id"]} {passed}', flush=True)
        report['results'][label] = {'total': len(records), 'passed': sum(r['passed'] for r in records),
            'tool_calls': sum(bool(row['expected']['calls']) for row in probes),
            'families': {key: dict(value) for key, value in sorted(totals.items())}, 'records': records}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    train = sub.add_parser('fit')
    train.add_argument('corpus', type=Path)
    train.add_argument('output', type=Path)
    train.add_argument('--extra', type=Path, action='append', default=[])
    train.add_argument('--accum', type=int, default=8)
    train.add_argument('--max-tokens', type=int, default=6144)
    train.add_argument('--seed', type=int, default=7530)
    train.add_argument('--checkpoints', type=Path, required=True)
    train.add_argument('--resume', type=Path)
    train.add_argument('--save-steps', type=int, default=25)
    train.add_argument('--stop-after', type=int, default=0)
    ev = sub.add_parser('eval')
    ev.add_argument('probes', type=Path)
    ev.add_argument('adapter', type=Path)
    ev.add_argument('output', type=Path)
    ev.add_argument('--max-new-tokens', type=int, default=1600)
    ev.add_argument('--batch', type=int, default=1)
    ev.add_argument('--limit', type=int, default=0)
    ev.add_argument('--per-family', type=int, default=0)
    ev.add_argument('--server', help='score through this llama-server instead of transformers')
    ev.add_argument('--parallel', type=int, default=4, help='requests in flight with --server')
    ev.add_argument('--scale', type=float, default=1.0, help='adapter strength with --server')
    for command in (train, ev):
        command.add_argument('--base', default=BASE)
        command.add_argument('--tool-format', choices=('xml', 'json'), default='json')
    args = parser.parse_args()
    if args.action == 'fit':
        if args.accum < 1 or args.max_tokens < 1:
            parser.error('accum and max-tokens must be positive')
        fit(args)
    else:
        if args.max_new_tokens < 1 or args.batch < 1 or args.parallel < 1:
            parser.error('max-new-tokens, batch and parallel must be positive')
        evaluate(args)


if __name__ == '__main__':
    main()
