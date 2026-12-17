"""Benchmark greedy generation with and without the KV cache.

python bench.py [--device mps|cpu] [--dtype float32|bfloat16|float16] [--new-tokens 128]
"""
import argparse
import statistics
import time

import torch
from tokenizers import Tokenizer

from engine.chat import system_block, user_turn
from engine.generate import generate, generate_no_cache
from engine.model import KVCache, Model, pick_device

parser = argparse.ArgumentParser()
parser.add_argument("--device", default=pick_device())
parser.add_argument("--dtype", default="float32")
parser.add_argument("--new-tokens", type=int, default=128)
args = parser.parse_args()

PROMPT = "Explain step by step how a transformer language model generates text."


def greedy(logits):
    return logits.argmax().view(1)  # stays on the device, as generate() expects


def run(gen):
    """Consume a generator; return its tokens and the time each one arrived."""
    times, tokens = [time.perf_counter()], []
    for token in gen:
        tokens.append(token)
        times.append(time.perf_counter())
    return tokens, times


tok = Tokenizer.from_file("weights/tokenizer.json")
model = Model(device=args.device, dtype=getattr(torch, args.dtype))
ids = tok.encode(system_block() + user_turn(PROMPT)).ids
n = args.new_tokens
no_stop = set()  # never stop early, so every run generates exactly n tokens

# Warm-up: the first calls on a device include one-off setup cost.
run(generate(model, KVCache(model), ids, no_stop, greedy, 8))
run(generate_no_cache(model, ids, no_stop, 8))

base_tokens, t = run(generate_no_cache(model, ids, no_stop, n))
base_rate = n / (t[-1] - t[0])
first_half = (n // 2) / (t[n // 2] - t[0])
second_half = (n - n // 2) / (t[-1] - t[n // 2])

# Prefill alone: one pass over the prompt into an empty cache.
cache = KVCache(model)
start = time.perf_counter()
int(greedy(model.forward(torch.tensor(ids, device=model.device), cache, last_only=True)))  # reading the result waits for the GPU
prefill = time.perf_counter() - start

# Decode speed is noisy from run to run, so take the median of three.
rates = []
for _ in range(3):
    cache_tokens, t = run(generate(model, KVCache(model), ids, no_stop, greedy, n))
    rates.append((n - 1) / (t[-1] - t[1]))
decode_rate = statistics.median(rates)

weights_gb = sum(v.numel() * v.element_size() for v in model.w.values()) / 1e9
cache_mb = (cache.k.numel() + cache.v.numel()) * cache.k.element_size() / 1e6

print(f"device {args.device}, dtype {args.dtype}, torch {torch.__version__}")
print(f"prompt {len(ids)} tokens, {n} new tokens, greedy")
print(f"weights {weights_gb:.2f} GB, KV cache {cache_mb:.0f} MB for {model.max_len} tokens")
print(f"no cache : {base_rate:6.1f} tokens/s  (first half {first_half:.1f}, second half {second_half:.1f})")
print(f"KV cache : {decode_rate:6.1f} tokens/s decode (median of 3: {', '.join(f'{r:.1f}' for r in sorted(rates))}), prefill {prefill * 1000:.0f} ms "
      f"({len(ids) / prefill:.0f} tokens/s), first token after {(t[1] - t[0]) * 1000:.0f} ms")
print(f"speed-up : {decode_rate / base_rate:.1f}x, same tokens as no cache: {cache_tokens == base_tokens}")

if args.dtype != "float32":
    # What does lower precision cost? Compare against float32 on the same device.
    full = Model(device=args.device)
    x = torch.tensor(ids, device=model.device)
    diff = (model.forward(x).float() - full.forward(x)).abs().max().item()
    full_tokens, _ = run(generate(full, KVCache(full), ids, no_stop, greedy, n))
    same = next((i for i, (a, b) in enumerate(zip(cache_tokens, full_tokens)) if a != b), n)
    print(f"vs float32: max abs logit diff {diff:.3f} on the prompt, first {same} of {n} greedy tokens identical")
