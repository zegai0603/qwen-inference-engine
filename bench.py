"""Benchmark greedy generation with and without the KV cache.

python bench.py [--device mps|cpu] [--dtype float32|bfloat16|float16] [--new-tokens 128]
"""
import argparse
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
    return int(logits.argmax())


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
greedy(model.forward(torch.tensor(ids, device=model.device), cache)[-1])  # reading the result waits for the GPU
prefill = time.perf_counter() - start

cache_tokens, t = run(generate(model, KVCache(model), ids, no_stop, greedy, n))
decode_rate = (n - 1) / (t[-1] - t[1])

weights_gb = sum(v.numel() * v.element_size() for v in model.w.values()) / 1e9
cache_mb = (cache.k.numel() + cache.v.numel()) * cache.k.element_size() / 1e6

print(f"device {args.device}, dtype {args.dtype}, torch {torch.__version__}")
print(f"prompt {len(ids)} tokens, {n} new tokens, greedy")
print(f"weights {weights_gb:.2f} GB, KV cache {cache_mb:.0f} MB for {model.max_len} tokens")
print(f"no cache : {base_rate:6.1f} tokens/s  (first half {first_half:.1f}, second half {second_half:.1f})")
print(f"KV cache : {decode_rate:6.1f} tokens/s decode, prefill {prefill * 1000:.0f} ms "
      f"({len(ids) / prefill:.0f} tokens/s), first token after {(t[1] - t[0]) * 1000:.0f} ms")
print(f"speed-up : {decode_rate / base_rate:.1f}x, same tokens as no cache: {cache_tokens == base_tokens}")
