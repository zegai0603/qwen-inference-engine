"""Does it matter whether the loop waits for a token before or after it queues the next step?

Both loops run the same model code and produce the same tokens. The only
difference is the order of two things: reading the token back from the device,
and handing the device the next forward pass.

python -m experiments.loop_order [float32|float16] [mps|cpu]
"""
import sys

import torch

from engine.generate import generate
from engine.model import KVCache, Model, pick_device

from .common import decode_rate, greedy, prompt_ids

dtype = sys.argv[1] if len(sys.argv) > 1 else "float32"
device = sys.argv[2] if len(sys.argv) > 2 else pick_device()
model = Model(device=device, dtype=getattr(torch, dtype))
ids = prompt_ids()


def wait_then_queue(n):
    """The engine's first loop: read the token (this blocks), then queue the next pass."""
    cache = KVCache(model)
    logits = model.forward(torch.tensor(ids, device=device), cache, last_only=True)
    for _ in range(n):
        token = int(logits.argmax())  # blocks until the device has finished this step
        logits = model.forward(torch.tensor([token], device=device), cache, last_only=True)
        yield token


def queue_then_wait(n):
    """The engine's current loop (engine/generate.py)."""
    return generate(model, KVCache(model), ids, set(), greedy, n)


slow, a = decode_rate(wait_then_queue)
fast, b = decode_rate(queue_then_wait)
print(f"{device} {dtype}")
print(f"wait for the token, then queue the next step: {slow:6.1f} tokens/s")
print(f"queue the next step, then wait for the token: {fast:6.1f} tokens/s  ({fast / slow:.2f}x)")
print(f"same tokens: {a == b}")
