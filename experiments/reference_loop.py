"""Why is transformers' generate() faster than calling its model one token at a time?

Three measurements on the reference implementation (needs requirements-dev.txt):
1. its model called step by step in a plain loop that reads each token back,
2. its generate(),
3. a Python profile of generate(), to see where it waits for the device.

python -m experiments.reference_loop [float32|float16]
"""
import cProfile
import pstats
import sys
import time

import torch
from transformers import AutoModelForCausalLM

from engine.model import pick_device

from .common import prompt_ids

dtype = sys.argv[1] if len(sys.argv) > 1 else "float32"
device = pick_device()
model = AutoModelForCausalLM.from_pretrained("weights", dtype=getattr(torch, dtype)).to(device).eval()
ids = torch.tensor([prompt_ids()], device=device)
N = 200


@torch.no_grad()
def plain_loop(n):
    out = model(input_ids=ids, use_cache=True)
    for _ in range(n):
        token = int(out.logits[0, -1].argmax())  # read the token back: blocks until the device is done
        out = model(input_ids=torch.tensor([[token]], device=device), past_key_values=out.past_key_values, use_cache=True)


@torch.no_grad()
def its_generate(n):
    model.generate(ids, max_new_tokens=n, min_new_tokens=n, do_sample=False, use_cache=True, pad_token_id=151643,
                   repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)


def ms_per_token(fn):
    fn(8)  # warm-up
    start = time.perf_counter()
    fn(N)
    return (time.perf_counter() - start) / N * 1000


print(f"transformers on {device}, {dtype}")
print(f"model called one token at a time: {ms_per_token(plain_loop):5.2f} ms per token")
print(f"generate()                      : {ms_per_token(its_generate):5.2f} ms per token")

profile = cProfile.Profile()
profile.enable()
its_generate(N)
profile.disable()
print("generate(): the five functions with the most time spent inside them")
rows = sorted(pstats.Stats(profile).stats.items(), key=lambda item: -item[1][2])[:5]
for (path, line, name), (_, calls, own_time, _, _) in rows:
    print(f"  {own_time / N * 1000:6.2f} ms per token, {calls / N:5.1f} calls per token: {name} ({path.split('/')[-1]}:{line})")
