"""Speed of the reference implementation (Hugging Face transformers) on this machine.

Not part of the engine and not a test: a yardstick for bench.py. Same prompt,
greedy, KV cache on, exactly N new tokens.

python tests/reference_speed.py [--device mps|cpu] [--dtype float32|bfloat16|float16] [--new-tokens 256]
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent.parent))
from engine.chat import system_block, user_turn  # noqa: E402
from engine.model import pick_device  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--device", default=pick_device())
parser.add_argument("--dtype", default="float32")
parser.add_argument("--new-tokens", type=int, default=256)
args = parser.parse_args()

PROMPT = "Explain step by step how a transformer language model generates text."
ids = Tokenizer.from_file("weights/tokenizer.json").encode(system_block() + user_turn(PROMPT)).ids
x = torch.tensor([ids], device=args.device)
model = AutoModelForCausalLM.from_pretrained("weights", dtype=getattr(torch, args.dtype)).to(args.device)


def generate(n):
    with torch.no_grad():
        return model.generate(x, max_new_tokens=n, min_new_tokens=n, do_sample=False, use_cache=True,
                              pad_token_id=151643, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)


generate(8)  # warm-up
rates = []
for _ in range(3):
    start = time.perf_counter()
    generate(args.new_tokens)
    rates.append(args.new_tokens / (time.perf_counter() - start))
print(f"transformers {args.dtype} on {args.device}: {sorted(rates)[1]:.1f} tokens/s "
      f"(median of 3, prefill included: {', '.join(f'{r:.1f}' for r in sorted(rates))})")
