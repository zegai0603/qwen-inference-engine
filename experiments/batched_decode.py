"""What would batching buy? Decode B conversations at once and measure tokens per second.

The engine serves one conversation and has no batch dimension. This file is a
copy of its forward pass with one added in front (B = conversations), so the
question "how would this serve many users?" has a measured answer.

Every conversation gets the same prompt, so all have the same length. Real
serving also has to handle different lengths and requests that arrive and
finish at different times (continuous batching). That is not built here; this
measures the gain those systems are after.

python -m experiments.batched_decode [--device mps|cpu] [--dtype float32|float16] [--new-tokens 128]
"""
import argparse
import time

import torch

from engine.generate import generate
from engine.model import PAD, KVCache, Model, apply_rope, pick_device, rms_norm

from .common import greedy, prompt_ids

parser = argparse.ArgumentParser()
parser.add_argument("--device", default=pick_device())
parser.add_argument("--dtype", default="float32")
parser.add_argument("--new-tokens", type=int, default=128)
args = parser.parse_args()
model = Model(device=args.device, dtype=getattr(torch, args.dtype))
cfg, w = model.cfg, model.w
K = cfg.num_key_value_heads
G = cfg.num_attention_heads // K
d = cfg.hidden_size // cfg.num_attention_heads
prompt = prompt_ids()
max_len = -(-(len(prompt) + args.new_tokens) // PAD) * PAD  # cache only as long as this run needs


@torch.no_grad()
def forward(ids, keys, values, start):
    """ids (B, T) -> last position's logits (B, vocab). keys, values: (layers, B, K, 1, max_len, d)."""
    B, T = ids.shape
    S = -(-(start + T) // PAD) * PAD  # same padding as the engine
    cos, sin = model.cos[start : start + T], model.sin[start : start + T]
    mask = torch.full((T, S), float("-inf"), device=ids.device, dtype=cos.dtype).triu(start + 1)
    x = w["model.embed_tokens.weight"][ids]  # (B, T, D)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.rms_norm_eps)
        q = (h @ w[a + "q_proj.weight"].T + w[a + "q_proj.bias"]).view(B, T, K, G, d).permute(0, 2, 3, 1, 4)  # (B, K, G, T, d)
        k = (h @ w[a + "k_proj.weight"].T + w[a + "k_proj.bias"]).view(B, T, K, 1, d).permute(0, 2, 3, 1, 4)  # (B, K, 1, T, d)
        v = (h @ w[a + "v_proj.weight"].T + w[a + "v_proj.bias"]).view(B, T, K, 1, d).permute(0, 2, 3, 1, 4)
        keys[i, :, :, :, start : start + T] = apply_rope(k, cos, sin)
        values[i, :, :, :, start : start + T] = v
        scores = apply_rope(q, cos, sin) @ keys[i, :, :, :, :S].transpose(-1, -2) / d**0.5  # (B, K, G, T, S)
        out = torch.softmax(scores + mask, dim=-1) @ values[i, :, :, :, :S]  # (B, K, G, T, d)
        x = x + out.permute(0, 3, 1, 2, 4).reshape(B, T, -1) @ w[a + "o_proj.weight"].T
        x = x + model.mlp(rms_norm(x, w[p + "post_attention_layernorm.weight"], cfg.rms_norm_eps), p + "mlp.")
    return rms_norm(x[:, -1], w["model.norm.weight"], cfg.rms_norm_eps) @ w["model.embed_tokens.weight"].T


def decode(B, n):
    """Greedy-decode n tokens for B conversations. Returns (seconds per step, tokens per conversation)."""
    shape = (cfg.num_hidden_layers, B, K, 1, max_len, d)
    keys = torch.zeros(shape, device=args.device, dtype=model.cos.dtype)
    values = torch.zeros(shape, device=args.device, dtype=model.cos.dtype)
    logits = forward(torch.tensor([prompt] * B, device=args.device), keys, values, 0)
    on_cpu, steps, times = torch.zeros(B, dtype=torch.long), [], []
    for step in range(n):
        next_ids = logits.argmax(-1)  # (B,)
        # Same order as engine/generate.py: queue the next step, then wait for these tokens.
        on_cpu.copy_(next_ids, non_blocking=True)
        mark = None
        if args.device != "cpu":
            mark = torch.Event(device=args.device)
            mark.record()
        logits = forward(next_ids[:, None], keys, values, len(prompt) + step)
        if mark:
            mark.synchronize()
        steps.append(on_cpu.tolist())
        times.append(time.perf_counter())
    return (times[-1] - times[0]) / (n - 1), list(zip(*steps))


n = args.new_tokens
expected = tuple(generate(model, KVCache(model), prompt, set(), greedy, n))
kv_bytes = 2 * cfg.num_hidden_layers * K * d * model.cos.element_size()
print(f"{args.device} {args.dtype}, {len(prompt)}-token prompt, {n} new tokens per conversation")
print(f"KV cache: {kv_bytes / 1024:.1f} KB per token per conversation")
print("conversations | ms per step | tokens/s each | tokens/s total | vs one | identical to the engine")
one = None
for B in (1, 2, 4, 8, 16, 32):
    decode(B, 8)  # warm-up
    step, tokens = sorted(decode(B, n) for _ in range(3))[1]  # median of 3
    one = one or 1 / step
    same = sum(t == expected for t in tokens)
    print(f"{B:13d} | {step * 1000:11.2f} | {1 / step:13.1f} | {B / step:14.1f} | {B / step / one:5.1f}x | {same} of {B}")
