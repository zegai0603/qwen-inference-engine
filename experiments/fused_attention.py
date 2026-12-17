"""How much of the remaining gap to transformers is PyTorch's fused attention call?

The engine writes attention out as matmul, softmax, matmul. PyTorch also has
F.scaled_dot_product_attention, which does those three steps in one call and is
what transformers uses. This swaps it into the engine, changes nothing else,
and measures the difference. The engine does not use it: writing attention out
is the point of the exercise.

python -m experiments.fused_attention [float32|float16]
"""
import sys

import torch
import torch.nn.functional as F

from engine.generate import generate
from engine.model import KVCache, Model, apply_rope, pick_device

from .common import decode_rate, greedy, prompt_ids

dtype = sys.argv[1] if len(sys.argv) > 1 else "float32"
model = Model(device=pick_device(), dtype=getattr(torch, dtype))
ids = prompt_ids()


def fused_attention(self, x, prefix, mask, layer, cache):
    """engine/model.py attention() with its last five lines replaced by one fused call."""
    w, cfg = self.w, self.cfg
    T, D = x.shape
    K = cfg.num_key_value_heads
    G = cfg.num_attention_heads // K
    d = D // cfg.num_attention_heads
    q = (x @ w[prefix + "q_proj.weight"].T + w[prefix + "q_proj.bias"]).view(T, K, G, d).permute(1, 2, 0, 3)
    k = (x @ w[prefix + "k_proj.weight"].T + w[prefix + "k_proj.bias"]).view(T, K, 1, d).permute(1, 2, 0, 3)
    v = (x @ w[prefix + "v_proj.weight"].T + w[prefix + "v_proj.bias"]).view(T, K, 1, d).permute(1, 2, 0, 3)
    start, S = cache.len, mask.shape[1]
    cos, sin = self.cos[start : start + T], self.sin[start : start + T]
    cache.k[layer, :, :, start : start + T] = apply_rope(k, cos, sin)
    cache.v[layer, :, :, start : start + T] = v
    k = cache.k[layer, :, :, :S].expand(K, G, S, d)
    v = cache.v[layer, :, :, :S].expand(K, G, S, d)
    out = F.scaled_dot_product_attention(apply_rope(q, cos, sin), k, v, attn_mask=mask)
    return out.permute(2, 0, 1, 3).reshape(T, D) @ w[prefix + "o_proj.weight"].T


def run(n):
    return generate(model, KVCache(model), ids, set(), greedy, n)


ours, a = decode_rate(run)
Model.attention = fused_attention
fused, b = decode_rate(run)
print(f"{model.device} {dtype}")
print(f"attention written out (the engine): {ours:6.1f} tokens/s")
print(f"PyTorch's fused attention call    : {fused:6.1f} tokens/s  ({fused / ours:.2f}x)")
print(f"same tokens: {a == b}")
