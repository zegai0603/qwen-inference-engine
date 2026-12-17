"""Qwen2.5 decoder-only transformer, written with plain tensor operations.

Letters used in shape comments:
  T = tokens in the sequence      D = hidden size (896)
  H = query heads (14)            K = key/value heads (2)
  G = H // K (7)                  d = head size, D // H (64)
There is no batch dimension: the engine serves one sequence at a time.
"""
import json
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from safetensors.torch import load_file


@dataclass
class Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int  # longest context the model was trained for

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        return cls(**{f.name: raw[f.name] for f in fields(cls)})


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def rms_norm(x, weight, eps):
    # Divide each vector by its root-mean-square, then apply a learned scale.
    # Computed in float32: values here reach about 1,700, and their squares
    # overflow float16 (max 65,504). In float32 mode .float() changes nothing.
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def rope_tables(head_dim, theta, max_len):
    # One rotation speed per pair of dimensions: fast for the first pairs, slow for the last.
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2) / head_dim)  # (d/2,)
    angles = torch.outer(torch.arange(max_len), inv_freq)  # (max_len, d/2): position * speed
    angles = torch.cat([angles, angles], dim=-1)  # (max_len, d)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    # x: (..., T, d). Dimension i is paired with dimension i + d/2 and each pair is
    # rotated by that position's angle: (a, b) -> (a cos - b sin, b cos + a sin).
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


# With a cache, attention reads the cache up to a multiple of this many tokens (see forward).
PAD = 64


class ContextFull(Exception):
    pass


class KVCache:
    """Keys and values of every token seen so far, for every layer.

    Space for max_len tokens is allocated once. `len` says how many positions are
    filled; everything past it is unused. Keys are stored after RoPE: a key's
    rotation depends only on its own position, so it never needs recomputing.
    """

    def __init__(self, model):
        cfg = model.cfg
        d = cfg.hidden_size // cfg.num_attention_heads
        shape = (cfg.num_hidden_layers, cfg.num_key_value_heads, 1, model.max_len, d)
        dtype = model.cos.dtype
        self.k = torch.zeros(shape, device=model.device, dtype=dtype)
        self.v = torch.zeros(shape, device=model.device, dtype=dtype)
        self.len = 0


class Model:
    def __init__(self, weights_dir="weights", device="cpu", dtype=torch.float32, max_len=4096):
        weights_dir = Path(weights_dir)
        self.cfg = Config.load(weights_dir / "config.json")
        self.device = device
        self.max_len = max_len
        # The file stores bfloat16; cast to the dtype we compute in.
        self.w = {k: v.to(device, dtype) for k, v in load_file(weights_dir / "model.safetensors").items()}
        head_dim = self.cfg.hidden_size // self.cfg.num_attention_heads
        cos, sin = rope_tables(head_dim, self.cfg.rope_theta, max_len)
        self.cos, self.sin = cos.to(device, dtype), sin.to(device, dtype)

    def attention(self, x, prefix, mask, layer, cache):
        w, cfg = self.w, self.cfg
        T, D = x.shape
        K = cfg.num_key_value_heads
        G = cfg.num_attention_heads // K
        d = D // cfg.num_attention_heads

        q = x @ w[prefix + "q_proj.weight"].T + w[prefix + "q_proj.bias"]  # (T, H*d)
        k = x @ w[prefix + "k_proj.weight"].T + w[prefix + "k_proj.bias"]  # (T, K*d)
        v = x @ w[prefix + "v_proj.weight"].T + w[prefix + "v_proj.bias"]  # (T, K*d)

        # Grouped-query attention: query head h reads key/value head h // G.
        # Splitting the H query heads into (K, G) lets broadcasting share each
        # key/value head across its G query heads without copying it.
        q = q.view(T, K, G, d).permute(1, 2, 0, 3)  # (K, G, T, d)
        k = k.view(T, K, 1, d).permute(1, 2, 0, 3)  # (K, 1, T, d)
        v = v.view(T, K, 1, d).permute(1, 2, 0, 3)  # (K, 1, T, d)

        # The new tokens sit at absolute positions start .. start+T.
        start = cache.len if cache else 0
        cos, sin = self.cos[start : start + T], self.sin[start : start + T]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache:
            # Store the new keys/values, then attend over the first S cache slots.
            # S is start + T rounded up (see forward); the mask hides the unused slots.
            S = mask.shape[1]
            cache.k[layer, :, :, start : start + T] = k
            cache.v[layer, :, :, start : start + T] = v
            k = cache.k[layer, :, :, :S]  # (K, 1, S, d)
            v = cache.v[layer, :, :, :S]

        scores = q @ k.transpose(-1, -2) / d**0.5  # (K, G, T, S)
        probs = torch.softmax(scores + mask, dim=-1)
        out = probs @ v  # (K, G, T, d)
        out = out.permute(2, 0, 1, 3).reshape(T, D)  # heads back side by side
        return out @ w[prefix + "o_proj.weight"].T

    def mlp(self, x, prefix):
        # SwiGLU: a SiLU-activated gate multiplies a second linear projection.
        w = self.w
        gate = torch.nn.functional.silu(x @ w[prefix + "gate_proj.weight"].T)
        return (gate * (x @ w[prefix + "up_proj.weight"].T)) @ w[prefix + "down_proj.weight"].T

    @torch.no_grad()
    def forward(self, ids, cache=None, last_only=False):
        """ids: (T,) token ids -> logits (T, vocab): scores for the token after each position.

        With a cache, `ids` are only the new tokens; they attend to the cached ones too.
        last_only returns just the final position's logits (vocab,), which is all
        generation needs, and skips the output head for the other positions.
        """
        w, eps = self.w, self.cfg.rms_norm_eps
        T = len(ids)
        start = cache.len if cache else 0
        if start + T > self.max_len:
            raise ContextFull(f"{start + T} tokens would exceed the context limit of {self.max_len}")
        x = w["model.embed_tokens.weight"][ids]  # (T, D)
        # S = how many positions attention looks at. Without a cache, exactly T.
        # With a cache, start + T rounded up to a multiple of PAD: the tensor shapes
        # then stay the same for PAD steps in a row, and MPS is slower when every
        # step brings a new shape. Measured 9 to 13% faster decode, same tokens.
        S = min(-(-(start + T) // PAD) * PAD, self.max_len) if cache else T
        # Causal mask, (T, S): new token i sits at position start + i and may not look
        # at any later position. That also hides the unused cache slots up to S.
        mask = torch.full((T, S), float("-inf"), device=x.device, dtype=x.dtype).triu(start + 1)
        for i in range(self.cfg.num_hidden_layers):
            p = f"model.layers.{i}."
            x = x + self.attention(rms_norm(x, w[p + "input_layernorm.weight"], eps), p + "self_attn.", mask, i, cache)
            x = x + self.mlp(rms_norm(x, w[p + "post_attention_layernorm.weight"], eps), p + "mlp.")
        if cache:
            # Advance only after every layer has written, so an interrupted pass leaves the cache valid.
            cache.len += T
        if last_only:
            x = x[-1]
        x = rms_norm(x, w["model.norm.weight"], eps)
        # The output head shares its weights with the embedding table (tied weights).
        return x @ w["model.embed_tokens.weight"].T
