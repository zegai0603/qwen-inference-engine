"""Turning logits into a stream of tokens."""
import torch


def generate_no_cache(model, prompt_ids, stop_ids, max_new_tokens=256):
    """Baseline: greedy decoding that re-runs the whole sequence for every new token.

    Token n costs a forward pass over all n tokens so far, so the work per
    token grows as the reply gets longer. Kept as the benchmark baseline.
    """
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        logits = model.forward(torch.tensor(ids, device=model.device), last_only=True)
        next_id = int(logits.argmax())
        if next_id in stop_ids:
            return
        ids.append(next_id)
        yield next_id


def generate(model, cache, new_ids, stop_ids, pick, max_new_tokens=512):
    """Generate with the KV cache. `new_ids` are the tokens not yet in the cache.

    Prefill: one forward pass over all the new prompt tokens at once.
    Decode: one forward pass per generated token, over that single token.
    `pick` turns the last position's logits into the next token id.
    Every token yielded has been fed into the cache, so after this returns the
    cache holds exactly: everything before + new_ids + the yielded tokens.
    """
    logits = model.forward(torch.tensor(new_ids, device=model.device), cache, last_only=True)  # prefill
    for _ in range(max_new_tokens):
        next_id = pick(logits)
        if next_id in stop_ids:
            return
        logits = model.forward(torch.tensor([next_id], device=model.device), cache, last_only=True)  # decode
        yield next_id
