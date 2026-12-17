"""Turning logits into a stream of tokens."""
import torch


def generate_no_cache(model, prompt_ids, stop_ids, max_new_tokens=256):
    """Baseline: greedy decoding that re-runs the whole sequence for every new token.

    Token n costs a forward pass over all n tokens so far, so the work per
    token grows as the reply gets longer. Kept as the benchmark baseline.
    """
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        logits = model.forward(torch.tensor(ids, device=model.device))[-1]
        next_id = int(logits.argmax())
        if next_id in stop_ids:
            return
        ids.append(next_id)
        yield next_id
