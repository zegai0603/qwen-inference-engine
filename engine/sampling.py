"""Choosing the next token from the logits.

Order: repetition penalty -> temperature -> top-k -> top-p -> random draw.
"""
import torch


def candidates(logits, seen_ids=(), temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1):
    """Return (probs, ids): the tokens still allowed and their renormalised probabilities."""
    logits = logits.float().cpu().clone()  # clone: the penalty below edits in place

    # Repetition penalty: make tokens already in the conversation less likely.
    # Dividing a positive logit or multiplying a negative one both lower it.
    if repetition_penalty != 1.0 and len(seen_ids) > 0:
        seen = torch.tensor(sorted(set(seen_ids)))
        s = logits[seen]
        logits[seen] = torch.where(s > 0, s / repetition_penalty, s * repetition_penalty)

    # Temperature: below 1 sharpens the distribution, above 1 flattens it.
    logits = logits / temperature

    # Top-k: keep only the k most likely tokens. topk also returns them sorted, most likely first.
    logits, ids = torch.topk(logits, min(top_k, len(logits)))
    probs = torch.softmax(logits, dim=-1)

    # Top-p (nucleus): walk down the sorted list and keep tokens until the kept
    # ones add up to top_p. A token stays if the mass *before* it is under top_p,
    # so the most likely token always stays.
    mass_before = probs.cumsum(-1) - probs
    keep = mass_before < top_p
    probs, ids = probs[keep], ids[keep]
    return probs / probs.sum(), ids


def sample(logits, seen_ids=(), temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1):
    if temperature == 0:  # greedy: keep only the single most likely token (after the penalty)
        temperature, top_k = 1.0, 1
    probs, ids = candidates(logits, seen_ids, temperature, top_k, top_p, repetition_penalty)
    return int(ids[torch.multinomial(probs, 1)])
