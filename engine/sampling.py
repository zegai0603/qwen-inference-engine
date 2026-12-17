"""Choosing the next token from the logits.

Order: repetition penalty -> temperature -> top-k -> top-p -> random draw.

Everything here runs on the logits' own device and nothing reads a value back
to the CPU. On a GPU a read-back blocks until all queued work is done, and the
generation loop wants to queue the next step before it waits (see generate.py).
"""
import torch


def candidates(logits, seen=None, temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1):
    """Return (probs, ids): the top_k tokens, most likely first, and their probabilities.

    Tokens cut by top-p keep their place with probability 0.
    `seen` is a boolean vector over the vocabulary: True for tokens already in the conversation.
    """
    logits = logits.float()

    # Repetition penalty: make tokens already in the conversation less likely.
    # Dividing a positive logit or multiplying a negative one both lower it.
    if seen is not None and repetition_penalty != 1.0:
        penalised = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
        logits = torch.where(seen, penalised, logits)

    # Temperature: below 1 sharpens the distribution, above 1 flattens it.
    logits = logits / temperature

    # Top-k: keep only the k most likely tokens. topk also returns them sorted, most likely first.
    logits, ids = torch.topk(logits, min(top_k, len(logits)))
    probs = torch.softmax(logits, dim=-1)

    # Top-p (nucleus): walk down the sorted list and keep tokens until the kept
    # ones add up to top_p. A token stays if the mass *before* it is under top_p,
    # so the most likely token always stays. The others get probability 0.
    mass_before = probs.cumsum(-1) - probs
    probs = probs * (mass_before < top_p)
    return probs / probs.sum(), ids


def sample(logits, seen=None, temperature=0.7, top_k=20, top_p=0.8, repetition_penalty=1.1):
    """Return the chosen token id as a 1-element tensor on the logits' device."""
    if temperature == 0:  # greedy: keep only the single most likely token (after the penalty)
        temperature, top_k = 1.0, 1
    probs, ids = candidates(logits, seen, temperature, top_k, top_p, repetition_penalty)
    return ids[torch.multinomial(probs, 1)]
