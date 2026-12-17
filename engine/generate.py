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
    `pick` turns the last position's logits into the next token id, as a
    1-element tensor that stays on the device.

    A GPU runs its work in the background, and reading a value from it blocks
    until that value is ready. So each step queues the next forward pass first
    and only then waits for the current token: the CPU prepares step n+1 while
    the GPU is still finishing step n. The price is that a token is fed to the
    model before we know what it is. If it turns out to be a stop token, or the
    wait is interrupted, that one step is undone by moving the cache length back.

    Every token yielded has been fed into the cache, so after this returns the
    cache holds exactly: everything before + new_ids + the yielded tokens.
    """
    device = model.device
    logits = model.forward(torch.tensor(new_ids, device=device), cache, last_only=True)  # prefill
    token_cpu = torch.zeros(1, dtype=torch.long)
    for _ in range(max_new_tokens):
        next_id = pick(logits)  # on the device; its value is not known here yet
        token_cpu.copy_(next_id, non_blocking=True)  # start bringing it to the CPU
        mark = None
        if device != "cpu":  # on CPU every operation finishes before the next line runs
            mark = torch.Event(device=device)
            mark.record()  # a marker in the device's queue, right after that copy
        before = cache.len
        try:
            logits = model.forward(next_id, cache, last_only=True)  # decode: queue the next step now
            if mark:
                mark.synchronize()  # wait only as far as the marker, not for the step just queued
            token = int(token_cpu)
        except BaseException:  # e.g. Ctrl-C while waiting: the token was never shown
            cache.len = before
            raise
        if token in stop_ids:
            cache.len = before  # the stop token was fed ahead of time; take it back out
            return
        yield token
