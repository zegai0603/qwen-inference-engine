"""The KV cache is an optimisation only: it must not change which tokens come out."""
import pytest
import torch
from tokenizers import Tokenizer

from engine.chat import END_OF_REPLY, STOP_TOKENS, system_block, user_turn
from engine.generate import generate, generate_no_cache
from engine.model import ContextFull, KVCache, Model, pick_device


def greedy(logits):
    return int(logits.argmax())


@pytest.fixture(scope="module")
def model():
    return Model(device=pick_device())


@pytest.fixture(scope="module")
def tok():
    return Tokenizer.from_file("weights/tokenizer.json")


def test_cache_gives_same_tokens_as_no_cache(model, tok):
    stop = {tok.token_to_id(t) for t in STOP_TOKENS}
    ids = tok.encode(system_block() + user_turn("Name three primary colours.")).ids
    baseline = list(generate_no_cache(model, ids, stop, max_new_tokens=40))
    cached = list(generate(model, KVCache(model), ids, stop, greedy, max_new_tokens=40))
    assert len(baseline) > 5
    assert cached == baseline


def test_second_turn_reuses_cache(model, tok):
    """Prefilling only the new turn on top of the cache == re-running the whole conversation."""
    stop = {tok.token_to_id(t) for t in STOP_TOKENS}
    turn1 = tok.encode(system_block() + user_turn("Name three primary colours.")).ids
    cache = KVCache(model)
    reply1 = list(generate(model, cache, turn1, stop, greedy, max_new_tokens=40))
    assert cache.len == len(turn1) + len(reply1)

    turn2 = tok.encode(END_OF_REPLY + user_turn("Now name three fruits.")).ids
    reused = list(generate(model, cache, turn2, stop, greedy, max_new_tokens=40))
    fresh = list(generate_no_cache(model, turn1 + reply1 + turn2, stop, max_new_tokens=40))
    assert reused == fresh


def test_context_limit_raises_and_leaves_cache_untouched(model):
    cache = KVCache(model)
    cache.len = model.max_len - 2
    with pytest.raises(ContextFull):
        model.forward(torch.zeros(3, dtype=torch.long, device=model.device), cache)
    assert cache.len == model.max_len - 2
