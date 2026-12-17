"""The KV cache is an optimisation only: it must not change which tokens come out."""
import pytest
import torch
from tokenizers import Tokenizer

from engine.chat import END_OF_REPLY, STOP_TOKENS, system_block, user_turn
from engine.generate import generate, generate_no_cache
from engine.model import ContextFull, KVCache, Model, pick_device


def greedy(logits):
    return logits.argmax().view(1)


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


def test_unused_cache_slots_do_not_leak(model, tok):
    """Attention reads padded cache slots past the current length (and old data after /reset).
    The mask must hide them completely."""
    x = torch.tensor(tok.encode(system_block() + user_turn("Hello")).ids, device=model.device)
    clean = model.forward(x, KVCache(model))
    dirty = KVCache(model)
    dirty.k.fill_(123.0)
    dirty.v.fill_(-45.0)
    assert torch.equal(model.forward(x, dirty), clean)
    assert torch.allclose(clean, model.forward(x), atol=1e-3)  # and it agrees with the no-cache path


def test_stop_token_is_not_left_in_the_cache(model, tok):
    """generate() feeds each token before it knows its value; a stop token must be taken back out."""
    stop = {tok.token_to_id(t) for t in STOP_TOKENS}
    ids = tok.encode(system_block() + user_turn("Say hi in three words.")).ids
    cache = KVCache(model)
    reply = list(generate(model, cache, ids, stop, greedy, max_new_tokens=100))
    assert len(reply) < 100  # it stopped on a stop token, not on the length limit
    assert cache.len == len(ids) + len(reply)
