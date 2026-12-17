import torch

from engine.sampling import candidates, sample

# Probabilities 0.5, 0.3, 0.15, 0.05 for token ids 0..3.
LOGITS = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
PLAIN = dict(temperature=1.0, top_k=4, top_p=1.0, repetition_penalty=1.0)


def kept(probs, ids):
    return ids[probs > 0].tolist()


def seen_mask(size, ids):
    mask = torch.zeros(size, dtype=torch.bool)
    mask[ids] = True
    return mask


def test_no_filtering_keeps_the_distribution():
    probs, ids = candidates(LOGITS, **PLAIN)
    assert ids.tolist() == [0, 1, 2, 3]
    assert torch.allclose(probs, torch.tensor([0.5, 0.3, 0.15, 0.05]))


def test_top_k_keeps_k_most_likely():
    probs, ids = candidates(LOGITS, **{**PLAIN, "top_k": 2})
    assert ids.tolist() == [0, 1]
    assert torch.allclose(probs, torch.tensor([0.625, 0.375]))  # 0.5/0.8, 0.3/0.8


def test_top_p_keeps_smallest_set_reaching_p():
    # 0.5 alone is under 0.7, so token 1 is added (0.8 >= 0.7) and the rest are cut.
    probs, ids = candidates(LOGITS, **{**PLAIN, "top_p": 0.7})
    assert kept(probs, ids) == [0, 1]
    assert torch.allclose(probs, torch.tensor([0.625, 0.375, 0.0, 0.0]))
    # A tiny p still keeps the most likely token.
    assert kept(*candidates(LOGITS, **{**PLAIN, "top_p": 0.01})) == [0]


def test_temperature_sharpens_and_zero_is_greedy():
    cold, _ = candidates(LOGITS, **{**PLAIN, "temperature": 0.5})
    assert cold[0] > 0.5
    assert int(sample(LOGITS, temperature=0)) == 0


def test_repetition_penalty_lowers_seen_tokens():
    logits = torch.tensor([2.0, 1.9, -1.0, -1.1])
    before = logits.clone()
    probs, ids = candidates(logits, seen_mask(4, [0, 2]), **{**PLAIN, "repetition_penalty": 2.0})
    # Token 0 drops from 2.0 to 1.0 and token 2 from -1.0 to -2.0, so each falls below its neighbour.
    assert ids.tolist() == [1, 0, 3, 2]
    assert torch.equal(logits, before)  # the caller's logits are not modified


def test_sample_only_returns_allowed_tokens():
    torch.manual_seed(0)
    drawn = {int(sample(LOGITS, **{**PLAIN, "top_k": 2})) for _ in range(200)}
    assert drawn == {0, 1}


def test_greedy_still_applies_repetition_penalty():
    logits = torch.tensor([2.0, 1.9])
    assert int(sample(logits, temperature=0, repetition_penalty=1.0)) == 0
    assert int(sample(logits, seen_mask(2, [0]), temperature=0, repetition_penalty=2.0)) == 1
