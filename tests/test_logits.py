"""Our forward pass must give the same logits as the Hugging Face reference.

transformers is used here only, as a reference. The engine never imports it.
"""
import pytest
import torch
from tokenizers import Tokenizer

from engine.model import Model, pick_device

PROMPT = "<|im_start|>user\nWhy is the sky blue? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n"


@pytest.fixture(scope="module")
def ids():
    return Tokenizer.from_file("weights/tokenizer.json").encode(PROMPT).ids


@pytest.fixture(scope="module")
def reference(ids):
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained("weights", dtype=torch.float32)
    with torch.no_grad():
        return ref(torch.tensor([ids])).logits[0]


@pytest.mark.parametrize("device", ["cpu", pick_device()])
def test_logits_match_reference(ids, reference, device):
    ours = Model(device=device).forward(torch.tensor(ids, device=device)).cpu()
    diff = (ours - reference).abs().max().item()
    print(f"{device}: max abs logit diff {diff:.2e} (logit range {reference.min():.1f} to {reference.max():.1f})")
    assert diff < 1e-2
    assert torch.equal(ours.argmax(-1), reference.argmax(-1))


def test_last_only_equals_last_row(ids):
    model = Model()
    x = torch.tensor(ids)
    assert torch.allclose(model.forward(x, last_only=True), model.forward(x)[-1], atol=1e-4)


def test_float16_stays_close_to_float32(ids):
    """Guards a bug we hit: squaring inside RMSNorm overflowed float16 and wrecked the logits."""
    device = pick_device()
    x = torch.tensor(ids, device=device)
    full = Model(device=device).forward(x)
    half = Model(device=device, dtype=torch.float16).forward(x).float()
    assert (half - full).abs().max().item() < 1.0
    assert (half.argmax(-1) == full.argmax(-1)).float().mean().item() > 0.9
