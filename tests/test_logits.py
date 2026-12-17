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
