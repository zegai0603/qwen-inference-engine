"""Shared by the experiments: the benchmark prompt, greedy picking and a timer."""
import time

from tokenizers import Tokenizer

from engine.chat import system_block, user_turn

PROMPT = "Explain step by step how a transformer language model generates text."


def prompt_ids():
    return Tokenizer.from_file("weights/tokenizer.json").encode(system_block() + user_turn(PROMPT)).ids


def greedy(logits):
    return logits.argmax().view(1)


def decode_rate(make_generator, n=256):
    """Tokens per second of a token generator (median of 3, first token excluded), and its tokens."""
    list(make_generator(8))  # warm-up
    rates = []
    for _ in range(3):
        tokens, times = [], [time.perf_counter()]
        for token in make_generator(n):
            tokens.append(token)
            times.append(time.perf_counter())
        rates.append((n - 1) / (times[-1] - times[1]))
    return sorted(rates)[1], tokens
