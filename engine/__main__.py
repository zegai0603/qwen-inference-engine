"""Command line chat:  python -m engine chat"""
import argparse
import readline  # noqa: F401  (importing it gives input() line editing and history)
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .chat import END_OF_REPLY, STOP_TOKENS, encode_user_turn, system_block
from .generate import generate
from .model import ContextFull, KVCache, Model, pick_device
from .sampling import sample


def chat(args):
    # Reject values that would crash or give nonsense later, before the slow model load.
    for flag, ok, need in [
        ("--max-len", args.max_len >= 2, "at least 2"),
        ("--max-new-tokens", args.max_new_tokens >= 1, "at least 1"),
        ("--temperature", args.temperature >= 0, "0 or more"),
        ("--top-k", args.top_k >= 1, "at least 1"),
        ("--top-p", 0 < args.top_p <= 1, "above 0 and at most 1"),
        ("--repetition-penalty", args.repetition_penalty > 0, "above 0"),
    ]:
        if not ok:
            raise SystemExit(f"{flag} must be {need}")
    if not Path("weights/model.safetensors").exists():
        raise SystemExit("weights/ not found: run ./download_weights.sh from the repo root first")
    print("loading model...", end="", flush=True)
    tok = Tokenizer.from_file("weights/tokenizer.json")
    stop_ids = {tok.token_to_id(t) for t in STOP_TOKENS}
    model = Model(device=args.device, dtype=getattr(torch, args.dtype), max_len=args.max_len)
    if not 2 <= args.max_len <= model.cfg.max_position_embeddings:
        raise SystemExit(f"\r--max-len must be between 2 and {model.cfg.max_position_embeddings}, the model's trained context")
    cache = KVCache(model)  # lives for the whole conversation
    # Which tokens have appeared in the conversation, for the repetition penalty.
    seen = torch.zeros(model.cfg.vocab_size, dtype=torch.bool, device=args.device)
    stats = "no turns yet"
    print(f"\rQwen2.5-0.5B-Instruct on {args.device} ({args.dtype}), context {args.max_len} tokens. /reset  /stats  /quit")

    def pick(logits):
        next_id = sample(logits, seen, args.temperature, args.top_k, args.top_p, args.repetition_penalty)
        seen[next_id] = True  # marked on the device, without reading the id back
        return next_id

    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text == "/quit":
            return
        if text == "/reset":
            cache.len = 0  # old entries are simply overwritten later
            seen.zero_()
            stats = "no turns yet"
            print("[conversation cleared]")
            continue
        if text == "/stats":
            print(f"last turn: {stats}\ncontext:   {cache.len} / {model.max_len} tokens used")
            continue
        if not text:
            continue
        if text.startswith("/"):  # a typo such as /rest should not be sent to the model
            print(f"[unknown command {text.split()[0]}. Commands: /reset  /stats  /quit]")
            continue

        # Only the new text is tokenised and prefilled; earlier turns are already in the cache.
        prefix = END_OF_REPLY if cache.len else system_block()
        new_ids = encode_user_turn(tok, prefix, text)
        free = model.max_len - cache.len
        if len(new_ids) >= free:
            print(f"[context full: this message needs {len(new_ids)} tokens and {free} of "
                  f"{model.max_len} are free. /reset starts a new conversation.]")
            continue
        seen[new_ids] = True

        print("qwen> ", end="", flush=True)
        reply, printed = [], 0
        start = first = time.perf_counter()
        try:
            for token in generate(model, cache, new_ids, stop_ids, pick, args.max_new_tokens):
                if not reply:
                    first = time.perf_counter()
                reply.append(token)
                # Decode the whole reply each time: one character can span several tokens.
                # U+FFFD at the end means a character is still incomplete, so wait.
                shown = tok.decode(reply)
                if not shown.endswith("�"):
                    print(shown[printed:], end="", flush=True)
                    printed = len(shown)
        except ContextFull:
            print(f"\n[context full at {model.max_len} tokens: reply cut off. /reset starts a new conversation.]", end="")
        except KeyboardInterrupt:
            print(" [stopped]", end="")
        else:
            if len(reply) == args.max_new_tokens:
                print(f"\n[reply cut off at {args.max_new_tokens} tokens: raise --max-new-tokens for longer replies.]", end="")
        end = time.perf_counter()
        print()

        stats = f"prefilled {len(new_ids)} tokens, first token after {first - start:.2f} s, {len(reply)} tokens generated"
        if len(reply) > 1:
            stats += f" at {(len(reply) - 1) / (end - first):.1f} tokens/s"


parser = argparse.ArgumentParser(prog="python -m engine")
sub = parser.add_subparsers(dest="command", required=True)
p = sub.add_parser("chat", help="chat with the model")
p.add_argument("--device", default=pick_device(), choices=["mps", "cpu"])
p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
p.add_argument("--max-len", type=int, default=4096, help="context limit in tokens")
p.add_argument("--max-new-tokens", type=int, default=512, help="longest reply")
p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
p.add_argument("--top-k", type=int, default=20)
p.add_argument("--top-p", type=float, default=0.8)
p.add_argument("--repetition-penalty", type=float, default=1.1)
chat(parser.parse_args())
