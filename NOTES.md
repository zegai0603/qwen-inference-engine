# NOTES (working record, raw material for the README)

Facts only: decisions, measured numbers with the command that produced them, bugs, progress.

## How to run (all from the repo root)
```
uv venv --python 3.13 .venv && uv pip install -r requirements-dev.txt   # or python -m venv + pip
./download_weights.sh                                # about 1 GB into ./weights (gitignored)
.venv/bin/python -m engine chat                      # streaming multi-turn chat
.venv/bin/python -m engine chat --dtype float16      # half the memory, faster on MPS
.venv/bin/python -m engine chat --device cpu --temperature 0
.venv/bin/python -m pytest -q                        # 15 tests
.venv/bin/python bench.py --new-tokens 256           # benchmark
```
- Chat commands: `/reset`, `/stats`, `/quit`. Ctrl-C during a reply stops the reply and keeps the conversation.
- Chat flags: `--device`, `--dtype`, `--max-len` (context limit), `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`.
- Only `requirements.txt` (torch, safetensors, tokenizers) is needed to chat. `requirements-dev.txt` adds pytest and transformers for the tests.

## Environment used for every number below
- Apple M5 Pro (6 performance + 12 efficiency cores), 24 GB RAM, macOS (Darwin 27.2).
- Python 3.13, torch 2.15.0, safetensors 0.8.0, tokenizers 0.23.3, transformers 5.27.1 (tests only).
- Other apps were open during the runs (load average about 3.7).

## Model
- Qwen2.5-0.5B-Instruct. Apache-2.0, ungated. 494M parameters, 24 layers, hidden size 896.
- 14 query heads, 2 key/value heads (grouped-query attention), head size 64.
- RoPE positions (theta 1e6), RMSNorm before each sub-layer, SwiGLU MLP (896 -> 4864 -> 896).
- Output head shares the embedding table (tied weights). Vocabulary 151,936. ChatML prompt format.
- Weights file stores bfloat16, 988 MB.

## What is ours and what is borrowed
- Borrowed: PyTorch for tensor maths (matmul, softmax, silu, topk, multinomial), `safetensors` to read the weight file, `tokenizers` for text <-> token ids.
- Ours: config loading, every layer of the forward pass, RoPE, GQA attention, KV cache, sampling, generation loop, chat template, CLI, benchmark.
- No `nn.Module`, `nn.Linear` or `scaled_dot_product_attention`. The weights stay in a dict under their original names and each layer is written as explicit matmuls.
- `transformers` appears in `tests/` only, as the reference to compare against. The engine never imports it.

## Files
| File | Lines | What it holds |
|---|---|---|
| `engine/model.py` | 166 | Config, RMSNorm, RoPE, KVCache, attention, MLP, forward |
| `engine/generate.py` | 36 | `generate_no_cache` (baseline) and `generate` (prefill + decode with cache) |
| `engine/sampling.py` | 39 | repetition penalty, temperature, top-k, top-p, random draw |
| `engine/chat.py` | 21 | ChatML strings |
| `engine/__main__.py` | 100 | CLI chat loop |
| `bench.py` | 84 | benchmark |
| `tests/` | 4 files | 15 tests |

## Decisions and why
1. **Model: Qwen2.5-0.5B-Instruct.** Small enough to iterate fast on a laptop, ungated, and it has the parts of a current LLM (RoPE, RMSNorm, SwiGLU, GQA), so the engine is not a toy architecture.
2. **PyTorch tensors, no `nn.Module`.** Every operation is visible in `model.py`. Weight loading is one dict comprehension because we use the file's own tensor names; there is no name mapping to get wrong.
3. **No batch dimension.** The CLI serves one sequence. Shapes are `(T, D)`, which removes padding, attention masks for padding and per-sequence lengths. Cost: no batching without adding a leading dimension.
4. **GQA by broadcasting.** Queries are shaped `(K=2, G=7, T, d)` and keys/values `(K=2, 1, S, d)`. Broadcasting shares each key/value head across its 7 query heads. The alternative, repeating keys 7 times, copies memory. The cache stores 2 heads per layer, not 14.
5. **KV cache preallocated for `max_len` tokens.** Two tensors `(24 layers, 2 heads, 1, 4096, 64)`, 101 MB in float32. A length counter says how much is valid. No reallocation or concatenation while generating. Cost: memory is reserved up front. `/reset` just sets the counter to 0.
6. **Keys are cached after RoPE.** A key's rotation depends only on its own absolute position, so it is computed once.
7. **The cache length advances only after all 24 layers have written.** An interrupted forward pass (Ctrl-C) leaves the cache valid; half-written entries sit beyond the counter and are overwritten later.
8. **Prefill and decode are the same `forward`.** Prefill passes T new tokens (mask `(T, start+T)`), decode passes 1. `generate()` calls it once for the prompt, then once per token.
9. **A token is shown only after it is in the cache.** In `generate()`, the decode step for a token runs before the token is yielded. So the cache always equals what was printed, including after Ctrl-C or a context-limit stop. Cost: the first token appears one decode step (about 15 ms) later than it could. That is why "first token after" in the benchmark is prefill plus one decode step.
10. **Cache reuse across turns.** Each turn tokenises only `<|im_end|>\n` + the new user message + the assistant header and prefills that. Measured in the chat: turn 2 prefilled 15 tokens while the context held 82. Tested: tokens equal re-running the whole conversation from scratch.
11. **Context limit.** Default 4096 tokens (model supports 32,768; 4096 keeps the cache at 101 MB). A message that does not fit is rejected before any work with a message naming the sizes. A reply that hits the limit is cut off with a message. Both say to use `/reset`. No sliding window or summarising: dropping old tokens would invalidate the cache (every later key/value depends on them).
12. **Sampling defaults = the model's `generation_config.json`:** temperature 0.7, top-k 20, top-p 0.8, repetition penalty 1.1. Order: penalty, temperature, top-k, top-p, draw. `--temperature 0` is greedy (top-k 1) and still applies the penalty. The penalty covers every token in the conversation, prompt included (same as the Hugging Face behaviour).
13. **Sampling runs on CPU.** The logits (152k numbers) are moved off the GPU per token. Chat with default sampling (`python -m engine chat`, same prompt as the benchmark, `/stats`) measured 65.1 and 65.6 tokens/s in float32 and 83.1 in float16, against 63.7 and 84.9 for on-device greedy in the benchmark. The cost is within noise.
14. **Streaming text.** The whole reply is decoded each token and only the new suffix is printed, because one character can span several tokens. If the text ends in U+FFFD (incomplete character) printing waits. Checked with Chinese text.
15. **Default dtype float32.** It is the mode verified against the reference (diff about 3.6e-4) and 2 GB is fine on this machine. `--dtype float16` is opt-in; numbers below.
16. **RMSNorm always computed in float32** (see bug 1).
17. **Generation computes logits for the last position only** (`forward(..., last_only=True)`). The output head is a 896 x 151,936 matmul per position and only the last position picks the next token. `forward` without the flag still returns every position, which the logit-match test needs.

## Tests (`.venv/bin/python -m pytest -q`, 15 pass)
- `test_logits.py`: our logits vs `transformers` Qwen2 in float32 on a 19-token prompt. Max abs diff 3.59e-4 on CPU, 3.31e-4 on MPS (logit range -19.1 to 22.1). Same argmax at every position. Command: `pytest tests/test_logits.py -s -q` (run at commit a3ffd8d).
- `test_logits.py`: float16 stays within 1.0 of float32 (guards bug 1). `last_only=True` equals the last row of the full logits.
- `test_chat.py`: our ChatML strings equal the official chat template; `tokenizers` gives the same ids as the reference tokenizer.
- `test_cache.py`: greedy tokens with cache == without cache; second turn on a reused cache == whole conversation re-run without cache; exceeding the limit raises and leaves the cache untouched.
- `test_sampling.py`: top-k, top-p boundaries, temperature, repetition penalty, greedy, draws only from allowed tokens.

## Benchmarks
Command: `.venv/bin/python bench.py [--device D] [--dtype T] --new-tokens 256` at commit 5618708 (load average about 1.2).
Greedy, 42-token prompt, exactly 256 new tokens (stop tokens ignored), after a warm-up run. Decode rate is the median of 3 runs.

| Device | dtype | Weights | No cache | KV cache decode | Speed-up | Prefill 42 tokens | First token after | Same tokens as no cache |
|---|---|---|---|---|---|---|---|---|
| MPS | float32 | 1.98 GB | 23.8 tok/s | 69.0 tok/s | 2.9x | 22 ms (1948 tok/s) | 36 ms | yes |
| MPS | float16 | 0.99 GB | 40.1 tok/s | 84.9 tok/s | 2.1x | 16 ms (2574 tok/s) | 32 ms | yes |
| MPS | bfloat16 | 0.99 GB | 40.0 tok/s | 84.5 tok/s | 2.1x | 16 ms (2600 tok/s) | 28 ms | no |
| CPU | float32 | 1.98 GB | 8.6 tok/s | 56.5 tok/s | 6.6x | 58 ms (718 tok/s) | 76 ms | yes |

- No cache slows down as the reply grows. MPS float32: 30.4 tok/s for the first 128 tokens, 19.6 for the second 128. CPU: 11.7 then 6.8.
- The speed-up depends on length: the longer the sequence, the more the cache saves. At 256 new tokens it is 2.9x on MPS and 6.6x on CPU.
- KV cache size: 101 MB (float32) or 50 MB (half precision) for 4096 tokens.
- Run-to-run noise: before the median-of-3 change, separate runs of MPS float32 gave 53.0 and 65.3 tok/s decode. Treat differences under about 15% as noise.

### Before and after `last_only` (same command, commit 5df6715 against 5618708)
| Device | dtype | Prefill before | Prefill after | No cache before | No cache after | Decode before | Decode after |
|---|---|---|---|---|---|---|---|
| MPS | float32 | 28 ms | 22 ms | 17.5 tok/s | 23.8 tok/s | 63.7 tok/s | 69.0 tok/s |
| MPS | float16 | 17 ms | 16 ms | 33.9 tok/s | 40.1 tok/s | 84.9 tok/s | 84.9 tok/s |
| CPU | float32 | 75 ms | 58 ms | 6.4 tok/s | 8.6 tok/s | 56.6 tok/s | 56.5 tok/s |

- Prefill and no cache improve because they used to run the output head for every position. Decode already had one position, so it should not change.
- Caveat: the "before" runs had other apps busy (load average about 3.7 against 1.2). The MPS float32 decode change (63.7 to 69.0) is probably that, not the code. CPU and float16 decode did not move.
- One short CPU float16 run before this change (`--device cpu --dtype float16 --new-tokens 32`): 73.1 tok/s decode, prefill 134 ms, no cache 5.5 tok/s. Only 32 tokens, so not comparable with the table rows.

### Day 3 extra: half precision vs float32 on MPS (same command, non-float32 runs print the comparison; same result before and after `last_only`)
| dtype | Max abs logit diff vs float32 (42-token prompt) | Greedy tokens identical to float32 |
|---|---|---|
| float16 | 0.396 | 256 of 256 |
| bfloat16 | 5.925 | first 58 of 256 |

- float16 and bfloat16 have the same size and speed. float16 is much closer to float32 here.
- Likely reason (not separately tested): float16 has 10 mantissa bits and bfloat16 has 7, and RMSNorm now runs in float32 so float16's small range no longer hurts.
- bfloat16 with cache and without cache gave different greedy tokens. Rounding differs between a 42-token pass and 1-token passes, and one flipped near-tie changes everything after it under greedy.

### What the numbers suggest (interpretation, not measured directly)
- Decode on MPS is limited by per-operation overhead, not arithmetic. One token takes about 14.5 ms (69.0 tok/s) while 42 tokens in one pass take 22 ms. Each forward pass issues roughly a thousand small tensor operations (estimate from counting the code, about 50 per layer).
- That is why CPU decode (56.5) is close to MPS decode (69.0), while MPS is about 2.7x faster at prefill and with no cache, where each pass has many tokens.
- It is also why servers batch requests: extra sequences in the same pass would be nearly free. Not relevant for one user.

## Bugs hit
1. **float16 gave wrong output.** First float16 benchmark: max logit diff 24.2 vs float32, 0 of 256 greedy tokens identical, and only 10 of 42 argmax positions agreed. Cause: RMSNorm squares its input, values in the residual stream reach about 1,700 (measured in float32: 827 entering layer 3, max 1,711), and 1,700 squared is over float16's maximum of 65,504. Fix: compute RMSNorm in float32 and cast back (commit 5df6715). After: diff 0.396, 256 of 256 identical. float32 results unchanged.
2. **Greedy ignored the repetition penalty.** `--temperature 0` returned the raw argmax before the penalty was applied; a greedy chat reply looped on one phrase. Fix: greedy is now top-k 1 after the penalty (commit a4b8068), with a test.
3. **Stale `/stats` after `/reset`.** It still showed the previous turn. Fixed to clear it.
4. **Benchmark noise.** Single decode runs varied 53 to 65 tok/s. Changed to median of 3.

## Deliberately not built, and why
- **Paged attention (vLLM).** It manages KV memory in blocks so many sequences of unknown length can share a GPU without fragmentation. Here there is one sequence and one contiguous preallocated buffer, so there is nothing to page.
- **Continuous batching.** It adds and removes requests from the running batch each decode step to raise throughput across users. A single-user CLI has one sequence, so there is nothing to batch.
- **int8 quantisation.** Chose the precision comparison as the one measured extra. In this design it would mean dequantising to float before each matmul, so the gain would be memory only; not tried.
- **CUDA.** Not available here, so not tested and not offered. The code is device-agnostic; it would need `"cuda"` added to `pick_device()` and the `--device` choices.
- **Sliding context window.** See decision 11.

## Known limits and possible next steps
- Decode is overhead-bound (see above). Fewer operations per layer or a compiled graph would help; neither tried.
- Must be run from the repo root (`weights/` is a relative path).
- One conversation per process. No saving of history.
- Ctrl-C was tested by a script that drives the chat through a pseudo-terminal and sends the Ctrl-C key mid-reply: the reply stops with `[stopped]`, the next question is answered with the conversation intact, and Ctrl-C at the prompt exits with code 0. Not kept as an automated test.

## Progress
All of this was done in one sitting on 17 Dec 2026 (commits 18:24 to 19:00 SGT). The day labels are the plan's milestones.

| Milestone | Commit | Step |
|---|---|---|
| Day 1 | 9214505 | venv, pinned deps, weight download script |
| Day 1 | a3ffd8d | forward pass in plain tensor ops; logits match the reference |
| Day 1 | b34d919 | ChatML strings, tested against the official template |
| Day 1 | 7f03745 | greedy generation with no cache (baseline) |
| Day 2 | 90434b8 | preallocated KV cache, prefill + decode, equality tests |
| Day 2 | 74d1dbd | sampler with edge-case tests |
| Day 2 | 96d312f | streaming CLI: multi-turn cache reuse, /reset, /stats, context-limit errors |
| Day 2 | 417c6e2 | benchmark script |
| Day 3 | 5df6715 | float16 overflow found and fixed; dtype flag; precision comparison |
| Day 3 | a4b8068 | greedy applies repetition penalty; missing-weights message |
| Day 3 | 5618708 | output head runs on the last position only; before/after measured |
