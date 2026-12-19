# NOTES (working log)

Claude's working log from the build: decisions, measured numbers with the command that produced them, bugs and progress. The README is the summary.

## How to run (all from the repo root)
```
uv venv --python 3.13 .venv && uv pip install -r requirements-dev.txt   # or python -m venv + pip
./download_weights.sh                                # about 1 GB into ./weights (gitignored)
.venv/bin/python -m engine chat                      # streaming multi-turn chat
.venv/bin/python -m engine chat --dtype float16      # half the memory, faster on MPS
.venv/bin/python -m engine chat --device cpu --temperature 0
.venv/bin/python -m pytest -q                        # 19 tests
.venv/bin/python bench.py --new-tokens 256           # benchmark
.venv/bin/python tests/reference_speed.py            # same benchmark on Hugging Face transformers, as a yardstick
```
- Chat commands: `/reset`, `/stats`, `/quit`. Ctrl-C during a reply stops the reply and keeps the conversation.
- Chat flags: `--device`, `--dtype`, `--max-len` (context limit), `--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`.
- Only `requirements.txt` (torch, safetensors, tokenizers, numpy) is needed to chat. numpy is not used by the engine; torch prints a warning at import when it is missing. `requirements-dev.txt` adds pytest and transformers for the tests.

## Environment used for every number below
- Apple M5 Pro (6 performance + 12 efficiency cores), 24 GB RAM, macOS (Darwin 27.2).
- Python 3.13, torch 2.15.0, safetensors 0.8.0, tokenizers 0.23.3, transformers 5.27.1 (tests only).
- Other apps were open during the runs. Load average was about 3.7 for the early runs and about 1.1 for the main benchmark table.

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
- `transformers` appears only in `tests/` and `experiments/`, as the reference to compare against. The engine never imports it.

## Files
| File | Lines | What it holds |
|---|---|---|
| `engine/model.py` | 178 | Config, RMSNorm, RoPE, KVCache, attention, MLP, forward |
| `engine/generate.py` | 61 | `generate_no_cache` (baseline) and `generate` (prefill + decode with cache) |
| `engine/sampling.py` | 46 | repetition penalty, temperature, top-k, top-p, random draw |
| `engine/chat.py` | 39 | ChatML strings; encoding a user turn without letting it create control tokens |
| `engine/__main__.py` | 109 | CLI chat loop |
| `bench.py` | 84 | benchmark |
| `tests/` | 5 files | 19 tests |
| `experiments/` | 6 files, 319 lines | reproducible measurements behind the claims below; not part of the engine |
| `tests/reference_speed.py` | 46 | not a test: times transformers `generate` on the same prompt |

## Decisions and why
1. **Model: Qwen2.5-0.5B-Instruct.** Small enough to iterate fast on a laptop, ungated, and it has the parts of a current LLM (RoPE, RMSNorm, SwiGLU, GQA), so the engine is not a toy architecture.
2. **PyTorch tensors, no `nn.Module`.** Every operation is visible in `model.py`. Weight loading is one dict comprehension because we use the file's own tensor names; there is no name mapping to get wrong.
3. **No batch dimension.** The CLI serves one sequence. Shapes are `(T, D)`, which removes padding, attention masks for padding and per-sequence lengths. Cost: no batching without adding a leading dimension.
4. **GQA by broadcasting.** Queries are shaped `(K=2, G=7, T, d)` and keys/values `(K=2, 1, S, d)`. Broadcasting shares each key/value head across its 7 query heads. The alternative, repeating keys 7 times, copies memory. The cache stores 2 heads per layer, not 14.
5. **KV cache preallocated for `max_len` tokens.** Two tensors `(24 layers, 2 heads, 1, 4096, 64)`, 101 MB in float32. A length counter says how much is valid. No reallocation or concatenation while generating. Cost: memory is reserved up front. `/reset` just sets the counter to 0. Measured: growing the cache with `torch.cat` each step instead was no slower (14.5 against 14.6 ms per token on MPS), so the reason for preallocating is fixed, predictable memory, not speed.
6. **Keys are cached after RoPE.** A key's rotation depends only on its own absolute position, so it is computed once.
7. **The cache length advances only after all 24 layers have written.** An interrupted forward pass (Ctrl-C) leaves the cache valid; half-written entries sit beyond the counter and are overwritten later.
8. **Prefill and decode are the same `forward`.** Prefill passes T new tokens (mask `(T, S)`), decode passes 1. `generate()` calls it once for the prompt, then once per token.
9. **The cache always equals what was shown.** `generate()` feeds each token to the model before it knows the token's value (decision 20). If the token turns out to be a stop token, or the wait is interrupted by Ctrl-C, the cache length is set back to what it was before that step. So after any turn the cache holds exactly the prompt plus the tokens that were yielded. Tested for the stop token; Ctrl-C checked in a pseudo-terminal (context count after the interrupt was 38 prompt + 195 shown = 233).
10. **Cache reuse across turns.** Each turn tokenises only `<|im_end|>\n` + the new user message + the assistant header and prefills that. Measured in the chat: turn 2 prefilled 15 tokens while the context held 82. Tested: tokens equal re-running the whole conversation from scratch.
11. **Context limit.** Default 4096 tokens (model supports 32,768; 4096 keeps the cache at 101 MB). A message that does not fit is rejected before any work with a message naming the sizes. A reply that hits the limit is cut off with a message. Both say to use `/reset`. No sliding window or summarising: dropping old tokens would invalidate the cache (every later key/value depends on them).
12. **Sampling defaults = the model's `generation_config.json`:** temperature 0.7, top-k 20, top-p 0.8, repetition penalty 1.1. Order: penalty, temperature, top-k, top-p, draw. `--temperature 0` is greedy (top-k 1) and still applies the penalty. The penalty covers every token in the conversation, prompt included (same as the Hugging Face behaviour).
13. **Sampling runs on the device, with no read-back.** Penalty, temperature, top-k, top-p and the random draw are all tensor operations on the logits' device, and the result is a 1-element tensor that stays there. The "seen" set for the repetition penalty is a boolean vector over the vocabulary on the device. Top-p zeroes probabilities instead of removing entries, because filtering by a mask needs a read-back to know the new size. Reason: decision 20. Cost against greedy, measured in the chat with default sampling (`python -m engine chat [--dtype float16]`, benchmark prompt, `/stats`, commit bd58948): 96.9 and 96.5 tok/s in float32, 150.4 and 150.0 in float16, against 103.9 and 165.1 for greedy in the benchmark. That figure also includes decoding and printing the text.
14. **Streaming text.** The whole reply is decoded each token and only the new suffix is printed, because one character can span several tokens. If the text ends in U+FFFD (incomplete character) printing waits. Checked with Chinese text.
15. **Default dtype float32.** It is the mode verified against the reference (diff about 3.6e-4) and 2 GB is fine on this machine. `--dtype float16` is opt-in; numbers below.
16. **RMSNorm always computed in float32** (see bug 1).
17. **Generation computes logits for the last position only** (`forward(..., last_only=True)`). The output head is a 896 x 151,936 matmul per position and only the last position picks the next token. `forward` without the flag still returns every position, which the logit-match test needs.
18. **Attention reads the cache padded to a multiple of 64 tokens.** With S growing by one each step, every step gives MPS tensors of a new shape, which it handles more slowly. Rounding S up to a multiple of 64 keeps shapes fixed for 64 steps. The causal mask already hides every position after the current token, so the extra slots (zeros, or old data after `/reset`) contribute exactly nothing; a test fills them with junk and checks the logits are bit-identical. Gain: 9 to 13% decode on MPS, none on CPU. Cost: up to 63 masked positions of wasted arithmetic per layer. Larger padding was slower (see the profiling table).
19. **User text cannot create control tokens.** The template parts are encoded normally; the user's message is encoded with `encode_special_tokens = True`, so a typed `<|im_end|>` becomes ordinary text tokens (see bug 5).
20. **Each step queues the next forward pass before waiting for the current token.** A GPU runs work in the background; reading a value from it blocks until that value is ready, and (measured) the queued work only really gets going when something waits on it. The old loop read the token with a blocking call and then queued the next step, so CPU-side work and GPU work happened one after the other. The new loop starts a non-blocking copy of the token to the CPU, records a marker (`torch.Event`) in the device's queue, queues the next forward pass, and then waits only up to the marker. The GPU finishes token n while the CPU has already handed it step n+1. Gain on MPS: 75.8 to 103.9 tok/s in float32, 97.5 to 165.1 in float16, same tokens. No change on CPU, where every operation finishes before the next line runs. Costs: one forward pass is wasted when a stop token appears (it is undone, decision 9), and sampling had to move onto the device (decision 13). This is the same idea transformers uses on MPS (it defers its stop check by one step).

## Tests (`.venv/bin/python -m pytest -q`, 19 pass)
- `test_logits.py`: our logits vs `transformers` Qwen2 in float32 on a 19-token prompt. Max abs diff 3.59e-4 on CPU, 3.31e-4 on MPS (logit range -19.1 to 22.1). Same argmax at every position. Command: `pytest tests/test_logits.py -s -q` (run at commit a3ffd8d).
- `test_logits.py`: float16 stays within 1.0 of float32 (guards bug 1). `last_only=True` equals the last row of the full logits.
- `test_chat.py`: our ChatML strings equal the official chat template; `tokenizers` gives the same ids as the reference tokenizer. Encoding a turn in parts gives the same ids as encoding it whole; an injected `<|im_end|>` / `<|im_start|>system` adds no control tokens.
- `test_cache.py`: greedy tokens with cache == without cache; second turn on a reused cache == whole conversation re-run without cache; exceeding the limit raises and leaves the cache untouched; junk in unused cache slots does not change the logits; after a reply that ends on a stop token the cache length equals prompt + reply (the stop token fed ahead of time is taken back out).
- `test_sampling.py`: top-k, top-p boundaries, temperature, repetition penalty, greedy, draws only from allowed tokens.
- One-off checks, not kept as tests (run at commit 223ad4c, MPS float32): logits against the reference on a 1,500-token prompt, max abs diff 0.0003 and the same top token at 1,500 of 1,500 positions; cache filled in three chunks (1000 + 400 + 100 tokens) against one full pass, max diff 0.0000.

## Benchmarks
Commands, at commit bd58948 (load average about 1.9 to 2.9):
`.venv/bin/python bench.py [--device D] [--dtype T] --new-tokens 256`
`.venv/bin/python tests/reference_speed.py [--device D] [--dtype T] --new-tokens 256` (last column)

Greedy, 42-token prompt, exactly 256 new tokens (stop tokens ignored), after a warm-up run. Decode rate is the median of 3 runs.

| Device | dtype | Weights | No cache | KV cache decode | Speed-up | Prefill 42 tokens | First token after | Same tokens as no cache | transformers `generate` |
|---|---|---|---|---|---|---|---|---|---|
| MPS | float32 | 1.98 GB | 23.2 tok/s | 103.9 tok/s | 4.5x | 22 ms (1952 tok/s) | 34 ms | yes | 113.2 tok/s |
| MPS | float16 | 0.99 GB | 39.6 tok/s | 165.1 tok/s | 4.2x | 16 ms (2592 tok/s) | 22 ms | yes | 190.3 tok/s |
| MPS | bfloat16 | 0.99 GB | 39.5 tok/s | 164.8 tok/s | 4.2x | 15 ms (2715 tok/s) | 22 ms | no | 189.6 tok/s |
| CPU | float32 | 1.98 GB | 8.6 tok/s | 56.3 tok/s | 6.6x | 59 ms (713 tok/s) | 76 ms | yes | 55.6 tok/s |

- The transformers figure is end to end (its prefill included); ours is decode only. Including our prefill changes our figure by under 1%.
- No cache slows down as the reply grows. MPS float32: 29.5 tok/s for the first 128 tokens, 19.2 for the second 128. CPU: 11.7 then 6.8.
- The speed-up depends on length: the longer the sequence, the more the cache saves.
- KV cache size: 101 MB (float32) or 50 MB (half precision) for 4096 tokens.
- Run-to-run noise: before the median-of-3 change, separate runs of MPS float32 gave 53.0 and 65.3 tok/s decode. Treat differences under about 15% as noise.

How decode speed moved (KV cache decode, tok/s, same benchmark):

| Commit | Change | MPS float32 | MPS float16 | CPU float32 |
|---|---|---|---|---|
| 5df6715 | first benchmark | 63.7 | 84.9 | 56.6 |
| 5618708 | output head on the last position only | 69.0 | 84.9 | 56.5 |
| 89c71f1 | attention over the cache padded to 64 | 75.8 | 97.5 | 56.2 |
| bd58948 | queue the next step before waiting | 103.9 | 165.1 | 56.3 |
| | transformers `generate`, for reference | 113.2 | 190.3 | 55.6 |

The first row was measured with other apps busy (load average about 3.7), so part of its gap to the second row is noise.

### Against the reference implementation
- CPU: ours matches it (56.3 against 55.6 tok/s).
- MPS: ours reaches 92% of it in float32 (103.9 against 113.2) and 87% in half precision (165.1 against 190.3).
- Before the work described below it was 1.5x behind in float32 and 2.0x behind in half precision (75.8 against 114.2, 97.5 against 190.8, at commit 89c71f1).
- What is left is mostly the fused attention kernel, which we do not use on purpose. Swapping it into the engine gives 109.8 tok/s in float32 and 183.6 in float16 (experiment 3 below), against 113.2 and 190.3 for the reference. The last 3 to 4% is unexplained.

### Finding the rest of the gap (one-off experiments on MPS, float32 unless noted; steps 1, 6 and 7 can be rerun with `experiments/`, see below)
The question after the profiling below: the reference was still 1.5 to 2x faster, and the fused kernel explained only part of it. Steps, in order:

1. **Is the reference's model code faster?** No. Calling the reference model one token at a time in our own loop: 11.7 ms per token with its fused kernel, 15.6 to 17.4 ms with its plain ("eager") attention. Ours at that point: 12.9 ms. But its `generate` took 8.8 ms. So the difference was in the loop around the model.
2. **Does reading the token back less often help?** No. Reading every 2, 4, 8, 16 steps or never: 13.2, 14.1, 14.0, 14.5, 15.3 ms (ours), no better than every step (12.9).
3. **Does the GPU work on queued steps while the CPU does something else?** No. Queue a step, then idle for 0 to 12 ms before the blocking read: the read still blocked for 10.1 to 12.8 ms. The queued work was not finishing in the background.
4. **Does `generate` skip the per-token read?** No. It reads a scalar 1.01 times per token, but that read takes 0.004 ms: the value is already there. A streamer that pulls every token to the CPU made no difference (110.5 against 110.8 tok/s).
5. **Is it the arguments `generate` passes?** No. Replaying its exact arguments (its cache object, `logits_to_keep`, `position_ids`) in a manual loop: 11.8 to 12.2 ms.
6. **Where does `generate` wait, then?** A Python-level profile (cProfile) showed one call to `torch.Event.synchronize` per token, 3.7 ms. The source (`transformers/generation/utils.py`) defers the stop decision by one step on MPS: non-blocking copy of the token to the CPU, record an event, run the next forward pass, then wait on the earlier event.
7. **Does the same pattern work in our engine?** Yes. Same tokens, 15.6 to 10.9 ms per token in float32 and 11.5 to 6.7 in float16 in the test (machine busy, load average about 7). Built in as decision 20.

### Experiments that can be rerun (`experiments/`, commit 993d94e, load average about 2.3 to 3.4)
These are the measurements behind the main claims, as scripts. Each prints its own numbers. Run from the repo root.

**1. Loop order.** `.venv/bin/python -m experiments.loop_order [float32|float16] [mps|cpu]`
Same model code, same tokens; only the order of "read the token" and "queue the next pass" differs.

| Device, dtype | Wait, then queue | Queue, then wait | Ratio |
|---|---|---|---|
| MPS float32 | 72.7 tok/s | 101.6 tok/s | 1.40x |
| MPS float16 | 103.0 tok/s | 160.5 tok/s | 1.56x |
| CPU float32 | 54.4 tok/s | 53.7 tok/s | 0.99x |

**2. Where the reference waits.** `.venv/bin/python -m experiments.reference_loop [float32|float16]` (needs `requirements-dev.txt`)

| dtype | Reference model called one token at a time | Its `generate()` | Largest own-time function in `generate()` |
|---|---|---|---|
| float32 | 12.04 ms per token | 9.08 ms per token | `torch.Event.synchronize`, 4.58 ms per token, 1.0 calls per token |
| float16 | 8.45 ms per token | 5.40 ms per token | `torch.Event.synchronize`, 1.59 ms per token, 1.0 calls per token |

**3. Fused attention.** `.venv/bin/python -m experiments.fused_attention [float32|float16]`
The engine with `F.scaled_dot_product_attention` swapped in, nothing else changed, same tokens.

| dtype | Attention written out | Fused call | Ratio | Reference (benchmark table) |
|---|---|---|---|---|
| float32 | 101.0 tok/s | 109.8 tok/s | 1.09x | 113.2 tok/s |
| float16 | 161.7 tok/s | 183.6 tok/s | 1.14x | 190.3 tok/s |

With the fused call the engine would be at about 96 to 97% of the reference. An earlier one-off run gave 106.8 (float32) and 187.6 (float16); the float32 figure moves by a few percent between runs.

**4. Batched decode.** `.venv/bin/python -m experiments.batched_decode [--device mps|cpu] [--dtype float32|float16]`
A copy of the forward pass with a batch dimension in front. Every conversation gets the same 42-token prompt and 128 greedy tokens. Decode only, median of 3. In every row all conversations produced exactly the engine's tokens.

| Conversations | MPS float32 total | each | MPS float16 total | each | CPU float32 total | each |
|---|---|---|---|---|---|---|
| 1 | 103.5 tok/s | 103.5 | 166.6 tok/s | 166.6 | 55.6 tok/s | 55.6 |
| 2 | 197.8 | 98.9 | 296.4 | 148.2 | 42.9 | 21.5 |
| 4 | 364.1 | 91.0 | 534.4 | 133.6 | 83.1 | 20.8 |
| 8 | 621.7 | 77.7 | 912.0 | 114.0 | 159.3 | 19.9 |
| 16 | 717.0 | 44.8 | 1364.4 | 85.3 | 294.1 | 18.4 |
| 32 | 1055.0 | 33.0 | 1780.3 | 55.6 | 495.7 | 15.5 |

- One step for 1 conversation and one step for 8 cost nearly the same on MPS (9.66 ms against 12.87 ms in float32). Each step reads every weight once whatever the batch size, so the weight reads are shared.
- Total throughput rises about 10x at 32 conversations; each conversation gets slower (103.5 to 33.0 tok/s in float32). That is the throughput against latency trade-off of batching.
- KV cache memory: 24.0 KB per token per conversation in float32 (2 tensors x 24 layers x 2 heads x 64 x 4 bytes), 12.0 KB in half precision. A full 4096-token conversation is 101 MB. With 14 key/value heads instead of 2 it would be 7 times that.
- On CPU, going from 1 to 2 conversations makes a step 2.6x slower (17.99 ms to 46.58 ms), so 2 conversations are slower in total than 1. From 2 to 32 the step time barely grows. Cause found in experiment 5: batching on CPU pays from 4 conversations up.
- What this does not cover: conversations of different lengths (needs padding and a per-conversation mask), requests joining and leaving a running batch (continuous batching), and memory shared in blocks between conversations (paged attention). The experiment measures the gain those are built to capture.

**5. CPU multiply by number of rows.** `.venv/bin/python -m experiments.cpu_rows` (commit 9063158, 19 Dec 2026, load average about 1.3)
Explains the CPU column above. Times `x @ W.T` for a weight the size of the output layer (151936 x 896) and 1 to 32 rows of `x`, next to doing the same rows one at a time. Median of 30.

| Rows | `x @ W.T` | one row at a time |
|---|---|---|
| 1 | 2.45 ms | 2.50 ms |
| 2 | 10.78 ms | 5.33 ms |
| 4 | 10.80 ms | 9.91 ms |
| 8 | 10.76 ms | 19.83 ms |
| 32 | 11.07 ms | 79.85 ms |

- One row is fast. Two rows or more cost 4.4x as much, and then the cost stays flat up to 32 rows. PyTorch's CPU maths on this Mac is Apple's Accelerate library; with one row the multiply is a matrix times a vector, with more it is a matrix times a matrix, and that routine has a fixed cost that depends on the size of the weight, not on the number of rows.
- A one-off profile of the batched decode step confirms that this is the whole jump. The step makes 169 weight multiplies. They take 14.1 ms of an 18.2 ms step for 1 conversation, 41.7 ms of 46.2 ms for 2 and 42.7 ms of 52.9 ms for 8. Nothing else in the step changes by more than a millisecond between 1 and 2.
- So on CPU a batch of 2 or 3 loses and a batch of 4 or more wins (83.1 tok/s total at 4 against 55.6 at 1). For 2 rows, doing them one at a time would be twice as fast as the batched multiply (5.33 ms against 10.78 ms). Not applied: the experiment is there to measure, and the engine has no batch dimension.
- Not checked: why Accelerate's matrix-times-matrix routine has that fixed cost. My guess is that it rearranges the large matrix into blocks before multiplying, which costs the same whatever the number of rows. MPS does not show the jump (9.66 ms to 10.11 ms from 1 to 2).

### Where decode time goes (MPS, one-off profiling; scripts were scratch files and are not in the repo)
Method: prefill the benchmark prompt, then time 150 to 200 single-token decode steps. Before any change one token took about 14.5 ms in float32 and 11.6 ms in float16.

- PyTorch profiler over 50 steps: on the CPU side most operations cost about 1 microsecond each (add, mul, 2-D matmul), but each batched matmul (`aten::bmm`, two per layer, 48 per token) cost 61 microseconds, about 2.9 ms per token. Most of the wall time (11 ms per token) was spent waiting for the GPU.
- Removing one part at a time and timing (output is wrong, only the time matters), float32:

| Removed | ms per token | So that part costs |
|---|---|---|
| nothing | 14.75 | |
| all of attention | 8.33 | 6.4 ms |
| the MLP | 10.58 | 4.2 ms |
| attention core only (scores, softmax, weighted sum) | 10.27 | 4.1 ms |
| RoPE | 13.60 | 0.75 ms |
| RMSNorm | 14.22 | 0.5 ms |

- The output head alone measured 2.1 ms per token in a micro-benchmark (one 896 x 151,936 matmul).
- So the MLP and the output head (6.3 ms) are the large weight reads. Attention costs as much (6.4 ms) although its arithmetic is small, and most of that is the attention core.

Changes tried, decode ms per token on MPS (float32 / float16 where both were measured):

| Change | Result | Kept |
|---|---|---|
| Attend over S rounded up to 64, masked | 14.4 to 13.1 / 11.6 to 10.05, same tokens | yes (decision 18) |
| Same, rounded up to 1024 or 4096 | 15.7 or 25.2 | no: cost grows with S |
| Cache size 256 to 16,384 tokens | 15.0 to 15.9, no effect | |
| Grow the cache with `torch.cat`, no preallocation | 14.5, no effect | no |
| One cache tensor per layer | 15.2, no effect | no |
| `F.linear` for the projections or the MLP | 14.25 / 14.6, no effect | no |
| 2-D matmul per key/value head | 14.35, no effect | no |
| Fold the 7 query heads into rows, batch of 2 | 14.3 to 16.2, no gain | no |
| One 2-D matmul over all heads with a block mask | 12.5 to 13.7 against 12.9, no gain | no |
| RMSNorm in the native dtype in half precision | 9.6 against 9.9 | no: float16 overflows (bug 1) |
| PyTorch's fused `scaled_dot_product_attention` | 10.9 / 8.0 | no, on purpose |

- The fused kernel would bring decode to about 92 tok/s in float32 and 125 in half precision. Not used: writing attention out is the point of the assignment.
- Even with it we would have been behind the reference (92 against 114, 125 against 191).
- Result of this part: decode went from 69.0 to 75.8 tok/s in float32 and from 84.9 to 97.5 in float16 (benchmark at commits 5618708 and 89c71f1, both at load average about 1.1 to 1.2).
- The numbers in this section are with the old blocking loop. "Even with it we would be behind" was explained afterwards: see "Finding the rest of the gap" above.

### Before and after `last_only` (same command, commit 5df6715 against 5618708)
| Device | dtype | Prefill before | Prefill after | No cache before | No cache after | Decode before | Decode after |
|---|---|---|---|---|---|---|---|
| MPS | float32 | 28 ms | 22 ms | 17.5 tok/s | 23.8 tok/s | 63.7 tok/s | 69.0 tok/s |
| MPS | float16 | 17 ms | 16 ms | 33.9 tok/s | 40.1 tok/s | 84.9 tok/s | 84.9 tok/s |
| CPU | float32 | 75 ms | 58 ms | 6.4 tok/s | 8.6 tok/s | 56.6 tok/s | 56.5 tok/s |

- Prefill and no cache improve because they used to run the output head for every position. Decode already had one position, so it should not change.
- Caveat: the "before" runs had other apps busy (load average about 3.7 against 1.2). The MPS float32 decode change (63.7 to 69.0) is probably that, not the code. CPU and float16 decode did not move.
- One short CPU float16 run before this change (`--device cpu --dtype float16 --new-tokens 32`): 73.1 tok/s decode, prefill 134 ms, no cache 5.5 tok/s. Only 32 tokens, so not comparable with the table rows.

### Half precision vs float32 on MPS (same command, non-float32 runs print the comparison; same result before and after `last_only`)
| dtype | Max abs logit diff vs float32 (42-token prompt) | Greedy tokens identical to float32 |
|---|---|---|
| float16 | 0.396 | 256 of 256 |
| bfloat16 | 5.925 | first 58 of 256 |

- float16 and bfloat16 have the same size and speed. float16 is much closer to float32 here.
- The bfloat16 drift is mostly the format, not our code: the reference in bfloat16 against the reference in float32 on the same prompt has a max logit diff of 3.621 (one-off check). float16 has 10 mantissa bits and bfloat16 has 7, and RMSNorm runs in float32 so float16's small range no longer hurts.
- bfloat16 with cache and without cache gave different greedy tokens. Rounding differs between a 42-token pass and 1-token passes, and one flipped near-tie changes everything after it under greedy.

### What the numbers mean (interpretation)
- Every decode step reads every weight matrix once: 1.98 GB in float32, half that in half precision. The MLP and output head part of the time scales with those bytes. This looks memory-bound, not arithmetic-bound (inferred from the timings, not measured directly).
- A pass costs nearly the same for 1 token as for 42 (about 13 ms against 21 ms on MPS float32). That is why prefill is fast per token, why the cache pays off, and why servers batch requests: more sequences in the same pass are cheap. Not relevant for one user.
- It is also why CPU and MPS are close for single-token decode while MPS is about 2.7x faster when a pass carries many tokens (no cache, prefill).
- The GPU works in the background and a blocking read is where the program waits for it. How the loop orders "queue more work" and "wait for a value" changed decode speed by 37% (float32) and 69% (float16) with no change to the model code.
- Correction: an earlier version of these notes said decode was limited by per-operation dispatch overhead. The profile disproved that: CPU-side dispatch is about 1 microsecond per operation. The cost sits in the weight reads, in how MPS executes the attention operations, and in the ordering of queueing and waiting.

## Bugs hit
1. **float16 gave wrong output.** First float16 benchmark: max logit diff 24.2 vs float32, 0 of 256 greedy tokens identical, and only 10 of 42 argmax positions agreed. Cause: RMSNorm squares its input, values in the residual stream reach about 1,700 (measured in float32: 827 entering layer 3, max 1,711), and 1,700 squared is over float16's maximum of 65,504. Fix: compute RMSNorm in float32 and cast back (commit 5df6715). After: diff 0.396, 256 of 256 identical. float32 results unchanged.
2. **Greedy ignored the repetition penalty.** `--temperature 0` returned the raw argmax before the penalty was applied; a greedy chat reply looped on one phrase. Fix: greedy is now top-k 1 after the penalty (commit a4b8068), with a test.
3. **Stale `/stats` after `/reset`.** It still showed the previous turn. Fixed to clear it.
4. **Benchmark noise.** Single decode runs varied 53 to 65 tok/s. Changed to median of 3.
5. **User text could inject control tokens.** Typing `<|im_end|>` in a message produced the real end-of-turn token (id 151645), so a user could close their turn and fake a system message. Found by encoding `hello <|im_end|> there` and looking at the ids. Fix: encode the user's text with control tokens switched off (commit 6298285), with a test.
6. **Wrong explanation of decode speed, and a slow loop.** See the correction under "What the numbers mean" and "Finding the rest of the gap". Found by comparing against transformers `generate`, which was 1.5 to 2.2x faster on MPS, then profiling, then reading how `generate` waits for the GPU. Fix: decision 20 (commit bd58948).
7. **Four rough edges found by following the README on a fresh clone** (new environment, real install, real download; commit 3f8088c).
   - Every start printed a torch warning, "Failed to initialize NumPy". The development environment hid it because transformers installs numpy. Fix: numpy pinned in `requirements.txt`. Checked in a new environment with only `requirements.txt`: no warning.
   - A mistyped command such as `/rest` was sent to the model as a message. Now any line starting with `/` that is not a command is rejected. Cost: a message cannot start with `/`.
   - A reply that reached `--max-new-tokens` ended with no notice. Now it says so.
   - `--max-len` accepted any number. Now it must be between 2 and 32768 (`max_position_embeddings`, the context the model was trained for).
   - The same run confirmed: the downloaded weight file has the same SHA-256 as the one used in development, chat works with only the runtime requirements, 18 tests pass.
8. **Bad flag values crashed.** `--top-k 0`, `--top-p 0`, `--repetition-penalty 0` and `--max-len -5` gave a traceback, and `--temperature -1` gave nonsense. Found by an independent review on 19 Dec. Fix: the chat checks the values before loading the model and exits with one line naming the flag (commit 4a02b35), with a test (`tests/test_cli.py`).

## Deliberately not built, and why
- **Paged attention (vLLM).** It manages KV memory in blocks so many sequences of unknown length can share a GPU without fragmentation. Here there is one sequence and one contiguous preallocated buffer, so there is nothing to page.
- **Continuous batching.** It adds and removes requests from the running batch each decode step to raise throughput across users. A single-user CLI has one sequence, so there is nothing to batch. What batching would gain is measured in `experiments/batched_decode.py`: about 10x total throughput at 32 conversations.
- **int8 quantisation.** Chose the precision comparison as the one measured extra. In this design it would mean dequantising to float before each matmul, so the gain would be memory only; not tried.
- **CUDA.** Not available here, so not tested and not offered. The code is device-agnostic; it would need `"cuda"` added to `pick_device()` and the `--device` choices.
- **Sliding context window.** See decision 11.

## Known limits and possible next steps
- On MPS the reference implementation is still 8 to 13% faster. That is its fused attention kernel, which we leave out on purpose; a few percent is unexplained (see the experiments section).
- The speculative step (decision 20) is tested for stop tokens and checked by hand for Ctrl-C, but not on CUDA, where `torch.Event` also exists.
- Must be run from the repo root (`weights/` is a relative path).
- One conversation per process. No saving of history.
- Ctrl-C was tested by a script that drives the chat through a pseudo-terminal and sends the Ctrl-C key mid-reply: the reply stops with `[stopped]`, the next question is answered with the conversation intact, and Ctrl-C at the prompt exits with code 0. Not kept as an automated test.

## Progress
Built in one sitting on 17 Dec 2026 (commits 18:24 to 23:53 SGT), plus one experiment and one CLI fix on 19 Dec.

| Commit | Step |
|---|---|
| 9214505 | venv, pinned deps, weight download script |
| a3ffd8d | forward pass in plain tensor ops; logits match the reference |
| b34d919 | ChatML strings, tested against the official template |
| 7f03745 | greedy generation with no cache (baseline) |
| 90434b8 | preallocated KV cache, prefill + decode, equality tests |
| 74d1dbd | sampler with edge-case tests |
| 96d312f | streaming CLI: multi-turn cache reuse, /reset, /stats, context-limit errors |
| 417c6e2 | benchmark script |
| 5df6715 | float16 overflow found and fixed; dtype flag; precision comparison |
| a4b8068 | greedy applies repetition penalty; missing-weights message |
| 5618708 | output head runs on the last position only; before/after measured |
| 6298285 | user text can no longer create control tokens |
| 89c71f1 | compared against transformers, profiled decode, padded attention; reference speed script |
| bd58948 | found why transformers was faster; queue the next step before waiting; sampling on the device |
| 3f8088c | fresh-clone check; CLI rough edges; numpy added |
| 993d94e | `experiments/`: the main measurements as rerunnable scripts, and batched decode |
| 9063158 | `experiments/cpu_rows.py`: why 2 conversations on CPU are slower than 1 |
| 4a02b35 | bad flag values are rejected with a message, with a test |
