# A small LLM inference engine

Together with Claude, we built an inference engine for **Qwen2.5-0.5B-Instruct**, written from scratch, with a streaming chat in the terminal. It runs on an Apple-silicon GPU (MPS) or on CPU.

3 libraries are borrowed: PyTorch for tensor maths, `safetensors` to read the weight file, and `tokenizers` to turn text into token ids. Everything else is our collaborative effort: the forward pass, RoPE, grouped-query attention, the KV cache, the generation loop, sampling, the chat template and the CLI.

Hugging Face `transformers` is used only in tests and experiments, as a reference to check against.

## How to run

Run from the repo root. Tested with Python 3.13 on macOS (Apple M5 Pro, 24 GB)

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt     # torch, safetensors, tokenizers, numpy
./download_weights.sh                         # about 1 GB into ./weights
.venv/bin/python -m engine chat
```

In the chat: `/reset` starts a new conversation, `/stats` shows speed and prefill sizes from the last reply and context use of the whole conversation so far, `/quit` exits. Ctrl-C stops a reply and keeps the conversation.

```bash
.venv/bin/python -m engine chat --dtype float16     # half the memory, faster on MPS
.venv/bin/python -m engine chat --device cpu
.venv/bin/python -m engine chat --temperature 0     # greedy
```

Other flags: `--top-k`, `--top-p`, `--repetition-penalty`, `--max-new-tokens` (default 512), `--max-len` (context limit, default 4096)

Tests and benchmark:

```bash
.venv/bin/pip install -r requirements-dev.txt  # adds pytest and transformers
.venv/bin/python -m pytest -q                  # 19 tests
.venv/bin/python bench.py --new-tokens 256     # add --device cpu or --dtype float16
.venv/bin/python tests/reference_speed.py --new-tokens 256   # the transformers column, same flags
```

## How it works

A message goes through these files:

| File | What it does |
| --- | --- |
| `engine/chat.py` | Wraps the message in ChatML |
| `engine/model.py` | The forward pass: token ids -> a score for every possible next token. Also holds the KV cache |
| `engine/generate.py` | The loop: run the model, pick a token, feed it back until the model emits a stop token |
| `engine/sampling.py` | Picks the next token: repetition penalty, temperature, top-k, top-p |
| `engine/__main__.py` | The chat program |

`tests/` for test cases, `bench.py` the benchmark, and `experiments/` the scripts behind the numbers below

## Design choices

Cost attached to each decision if applicable.

1. **Model:** Qwen2.5-0.5B is small enough to iterate on a laptop, is Apache-2.0 and doesn't need login. It uses the same parts as current large models: RoPE, RMSNorm, SwiGLU and grouped-query attention.
2. **Plain tensors (no `nn.Module`):** Weights are in a dict under the names in the weight file with every layer being an explicit matrix multiply. Only one line to load. **Cost:** the code only works for this architecture.
3. **No batch dimension:** Assumed single conversation for assignment so there's no padding and no padding mask. **Cost:** batching would need a new leading dimension throughout.
4. **Preallocated KV cache:** Keys and values for all 24 layers are in two tensors, both sized for the full context, with a `cache.len`counting how much is filled. `/reset` sets the counter to zero. **Cost**: 101 MB is reserved up front even for a short chat. In return memory use is fixed and known. For an extension of this project I would consider vLLM's PagedAttention for virtual memory handling of the KV cache blocks.
   - The model has 14 query heads but only 2 key/value heads, so the cache is 7 times smaller than it would be with 14.
   - The counter moves only after all layers have written, so an interrupted pass leaves the cache valid.
   - Prefill and decode are the same `forward`, with both many tokens or with one.
   - The cache lasts the whole conversation. Each turn only processes the new message.
5. **The loop queues the next step before it reads the current token:** Python hands work to the GPU and carries on without waiting. It only has to wait when it reads a result back. The first version read each token and then queued the next forward pass, so the GPU sat idle while Python prepared that pass, which leads to higher unnecessary latency per pass. The loop now queues the next pass first and reads the token afterwards. Decode went from 72.7 to 101.6 tok/s in float32 with identical output (`experiments/loop_order.py`). **Cost:** the loop always runs one step ahead. When the model decides to stop, the next step has already been sent to the GPU. That step is thrown away and the cache counter moves back by one to undo it.
6. **Attention is written out by hand:** PyTorch has a fused attention call that runs on GPU compiled code that is faster but writing attention out is the point of this assignment. **Cost:** 8% slower in float32 and 12% in float16.
7. **Attention reads the cache in blocks of 64 tokens:** MPS (PyTorch GPU for Mac) is faster when tensor shapes stay the same between steps. The causal mask already hides the unused slots, so the output is identical. **Gain:** 9 to 13% faster on MPS, nothing on CPU.
8. **No sliding window:** When a request or reply hits the context limit in a conversation, a message that does not fit is refused and a reply that hits the limit is cut off, each with a clear notice. If we drop the old tokens at the start of the conversation, that would invalidate every cached key and value after them
9. **User text cannot create control tokens:** The template is encoded normally with control tokens allowed, but the user's text is encoded with control tokens switched off. This is so that typing `<|im_end|>` cannot end the turn or fake a system message. **Cost:** three tokenizer calls per turn.
10. **Sampling runs on the GPU:** Default settings match the model's own config (temperature 0.7, top-k 20, top-p 0.8, repetition penalty 1.1). Python never looks at a number while a token is being picked, which is what lets the loop queue the next step early (5.). For that reason top-p does not remove the tokens it cuts. It sets their probability to zero, so the tensor keeps the same size.
11. **float32 is the default:** Mode selected for more direct comparison with the reference. float16 can be configured via a flag and it is also about 60% faster on MPS.
12. **Not built: continuous batching and paged attention.** Both solve problems of serving many users, which I assume is out of scope for this assignment. Batching is also not built, but its gains are measured below in an experiment.

## Correctness

- Logits match `transformers` in float32 to within 0.00036, with the same top token at every position, on CPU and MPS.
- Greedy generation via the cache gives exactly the same tokens as without it on both a first turn without the cache and a second turn that reuses the cache.
- The chat format is written by hand in `chat.py`. A test checks that it produces exactly the same processed input text as the model's official chat template.
- Filling unused cache slots with junk does not change the logits.

## Speed

Tokens generated per second, higher is better. The last column is Hugging Face `transformers` on the same machine as a reference.

| Device | dtype | No cache | With KV cache | transformers |
| --- | --- | --- | --- | --- |
| MPS | float32 | 23.2 | 103.9 | 113.2 |
| MPS | float16 | 39.6 | 165.1 | 190.3 |
| CPU | float32 | 8.6 | 56.3 | 55.6 |

Measured on an Apple M5 Pro: greedy decoding, 42-token prompt, 256 new tokens, median of 3 runs (the no-cache column is one run).

- **The KV cache speeds up generation by 4 to 7 times.** Without it, every new token reprocesses the whole sequence, which means longer time needed as replies grow.
- **Changing the loop order made MPS 1.4 to 1.7 times faster.** Decode went from 72.7 to 101.6 tok/s in float32. The idea came from profiling `transformers`, which queues the next step before it waits for the current token. (5. in Design Choices)
- **On MPS the engine is still 8 to 13% slower than `transformers`.** Most of that is PyTorch's fused attention call, which this engine does not use. On CPU the two are equal. (6. in Design Choices)
- **float16 is about 60% faster than float32 on MPS and gave the same output.** All 256 greedy tokens were identical.

Each of these can be rerun:

```bash
.venv/bin/python -m experiments.loop_order        # read-then-queue against queue-then-read
.venv/bin/python -m experiments.reference_loop    # where transformers waits
.venv/bin/python -m experiments.fused_attention   # what the fused attention call is worth
.venv/bin/python -m experiments.batched_decode    # the table below
.venv/bin/python -m experiments.cpu_rows          # why 2 conversations on CPU are slower than 1
```

### Potential gains from batching (experimental)

The engine serves one conversation currently. To measure what batching would gain, `experiments/batched_decode.py` contains a minimal batched version of the forward pass. It only handles conversations of equal length that start together, so it is not part of the engine. Every conversation in the batch produced the same tokens as the engine does alone.

| Conversations at once | Each (tok/s) | Total (tok/s) |
| --- | --- | --- |
| 1 | 103.5 | 103.5 |
| 8 | 77.7 | 621.7 |
| 32 | 33.0 | 1,055.0 |

Tokens per second on MPS in float32.

**Why it works:** A decode step reads every weight once, whatever the batch size. So a step for 8 conversations takes 12.9 ms, against 9.7 ms for one.

**What it costs:** At 32 conversations, total throughput is 10 times higher, but each conversation is 3 times slower. AKA batching trades each user's speed for total output.

**What limits it:** Memory. The cache needs 24 KB per token for every conversation.

**What a real server would add (extension from this assignment):** **Paged attention**, which hands out cache memory in small blocks as a conversation grows. **Continuous batching**, which lets conversations join and leave the batch between steps.

## Development progress

| Phase | Commits | What it covers | The check before moving on |
| --- | --- | --- | --- |
| Make it correct | a3ffd8d to 7f03745 | Forward pass, chat format, no-cache baseline | Logits within 0.00036 of `transformers`, same top token at every position |
| Make it usable | 90434b8 to 417c6e2 | KV cache, sampling, chat, benchmark | Cached output identical to the no-cache baseline |
| Measure and explain | 5df6715 to 9063158 | float16, comparison with `transformers`, loop order, clean install, experiments | The main numbers come from scripts that can be rerun |

Commits:

1. Forward pass, checked against `transformers` until the logits matched. (a3ffd8d)
2. Chat template, checked against the official one. (b34d919)
3. Generation with no cache, as a baseline. (7f03745)
4. KV cache, with tests that its tokens equal the baseline. (90434b8)
5. Sampling, then the streaming multi-turn chat. (74d1dbd, 96d312f)
6. Benchmark, and the float16 and bfloat16 comparison. (417c6e2, 5df6715)
7. Comparison with `transformers`: profiling, then the new loop order. (89c71f1, bd58948)
8. A clean-install check from the run instructions, which found four rough edges. (3f8088c)
9. The experiments, so the main numbers can be rerun. (993d94e, 9063158)

Decode speed after each change, in tok/s with the KV cache:

| Change | MPS float32 | MPS float16 | CPU float32 |
| --- | --- | --- | --- |
| First benchmark (5df6715) | 63.7 | 84.9 | 56.6 |
| Output head on the last position only (5618708) | 69.0 | 84.9 | 56.5 |
| Attention over the cache in blocks of 64 (89c71f1) | 75.8 | 97.5 | 56.2 |
| Queue the next step before waiting (bd58948) | 103.9 | 165.1 | 56.3 |
| transformers `generate`, for reference | 113.2 | 190.3 | 55.6 |

The first row was measured with other apps busy, so most of the step from 63.7 to 69.0 is noise.

What did not work:

- Six smaller rewrites of the attention and cache code: no gain.
- Growing the cache step by step instead of reserving it up front: 14.5 ms against 14.6 ms per token, no difference.
- Reading the cache in blocks of 1,024 or 4,096 instead of 64: slower, 15.7 ms and 25.2 ms against 13.1 ms.
- Reading the token back less often, every 2 to 16 steps: no better, 13.2 to 14.5 ms against 12.9 ms.
- PyTorch's fused attention alone: 92 tok/s against 114 for `transformers` at that point, so it would not have closed the gap.

Problems found on the way:

- **float16 produced garbage :(** RMSNorm squares its input so when values reach about 1,700 at some steps, 1,700 squared is past float16's maximum of 65,504. The fix is to change the norm to be computed in float32 (current float16 version).
- **Greedy mode ignored the repetition penalty.** It took the top-scoring token directly and skipped the penalty which led to one reply got stuck repeating the same phrase. Greedy now applies the penalty first and then takes the top token.
- **User text could inject control tokens.** Typing `<|im_end|>` in a message produced the real end-of-turn token, so a user could end their own turn and fake a system message. User text is now encoded with control tokens switched off, and a test covers it.
- **My first explanation for the speed gap was wrong.** I blamed the overhead of each GPU operation. After that profiling showed that overhead was only about a microsecond per operation. Turns out the real cause was the order in which the loop queued work and read results.

## Limits and next steps

**Limits**

- Only tested on a Mac - I have not run it on Linux or on an NVIDIA GPU (CUDA).
- The tokenizer is not mine - Turning text into token ids uses the `tokenizers` library.
- It only works for this model family - The code uses Qwen2.5's weight names and layer layout directly.
- One conversation at a time - Chat history is lost when the program exits.
- Batching is not in the engine - It exists only as an experiment, for conversations of the same length that start together.
- No quantisation - Weights run in float32 or float16 only.

**What I would do next**

1. Run and test it on Linux with an NVIDIA GPU.
2. Move batching into the engine, with conversations of different lengths.
3. Add quantisation, and measure what it costs the same way I measured float16.

`NOTES.md` is Claude's detailed working log: each decision, the command behind each number, and the bugs.

## Personal Note

This was a really fun and cool project. I have only understood LLM architecture from a very high level and only in theory but have never gotten my hands on building any part of the pipeline. Building this taught me alot about inference engines and how much of the speed comes from the code around the model, not from the model itself.

Cool stuffs:

- The KV cache only made sense to me after seeing the no-cache version get slower with every token.
- The biggest speed-up was not in the maths. Math might be wrong, but its more likely that my code is wrong.

On working with AI: Claude wrote the code. My part was questioning the results, for example why 2 conversations on CPU were slower than 1, and grilling Claude for the inconsistencies/questions I have.
