# Mistral 5 Nano on a 64 GB Mac Studio

We ran each engine separately on the same 40-core GPU in an Apple M5 Max Mac Studio, using macOS 27.3.1.
Every run used the same 39,965,122,144-byte `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` target.
Drafts, cache precision, scheduling and compute precision differed by engine.

## Session replay

The [five sessions](../tests/bench_sessions.py) contain 17 requests.
Each run used one unrelated 2,081-token warm-up, greedy generation and at most three simultaneous requests.
Timing excludes model loading and warm-up.
These are individual trials, so small differences may reflect run-to-run variation.

The [2,048-token reference](../benchmarks/sessions-2048.json) stays at 100.
The [scoring function](../tests/benchmark.py) takes the weighted geometric mean of reference time divided by measured time, multiplied by 100.
Times below are seconds.
Cold measures engine prefill for 44,450 uncached tokens.
Foreground measures the short chat during a background review.

### Dotori scores

Both versions passed every strict trace and concurrency check, including tool calls, reasoning counts and output lengths.
All runs used three slots and 2,048-token prefill chunks.
The MTP runs used the MXFP4 head with up to three proposals.
The starting point was the version after [PR 14](https://github.com/csehydrogen/dotori/pull/14).

| Dotori | Score | Chat | Coding | Long | Subagents | Background | Cold | Foreground |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 100.01 | 4.99 | 12.10 | 46.75 | 3.48 | 9.38 | 38.74 | 0.52 |
| Before, MTP | 107.36 | 4.05 | 11.38 | 47.52 | 3.36 | 8.85 | 39.67 | 0.53 |
| After | 124.98 | 4.70 | 9.50 | 31.67 | 2.69 | 8.52 | 25.71 | 0.43 |
| After, MTP | 136.24 | 3.79 | 8.67 | 32.52 | 2.52 | 7.98 | 26.74 | 0.45 |

The target-only score rose 25.0%. With three MTP proposals the score rose 26.9%.
Cold prefill took 33.6% less time and the three long-session turns took 32.3% less time.
Both versions reused 44,448 and 51,424 tokens on those follow-ups.

### Other engines

These are timing indices, calculated with the same weights.
None of the other engines reproduced all five reference traces.
Each passed the session content checks with natural generation.
All reproduced the long session exactly.
Strata, OXIL and llama.cpp also matched the subagent trace.

A local replay harness rendered the benchmark requests with Dotori's tokenizer, then passed prompt IDs to each engine.
It parsed generated IDs with Dotori's Responses code and normalized the resulting tool calls.
Natural runs fed each engine's own responses into subsequent turns.
Fixed runs replayed Dotori's exact histories and forced its output lengths, ignoring EOS.
Fixed runs measure speed only.

Peer timings include native transport and queueing, with client-side prompt rendering and response parsing outside the timer.
Dotori timings include its HTTP Responses processing.
Strata serialized overlapping work, so its subagent timing cannot establish concurrent throughput.
Only Splash and llama.cpp provided the required forced-length controls for these runs.

| Engine | Replay | Index | Chat | Coding | Long | Subagents | Background | Cold | Foreground |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Splash | Natural | 313.14 | 1.78 | 3.67 | 10.71 | 1.24 | 4.77 | 8.70 | 0.15 |
| Strata | Natural | 117.55 | 5.27 | 9.17 | 28.56 | 4.34 | 8.52 | 23.00 | 2.45 |
| OXIL | Natural | 105.79 | 6.71 | 10.32 | 29.85 | 3.91 | 10.64 | 24.12 | 0.48 |
| llama.cpp | Natural | 77.50 | 6.79 | 14.10 | 56.77 | 5.75 | 12.17 | 46.09 | 0.68 |
| Splash | Fixed | 305.98 | 2.03 | 3.98 | 10.70 | 1.21 | 3.58 | 8.70 | 0.15 |
| Splash BF16 activations | Fixed | 284.68 | 1.99 | 4.28 | 11.62 | 1.30 | 4.54 | 9.50 | 0.18 |
| llama.cpp | Fixed | 77.99 | 6.45 | 14.38 | 56.54 | 5.66 | 12.20 | 45.90 | 0.67 |

- [Splash 1.9.3](https://github.com/incoai/splash/blob/1.9.3/docs/models.md#mistral-5-nano) used [DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2), three slots and a 65,536-token limit.
  Its native engine used INT8 KV and cached states, with [INT8 activations for eligible prefill operations](https://github.com/incoai/splash/blob/1.9.3/docs/internals.md#int8-activation-prefill).
  The local Python transport exposed token IDs from native events.
- [Strata v0.2.49](https://github.com/Niko1221/Strata/releases/tag/v0.2.49) used the 0.1.101 Metal component, FP16 KV, prefix caching, a 65,536-token limit and no speculative decoding.
  The harness used the component's native token protocol.
- [OXIL v0.3.14](https://github.com/zach0028/oxil/releases/tag/v0.3.14) used Direct Metal 4, FP8 KV, four available slots and a 56 GiB ceiling.
  MTP, DFlash and SSD caching were off.
  A local route exposed token IDs, including the final stop token.
- [llama.cpp b13909](https://github.com/ggml-org/llama.cpp/releases/tag/b13909) used its native completion endpoint, full GPU offload, flash attention, unified KV, three slots and a 65,536-token context.
  Batch and microbatch limits were 2,048 and 512.
  We repeated the fixed chat separately using the engine's generated count because the stream omitted one ID.
- [MoEShift](https://github.com/davide-troiani/moeshift) failed to complete Metal warm-up under memory pressure in two attempts.
  We excluded it from the timing indices.

### Speculative decoding

The first chat request started from the same prompt and generated 230 tokens in both the fixed Splash replay and Dotori's MTP run.
After the first token, Splash generated 229 tokens in 51 DFlash2 cycles, or 4.49 per cycle.
Dotori generated 229 in 85 verification steps, or 2.69 per step.
The respective decode times were 0.79 and 1.58 seconds.
This comparison controls length. The output text and verification kernels differ.

### Isolating activation precision

We reran Splash with only `--activations bf16` changed, keeping DFlash2, the INT8 cache and fixed lengths.
Cold prefill changed from 8.70 to 9.50 seconds.
This comparison still uses different attention, scheduling and speculative decoding from Dotori.

### Fixed-length grid

The [quick grid](../tests/bench_quick.py) measures seconds to complete each group with zero prefix hits.
The last column covers all three simultaneous requests.
All engines returned the requested lengths.
Strata's serial interface was excluded.

| Engine | 512 → 256 | 2,048 → 128 | 4,096 → 128 | 3 × 512 → 128 |
| --- | ---: | ---: | ---: | ---: |
| Dotori after | 2.76 | 2.25 | 3.31 | 2.85 |
| Splash | 1.56 | 1.12 | 1.50 | 1.32 |
| OXIL | 3.32 | 2.67 | 3.70 | 3.04 |
| llama.cpp | 3.96 | 3.47 | 5.09 | 4.10 |

## What changed in Dotori

[Strata's dense path](https://github.com/Niko1221/Strata/blob/d23d8a368d0d/engine/src/nemochonk/pack/metal/nc_engine.mm#L2517-L2567) expands eligible weights before multiplication.
Dotori now expands supported half-precision operands once per projection for chunks of at least 512 tokens.
The [64×64 kernel](../kernels/linear.metal) uses Metal Performance Primitives and FP32 accumulation.
It borrows unused activation buffers and falls back to the previous kernel when space is insufficient.
Q4_K keeps its FP32 operands.

[Strata's routed kernel](https://github.com/Niko1221/Strata/blob/d23d8a368d0d/engine/src/nemochonk/pack/metal/nc_kernels.metal#L6469-L6554) also demonstrated larger tiles and fused activation.
Dotori now groups 32 assignments and 64 output channels for eligible IQ expert pairs.
It scatters results directly and converts the activated rows to FP16 where the down projection already used FP16.
True singleton experts retain FP32 inputs.

[Attention](../kernels/nano.metal) shares each KV read across four query heads.
The first scores stay in registers during softmax reductions to fit 32 KiB of threadgroup memory.
Recurrent convolution processes 128-token tiles.
The recurrent update now computes decay and sigmoid once per head and token.

### Profile of the cold prompt

Separate instrumented runs timed Metal encoders.
Durations can overlap, so these rows do not sum to wall time.

| Work | Before | After |
| --- | ---: | ---: |
| Dense projections including operand expansion | 12.21 s | 8.46 s |
| Routed up projection | 4.03 s | 3.05 s |
| Routed down and concurrent shared projection | 6.99 s | 4.24 s |
| Sparse attention after selection | 8.63 s | 4.36 s |
| Recurrent convolution and delta updates | 2.33 s | 1.86 s |
| Complete prefill | 38.59 s | 25.58 s |

We also tested resolving sparse row addresses in advance and pairing shared and routed projections during decode.
Address resolution saved only 0.03 seconds overall.
Pairing increased median single-request decode time from 2.51 to 2.64 seconds over three trials.
Both experiments were dropped.

### Repeating the Dotori measurements

Use the same target and draft files on an idle GPU.
The [kernel tests](../tests/linear.cpp) compare packed and routed projections bitwise against the previous implementations.
[Core tests](../tests/core.cpp) cover convolution boundaries, recurrent state rollback and attention equivalence.

```sh
make test
make test-model
make bench-quick
make bench MTP=models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```
