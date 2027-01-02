# Mistral 5 Nano on a 64 GB Mac Studio

We ran each engine separately on the same 40-core GPU in an Apple M5 Max Mac Studio, using macOS 27.3.1.
Every run used the same 39,965,122,144-byte `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` target.
Drafts, cache precision, scheduling and compute precision differed by engine.

## Routed expert projections

The [Metal kernels](../kernels/linear.metal) share unpacked weights across up to 64 assignments to the same expert.
The grouping pass considers pairs of 32-row records. It combines them when the second record holds at least 17 assignments.
This keeps smaller tails on the register path and preserves FP32 for experts selected just once.
The dispatch visits eight neighboring records per output block to reuse weights.
The compiler expands IQ3 codebook entries to FP16 once. Every integer in the codebook fits exactly. Scaling and accumulation stay in FP32.

The [numerical tests](../tests/linear.cpp) require bitwise agreement with the 16-row implementation.
They cover singletons, partial tiles, large experts, and grids with extra threadgroups.
We kept the existing [tiled session references](benchmarking.md#session-references) and all workload checks.

### Session timings

Each version ran three times with 2,048-token chunks, three slots and MTP off.
The optimized build ran second, first and second in successive pairs.
All 17 requests matched across all six runs.
The follow-ups reused 44,448 and 51,424 tokens each time.

| Metric | Previous median | Optimized median | Change |
| --- | ---: | ---: | ---: |
| Cold prefill, 44,450 tokens | 15.83 s | 15.31 s | -3.3% |
| Long session, three turns | 19.90 s | 19.29 s | -3.0% |
| Session score | 99.09 | 101.00 | +1.9% |

Cold prefill took 15.74, 15.83, 15.85 seconds before and 15.27, 15.31, 15.63 seconds after.
This corresponds to 2,807 and 2,904 tokens/s at the medians.
Session scores include variable-length generation and concurrent requests.
A separate replay on the optimized build scored 98.59 without MTP and 113.47 with three draft proposals.

The compact path now starts at 128 tokens on devices that pass the layout check.
A single 128-token replay scored 103.55 against its [own reference](../benchmarks/sessions-tiled-128.json).
Cold prefill took 35.31 seconds, down from 37.47 seconds.

### Expert GPU time

We instrumented the same cold prompt once per version using the [method below](#gpu-timings).
The two projection rows show elapsed GPU time including overlap.
The total splits overlaps evenly and includes shared experts, grouping and combination.

| Work | Previous | Optimized |
| --- | ---: | ---: |
| Routed up | 2.81 s | 2.47 s |
| Routed down | 2.56 s | 2.38 s |
| Entire expert stage | 6.81 s | 6.32 s |

Register-only products for all rows and 128-row staged tiles both slowed the projection tests.
Overlapping the shared and routed projections also slowed the full prompt.
The 64-row kernel uses 16 KiB of threadgroup memory and fits the existing routing and activation buffers.
The [quick grid](#fixed-work) still matched all four original traces.
Single runs took 2.68, 1.90, 2.58 and 2.59 seconds respectively, in table order.

## Tiled prefill on the M5 Max

The starting point was Dotori after [PR 15](https://github.com/csehydrogen/dotori/pull/15).
Both builds used the same GGUF, three slots and 2,048-token chunks as the [previous comparison](#previous-session-replay).
The target runs alone unless a draft is listed.
Each cold request had 44,450 uncached input tokens and produced 28 tokens.
All three long-session turns matched the previous trace, including the reasoning counts.
The following turns reused 44,448 and 51,424 tokens.

| Engine | Cold prefill | Long session | Cold throughput |
| --- | ---: | ---: | ---: |
| Before | 25.71 s | 31.67 s | 1,729 tokens/s |
| Tiled | 15.66 s | 19.69 s | 2,838 tokens/s |
| Before with MTP | 26.74 s | 32.52 s | 1,662 tokens/s |
| Tiled with MTP | 15.93 s | 19.67 s | 2,791 tokens/s |

The tiled target-only figures are medians of three fresh runs. The other figures are single runs.
Cold prefill dropped 39.1% and the long session dropped 37.8% without MTP.
On the [same cold prompt](#other-engines), Splash took 8.70 seconds with its default precision settings.
Its throughput advantage fell from 2.95× to 1.80×.

The new [2,048-token reference](../benchmarks/sessions-tiled-2048.json) fixes a score of 100 for these traces.
A separate replay scored 99.36 without MTP and 111.81 with three draft proposals.
Both replays matched all 17 requests.

Small rounding differences changed greedy choices on the other four sessions.
For example, the coding session generated 311 tokens across four turns, down from 403.
The benchmark correctly rejected the previous reference at the first conversation turn.
A change in total session score across these references would mix runtime changes with changes in generated work.

### Fixed work

All four quick workloads matched the original reference. Each row reports one run per version, with caching and MTP disabled.

| Input → output | Before | Tiled |
| --- | ---: | ---: |
| 512 → 256 | 2.76 s | 2.71 s |
| 2,048 → 128 | 2.25 s | 1.96 s |
| 4,096 → 128 | 3.31 s | 2.62 s |
| 3 × 512 → 128 | 2.85 s | 2.66 s |

### GPU timings

Separate instrumented runs on the same cold prompt captured Metal encoder boundaries.
Time shared by overlapping encoders was split evenly.
Each row includes operations fused into that stage.
The table uses one run per implementation and excludes loading and warm-up.
The instrumented trial preceded the final bounds checks and the startup check for Metal's tensor layout.
The Splash column uses its default precision settings.

| Stage | Before | Tiled | Splash 1.9.3 |
| --- | ---: | ---: | ---: |
| Apply sparse attention | 4.35 s | 0.89 s | 0.27 s |
| Score and select keys | 2.19 s | 0.66 s | 0.14 s |
| Routed and shared experts, grouping and combination | 8.73 s | 6.81 s | 3.68 s |
| Q4_K outside the expert group | 2.86 s | 0.72 s | 0.61 s |
| Other dense work, including router and latent projections | 4.29 s | 4.34 s | 3.09 s |
| Recurrent convolution, normalization and delta updates | 2.09 s | 1.43 s | 0.63 s |
| Residual stream mixing | 0.87 s | 0.61 s | 0.25 s |
| **Complete instrumented prefill** | **25.53 s** | **15.70 s** | **8.89 s** |

The total includes smaller operations and time outside the measured GPU intervals.
The expert layers account for 3.13 seconds of the 6.81-second gap between the two instrumented engines.
Splash uses INT8 for eligible activations, cached keys and values, and sparse index queries and keys.
The [indexer](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/shared/token_indexer.metal) accumulates integer dot products in INT32 and computes final ranking scores in FP32.
Dotori retains FP32 KV and index scoring, with FP16 operands and FP32 accumulation for packed Q4_K projections.
The [projection tests](../tests/linear.cpp) check Q4_K against FP32 with 0.1% bounds on relative RMS and peak error.
The routed expert fixtures require bitwise agreement.
The [graph tests](../tests/core.cpp) cover sparse selection, causal attention, extreme logits, residual transitions, recurrent state and rollback.

These kernels use the strategies described in Splash's [attention](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/common/token_attention_tile.h), [indexer](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/shared/token_indexer.metal), [expert projections](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/common/moe_matrix_tile.h) and [delta recurrence](https://github.com/incoai/splash/blob/1.9.3/runtime/metal/kernels/common/delta_blocks.h).
Dotori reuses its existing FP32 pages and feed-forward workspace.
No additional per-token cache or activation allocation is required.

## Previous session replay

The [five sessions](../tests/bench_sessions.py) contain 17 requests.
Each run used one unrelated 2,081-token warm-up, greedy generation and at most three simultaneous requests.
Timing excludes model loading and warm-up.
These are individual trials, so small differences may reflect run-to-run variation.

This table uses the [previous 2,048-token reference](../benchmarks/sessions-2048.json) at 100.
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

## Previous kernel changes

[Strata's dense path](https://github.com/Niko1221/Strata/blob/d23d8a368d0d/engine/src/nemochonk/pack/metal/nc_engine.mm#L2517-L2567) expands eligible weights before multiplication.
In that comparison, Dotori expanded supported half-precision operands once per projection for chunks of at least 512 tokens.
The [64×64 kernel](../kernels/linear.metal) uses Metal Performance Primitives and FP32 accumulation.
It borrows unused activation buffers and falls back to the previous kernel when space is insufficient.
Q4_K still used FP32 operands at that point.

[Strata's routed kernel](https://github.com/Niko1221/Strata/blob/d23d8a368d0d/engine/src/nemochonk/pack/metal/nc_kernels.metal#L6469-L6554) also demonstrated larger tiles and fused activation.
Dotori grouped 32 assignments and 64 output channels for eligible IQ expert pairs.
It scattered results directly and converted the activated rows to FP16 where the down projection already used FP16.
True singleton experts retained FP32 inputs.

[Attention](../kernels/nano.metal) shared each KV read across four query heads.
The first scores stayed in registers during softmax reductions to fit 32 KiB of threadgroup memory.
Recurrent convolution processed 128-token tiles.
The recurrent update computed decay and sigmoid once per head and token.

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

## Repeating the Dotori measurements

Use the same target and draft files on an idle GPU.
The [kernel tests](../tests/linear.cpp) compare packed and routed projections with their staged implementations.
[Core tests](../tests/core.cpp) cover convolution boundaries, recurrent state rollback and attention equivalence.

```sh
make test
make test-model
make bench-quick
make bench MTP=models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
```
