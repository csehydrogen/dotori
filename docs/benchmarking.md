# Measuring Dotori

Run these targets from the checkout on an otherwise idle GPU. They use Python's standard library and a temporary loopback server. An existing Dotori server remains untouched.

```sh
make bench-quick
make bench
make bench BENCH_ARGS="--repeat 3"
```

Each trial starts a fresh server. An unrelated 2,081-token prompt warms the model and both attention paths. Timings exclude startup and warm-up. The reported total runtime includes both. Pass `MODEL=/path/to/model.gguf` to select the weights. Both suites start with the main model alone, even with an adjacent draft. Adding `MTP=/path/to/draft.gguf` repeats the suite with speculative decoding.

See the [M5 Max comparison](metal-comparison.md) for the latest Dotori scores, measurements of four other engines and the prefill kernel changes.

The historical measurements below use the original 32-token reference unless specified. The initial reference used IQ3_S on a 64 GB Apple M5 Max with three decode slots, 32-token prefill chunks and speculative decoding disabled. The configured context was 1,048,576 tokens. Both suites use medians from three trials. Including startup, the quick grid averaged 45 seconds and session replay averaged 4 minutes 43 seconds.

## Prefill chunk size

Dotori defaults to 2,048 prompt tokens per step. Use `--batch` to change the limit up to 49,152, subject to [available memory](../README.md#memory-budget). The number of decode slots is independent of this limit.

The 2,048-token default reached 99.6% of the fastest measured long-prompt throughput. An 8,192-token arrival paused another stream for up to 1.70 seconds, compared with 6.54 seconds at the fastest size. Use `--batch 128` to favor shorter pauses.

### Dense projection tile order

The [general dense kernel](../kernels/linear.metal) multiplies 32×32 tiles. For chunks wider than 1,024 rows it groups the input into bands of 32 token tiles. Within each band, neighboring threadgroups process successive token tiles for the same output block. This limits the active input region to 12 MiB for a 3,072-column FP32 projection, even when its full input spans hundreds of MiB.

The sweep below predates the [64×64 path](metal-comparison.md#previous-kernel-changes) for eligible projections of at least 512 tokens.

The last band can be shorter. Only live tiles participate in the permutation. The [GPU tests](../tests/linear.cpp) compare every output bit with the original order on slices of up to 1,024 rows. They include partial rows and columns, padded grids and a 49,152-row projection.

To repeat the [sweep](../tests/bench_prefill.py), start with the sizes that fit the selected model and device.

```sh
python3 tests/bench_prefill.py build/dotori "$MODEL" --batches 128 8192 256 512 1024 2048 4096 16384 24576 32768 44448
```

We ran one trial per size on a 64 GB M5 Max with IQ3_S, greedy decoding, three slots and MTP disabled. Each trial used a fresh server and excluded an unrelated warm-up. We measured engine seconds to the first generated token. The long prompt contained 44,450 uncached tokens. Dotori saved a checkpoint at 44,448 and processed the last two tokens separately.

| Chunk limit | 4,096 tokens | 44,450 tokens | Long prompt tok/s | Throughput change at same size | Longest text gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3.47 s | 48.59 s | 915 | +0.9% | 128 ms |
| 256 | 3.28 s | 44.00 s | 1,010 | −0.2% | 229 ms |
| 512 | 3.23 s | 41.34 s | 1,075 | −0.5% | 441 ms |
| 1,024 | 3.22 s | 40.23 s | 1,105 | +0.3% | 871 ms |
| 2,048 | 3.17 s | 38.60 s | 1,151 | +5.9% | 1,698 ms |
| 4,096 | 3.19 s | 38.56 s | 1,153 | +10.2% | 3,369 ms |
| **8,192** | **3.18 s** | **38.46 s** | **1,156** | **+15.5%** | **6,537 ms** |
| 16,384 | 3.19 s | 38.78 s | 1,146 | — | 6,516 ms |
| 24,576 | 3.23 s | 39.28 s | 1,132 | — | 6,516 ms |
| 32,768 | 3.19 s | 39.34 s | 1,130 | — | 6,540 ms |
| 44,448 | 3.20 s | 39.93 s | 1,113 | — | 6,510 ms |

The percentage column compares long-prompt throughput against the [previous sweep](#fused-index-scoring-and-selection), which stopped at 8,192. The four smallest limits kept the original order. Their timings changed by less than 1%. All seven overlapping sizes reproduced their earlier request and output traces.

The fastest observed prefill saved 10.13 seconds over the previous 128-token limit. Limits from 2,048 through 8,192 finished within 0.15 seconds of each other. A single trial cannot reliably separate them.

The last column measures pauses in another stream during an 8,192-token arrival. For larger chunk limits this test cannot measure the delay of a full chunk. Every size recovered both failure names in order and reused 44,448 then 51,424 tokens. The second reply used 26 or 39 tokens depending on size, so the table compares only the identical cold prompt.

#### Isolating tile order

We repeated the first long turn immediately after warm-up, using the same binary and activation layout for both orders. Only the Metal kernels changed. Each pair had identical memory accounting and matched the same 28-token response trace.

| Chunk limit | Original order | Reordered | Throughput gain |
| ---: | ---: | ---: | ---: |
| 8,192 | 44.01 s | 38.38 s | +14.7% |
| 32,768 | 45.48 s | 39.05 s | +16.5% |

At the previous 128-token limit, `make bench` matched all 17 requests in the [session reference](../benchmarks/sessions-128.json). The score was 99.61 against 100. The full long session took 58.30 seconds.

#### Memory limits

The largest useful chunk for this replay was 44,448 tokens. At that limit, fixed buffers used 50.12 GiB and left room for 255,744 raw KV positions. Moving from 128 to 2,048 reduced capacity from 920,576 to 891,648 positions. With three draft tokens, moving from 2,048 to 8,192 reduced capacity from 629,760 to 534,784 positions.

We separately tested the largest multiple of 32 admitted at startup with and without MTP. Each test warmed a fresh server, disabled caching and retrieved a secret word from a single full chunk. Both returned the expected word. Prompt lengths differed, so the times below do not compare MTP performance.

| Model | Full chunk | Prefill | Fixed buffers | Raw KV positions |
| --- | ---: | ---: | ---: | ---: |
| Main only | 45,440 | 41.02 s | 50.40 GiB | 240,896 |
| Three draft tokens | 29,664 | 25.86 s | 50.64 GiB | 203,008 |

During testing, a 47,168-token chunk exhausted Metal memory before decode. A 46,080-token run stalled during decode. The [startup check](../README.md#memory-budget) now reserves 512 MiB within Metal's recommended working set for command submission. This margin is empirical and covers one chunk. Cached sessions and simultaneous requests need additional space.

### Fused index scoring and selection

This earlier comparison used the original dense tile order and separate activation buffers. Each limit started a fresh server and warmed it with an unrelated prompt.

```sh
python3 tests/bench_prefill.py build/dotori "$MODEL" --batches 128 8192 256 512 1024 2048 4096
```

The sweep accepts multiples of 32 to preserve the same prompt checkpoints. Use `--repeat 2` to rotate the starting size and check that each size reproduces its own traces. Use `--no-interruption` to skip the concurrent stream.

The [prefill kernel](../kernels/nano.metal) used in this sweep computes FP32 scores for up to 5,120 visible keys per query. It keeps 2,048 winners, adds up to 3,072 new scores and repeats until it reaches the query position. Each merge uses the same radix cutoff and tie rules as decode. Only the final key positions leave the threadgroup. This kernel remains available when the [tiled indexer](../README.md#memory-budget) cannot use the feed-forward workspace.

The old score matrix grew with both context length and chunk size. At 8,192 rows and 262,144 keys, a single FP32 matrix would take 8 GiB. Fusion removes that allocation. The remaining score reservation covers decode and verification, including buffer growth. Other activations still grow with the chunk limit.

We ran one trial per size on a 64 GB Apple M5 Max with IQ3_S, greedy decoding, three slots and MTP disabled. The first three timing columns show engine seconds to the first generated token from a cold prompt. The last two columns measure the effect of an 8,192-token arrival on a separate 384-token counting stream.

| Limit | 512 tokens | 4,096 tokens | 44,450 tokens | Long prompt tok/s | Counter with arrival | Longest text gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.411 | 3.50 | 49.01 | 907 | 11.20 s | 129 ms |
| 256 | 0.384 | 3.26 | 43.92 | 1,012 | 10.82 s | 232 ms |
| 512 | 0.378 | 3.22 | 41.13 | 1,081 | 10.75 s | 438 ms |
| **1,024** | **0.373** | **3.20** | **40.35** | **1,102** | **10.82 s** | **865 ms** |
| 2,048 | 0.379 | 3.31 | 40.89 | 1,087 | 10.98 s | 1,769 ms |
| 4,096 | 0.384 | 3.51 | 42.49 | 1,046 | 11.33 s | 3,673 ms |
| 8,192 | 0.373 | 3.49 | 44.44 | 1,000 | 11.80 s | 7,602 ms |

At 1,024, cold prefill took 8.66 seconds less than at 128, increasing throughput by 21.5%. The 512 and 2,048 timings were within 2% of the fastest run. A single trial cannot reliably rank those three. The counter alone took 3.77–3.80 seconds. The 128-token limit kept pauses short when a second request arrived.

All seven sizes returned the expected failure names and reused 44,448 then 51,424 tokens. Only the second turn's trace varied. Limits of 512, 1,024 and 4,096 produced 26 tokens there, compared with 39 elsewhere. The comparison uses the identical cold turn.

#### Isolating the effect of fusion

For a control, we raised only the previous engine's batch cap and replayed the same workloads with its two-pass selector. At 512 and 1,024, each control matched the corresponding fused outputs, reasoning token counts and requests. Both controls reproduced the shorter second turn. The 128 and 256 runs also matched their earlier traces.

| Limit | Two-pass cold prefill | Fused cold prefill | Two-pass scratch | Fused scratch |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 42.17 s | 41.13 s | 2,957 MiB | 6.94 MiB |
| 1,024 | 41.12 s | 40.35 s | 4,990 MiB | 6.84 MiB |

At 1,024, fusion saved about 1.9% of the cold prefill time at the same chunk size. The larger gain came from increasing the chunk size. Scratch here is the maximum reservation during resizing. The 44,450-token prompt used only part of it.

The [kernel tests](../tests/core.cpp) compare all 2,048 key positions in order against the two-pass path and a CPU reference. They cover negative cutoffs, ties, adjacent FP32 scores, page boundaries and a 1,048,576-position scan with repeated read-only pages.

At 128, a separate `make bench` replay matched all 17 requests in the [session reference](../benchmarks/sessions-128.json). The session score was 99.76 against 100. The full long session took 58.09 seconds.

#### Capacity with fused selection

The [56 GiB budget](../README.md#memory-budget) includes the weights, fixed buffers, host allowance, scratch reservation and shared KV pool. The last column comes from separate startup measurements with the MXFP4 draft and three proposals.

| Limit | Main only, weights and fixed buffers | Main only, index scratch | Main only, KV positions | With MTP, KV positions |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 37.46 GiB | 7.03 MiB | 918,784 | 658,176 |
| 256 | 37.53 GiB | 7.00 MiB | 915,200 | 655,104 |
| 512 | 37.67 GiB | 6.94 MiB | 908,288 | 648,704 |
| 1,024 | 37.94 GiB | 6.84 MiB | 893,952 | 635,904 |
| 2,048 | 38.49 GiB | 6.63 MiB | 865,280 | 610,560 |
| 4,096 | 39.58 GiB | 6.19 MiB | 808,192 | 559,872 |
| 8,192 | 41.76 GiB | 5.31 MiB | 693,760 | 458,240 |

As larger chunks increase fixed allocations, the pool holds fewer keys. This also reduces the maximum score reservation for decode.

### Before fusion

The original [chunk comparison](../tests/bench_prefill.py) used the two-pass indexer and a maximum chunk size of 256.

```sh
python3 tests/bench_prefill.py build/dotori "$MODEL" --repeat 2
```

We ran two trials per size on a 64 GB M5 Max with IQ3_S, greedy decoding, three slots and no MTP. An unrelated prompt warmed each fresh server. Every timed cold prompt reported zero cache hits. The 512-token and 4,096-token prompts use the quick grid's writing task. The 44,450-token prompt starts the three-turn CI log session from `make bench`.

Each cell reports **mean engine time to first token** in seconds and **prefill tokens/s** across both runs. The first generated token can be a reasoning token. Time to visible text also includes time spent reasoning.

| Chunk limit | 512 tokens | 4,096 tokens | 44,450 tokens |
| ---: | ---: | ---: | ---: |
| 32 | 0.582 / 879 | 5.13 / 798 | 78.41 / 567 |
| 64 | 0.471 / 1,086 | 3.96 / 1,033 | 58.77 / 756 |
| **128** | **0.414 / 1,236** | **3.48 / 1,178** | **49.02 / 907** |
| 256 | 0.383 / 1,337 | 3.27 / 1,254 | 44.32 / 1,003 |

All four sizes identified both failed tests in order. The two follow-ups reused 44,448 and 51,424 tokens respectively. Moving from 32 to 128 reduced the full session time from 92.89 to 58.80 seconds. Both 64-token runs used one additional reasoning token on the final turn, so the table compares cold prefill alone.

### Streaming and memory tradeoffs

We timed a 384-token counting response alone and again with a second request. We sent the 8,192-token prompt after the first visible text from the counter. The counter had to produce the same answer, reasoning and usage both times. The new request had to recover the secret word and share at least one decode step with the counter.

The first trial used separate servers for cold prefill and the streaming test. The second ran both tests on one server per size. Times are means and gaps are maxima across both trials.

| Chunk limit | Counter alone | With arrival | Longest text gap with arrival | Index scratch budget | KV positions | KV positions with MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 3.76 s | 14.26 s | 71 ms | 222 MiB | 910,592 | 654,080 |
| 64 | 3.76 s | 12.11 s | 85 ms | 439 MiB | 898,560 | 646,400 |
| **128** | **3.76 s** | **11.22 s** | **133 ms** | **855 MiB** | **875,520** | **631,040** |
| 256 | 3.78 s | 10.83 s | 234 ms | 1,626 MiB | 832,512 | 602,368 |

Each decode round can wait for a whole prefill chunk. The longest gap between visible text deltas was 10–11 ms when counting alone. At 128, the long cold prompt finished prefill 37.5% sooner than at 32. Doubling again to 256 saved another 4.7 seconds but nearly doubled the longest gap between text deltas. That tradeoff favors 128 for a mix of interactive requests and long prefills.

Scratch is the maximum reservation for two index score buffers during resizing. Actual allocations grow with live context. Fixed memory rose from 37.41 to 37.46 GiB at 128. The last column uses separate startup measurements with the MXFP4 draft and three proposals. All configurations keep the [56 GiB budget](../README.md#memory-budget).

### Session references

The [current 2,048-token reference](../benchmarks/sessions-tiled-2048.json) uses three target-only trials from `make bench BENCH_ARGS="--batch 2048 --record --repeat 3"`.
All 17 requests matched across the three trials.
The [128-token](../benchmarks/sessions-tiled-128.json) and [32-token](../benchmarks/sessions-tiled-32.json) references each use one target-only trial.
Select them with `make bench BENCH_ARGS="--batch 128"` or `make bench BENCH_ARGS="--batch 32"`.
Other chunk sizes use the 2,048-token trace by default. Use `--record` to measure a different trace.

Packed Q4_K projections now round operands to FP16 and accumulate in FP32.
Tiled attention, index scoring and recurrent updates also change the order of FP32 sums.
These changes affected greedy generation in four sessions, so the tiled engine has separate references.
Each reference starts at 100. Compare scores only within a reference.
The [timing comparison](metal-comparison.md#tiled-prefill-on-the-m5-max) uses the matching long session and the unchanged quick benchmark.

#### Historical references

The [2,048-token reference](../benchmarks/sessions-2048.json) comes from `make bench BENCH_ARGS="--batch 2048 --record --repeat 3"`. All 17 requests matched across three target-only trials. The conversation and long-session traces also matched the 128-token reference. Coding, subagent and background responses passed their content checks with different output lengths.

| Matched workload | 128 tokens | 2,048 tokens | Time saved |
| --- | ---: | ---: | ---: |
| Cold prefill, 44,450 tokens | 48.70 s | 38.70 s | 20.5% |
| All three long-session turns | 58.38 s | 46.71 s | 20.0% |

Each time is the median across three trials. Both sizes reused 44,448 and 51,424 tokens on the follow-ups. A separate `make bench` replay at the new default matched all 17 requests and scored 99.29. Cold prefill took 38.61 seconds and the full long session took 46.57 seconds.

Larger chunks can group more assignments to the same expert, changing which projections use tiled arithmetic. Small rounding differences can change subsequent greedy choices. The 128-token run matched the original quick, conversation and long-session traces. It also changed the output lengths for coding, subagents and background work.

The [128-token reference](../benchmarks/sessions-128.json) uses three target-only trials at the previous default. All 51 requests matched across trials. Median cold prefill took 48.70 seconds. The full long session took 58.38 seconds. A separate replay with three MTP proposals matched all 17 requests and scored 106.60.

We retained these two files and the [original 32-token reference](../benchmarks/sessions.json) for earlier engines.
Use `--baseline` with the corresponding file and chunk size when replaying them.

## Quick measurements

`make bench-quick` runs [four fixed workloads](../tests/bench_quick.py) with the prompt cache disabled. The 512/256 case retains the original benchmark prompt. The 2,048-token case crosses into sparse attention during decoding. The 4,096-token case also uses it during prefill. The last case submits three requests together.

These prompts deliberately reach their token limit. Hidden reasoning counts toward the limit and can consume the entire response. Use this grid to investigate changes to kernels, prefill, decoding and batching.

| Concurrent requests | Input per request | Output per request | Wall time | Prefill tokens/s per request | Decode tokens/s per request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 256 | 4.80 s | 456.1 | 69.3 |
| 1 | 2,048 | 128 | 7.36 s | 442.3 | 46.6 |
| 1 | 4,096 | 128 | 12.28 s | 428.8 | 46.6 |
| 3 | 512 | 128 | 5.93 s | 160.6 | 46.4 |

The earlier 512/256 benchmark used an 8,192-token context on the same hardware. It measured 457 prefill and 69.6 decode tokens/s without MTP. With the MXFP4 draft it measured 454 prefill and 82.8 decode tokens/s.

## Multi-token prediction

Run the [MTP comparison](../tests/bench_mtp.py) with both weight files available.

```sh
python3 tests/bench_mtp.py build/dotori "$MODEL" --mtp "$MTP" --repeat 3
```

We ran three trials on the 64 GB M5 Max using IQ3_S and the adjacent MXFP4 draft. Each combination started a fresh server with three slots, 32-token chunks and no prompt cache. Launch order rotated across trials. Greedy outputs, including reasoning and token counts, matched across all depths.

The writing task requests a contributor guide with 512 input tokens and a 256-token output limit. Sampled requests use the server defaults. Python asks for a `lower_bound` function and five assertions. It stopped naturally after 519 tokens, including 321 reasoning tokens. Arithmetic repeats the warm-up question and stops after 24 tokens. Python and arithmetic use greedy decoding.

Wall time includes prefill. Times and rates are medians. Counts sum all trials.

The target computes all rows, but a mismatch ends comparison before later proposals are tested. Acceptance length is the mean number of committed tokens per verification, including the target's extra token when present. It excludes ordinary steps and the first token from prefill. An accepted end token can finish a round without the extra token.

| Workload | Depth | Wall time | Decode tokens/s | Accepted / tested | Proposed | Tokens / verification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sampled writing | Off | 3.07 s | 102.3 | — | 0 | — |
| Sampled writing | 1 | 2.61 s | 126.1 | 296 / 468 | 468 | 1.63 |
| Sampled writing | 2 | 2.62 s | 125.0 | 376 / 631 | 772 | 1.97 |
| Sampled writing | 3 | 2.77 s | 116.7 | 416 / 701 | 1,041 | 2.20 |
| Greedy writing | Off | 3.06 s | 102.5 | — | 0 | — |
| Greedy writing | 1 | 2.64 s | 124.0 | 282 / 480 | 480 | 1.59 |
| Greedy writing | 2 | 2.76 s | 117.0 | 354 / 645 | 813 | 1.87 |
| Greedy writing | 3 | 2.86 s | 111.7 | 390 / 705 | 1,107 | 2.05 |
| Python | Off | 5.13 s | 103.2 | — | 0 | — |
| Python | 1 | 3.60 s | 148.4 | 738 / 819 | 819 | 1.90 |
| Python | 2 | 3.23 s | 165.9 | 966 / 1,104 | 1,176 | 2.64 |
| Python | 3 | 3.07 s | 174.7 | 1,074 / 1,248 | 1,449 | 3.22 |
| Arithmetic | Off | 0.28 s | 104.0 | — | 0 | — |
| Arithmetic | 1 | 0.22 s | 151.6 | 36 / 36 | 36 | 1.92 |
| Arithmetic | 2 | 0.21 s | 162.0 | 45 / 51 | 54 | 2.56 |
| Arithmetic | 3 | 0.21 s | 158.3 | 48 / 60 | 72 | 2.88 |

The default of three proposals follows [Mistral's recommendation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/README.md#serving-notes) and was fastest on the Python function. One proposal led on greedy writing and narrowly beat two on sampled writing. Earlier three-trial medians for sampled writing were 93.0 tokens/s with one proposal and 77.0 with three. Greedy medians were 89.8 and 75.7 tokens/s respectively.

### Why acceptance and speedup differ

A round includes drafting and checking the proposals. To estimate speedup, multiply acceptance length by the time for one ordinary step, then divide by the entire round time.

For the greedy writing prompt, we estimate 3.31 GB of active weights per target step, including 696 MB of routed experts. A full draft step used another 976 MB, including its 856 MB Q8_0 output matrix. We counted tensor bytes and active experts. Actual memory traffic depends on caching and expert overlap.

Before optimization, the draft output projection alone took about 1.5 ms per proposal. The four-row target pass took 21.35 ms, including about 5.94 ms for routed projections. One-row routed projections took 1.62 ms. Extra rows can activate different experts even when dense projections reuse weights.

The [draft shortlist](../README.md#multi-token-prediction) reduces output weights scored per proposal to 104 MB. The target still scores all 262,144 tokens. Dotori keeps the draft chain on the GPU, fuses mixer projections across verification rows and scores multiple attention queries in parallel.

We profiled greedy writing separately with one slot. Times below are medians of Metal command durations, including encoding and waiting, summed within each round. We excluded the first six rounds, the last round and rounds with per-kernel timestamps. Kernel estimates above used separate samples from the same run.

| Round | Before | Optimized |
| --- | ---: | ---: |
| Ordinary target step | 9.67 ms | 9.69 ms |
| One proposal plus verification | 17.76 ms | 12.81 ms |
| Three proposals plus verification | 27.83 ms | 18.45 ms |

The three draft output projections together took about 0.52 ms after optimization. Routed projections across the whole round still took about 6.1 ms. With 2.05 committed tokens per round, the measured costs predict about 1.08× speedup on greedy writing. The uninstrumented benchmark measured 1.09×.

For comparison, [vLLM on DGX Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark/blob/main/results/concurrency/README.md) reported 2.42 tokens per verification on 30 greedy prompts at concurrency one. The [ONNX Runtime GenAI MTP-3 comparison](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2#acceptance-on-standard-datasets) reported 2.430 sampled and 2.585 greedy across 2,430 calls. Both used three proposals. Prompts, sampling and hardware differ from Dotori's tests.

### Concurrent requests and memory

These groups submit three writing requests together. Wall time covers the whole group, and output rates include prefill. Once requests share a decode step, they finish on the target alone. Only three verification passes ran across all concurrent trials.

| Depth | Sampled wall | Sampled output tokens/s | Greedy wall | Greedy output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Off | 6.17 s | 124.5 | 6.11 s | 125.6 |
| 1 | 6.23 s | 123.3 | 6.15 s | 124.9 |
| 2 | 6.24 s | 123.1 | 6.18 s | 124.3 |
| 3 | 6.25 s | 122.8 | 6.15 s | 124.8 |

The [engine budget](../README.md#memory-budget) counts mapped weights and Metal allocations. These prompts fit in a single KV segment, using 80 MiB without MTP and 90 MiB with MTP. At the default depth of three, fixed allocations rose from 37.41 to 40.80 GiB. Raw KV capacity fell from 910,592 to 654,080 tokens. Use `--no-mtp` when capacity matters more than single-request latency.

### Session replay at one and three draft tokens

We ran the session suite once each with MTP off, one proposal and three proposals. The first two runs preceded the change to the three-token default. All 51 requests matched the reference. Small differences can reflect run-to-run variation. Percentage changes use unrounded measurements.

Serial throughput covers 866 decode tokens across ten conversation, coding and long-session requests. One proposal committed those tokens in 502 verification rounds, averaging 1.73 per round. With three proposals, the target accepted 523 of 760 tested proposals and committed 866 tokens in 351 rounds, averaging 2.47 per round. All three runs reused 51,424 tokens on the final long-session turn.

| Metric | Off | One proposal | Three proposals | Three vs off |
| --- | ---: | ---: | ---: | ---: |
| Serial decode tokens/s | 97.51 | 127.53 | 127.30 | +30.6% |
| Serial decode time | 8.88 s | 6.79 s | 6.80 s | -23.4% |
| Conversation | 5.66 s | 4.79 s | 4.75 s | -16.1% |
| Coding | 19.43 s | 18.77 s | 18.76 s | -3.4% |
| Long session | 92.94 s | 93.53 s | 93.11 s | +0.2% |
| Cold prefill of 44,450 tokens | 78.39 s | 79.13 s | 78.84 s | +0.6% |
| Final turn at 51,468 tokens | 0.59 s | 0.45 s | 0.43 s | -27.3% |
| Subagents | 5.72 s | 5.66 s | 5.52 s | -3.5% |
| Background | 12.37 s | 11.38 s | 11.81 s | -4.5% |
| Foreground request during review | 0.52 s | 0.52 s | 0.53 s | +2.0% |
| Weighted session score | 188.17 | 198.67 | 199.17 | +5.8% |

## Session score

`make bench` uses [five synthetic sessions](../tests/bench_sessions.py) and the native streaming Responses API. These fixtures contain no private session data. Python provides deterministic tool results. The two worker prompts and the parent are real model requests.

| Workload | Weight | Median wall time | Cache reuse | What happens |
| --- | ---: | ---: | ---: | --- |
| Conversation | 20% | 9.97 s | 63.6% | Update a trip itinerary, write a checklist, then recall the new meeting time. |
| Coding | 35% | 36.56 s | 69.6% | Request two source files sequentially, diagnose a bug, then write a regression test. |
| Long session | 20% | 187.50 s | 60.3% | Read two CI log excerpts, then recall both failures in a 51,468-token history. |
| Subagents | 15% | 10.42 s | 49.7% | Launch two workers, generate a parent wait call concurrently, then combine both answers. |
| Background | 10% | 24.26 s | 0% | Start a short interactive request as the first text of a background review becomes visible. |

Each trial issued 17 requests with 191,400 cumulative input tokens and 1,737 generated tokens. The median foreground request during the background review took 0.69 seconds. All three trials reached three-way decoding during the subagent scenario.

The longest prompt is 51,468 tokens. The final turn adds only 18 tokens. The previous prompt exceeded the original 1 GiB shared checkpoint budget. This case checks long-prefix reuse in the [shared page pool](../README.md#prompt-cache). It leaves full-window stress testing for a separate run.

The weights are initial priorities for a personal assistant. Each trial keeps the cache enabled throughout the five scenarios. The first request in each starts with a distinct prompt. Follow-up turns replay visible messages, calls and results. Each response must finish naturally within a 2,048-token ceiling. The benchmark checks expected results and tool arguments.

For comparison with the original baseline, the benchmark omits reasoning items from histories and fingerprints. It still counts generated reasoning tokens. The real-model tests separately verify [reasoning replay](../README.md#reasoning-across-turns).

A recording stores token lengths and a fingerprint for each group. The fingerprint covers the requests, normalized output items, launch pattern and reasoning token counts. Subsequent trials regenerate answers greedily and must match these records. Only volatile response item and call IDs are normalized. The cache hit count can change with engine improvements. Early stops, changed replies, missing tool calls and missing decode overlap invalidate the comparison.

A group takes the time from the first request starting to the last response finishing. Sequential groups add together. This measures elapsed time on the critical path and excludes user delays, external tool time and Python fixture construction. For background work, also check the foreground request latency separately.

For each scenario, divide its reference median wall time by its candidate median. The score is 100 times the weighted geometric mean of these ratios. A score of 110 represents a 1.10× weighted speedup. Check individual times and answer correctness alongside the score. A small difference from 100 can reflect thermal or scheduling variation.

### Reusing oversized checkpoints

Three more trials on the same M5 Max used [in-place KV reuse](../README.md#prompt-cache) with speculative decoding disabled. All 51 requests matched the reference outputs and token counts. The original reference remains the basis for scoring.

| Metric | Reference | With reuse |
| --- | ---: | ---: |
| Final turn cached tokens | 44,448 | 51,424 |
| Final turn tokens to prefill | 7,020 | 44 |
| Final turn prefill | 23.04 s | 0.19 s |
| Final turn wall time | 23.98 s | 1.13 s |
| Long session wall time | 187.50 s | 164.59 s |
| Weighted session score | 100.00 | 102.64 |

The final turn was 21.2× faster. The initial 44,450-token read still took about 139 seconds, so the whole session took 12.2% less time. In this workload the idle slot kept 66,816 KV positions plus a recurrent snapshot and token IDs, about 1.30 GiB beyond the shared cache.

### Reusing the tool catalog during compaction

We replayed a single reconstructed Codex summary request on the M5 Max using IQ3_S, 32-token prefill batches, greedy decoding and no MTP. The request omitted tools. Before [catalog restoration](sessions.md#context-and-compaction), the summary shared just 261 initial tokens with the preceding request.

To recreate the checkpoint, we replayed the 234,509-token preceding prompt with a one-token output limit. This setup took 486.2 seconds. The timings below cover only the subsequent summary request. During a live session, the previous turn already creates that checkpoint.

| Metric | Without restoration | With restoration |
| --- | ---: | ---: |
| Prompt tokens | 239,417 | 243,655 |
| Cached tokens | 0 | 234,496 |
| Tokens to prefill | 239,417 | 9,159 |
| Prefill | 499.83 s | 23.35 s |
| Output tokens including reasoning | 17,000 | 15,657 |
| Generation | 293.69 s | 271.26 s |
| Total wall time | 793.53 s | 294.62 s |

The restored catalog accounted for 4,238 input tokens. Prefill ran 21.4× faster, saving 476.48 seconds. The full request ran 2.69× faster. Both runs produced a text handoff without tool calls. The different prompts also changed the generated content and length. Decode throughput stayed near 58 tokens per second.

For a reproducible isolation check, `make test-model` interleaves three sessions with matching history, tool names and cache hints. Their different catalog lengths identify the recovered definitions. Separate live checks used equal-length catalogs with distinct code words in the descriptions. All three concurrent summaries returned the word for their own thread.

### Cold prefill

The first long-session turn reads 44,450 uncached tokens and generates 28 tokens. A fresh run of the previous build took 139.20 seconds. The server spent 138.57 seconds on prefill and 0.63 seconds on decoding. The weights were already warm.

Separate profiles measured 137.23 GPU seconds before optimization and 87.85 seconds afterward across the 1,389 full 32-token chunks. Metal timestamps sampled 36 chunks spread across the prompt. Each serial dispatch and each concurrent group of dense projections had its own timed encoder. The profiler divided overlapping intervals equally among active encoders. Instrumentation changes scheduling, so the shares below are estimates.

| Share of sampled GPU time | Before | After |
| --- | ---: | ---: |
| Routed expert projections | 48.8% | 47.7% |
| Dense projections | 32.0% | 30.2% |
| Multi-query attention | 13.1% | 12.1% |
| Index scoring and key selection | 2.3% | 3.7% |
| Remaining work and gaps | 3.7% | 6.4% |

The [projection kernels](../kernels/linear.metal) now specialize weight unpacking by format and reuse each dense tile across up to 32 tokens. Single-assignment quantized experts can reuse activation loads across four output rows. Independent projections run concurrently, and [attention](../kernels/nano.metal) shares key and value loads across pairs of query heads.

The following medians cover three uninstrumented trials per build with oversized checkpoint reuse enabled. Both used the same M5 Max, IQ3_S weights, 32-token chunks and three slots with MTP disabled. The optimized build ran `make bench BENCH_ARGS="--repeat 3"`. All 51 requests matched the reference outputs, tool arguments and token counts.

| Metric | Before | After |
| --- | ---: | ---: |
| Cold turn prefill | 138.86 s | 88.88 s |
| Cold turn prefill tokens/s | 320.1 | 500.1 |
| Cold turn wall time | 139.49 s | 89.39 s |
| Final turn wall time | 1.13 s | 0.90 s |
| Whole long session | 164.59 s | 106.06 s |
| Conversation | 10.00 s | 7.82 s |
| Coding | 36.49 s | 24.60 s |
| Subagents | 10.42 s | 6.92 s |
| Background | 24.26 s | 18.01 s |
| Weighted session score | 102.64 | 148.04 |

Cold turns took 89.29, 89.39 and 89.74 seconds. The median fell by 50.1 seconds (35.9%). Every final turn still reused 51,424 tokens. The score uses the original reference of 100 from before oversized checkpoint reuse.

### Routed expert projections

A fresh profile of the 44,450-token prompt sampled 36 full chunks across 28 routed layers. Each layer selected ten experts for each of 32 tokens. All 322,560 selections were identical across the two builds.

The table shows average GPU time per sampled chunk, summed across layers. As in the cold prefill profile, overlapping intervals are divided equally among active encoders. Two projections accounted for 69.3% of the original routed time.

| Projection | Share of routed time before | Before | After |
| --- | ---: | ---: | ---: |
| IQ3_S up | 36.9% | 11.20 ms | 9.41 ms |
| IQ3_XXS down | 32.4% | 9.83 ms | 7.99 ms |
| IQ2_S down | 11.2% | 3.39 ms | 2.69 ms |
| IQ3_XXS up | 10.1% | 3.07 ms | 2.60 ms |
| IQ3_S down | 7.7% | 2.32 ms | 1.90 ms |
| IQ2_XXS up | 1.7% | 0.51 ms | 0.43 ms |
| **All routed projections** | **100%** | **30.33 ms** | **25.02 ms** |

An average layer used 115 of 512 routed experts per chunk. About 53 received a single assignment. For each projection, we fitted dispatch duration to the counts of singletons and tiles belonging to experts with multiple assignments. The fit attributed about 76% of the original routed time to experts with multiple assignments. Both paths run in one kernel, so this split is approximate.

The [routed projection kernel](../kernels/linear.metal) stages two 32-column panels in the existing 6 KiB of threadgroup memory. This halves synchronization inside the accumulation loop and preserves the order of the products. Singletons and short prompt chunks can reuse a vector load across eight output rows. Routed projections took 17.5% less GPU time and their share of sampled time fell from 48.0% to 43.3%.

These are three-trial medians from `make bench BENCH_ARGS="--repeat 3"`, using the preceding cold prefill results as the comparison. Both builds used the same M5 Max, IQ3_S model, 32-token chunks and three slots with MTP disabled. The benchmark ran without the profiler and retained the original scoring reference.

| Metric | Before | After |
| --- | ---: | ---: |
| Cold turn prefill | 88.88 s | 82.04 s |
| Cold turn prefill tokens/s | 500.1 | 541.8 |
| Cold turn wall time | 89.39 s | 82.55 s |
| Whole long session | 106.06 s | 98.04 s |
| Conversation | 7.82 s | 7.54 s |
| Coding | 24.60 s | 22.87 s |
| Subagents | 6.92 s | 6.32 s |
| Background | 18.01 s | 17.49 s |
| Weighted session score | 148.04 | 158.04 |

The three cold turns took 82.02, 82.55 and 82.65 seconds. The median fell by 7.7%. All 51 requests matched the reference outputs, tool arguments and token counts. Each trial reused 51,424 tokens on the final long-session turn and reached three simultaneous decodes during the subagent workload.

A separate check replayed one sampled chunk's routing decisions with randomized inputs and all 56 routed matrices from the model. The original and optimized kernels produced bit-identical outputs on this check.

### Dense projections

On the preceding build, dense projections took 19.22 ms per sampled chunk, or 33.2% of GPU time. Recurrent layers accounted for 8.70 ms, including 7.15 ms for their input projections. The dense projections inside mixture-of-experts layers accounted for another 6.30 ms.

The [dense kernel](../kernels/linear.metal) writes complete 32×32 tiles directly to the output. When the input width is divisible by 64, the half-precision path stages two panels between barriers. Q4_K retains single-precision arithmetic and stages one panel in the same 8 KiB. Partial tiles keep the original bounds checks. Replaying 428 dense matrices with 32 randomized inputs produced bit-identical outputs across both builds.

The [prefill schedule](../src/nano.cpp) runs each shared expert's down projection alongside the routed down projection. Attention also runs its query projection alongside keys and values. An experiment rotated eight schedules across neighboring chunks of the same prompt. Overlapping the down projections saved about 1.1 ms per chunk. Overlapping the up projections cost about 0.4 ms per chunk. Staging four or eight panels in the routed kernel also slowed the two most expensive projections in isolation.

The table uses the same 36 sampled chunks of the 44,450-token prompt. The expert row combines router, latent, shared and routed projections because the two down projections now share a timed encoder. All 322,560 sampled expert choices matched.

| Average GPU time per 32-token chunk | Before | After |
| --- | ---: | ---: |
| Recurrent projections | 8.70 ms | 7.65 ms |
| Attention and indexer projections | 2.54 ms | 1.88 ms |
| Dense feed-forward layers | 1.67 ms | 1.39 ms |
| Mixture-of-experts projections | 31.32 ms | 29.40 ms |
| **All projections** | **44.24 ms** | **40.32 ms** |

Combined projection time fell by 8.9%. GPU time across all 1,389 full chunks fell from 80.68 to 75.86 seconds. Separate runs of `make bench BENCH_ARGS="--repeat 3"` measured the following medians without profiling. Both builds used the same M5 Max, IQ3_S weights, three slots and 32-token chunks with MTP disabled.

| Metric | Before | After |
| --- | ---: | ---: |
| Cold turn prefill | 82.04 s | 76.76 s |
| Cold turn prefill tokens/s | 541.8 | 579.1 |
| Cold turn decode tokens/s | 53.5 | 53.7 |
| Cold turn wall time | 82.55 s | 77.27 s |
| Whole long session | 98.04 s | 91.87 s |
| Conversation | 7.54 s | 7.43 s |
| Coding | 22.87 s | 21.78 s |
| Subagents | 6.32 s | 5.96 s |
| Background | 17.49 s | 17.15 s |
| Weighted session score | 158.04 | 165.06 |

The three cold turns took 77.35, 77.27 and 77.16 seconds. Prefill accounted for nearly the entire 5.28-second median saving. All 51 requests matched the original reference outputs, tool arguments and token counts. Each trial reused 51,424 tokens on the final long-session turn and reached three simultaneous decodes in the subagent scenario.

### Specializing routed projections

The [routed IQ kernel](../kernels/linear.metal) now specializes the 768×4096 up projection and the 4096×768 down projection for ten routes. This gives Metal constant strides and loop bounds. Unrolling two consecutive iterations keeps the same 6 KiB of scratch space and accumulation order. Separate dispatches for singletons and smaller matrix tiles were slower.

We replayed all 56 routed matrices using expert assignments from three positions in the long prompt. We measured each sample four times, using the new kernel for the middle two measurements. Each measurement used the median of 12 repetitions after three warmups. Mean GPU time per 32-token chunk fell from 25.31 to 24.49 ms (3.3%). A separate replay with randomized inputs and one routing sample produced bit-identical results for all 56 matrices.

We also alternated kernels in the same order across consecutive chunks of the 44,450-token prompt. After the first 64 chunks, 331 complete groups of four remained. The new kernel won 289 groups. Mean GPU time for a full chunk, including all other layers, fell by 0.72 ms (1.3%).

For two or three tokens, [routed vector products](../include/dotori/linear.hpp) now reuse each input load across eight output rows when the row count permits. On the same 56 matrices, three-token GPU time fell from 4.89 to 4.66 ms. One-token dispatch is unchanged.

These medians come from three uninstrumented trials per build with the same M5 Max, IQ3_S weights, 32-token chunks, three slots and MTP disabled. The command was `make bench BENCH_ARGS="--repeat 3"`.

| Metric | Before | After |
| --- | ---: | ---: |
| Cold turn prefill | 76.76 s | 76.01 s |
| Cold turn prefill tokens/s | 579.1 | 584.8 |
| Cold turn decode tokens/s | 53.7 | 53.6 |
| Cold turn wall time | 77.27 s | 76.51 s |
| Whole long session | 91.87 s | 91.08 s |
| Conversation | 7.43 s | 7.42 s |
| Coding | 21.78 s | 21.64 s |
| Subagents | 5.96 s | 5.91 s |
| Background | 17.15 s | 17.10 s |
| Weighted session score | 165.06 | 166.05 |

The cold turns took 76.46, 76.51 and 76.53 seconds. The median fell by 1.0%, while the weighted score rose by 0.6%. Small differences in individual scenarios may reflect run-to-run variation. All 51 requests matched the reference outputs, tool arguments and token counts. All trials reached three simultaneous decodes and reused 51,424 tokens on the final long-session turn.

### Single-request decode

For a 4,096-token prompt, dense projections and multi-query attention accounted for 36.6% and 35.5% of sampled GPU time respectively. The previous attention kernel launched just 16 threadgroups per layer for one query. Each group scored up to 2,048 keys for one head.

The new [attention kernels](../kernels/nano.metal) distribute keys across up to 256 threadgroups. Each SIMD group scores one key against all 16 heads. A second kernel stages sparse offsets, applies softmax and sums values in the original order. All layers reuse one 128 KiB score buffer. Sparse key selection now stops once the cutoff is unique and scans eight positions per thread. This preserves the order of selected keys, including ties.

We collected Metal timestamps every eighth decode step, giving 16 samples over 127 steps at 4,096 input tokens. Each sample used separate encoders for serial operations and one encoder per concurrent group. These averages include profiling overhead. The attention row excludes the indexer and projections.

| Mean GPU time per decoded token | Before | After |
| --- | ---: | ---: |
| Dense projections excluding vocabulary | 5.80 ms | 5.61 ms |
| Multi-query attention | 5.63 ms | 0.40 ms |
| Routed projections | 1.80 ms | 1.83 ms |
| Vocabulary projection | 0.88 ms | 0.88 ms |
| Sparse key selection | 0.14 ms | 0.13 ms |
| **Total sampled time including gaps** | **15.86 ms** | **11.17 ms** |

At 16,384 input tokens, sparse key selection fell from 0.45 to 0.35 ms per decoded token. Each of the four profiled workloads matched its original output trace.

A separate experiment rotated 32 projection schedules across 13 blocks of 32 decode steps. Running the six DeltaProduct input projections concurrently saved a median 0.45 ms per step, including host overhead. Overlapping expert up or down projections cost 0.41 or 0.26 ms respectively. The [single-token path](../src/nano.cpp) only overlaps the DeltaProduct projections.

Both suites report medians from three uninstrumented trials per build. We used the same M5 Max, IQ3_S weights, three slots and 32-token chunks with MTP disabled. `make bench-quick` reports decode rates per request and wall time for the entire workload, including prefill.

| Requests × input → output | Before (tokens/s) | After (tokens/s) | Decode change | Wall time before | Wall time after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 512 → 256 | 77.2 | 93.0 | +20.4% | 3.87 s | 3.31 s |
| 1 × 2,048 → 128 | 57.9 | 89.4 | +54.3% | 4.56 s | 3.79 s |
| 1 × 4,096 → 128 | 57.8 | 87.8 | +52.0% | 7.15 s | 6.39 s |
| 3 × 512 → 128 | 51.9 | 51.7 | −0.4% | 4.12 s | 4.11 s |

We also ran `make bench BENCH_ARGS="--repeat 3"`. The conversation, coding and long-session workloads contain ten serial requests. We divided their 866 decode tokens by their combined decode time in each trial. The first token of each request counts toward prefill. Scenario times include both phases. Percentage changes use unrounded measurements.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Decode tokens/s across ten serial requests | 61.9 | 89.2 | +43.9% |
| Decode time across ten serial requests | 13.98 s | 9.71 s | −30.5% |
| Conversation | 7.42 s | 6.04 s | −18.5% |
| Coding | 21.64 s | 19.36 s | −10.6% |
| Long session | 91.08 s | 89.98 s | −1.2% |
| Cold prefill (44,450 tokens) | 76.01 s | 75.65 s | −0.5% |
| Last turn (51,468 tokens) | 0.88 s | 0.61 s | −29.9% |
| Subagents | 5.91 s | 5.70 s | −3.7% |
| Background | 17.10 s | 12.87 s | −24.7% |
| **Weighted session score** | 166.05 | 186.57 | +12.4% |

Decode throughput on the final long-session turn rose from 52.6 to 80.6 tokens/s. Its cached prefix covered 51,424 tokens in every trial. The initial prefill still took 75.65 seconds, limiting the reduction in total session time. With three concurrent requests, the quick benchmark changed by less than 1%. The subagent scenario finished 3.7% sooner, though its median per-request decode rate fell from 47.2 to 45.8 tokens/s.

All 51 requests matched the reference outputs, tool arguments and token counts. Every trial reached three simultaneous decodes. Dense projections now account for about half the sampled GPU time at 4,096 input tokens.

### Dense projections during decode

A single target token at 4,096 input tokens uses 429 dense matrices, including the vocabulary projection. The original weights total 2.72 GB. We tested input widths, weight formats, row counts per SIMD group and loop unrolling against these matrices.

The new [single-token kernels](../kernels/linear.metal) use fixed input widths. Each SIMD group computes two packed rows or one Q8, FP16, BF16 or FP32 row. The kernels issue independent loads across adjacent blocks while retaining the original accumulation order. The vocabulary projection keeps its four-row kernel.

The [model graph](../src/nano.cpp) combines each layer's independent input projections into one dispatch. In routed layers, the router and latent projection already have their input before the mixer runs. Both join that dispatch. The shared expert waits for the updated residual stream. A separate experiment rotated schedules across 13 blocks of 32 decode steps. Grouping the recurrent inputs saved a median 0.21 ms per token, including host overhead.

In this IQ3_S model the low 16 bits of every FP32 router weight were zero across all 28 routed layers. At startup Dotori checks each router matrix. It makes a BF16 copy only when the original FP32 values can be recovered exactly. This adds 84 MiB of storage and removes 84 MiB of weight reads per single-token step. It saved a median 0.16 ms per token in the scheduling experiment. Multi-token projections use the original weights.

We replayed all 429 matrices with randomized inputs. All 1,403,936 outputs matched bit for bit. The isolated replay ran independent projections without the model's intervening operations. We repeated four runs 24 times, using the new path for the middle pair. Median GPU time rose from 5.61 to 5.66 ms. Median wall time fell from 6.03 to 5.98 ms.

The full graph showed a larger improvement. With 4,096 input tokens, we profiled every eighth decode step as in the preceding section. The first row averages 16 sampled steps. The remaining rows use medians from steps without per-encoder timestamps.

| Time per decode step | Before | After |
| --- | ---: | ---: |
| Dense projections excluding vocabulary | 5.61 ms | 5.06 ms |
| All GPU work | 10.59 ms | 9.77 ms |
| Host command encoding | 0.41 ms | 0.28 ms |
| Whole forward pass | 11.14 ms | 10.25 ms |

Both suites used three uninstrumented trials per build on the same M5 Max with IQ3_S weights, 32-token chunks, three slots and MTP disabled. The baseline includes the preceding single-request attention improvements.

| Quick suite | Decode tokens/s before | Decode tokens/s after | Change | Wall time before | Wall time after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 → 256 | 93.0 | 103.1 | +10.9% | 3.31 s | 3.04 s |
| 2,048 → 128 | 89.4 | 97.9 | +9.5% | 3.79 s | 3.66 s |
| 4,096 → 128 | 87.8 | 97.6 | +11.1% | 6.39 s | 6.24 s |
| 3 × 512 → 128 | 51.7 | 51.9 | +0.4% | 4.11 s | 4.07 s |

For `make bench BENCH_ARGS="--repeat 3"`, we used the same ten serial requests and 866 decode tokens as in the preceding section.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Decode tokens/s across ten serial requests | 89.2 | 97.6 | +9.4% |
| Decode time across ten serial requests | 9.71 s | 8.87 s | −8.6% |
| Conversation | 6.04 s | 5.64 s | −6.6% |
| Coding | 19.36 s | 19.03 s | −1.7% |
| Long session | 89.98 s | 90.06 s | +0.1% |
| Cold prefill (44,450 tokens) | 75.65 s | 75.77 s | +0.2% |
| Last turn (51,468 tokens) | 0.61 s | 0.58 s | −5.8% |
| Subagents | 5.70 s | 5.65 s | −0.8% |
| Background | 12.87 s | 12.21 s | −5.2% |
| **Weighted session score** | 186.57 | 191.49 | +2.6% |

The last long-session turn reused 51,424 tokens in each trial. Decode throughput on that turn rose from 80.6 to 87.1 tokens/s. Prefill still dominated the long session, whose total time rose by 0.1%. All 51 requests matched the reference outputs, tool arguments and token counts. Every trial reached three simultaneous decodes.

### Alternating long sessions with paged KV

The regular benchmark exercises one long history. To check retention across unrelated turns, we alternated two 51,468-token prompts on one fresh server. Each exceeded the former 1 GiB checkpoint budget. We used IQ3_S, three slots, 32-token chunks and greedy decoding without MTP on the M5 Max.

Both prompts used the [secret-word fixture](../tests/model_test.py) with 51,434 repetitions of a single padding token. We sent MAPLE with red padding and BIRCH with blue padding, then repeated both in the same order. Finally, we shortened the MAPLE padding to 50,000 repetitions. Each turn allowed 128 output tokens.

| Turn | Input | Reused | Prefilled | Wall time |
| --- | ---: | ---: | ---: | ---: |
| MAPLE | 51,468 | 0 | 51,468 | 78.65 s |
| BIRCH | 51,468 | 0 | 51,468 | 69.39 s |
| MAPLE replay | 51,468 | 51,456 | 12 | 0.50 s |
| BIRCH replay | 51,468 | 51,456 | 12 | 0.43 s |
| MAPLE edit | 50,034 | 49,152 | 882 | 1.64 s |

Both replays matched their original replies and output lengths. The edit reused an intermediate checkpoint. These timings come from one run and compare cold requests with replays on the same build.

## Reading results

Each invocation saves a timestamped directory under `build/bench/`. It contains a summary, per-trial JSON and the server logs. Save runs you want to keep before `make clean`.

- The wall time column is the median trial duration for that scenario. Cache reuse is the fraction of all input tokens restored from checkpoints.
- Prefill and decode rates are medians of per-request server rates in tokens per second. They include time waiting for peers. The first generated token belongs to prefill.
- The first visible text and first executable tool timings use the first nonempty text delta and completed function item respectively. Stream progress events count toward neither.
- Request p50 and p95 pool all timed HTTP calls. The p95 uses the nearest rank. With few samples it can equal the maximum.
- Client requests appear in submission order and engine records in completion order. The benchmark reconciles token counts for the group without assuming matching order.
- Peak child RSS is the operating system's process memory metric. Metal allocations and memory-mapped weights can make device memory usage differ substantially.

## Comparing a change

The default references are [quick.json](../benchmarks/quick.json) and [sessions-tiled-2048.json](../benchmarks/sessions-tiled-2048.json). See [session references](#session-references) for the 32-token and 128-token comparisons. The benchmark writes new results under `build/` and leaves the references intact.

```sh
# Measure a fresh reference, for example before changing a kernel.
make bench BENCH_ARGS="--record --repeat 3"
# On the candidate build, supply the path printed by the previous command.
make bench BENCH_ARGS="--baseline build/bench/sessions-TIMESTAMP/summary.json --repeat 3"
```

For small differences, alternate builds on the same machine and compare several runs. Match the model, hardware and power settings. The harness checks the model filename and size. Use the verified weights from the [download script](../tools/download.sh). Check the model tests and live [Codex probe](sessions.md#repeat-with-the-cli) separately before accepting a change.
