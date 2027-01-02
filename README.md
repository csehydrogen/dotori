# dotori · 도토리

Dotori is a local, text-only inference server for Mistral 5 Nano Preview (NemoChonk 95B-A7B) on Apple Silicon. It reads packed GGUF tensors directly and runs the model on Metal. It serves OpenAI-compatible subsets of Chat Completions and Responses on loopback.

**Experimental.** The supported checkpoint is ISTA-DASLab GSQ-RCO IQ3_S. The main model and optional prediction head are separate downloads. The engine has its own inference graph, scheduler, tokenizer and GPU kernels. It has no llama.cpp, MLX, PyTorch or Python runtime dependency.

See [Clients and sessions](docs/sessions.md) for the phone and laptop design, desktop provider setup and direct Codex tests.

## Build

Use a Mac with Metal 4 and the Apple command line tools. Development targets an M5 Max with 64 GB of unified memory. The C++20 build needs Make, pkg-config and PCRE2. Install dependencies with `brew install pkgconf pcre2`. From the repository root run

```sh
make -j6
make test
```

The first build downloads two checksum-pinned headers, cpp-httplib and nlohmann/json. The Metal driver compiles the shaders at runtime. Run from this directory or pass `--kernels /path/to/dotori/kernels`. The test suite also uses Python 3 for its HTTP client.

If startup reports an incompatible shader ABI, run `make` and use the `kernels` directory from the same checkout as the binary.

## Get the model

Choose a location with at least 44 GB of free storage plus working space. Use a local SSD for faster loading. Review [Mistral's model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and the [quantization notes](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF).

```sh
DIR="$PWD/models"
tools/download.sh --mtp "$DIR"

MODEL="$DIR/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"
MTP="$DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
```

Omit `--mtp` for the 39.97 GB main file alone. Use `--mtp-only` to fetch the 3.53 GB draft file separately. Interrupted transfers can be continued with `--resume`. Wait for the SHA-256 check and final rename before opening a file. Never run two downloaders on the same partial file.

## Run

With the files under `models/`, use `make serve`. Dotori automatically enables [multi-token prediction](#multi-token-prediction) when the adjacent draft is available. Set `PORT=8081` to change the port. For a single prompt or more control, call the binary directly.

```sh
build/dotori run --model "$MODEL" --prompt "안녕 도토리! 한 문장으로 자기소개해 줘."
build/dotori serve --model "$MODEL" --ctx 1048576 --batch 2048 --port 8080
```

In another terminal

```sh
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/models
curl -sS http://127.0.0.1:8080/v1/codex/models
curl -NsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dotori","messages":[{"role":"user","content":"Write a haiku about acorns."}],"stream":true}'
```

Omit the `stream` field for a single JSON response. Text messages support `system`, `user`, and `assistant`. Optional fields include `reasoning_effort` (low, high, max) and `stream_options.include_usage`. Set either `max_tokens` or `max_completion_tokens` to limit output. The API reports reasoning tokens in `usage.completion_tokens_details.reasoning_tokens` and returns [plaintext reasoning](#reasoning-across-turns) separately.

### Sampling

Both API routes and `dotori run` use [Mistral’s recommended settings](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview#usage-guidelines) by default.

| API field | Default | Behavior |
| --- | ---: | --- |
| `temperature` | 1 | Accepts 0–2. Set 0 for greedy decoding, with or without MTP. |
| `top_p` | 1 | Only 1 is supported. This leaves nucleus filtering off. |
| `min_p` | 0.005 | Accepts 0–1. Set 0 to disable this filter. |

At the default settings, the sampler keeps tokens with at least 0.5% of the most likely allowed token’s probability. It applies this filter after temperature scaling. Greedy decoding skips sampling. Use `--temperature` and `--min-p` to override the defaults for `dotori run`. Both benchmark suites explicitly request greedy decoding for reproducibility.

### Token limits

Dotori advertises a 262,144-token default and a 1,048,576-token model maximum. An explicit `--ctx` caps both. The actual generation must fit the [56 GiB engine budget](#memory-budget). Read `kv_positions` in the startup log for the shared physical limit. The prompt includes instructions, tools, messages, replayed reasoning and formatting. Both endpoints accept JSON bodies up to 16 MiB.

The default and maximum output is 262,144 tokens, including reasoning and tool calls. Dotori rejects larger output limits. Generation stops at the requested limit, remaining context or remaining physical KV capacity, whichever comes first. A prompt that leaves no output space fails with `context_length_exceeded`.

At the generation limit, Chat Completions reports `length` and Responses reports `incomplete` with reason `max_output_tokens`. See [Codex context settings](docs/sessions.md#context-and-compaction) for the client-side limits.

### Responses and tools

Use `POST /v1/responses` for stateless text turns with optional function calls. Set `stream` to `true` for named server-sent events. The terminal event is `response.completed`, `response.incomplete` or `response.failed`. The existing Chat Completions route retains its text-only request format and stream framing.

Dotori repeats `response.in_progress` after 15 seconds without a stream event, including while waiting for the GPU or processing a single large chunk. Each stream tracks its own deadline. These events share the response ID and advance the stream sequence number.

```sh
curl -sS http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "dotori",
    "input": "Use get_temperature for Tokyo. Reply with the number only.",
    "tools": [{
      "type": "function", "name": "get_temperature",
      "description": "Current temperature in Celsius.",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    }]
  }'
```

The client owns tool execution. When Dotori returns a `function_call`, check the function name, validate the JSON in `arguments` against your schema, and authorize the operation. For the next request, send the original user message, the returned output items, and a `function_call_output` for each call. Use the original `call_id` and put the result in `output`. See the [two-turn example](tests/model_test.py) for a synthetic tool result.

- `input` accepts text or a list of messages, calls and matching results. Messages support system, developer, user and assistant roles, with strings or text parts. `instructions` supplies a system message.
- `tools` accepts functions and namespaces of functions. `tool_choice` accepts `auto`, `none`, `required` or a named function. `parallel_tool_calls` defaults to true.
- For [client-executed tool search](https://developers.openai.com/api/docs/guides/tools-tool-search/), declare `tool_search` with `execution: "client"`. When Dotori emits a `tool_search_call`, look up its argument object and return a matching `tool_search_output`. Include the call ID and the functions or namespaces that the client authorizes for this request.
- You can replay past tool searches without enabling search on the current request, including during context compaction. Dotori preserves the returned names in history. Only tools declared on the current request remain callable when client search is absent.
- When no tools are available, Dotori excludes the native `[TOOL_CALLS]` and `[ARGS]` tokens from generation. This includes Codex compaction and requests with `tool_choice: "none"`. Ordinary text can still mention tools or quote these markers.
- For a text-only summary, send the same ordered `tools` with `tool_choice: "none"`. The definitions stay in the prompt for prefix reuse, but Dotori authorizes no calls. Omit the definitions if the model should no longer see them.
- For a text-only user follow-up after earlier tool calls, Dotori adds a system reminder to deliver the requested result using the existing conversation.
- Dotori validates declared names and JSON object syntax before emitting any calls from a group. It buffers arguments until generation stops. Truncated calls are discarded. Strict schema enforcement, hosted tools and image inputs are unsupported.
- The model sometimes omits the first `[TOOL_CALLS]` marker. Dotori accepts that form only when the entire text before the native `[ARGS]` token exactly matches an allowed tool name. Typing either marker as ordinary text cannot trigger a call.
- If the model emits an invalid or disallowed call, or omits a required call, Dotori discards the whole group. The response has status `incomplete` and the Dotori-specific reason `invalid_tool_call`. Retrying the same request at temperature zero can repeat the error.
- Codex can include optional cached search by default. Dotori skips `{"type":"web_search","external_web_access":false}` for `auto` and `none`. Live or required search is rejected.
- `max_output_tokens` and [sampling parameters](#sampling) follow the limits above. `reasoning.effort` supports low, high and max. Codex presets none, minimal and medium use low, while xhigh uses max. The server accepts summary preferences and leaves the summary empty.
- Replay history on every turn. Omit `store` or use `false`. Stored responses and `previous_response_id` are unsupported.

### Reasoning across turns

Dotori preserves completed reasoning by default when clients replay the returned history. Only the client holds that history across restarts. Replayed reasoning counts toward input usage and can match a cached prefix.

- **Responses** returns a `reasoning` item with `reasoning_text` content before the assistant message or function calls. Keep it in order, including across tool results. The default `reasoning.context` and `auto` both select `all_turns`. Set `current_turn` to use only reasoning since the last user message.
- **Chat Completions** uses `reasoning_content` on assistant messages. When streaming, copy that delta field into the assembled assistant message. Clients that omit it replay only the answer.

An interrupted Responses stream can leave a completed reasoning item without its assistant message or tool call. Dotori ignores that item when replaying the conversation, so the next turn can proceed.

Reasoning is plaintext. Clients and request logs may retain sensitive content. Dotori tokenizes replayed text as ordinary input, so literal control markers remain text. Earlier encrypted items must be omitted when resuming an old history.

### Prompt cache

`serve` reuses exact token prefixes across both API routes. Keep sending the full history, including tool definitions and results. Each request still has to fit the context window. Use `--no-cache` to disable reuse.

During [Codex compaction](docs/sessions.md#context-and-compaction), Dotori can restore omitted definitions from a matching checkpoint. This preserves the prompt prefix while keeping the summary text-only. Restored tokens count toward input usage. Ordinary requests without tools never inherit a catalog.

Dotori saves the recurrent state and convolution history before the final prompt chunk. With caching enabled, Dotori can shorten a chunk to leave at most 32 tokens for the final step. This keeps short tool catalogs and partial pages reusable even with a larger prefill limit. A matching request restores the longest available checkpoint and processes the remaining tokens for fresh logits. Speculative decoding matches one extra input token already consumed by the draft.

Long prefills add checkpoints at chunk boundaries that cross a multiple of 16,384 tokens and at useful branch points shared with waiting requests. Chunks wider than that interval can cross several boundaries before saving a checkpoint. Dotori can also save the final target state after at least 256 committed decode positions. Repeating the same continuation refreshes its existing checkpoint. Before saving a speculative continuation, Dotori updates draft KV using the verified target states. A shared decode produces a target-only continuation.

All sessions share one pool of FP32 attention pages. A checkpoint references those pages and stores its token IDs and about 30 MiB of recurrent state in additional pool pages. Appending to a shared partial page copies that page first. A complete page stays shared across matching live requests and checkpoints.

When space runs out, Dotori removes the least recently used checkpoints. Active requests keep their pages. Checkpoints are optional and disappear on restart. With `--no-cache`, live generations still use the pool and release their pages on completion.

Responses reports reused tokens in `usage.input_tokens_details.cached_tokens`. Chat Completions includes `usage.prompt_tokens_details.cached_tokens` on hits. Input and total counts include cached tokens. The server logs `cached` per request and computes `prefill_tps` from newly processed tokens.

### Multi-token prediction

Both `run` and `serve` look for `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` beside the supplied main model path. With no adjacent draft, the main model runs alone. Dotori checks the draft's metadata, required tensors and memory budget before serving requests. If the discovered draft fails to load, Dotori warns and starts again with the main model alone. Use `--mtp FILE` to require a specific draft and fail startup on errors. The Metal startup line reports the selected file and depth, or `MTP off`.

- Use `--no-mtp` or `make serve MTP=off` to maximize [KV capacity](#memory-budget) for long sessions.
- By default, Dotori proposes up to three tokens per verification, following [Mistral's recommendation](https://github.com/mistral/Mistral5-NemoChonk-Preview/blob/main/README.md#serving-notes). Choose a depth of one, two or three with `--mtp-tokens N` or `make serve MTP_TOKENS=N`. In our [M5 Max measurements](docs/benchmarking.md#multi-token-prediction), three proposals were fastest for Python and one was fastest for writing.
- Both greedy and sampled requests can speculate when the output budget permits at least three tokens. After the first shared decode step, that request uses the target alone.

For sampling, both models use the same random draw at each position, after applying their own tool mask and min-p filter. Dotori emits only the target's choice. A matching draft lets verification continue to the next row. The first mismatch discards the remaining rows and restores the recurrent state and convolution history at that point. Discarded rows consume no sampling draws.

If a proposal has no valid token, Dotori emits the target's choice and finishes the request with the target alone. Invalid proposals after an earlier mismatch or end token have no effect. A missing valid target token still fails generation.

Dotori scores 31,744 candidates for each proposal when the draft has a Q8_0 output matrix. It includes the first 16,384 token IDs and one token from each remaining group of 16. Recent target logits rank the candidates, with older scores losing half a logit per position. Only committed rows contribute to the next round. This shortcut can miss good proposals. Other draft formats and the target always score the full vocabulary.

Logs report the number of draft tokens generated (`proposals`) and matches over proposals actually compared (`accepted`). Divide `verified_tokens` by `verified_steps` for the mean number of committed tokens per verification, including any extra target token. This excludes the first token from prefill and ordinary decode steps.

### Continuous batching

Both API routes share three active slots by default. Use `--slots 1` for serial execution or `--slots 2` for two active requests. HTTP accepts up to the slot count plus two outstanding requests, then returns 429. The unauthenticated API binds to 127.0.0.1. Tool execution and image input are unsupported.

Each iteration processes at most one prompt chunk per prefilling request, then decodes ready sequences together. Requests can join or leave between iterations. Slots have separate page tables and recurrent state. They share model weights, projection scratch space and the page pool.

The [default chunk limit](docs/benchmarking.md#prefill-chunk-size) is 2,048 prompt tokens per request. Both `run` and `serve` accept `--batch 1` through `--batch 49152`, subject to memory availability. This setting is independent of `--slots`. Larger chunks can improve cold throughput. They also need more activation memory and can lengthen pauses in another stream. Use `--batch 128` for shorter pauses during concurrent prefill.

The scheduler considers requests that fit and prefers the longest reusable prefix, then the fewest additional pages, then arrival order. A sibling can wait for a common checkpoint. After four bypasses, an older request gets priority over later arrivals. Requests sharing a tool catalog scope stay ordered.

Server logs show `queue_s` through admission, `batched_steps` for shared decode steps and `peak_batch` for the largest decode group. `kv_capacity` counts mapped positions per request and `kv_copies` counts its partial page copies. `kv_stalls` counts pauses while waiting for safe KV growth. `kv_used` and `kv_committed` count occupied and allocated pool pages before release. `kv_evictions` counts checkpoint evictions since startup. Request times overlap, so use wall time for the entire workload.

### Memory budget

Dotori budgets 56 GiB per engine. At startup, it counts the mapped weights and allocated Metal buffers. Most activations use the largest of the prefill chunk size, slot count and verification width (up to four rows). A long prompt reuses the same buffers for each chunk.

The mixer and routed expert projections use the same workspace at different stages of a layer. The attention indexer reuses convolution storage. Only MTP retains hidden states between steps.

Dotori checks that the fixed buffers and KV for one chunk fit Metal's recommended working set with 512 MiB left for command submission. With caching enabled, the estimate includes the recurrent checkpoint and any private copy of its partial KV page before rounding to whole segments. If the check fails with an auto-discovered draft, Dotori warns and retries without MTP. Reduce `--batch` to keep MTP enabled. Longer histories and concurrent requests can still exceed the recommended working set.

For large prefills, the indexer scores 16 queries against 32 keys at a time in FP32. It borrows the feed-forward workspace and processes fewer query rows at once as the history grows. A sampled threshold narrows the ranking step. Every visible key is scored, and the selector falls back to full ranking if the shortlist is too small or too large.

Smaller prefills can score and select in one kernel. Decode and speculative verification use a separate score buffer sized by live KV capacity and verification width.

Dotori reserves 1 GiB for the host and allows both old and new index score buffers during resizing. The remaining space sets the shared pool limit. The host allowance estimates runtime, tokenizer and request memory. Actual process memory can vary, so 8 GiB of free memory is not guaranteed.

Each page holds 256 positions across all attention layers, including index keys. A page costs 5 MiB, or 5.625 MiB with MTP. Dotori allocates Metal buffers in segments of up to 16 pages on demand and releases empty segments when requests finish. Growing the pool leaves existing pages in place.

Measured with IQ3_S, three slots and the default 2,048-token prefill limit on the development Mac.

| Configuration | Weights and fixed buffers | KV per position | Pool budget | Pages | Raw positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main only | 37.98 GiB | 20 KiB | 17.01 GiB | 3,483 | 891,648 |
| MTP, one proposal | 41.40 GiB | 22.5 KiB | 13.59 GiB | 2,474 | 633,344 |
| MTP, two proposals | 41.43 GiB | 22.5 KiB | 13.55 GiB | 2,467 | 631,552 |
| MTP, three proposals | 41.47 GiB | 22.5 KiB | 13.51 GiB | 2,460 | 629,760 |

These are pool totals. Checkpoints, partially filled pages and concurrent requests use some of that space. Loading the draft reserves space even during shared decoding. Changing weights, batch size or slots can change the limit. Recomputing a prefix still needs physical KV capacity.

Each request reserves its prompt before prefill. The scheduler counts shared full pages once and reserves private space for writable tails. It permits growth only when every active request can finish in some order at its output limit. Otherwise, a request waits with its KV intact. A generation releases its reservation when it stops, including for a tool call or cancellation. Large output limits can serialize requests.

## Execution

- The C++ host loads a read-only mapping of each GGUF file. The Objective-C++ bridge in [gpu.mm](src/gpu.mm) wraps mapped memory in shared Metal buffers. During prefill, independent projections can run concurrently in one compute encoder. Dependent operations resume in a serial encoder on the same command buffer.
- [The model graph](src/nano.cpp) advances both prompt chunks and sampled tokens. It implements three residual streams, 32 gated DeltaProduct blocks, eight multi-query attention blocks, and 28 layers with ten routed experts plus one shared expert. Above 2,048 positions the learned indexer selects keys.
- [Linear kernels](kernels/linear.metal) read packed GGUF weights. With at least 512 rows and sufficient scratch, Dotori unpacks eligible weights once per projection and runs 64×64 matrix products. IQ, Q8_0 and Q4_K use FP16 operands and FP32 accumulation on this path. Smaller projections use staged tiles or SIMD matrix-vector products.
- Above 1,024 tokens, dense projections group the tiles into bands of 1,024 input rows. Each band visits the token tiles for one output block before moving to the next. This improves input reuse while keeping the same multiplication order inside each tile.
- For up to four rows, Dotori can group the independent inputs of each attention or DeltaProduct layer into one dispatch. The router and latent projection can join that dispatch because both read the pre-mixer shortcut. Dotori packs an FP32 router into BF16 only when every weight is exactly representable. These extra copies use 84 MiB for the IQ3_S model. Larger batches retain the mapped weights.
- A single Metal command buffer runs all proposals and target verification for one round. Each draft winner feeds the next embedding directly on the GPU. When refreshing draft state, earlier verified rows need only their attention keys and values.
- From 32 rows, routed projections group assignments by expert and share the route map across both projections. For large IQ2 and IQ3 batches, the engine checks Metal’s cooperative tensor layout at startup. Compatible devices keep intermediate rows together by expert and process short tiles in registers. Larger tiles share staged weights. True singletons retain FP32 inputs.
- [Attention](kernels/nano.metal) processes all 16 heads together for prefills of at least 16 rows. It computes FP32 matrix products over 256 keys at a time and updates a running softmax. Single-token decode keeps its separate scoring and value kernels.
- DeltaProduct groups eight tokens into 24 recurrent updates, solves a triangular system, and overlaps the next block preparation with the current state scan. Short tails and speculative verification keep the serial recurrence. Residual stream updates feed the next normalized inputs directly.
- Matrix reduction order and Q4_K input rounding can change greedy outputs across chunk sizes and engine versions. The KV pages and recurrent state remain FP32.
- Use `--batch 1` to compare the vector path against tiled prefill.

## Benchmarks

Run `make bench-quick` during kernel development and `make bench` to assess the impact on a personal assistant. Both start a temporary target-only server and save JSON under `build/bench/`. Add `BENCH_ARGS="--repeat 3"` for medians across three fresh server runs. Add `MTP="$MTP"` to run the suite again with the draft model.

The quick benchmark disables prefix caching and checks fixed input and output lengths. The session benchmark enables caching and measures conversation, coding, long history, subagents and background work. Its score starts at 100 on the [2,048-token reference](docs/benchmarking.md#session-references). Higher scores mean faster sessions with matching traces. Use `make bench BENCH_ARGS="--batch 32"` or `make bench BENCH_ARGS="--batch 128"` to replay the corresponding smaller-chunk references.

See [benchmarking](docs/benchmarking.md) for the score calculation and workload checks. The [tiled prefill comparison](docs/metal-comparison.md#tiled-prefill-on-the-m5-max) reports timings for work that matched across engine versions.

## Tests and provenance

`make test` runs synthetic GGUF, GPU numerical, local HTTP and benchmark tests without requiring the weights. The GPU tests require an Apple GPU. The API fixture uses a deterministic callback.

`make test-model MODEL="$MODEL"` checks the tokenizer against reference vectors, launches a temporary server and checks real English and Korean answers over JSON and SSE. It compares serial and batched answers across both routes, including sparse attention and a request joining an active stream. Small pools force two decoders to pause and resume, share pages and survive eviction. Tests also cover branching prompts, committed output replay, a Responses tool round trip and cancellation during prefill. With an adjacent draft or `MTP="$MTP"`, tests compare greedy replies and seeded samples, check acceptance and rejection, and exercise transitions into shared decoding.

The numerical IQ codebooks carry their upstream notice in [iq_tables.metal](kernels/iq_tables.metal). The model weights are distributed separately by their publishers. References include the [Nano configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json), the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and the [NemoChonk graph in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13815/src/models/nemochonk.cpp).
