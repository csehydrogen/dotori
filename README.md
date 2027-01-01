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

With the files under `models/`, use `make serve` for the main model or `make serve-mtp` to enable greedy speculation. Set `PORT=8081` to change the port. For a single prompt or more control, call the binary directly.

```sh
build/dotori run --model "$MODEL" --prompt "안녕 도토리! 한 문장으로 자기소개해 줘."
build/dotori serve --model "$MODEL" --ctx 1048576 --batch 32 --port 8080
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
| `temperature` | 1 | Accepts 0–2. Set 0 for greedy decoding, including speculative decoding with `--mtp`. |
| `top_p` | 1 | Only 1 is supported. This leaves nucleus filtering off. |
| `min_p` | 0.005 | Accepts 0–1. Set 0 to disable this filter. |

At the default settings, the sampler keeps tokens with at least 0.5% of the most likely allowed token’s probability. It applies this filter after temperature scaling. Greedy decoding skips sampling. Use `--temperature` and `--min-p` to override the defaults for `dotori run`. Both benchmark suites explicitly request greedy decoding for reproducibility.

### Token limits

Dotori advertises a 262,144-token default and a 1,048,576-token model maximum. An explicit `--ctx` caps both. The actual generation must fit the [56 GiB engine budget](#memory-budget). Read `kv_positions` in the startup log for the shared physical limit. The prompt includes instructions, tools, messages, replayed reasoning and formatting. Both endpoints accept JSON bodies up to 16 MiB.

The default and maximum output is 262,144 tokens, including reasoning and tool calls. Dotori rejects larger output limits. Generation stops at the requested limit, remaining context or remaining physical KV capacity, whichever comes first. A prompt that leaves no output space fails with `context_length_exceeded`.

At the generation limit, Chat Completions reports `length` and Responses reports `incomplete` with reason `max_output_tokens`. See [Codex context settings](docs/sessions.md#context-and-compaction) for the client-side limits.

### Responses and tools

Use `POST /v1/responses` for stateless text turns with optional function calls. Set `stream` to `true` for named server-sent events. The terminal event is `response.completed`, `response.incomplete` or `response.failed`. The existing Chat Completions route retains its text-only request format and stream framing.

During prefill, reasoning or tool buffering, Dotori repeats `response.in_progress` after 15 seconds without a stream event. These events share the response ID and advance the stream sequence number.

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

Reasoning is plaintext. Clients and request logs may retain sensitive content. Dotori tokenizes replayed text as ordinary input, so literal control markers remain text. Earlier encrypted items must be omitted when resuming an old history.

### Prompt cache

`serve` reuses exact token prefixes across both API routes. Keep sending the full history, including tool definitions and results. Each request still has to fit the context window. Use `--no-cache` to disable reuse.

During [Codex compaction](docs/sessions.md#context-and-compaction), Dotori can restore omitted definitions from a matching checkpoint. This preserves the prompt prefix while keeping the summary text-only. Restored tokens count toward input usage. Ordinary requests without tools never inherit a catalog.

Dotori saves the state just before the final prompt batch. A matching turn restores the longest available checkpoint and processes the remaining tokens to produce fresh logits. Prompts of one batch or less leave no checkpoint. Changing earlier tokens can cause a miss. Speculative decoding uses separate checkpoints and matches one extra input token consumed by the draft.

Shared checkpoints have a 1 GiB budget across local clients. Dotori evicts the least recently used checkpoints first. Each holds token IDs, attention keys and values, index keys, recurrent state and convolution history.

Beyond roughly 50,000 tokens without MTP, a checkpoint exceeds that budget. Dotori can keep one such checkpoint in the last slot to finish when the worker becomes idle. It leaves attention buffers in place and copies only token IDs and about 30 MiB of recurrent state and convolution history. The next request can reuse that slot if its prefix and draft mode match. On a miss, Dotori frees the slot's buffers and checks for a shorter shared checkpoint. Restarting the server clears both caches.

Responses reports reused tokens in `usage.input_tokens_details.cached_tokens`. Chat Completions includes `usage.prompt_tokens_details.cached_tokens` on hits. Input and total counts include cached tokens. The server logs `cached` per request and computes `prefill_tps` from newly processed tokens.

### Continuous batching

Both API routes share three active slots by default. Use `--slots 1` for serial execution or `--slots 2` for a smaller memory footprint. Two more requests can wait in FIFO order. Further requests get HTTP 429. The unauthenticated API binds to 127.0.0.1. Tool execution and image input are unsupported.

Each iteration processes at most one prompt chunk per prefilling request, then decodes one token per ready sequence in a shared Metal pass. Requests can join or leave between iterations. A later request can wait for an upcoming shared checkpoint. Oversized checkpoints are private to their slot. HTTP threads handle streaming and disconnects independently of the Metal worker.

Each slot has separate attention, convolution and recurrent state. Slots share model weights and projection scratch space. The live KV cache grows during prefill and decoding, including when restoring a checkpoint. The log field `kv_capacity` reports allocated positions for that request. An idle slot holding an oversized checkpoint retains this allocation in addition to the shared cache. Use `--no-cache` to release all KV buffers after each request.

Server logs show `batched_steps` for the number of shared decode steps and `peak_batch` for the largest group that included the request. Per-request times overlap and include time spent waiting for peers. Use wall time for the entire workload.

### Memory budget

Dotori budgets 56 GiB per engine. At startup, it counts the mapped weights and allocated Metal buffers. Most activations use the larger of the prefill chunk size, slot count and two speculative verification rows. A long prompt reuses the same buffers for each chunk. The attention index uses additional temporary scores proportional to the largest live capacity and chunk size.

Dotori budgets separately for the shared checkpoint cache, recurrent snapshots and a 1 GiB host allowance. The remaining space covers live FP32 KV, one overlapping buffer during growth and both copies of the index scores during resize. Buffers grow on demand. The host allowance estimates runtime, tokenizer and request memory. Actual process memory can vary, so 8 GiB of free memory is not guaranteed.

Measured with IQ3_S, three slots, a 32-token prefill chunk and the default checkpoint cache on the development Mac.

| Configuration | Weights and fixed buffers | KV per position | Live KV budget | Shared positions |
| --- | ---: | ---: | ---: | ---: |
| Default | 37.41 GiB | 20 KiB | 15.48 GiB | 811,776 |
| With MTP | 40.79 GiB | 22.5 KiB | 12.39 GiB | 577,280 |

Loading the draft reserves space for it even when sampling disables speculation. Changing weights, batch size, slots or caching can change the limit. A cache miss still needs KV during prefill, so recomputing the prompt cannot bypass physical capacity.

Each request reserves its entire prompt before prefill. Dotori permits KV growth only when the remaining space allows every request to finish in some order at its output limit. A waiting request keeps its KV intact. A generation releases its reservation when it stops, including for a tool call or cancellation. The session can continue later using any surviving checkpoint. Large output limits can serialize requests.

## Execution

- The C++ host loads a read-only mapping of each GGUF file. The Objective-C++ bridge in [gpu.mm](src/gpu.mm) wraps mapped memory in shared Metal buffers. During prefill, independent projections can run concurrently in one compute encoder. Dependent operations resume in a serial encoder on the same command buffer.
- [The model graph](src/nano.cpp) advances both prompt chunks and sampled tokens. It implements three residual streams, 32 gated DeltaProduct blocks, eight multi-query attention blocks, and 28 layers with ten routed experts plus one shared expert. Above 2,048 positions the learned indexer selects keys.
- [Linear kernels](kernels/linear.metal) read the same packed rows for both phases. At eight or more tokens, dense projections use 32×32 TensorOps tiles and share unpacked weights across up to 32 tokens. Full tiles can stage two half-precision panels together and write results directly to the output. Smaller batches use SIMD matrix-vector products that can share one weight unpack across three dense inputs.
- Single-token decode groups the independent inputs of each attention or DeltaProduct layer into one dispatch. The router and latent projection join that dispatch because both read the pre-mixer shortcut. Dotori packs an FP32 router into BF16 only when every weight is exactly representable. These extra copies use 84 MiB for the IQ3_S model. Larger batches retain the mapped weights.
- At 32 or more tokens, routed projections group assignments by expert and reuse their route map for up and down projections. The IQ2 and IQ3 kernels specialize Nano's 768×4096 and 4096×768 projections. Full tiles stage 64 input columns at a time and accumulate two consecutive 16×32 products. Single assignments and shorter chunks use vector products. An expert with 17 assignments uses the same tiled arithmetic for all 17, including the last row.
- [Other kernels](kernels/nano.metal) handle normalization, convolution, recurrence, sparse selection, attention, expert routing, residual mixing and token selection. During prefill, pairs of query heads share key and value loads for chunks of eight or more tokens. For a single token, each SIMD group scores one key against all 16 heads. A second kernel accumulates values in the same order as prefill. The GPU keeps active sequence state and intermediate activations. The host copies checkpoints through shared memory and detokenizes the selected token IDs.
- `--batch` controls the maximum prompt chunk (1–256), independently of request concurrency. Use `--batch 1` to compare the vector path against tiled prefill.
- Pass `--mtp "$MTP"` to enable experimental one-token speculative decoding for greedy requests. The target checks every proposal. A rejected proposal restores the convolution and recurrent checkpoint after the first row of the pair. Once a sequence shares a decode step, it uses the target alone for the rest of that request. Nonzero temperature uses target-only categorical sampling.

## Benchmarks

Run `make bench-quick` during kernel development and `make bench` to assess the impact on a personal assistant. Both use a temporary server and save JSON under `build/bench/`. Add `BENCH_ARGS="--repeat 3"` for medians across three fresh server runs. Add `MTP="$MTP"` to run the suite again with the draft model.

The quick benchmark disables prefix caching and checks fixed input and output lengths. The session benchmark enables caching and measures conversation, coding, long history, subagents and background work. Its score starts at 100 on the reference machine. Higher scores mean faster sessions with matching outputs.

See [benchmarking](docs/benchmarking.md) for the measurements, score calculation, workload checks and instructions for comparing builds.

## Tests and provenance

`make test` runs synthetic GGUF, GPU numerical, local HTTP and benchmark tests without requiring the weights. The GPU tests require an Apple GPU. The API fixture uses a deterministic callback.

`make test-model MODEL="$MODEL"` checks the tokenizer against reference vectors, launches a temporary server and checks real English and Korean answers over JSON and SSE. It compares serial and batched answers across both routes, including sparse attention and a request joining an active stream. It also checks shared prefix reuse, a Responses tool round trip and cancellation during prefill. Add `MTP="$MTP"` to compare greedy replies with and without speculative decoding and verify that the target accepts some proposals and rejects others.

The numerical IQ codebooks carry their upstream notice in [iq_tables.metal](kernels/iq_tables.metal). The model weights are distributed separately by their publishers. References include the [Nano configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json), the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and the [NemoChonk graph in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13815/src/models/nemochonk.cpp).
