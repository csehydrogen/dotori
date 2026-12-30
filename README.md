# dotori · 도토리

Dotori is a local, text-only inference server for Mistral 5 Nano Preview (NemoChonk 95B-A7B) on Apple Silicon. It reads the packed GGUF tensors directly, runs the model on Metal, and exposes an OpenAI-compatible subset of Chat Completions on the loopback interface.

**Experimental.** The supported checkpoint is ISTA-DASLab GSQ-RCO IQ3_S. The main model and optional prediction head are separate downloads. The engine has its own inference graph, scheduler, tokenizer and GPU kernels. It has no llama.cpp, MLX, PyTorch or Python runtime dependency.

## Build

Use a Mac with Metal 4 and the Apple command line tools. Development targets an M5 Max with 64 GB of unified memory. The C++20 build needs Make, pkg-config and PCRE2. For a Homebrew installation, the dependency command is `brew install pkgconf pcre2`. From the repository root run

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

With the main model under `models/`, use `make serve` for the local API. Set `PORT=8081` to change the port or `MTP="$MTP"` to enable greedy speculation. For a single prompt or more control, call the binary directly.

```sh
build/dotori run --model "$MODEL" --prompt "안녕 도토리! 한 문장으로 자기소개해 줘."
build/dotori serve --model "$MODEL" --ctx 8192 --batch 32 --port 8080
```

In another terminal

```sh
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/models
curl -NsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"dotori","messages":[{"role":"user","content":"Write a haiku about acorns."}],"max_tokens":512,"stream":true}'
```

Omit the `stream` field for a single JSON response. Text messages support `system`, `user`, and `assistant`. Optional fields are `temperature` (0–2, default 0), `reasoning_effort` (low, high, max), one of `max_tokens` or `max_completion_tokens` (default 256), and `stream_options.include_usage`. Reasoning consumes part of the token limit. Its text is omitted from the answer. Increase the limit if a response finishes with `length` before emitting visible text.

The unauthenticated API binds to 127.0.0.1. One generation runs at a time. Two more requests can wait in FIFO order. Further requests get HTTP 429. Requests start with fresh sequence state. There is no cross-request cache, tool execution, image input or continuous batching.

## Execution

- The C++ host loads a read-only mapping of each GGUF file. The Objective-C++ bridge in [gpu.mm](src/gpu.mm) wraps mapped memory in shared Metal buffers and dispatches operations on an ordered compute encoder.
- [The model graph](src/nano.cpp) advances both prompt chunks and sampled tokens. It implements three residual streams, 32 gated DeltaProduct blocks, eight multi-query attention blocks, and 28 layers with ten routed experts plus one shared expert. Above 2,048 positions the learned indexer selects keys.
- [Linear kernels](kernels/linear.metal) read the same packed rows for both phases. Dense projections use tiled TensorOps at eight or more tokens and SIMD matrix-vector products below that. For one or two tokens, specialized kernels reuse inputs across two or four output rows. During verification the two dense inputs share each weight unpack, while routed tokens keep independent expert IDs. At 32 or more tokens, routed projections group token assignments by expert and reuse their route map for up and down projections. Single-row tiles use vector products. These cutoffs are initial heuristics.
- [Other kernels](kernels/nano.metal) handle normalization, convolution, recurrence, sparse selection, attention, expert routing, residual mixing and token selection. The GPU keeps cache state and intermediate activations. Only selected token IDs come back for detokenization.
- Context supports up to 32,768 tokens including generation. `--batch` controls the maximum prompt chunk (1–256), independently of request concurrency. Use `--batch 1` to compare the vector path against tiled prefill.
- Pass `--mtp "$MTP"` to enable experimental one-token speculative decoding for greedy requests. The target checks every proposal. A rejected proposal restores the convolution and recurrent checkpoint after the first row of the pair. Nonzero temperature uses target-only categorical sampling.

## Tests and provenance

`make test` runs synthetic GGUF, GPU numerical and local HTTP tests without requiring the weights. `make test-model MODEL="$MODEL"` checks the tokenizer against reference vectors, launches a temporary server and checks real English and Korean answers over JSON and SSE. Add `MTP="$MTP"` to that command to compare greedy replies with and without speculative decoding. The GPU tests require an Apple GPU. The API fixture uses a deterministic callback.

The numerical IQ codebooks carry their upstream notice in [iq_tables.metal](kernels/iq_tables.metal). The model weights are distributed separately by their publishers. References include the [Nano configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json), the [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and the [NemoChonk graph in llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13815/src/models/nemochonk.cpp).
