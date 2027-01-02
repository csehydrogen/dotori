# Clients and sessions

## Design goals

Dotori is a general-purpose assistant for multiple clients. A chat app, a scheduled cloud worker and a local coding tool can all use the same inference API. Each client supplies the instructions, history and available tools for its session.

Give each conversation a persistent session. The session determines where work runs and which tools it can use. Opening a session on another device keeps those choices intact.

| Session | Where it appears | What runs where |
| --- | --- | --- |
| Cloud | Phone and laptop | A cloud worker runs turns and tools such as web search. It can keep working with both devices offline. |
| Local | Laptop only | A laptop worker can read and edit files, run commands, build code and execute tests under local permissions. |

On the phone, show cloud sessions as dots. A tap opens the conversation to read updates or send another prompt. A schedule or event can start a turn and notify the user before they ask. Cloud sessions have no access to the phone filesystem.

On the laptop, show the same cloud conversations alongside clearly labeled local sessions. Reading a cloud session on the laptop never grants it access to the checkout. A local session can work in that checkout.

Keep history, scheduling, notifications, approvals and tool execution with the session worker. The worker sends the necessary context to inference and routes tool results back to the right turn. The [current inference server](../src/http.cpp) stays on loopback. Cloud sessions will need their own reachable inference service.

## Connect local Codex to Dotori

The ChatGPT desktop app can run local Codex sessions with Dotori as a [custom model provider](https://learn.chatgpt.com/docs/enterprise/connect-to-a-gateway). Codex sends `POST /v1/responses` directly to Dotori. The app holds the conversation history, runs approved commands and manages subagents. Changing the provider does not redirect ChatGPT cloud chats or synchronize these sessions to a phone.

Build the server and set `MODEL` as described in the [README](../README.md#get-the-model). Start it from the repository root.

```sh
build/dotori serve --model "$MODEL" --port 8080
```

Add or update this table in the local client's `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`). Match the port in both URLs to the running server. The [provider-specific catalog](https://learn.chatgpt.com/docs/enterprise/roll-out-a-gateway#serve-a-remote-catalog) lets Codex discover Dotori while preserving OpenAI's model list.

```toml
[model_providers.dotori]
name = "Dotori"
base_url = "http://127.0.0.1:8080/v1"
model_catalog_url = "http://127.0.0.1:8080/v1/codex/models"
wire_api = "responses"
requires_openai_auth = false
```

Keep the provider on loopback and omit credentials. Avoid pinning a global `model` when switching providers. A top-level `model_catalog_json` takes precedence over the URL, so remove any previous Dotori catalog override. For isolated tests, you can set `web_search = "disabled"` and `sandbox_mode = "read-only"` before the first TOML table.

Restart the client after editing its configuration. In the desktop app, select Codex mode and choose Dotori under **Settings → Model Providers**. Start a new local chat and choose **Dotori** in the model picker.

The catalog enables client-side tool search. Codex sends a smaller initial set of tools and looks up additional definitions when Dotori requests them. The provider receives the text, tool definitions and tool results in each request. Loaded tool definitions and accumulated history count against the context limit.

The catalog sets a 10,000-token truncation policy for tool results. Codex can truncate longer results before sending them to Dotori. This setting is separate from the model’s output limit. When Codex omits sampling parameters, Dotori uses the [server defaults](../README.md#sampling).

If you see `Expected model 'dotori'.` after switching providers, Codex may still be sending the previous model name. Check that `curl -fsS http://127.0.0.1:8080/v1/codex/models` returns a model with `"slug": "dotori"`. Verify the catalog URL and port in the active client's configuration. Restart the client and check the new chat's model picker.

### Model instructions

The [Codex catalog](../tools/codex-models.json) provides a general-purpose prompt in `model_messages.instructions_template`. Coding guidance applies only to coding tasks. Codex 0.180.0 sends the template as a developer message, which Dotori treats as system text.

Other clients can supply their own `instructions` in Responses or `system` messages in Chat Completions. Dotori never adds the catalog prompt automatically.

To inspect the instructions served to Codex, run

```sh
curl -fsS http://127.0.0.1:8080/v1/codex/models | jq -r '.models[0].model_messages.instructions_template'
```

After editing the template, rebuild with `make`, restart Dotori and start a fresh session once Codex refreshes its catalog. [Codex can recreate the legacy field](https://github.com/openai/codex/blob/rust-v0.180.0/codex-rs/protocol/src/openai_models.rs#L1135-L1166) in `codex debug models` even though Dotori omits `base_instructions`.

### Context and compaction

Dotori advertises `context_window = 262144` and `max_context_window = 1048576` with or without MTP. Leave `model_context_window` unset for the default. The [56 GiB memory budget](../README.md#memory-budget) can limit generation below the advertised model maximum. To increase the client window, check both the catalog and the server's startup log.

```sh
curl -fsS http://127.0.0.1:8080/v1/codex/models | jq '.models[0] | {context_window, max_context_window}'
```

Set `model_context_window` at the top level of the Dotori profile's `config.toml`. A value above the logged `kv_positions` can delay compaction until after the server runs out of KV capacity.

The maximum covers both input and output in the [engine window](../README.md#token-limits). Generation can use up to 262,144 tokens or the remaining space, whichever is smaller. A smaller server `--ctx` caps both advertised values.

Dotori omits `effective_context_window_percent`. Codex 0.180.0 applies its own 95% default.

| Codex window | Normal compaction threshold (90%) | Usable window (95%) |
| --- | ---: | ---: |
| 262,144 (default) | 235,929 | 249,036 |
| 1,048,576 (model maximum) | 943,718 | 996,147 |

[Codex 0.180.0 computes both percentages](https://github.com/openai/codex/blob/rust-v0.180.0/codex-rs/protocol/src/openai_models.rs#L606-L630) from its selected window. By default, both checks count the entire active context, so the 90% threshold wins. The [95% check](https://github.com/openai/codex/blob/rust-v0.180.0/codex-rs/core/src/session/context_window.rs#L93-L146) still includes the initial prefix when the compaction scope excludes it. Neither check interrupts a running generation.

Codex replays plaintext reasoning items with conversation history. Dotori [retains them across turns](../README.md#reasoning-across-turns) by default. The `x-reasoning-included: true` response header tells Codex the reported context usage already accounts for this history. Compaction can replace the history with a summary.

Codex 0.180.0 omits the tool list when requesting a summary. Nano’s template places the list before the first user message. Removing it changes the prompt early, even when the conversation history is identical.

Dotori reads the JSON string in `client_metadata["x-codex-turn-metadata"]` on the Responses route. For `request_kind: "turn"`, it records the tool catalog’s token range in the [prompt checkpoint](../README.md#prompt-cache). For `request_kind: "compaction"`, an omitted or empty tool list can reuse that catalog under the following conditions.

- The installation, session, thread and context window IDs all match. A shared `prompt_cache_key` alone never selects a catalog.
- The earlier tokenized prompt matches in full after accounting for the omitted catalog, including the final batch beyond the checkpoint.
- The restored tokens leave room for the explicit output budget. Without an explicit limit, generation uses the space remaining after restoration, up to 262,144 tokens.

Dotori chooses the decoding mode after restoring the catalog. If only one or two tokens remain, the summary runs on the main model alone. KV reuse also requires a matching decoding mode and an exact token prefix. A summary can recover the catalog even when it cannot reuse the KV cache. Saving a summary checkpoint leaves the catalog linked to the original turn, so retries can change the summary instructions.

The historical definitions are visible to the model during summarization. The server masks tool markers and authorizes no calls. Explicitly supplied definitions take precedence. If the catalog checkpoint was evicted or the history checks fail, Dotori uses the request as supplied.

These client-provided identifiers distinguish conversations on a trusted local server. They do not authenticate clients. Isolate the server and its cache per trusted user. Other clients can send the original tools with `tool_choice: "none"` for a text-only summary that preserves the prefix.

### Verify in the desktop app

1. Open a disposable project containing `sample.txt` with a random value. Ask the app to run `cat sample.txt` and return just the file contents. Confirm the command ran and compare the answer with the file.
2. Restart the app, open the same chat and ask for the previous answer in uppercase without using tools. Confirm there is no second command.
3. In a fresh chat, send the prompt below. Verify two distinct subagents, the wait results and the parent's reply.

> Please launch two subagents in parallel. Ask one to calculate 17 times 5 and the other to calculate 23 times 5. Each should reply with digits only. Use wait_agent to collect both answers, then report them together.

The original desktop checks passed in ChatGPT for macOS 26.1218.102019 with bundled Codex 0.180.0-alpha.5.1. That separate test profile pinned `dotori` and loaded a local catalog. Those runs predated provider-specific catalog discovery. With [continuous batching](../README.md#continuous-batching), a parent and two subagents can now decode together. The [prompt cache](../README.md#prompt-cache) can restore the parent's state after a child runs and share an identical prefix between siblings.

### Desktop timing

These desktop timings predate continuous batching. We timed one fresh chat per configuration from Send until the Stop button disappeared. Each used a separate server process warmed with the same unrelated prompt. Both ran IQ3_S on an M5 Max with a 32,768-token context, batch size 32 and MTP disabled.

| Cache | Elapsed | Requests | Input tokens | Reused tokens | Prefill time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 98.1 s | 6 | 28,745 | 0 | 88.2 s |
| On | 42.0 s | 7 | 34,594 | 25,312 | 27.7 s |

Both runs returned 85 and 115. The cached run also closed the agents, adding one request. Tool choices and generated lengths can vary. Use `--slots 1 --no-cache` on the server to repeat the baseline.

### Repeat with the CLI

For quick tests, keep the server running and use the [Codex test](../tests/codex_probe.py) with the port above. It creates a separate Codex home and uses a read-only sandbox. The probe selects the Dotori provider and lets Codex discover the model from the server's catalog. Each repetition starts a fresh thread in the same temporary workspace. The test checks the two child IDs, their wait results and the final reply. Omit `--repeat` to run once.

```sh
python3 tests/codex_probe.py --port 8080 --subagents-only --repeat 3
```

For a serial comparison, restart Dotori with `--slots 1` and rerun the same command. Keep the prompt cache enabled for both runs. Check the server log for `peak_batch=3` to confirm both children shared a decode step with the parent.

The CLI uses a different set of tools and typically sends smaller prompts. Use its timings for CLI comparisons. To also check file access and session resume, omit `--subagents-only`. To launch a temporary server, supply the binary and model paths instead of `--port`. This example uses the CLI bundled in ChatGPT for macOS. Omit `--codex` for the executable on `PATH`.

```sh
python3 tests/codex_probe.py build/dotori "$MODEL" \
  --codex /Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex
```

This test depends on Codex's available tools and the model's choices. The [HTTP tests](../tests/http_test.py) use a deterministic engine for streaming, invalid requests, malformed tool calls, cancellation and queue saturation.

### Continuous batching measurements

We ran the prompt above five times with the bundled CLI in each configuration. We kept the workspace path fixed between CLI runs and used the desktop test's model settings. Each server received the same unrelated warm-up before the first chat. Both children returned the expected numbers in every trial. The batched server reached three simultaneous sequences in all five trials.

| CLI wall time | Serial | Three slots |
| --- | ---: | ---: |
| First chat with no matching prefix | 31.31 s | 34.47 s |
| Median of four warm repeats | 14.66 s | 11.42 s |

The parent varied its wait calls and generation length. The slower first batched run generated 730 tokens across all requests, compared with 577 for the serial run.

To isolate batching, we replayed the same native requests from a separate CLI run with warm prefixes. We alternated serial and concurrent submissions over five pairs and checked identical outputs and token counts. The two child requests alone took a median 1.25 s serially and 0.78 s together. Including the parent's first wait request took 2.92 s serially and 2.04 s together. These replay timings exclude the initial launch and final answer.
