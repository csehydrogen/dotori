# Sessions and Codex

## Design goals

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

Build the server and set `MODEL` as described in the [README](../README.md#get-the-model). Start it from the repository root with the context size advertised in the [model catalog](../tools/codex-models.json).

```sh
build/dotori serve --model "$MODEL" --ctx 32768 --port 8080
```

Use a dedicated Codex profile for the test. The local [catalog replaces the built-in model list](https://learn.chatgpt.com/docs/enterprise/roll-out-a-gateway#model-catalog-reference) while active. In the test user's `~/.codex/config.toml`, put top-level keys before the first table and use the absolute catalog path. Merge existing keys without duplicating them.

```toml
model = "dotori"
model_provider = "dotori"
model_catalog_json = "/absolute/path/to/dotori/tools/codex-models.json"
web_search = "disabled"
sandbox_mode = "read-only"

[model_providers.dotori]
name = "Dotori"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
requires_openai_auth = false
```

Keep the provider on loopback and omit credentials. Restart the desktop app and select Codex mode. Check **Settings → Model Providers** and confirm Dotori appears in the composer for a new local chat. The provider receives the text, tool definitions and tool results in each request. A large tool catalog and accumulated history count against the context limit.

### Verify in the desktop app

1. Open a disposable project containing `sample.txt` with a random value. Ask the app to run `cat sample.txt` and return just the file contents. Confirm the command ran and compare the answer with the file.
2. Restart the app, open the same chat and ask for the previous answer in uppercase without using tools. Confirm there is no second command.
3. In a fresh chat, ask for two parallel subagents to compute 17 × 5 and 23 × 5 separately. Ask the parent to wait and collect both answers. Verify two distinct subagents and the results 85 and 115.

These checks passed in ChatGPT for macOS 26.1218.102019 with bundled Codex 0.180.0-alpha.5.1 and a separate test profile. Both subagents can be active at once. Dotori processes one generation at a time and queues up to two more. The server has no prompt cache, so each tool result or follow-up requires another prefill.

### Repeat with the CLI

The optional [Codex test](../tests/codex_probe.py) starts a temporary native server and creates a separate Codex home. It runs the same scenarios in a read-only sandbox. It checks command output, session identity, child IDs, tool results and the final reply. Run it with the CLI bundled in ChatGPT for macOS or omit `--codex` for the executable on `PATH`.

```sh
python3 tests/codex_probe.py build/dotori "$MODEL" \
  --codex /Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex
```

This test depends on Codex's available tools and the model's choices. The [HTTP tests](../tests/http_test.py) use a deterministic engine for streaming, invalid requests, malformed tool calls, cancellation and queue saturation.
