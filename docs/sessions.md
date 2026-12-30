# Sessions and the Codex experiment

## Design goals

Give each conversation a persistent session. The session determines where work runs and which tools it can use. Opening a session on another device keeps those choices intact.

| Session | Where it appears | What runs where |
| --- | --- | --- |
| Cloud | Phone and laptop | A cloud worker runs turns and tools such as web search. It can keep working with both devices offline. |
| Local | Laptop only | A laptop worker can read and edit files, run commands, build code and execute tests under local permissions. |

On the phone, show cloud sessions as dots. A tap opens the conversation to read updates or send another prompt. A schedule or event can start a turn and notify the user before they ask. Cloud sessions have no access to the phone filesystem.

On the laptop, show the same cloud conversations alongside clearly labeled local sessions. Reading a cloud session on the laptop never grants it access to the checkout. A local session can work in that checkout.

Keep history, scheduling, notifications, approvals and tool execution with the session worker. The worker sends the necessary context to inference and routes tool results back to the right turn. The [current inference server](../src/http.cpp) stays on loopback. Cloud sessions will need their own reachable inference service.

## First experiment on the laptop

Use local Codex in the ChatGPT desktop app as the session worker. OpenAI documents [custom providers for desktop chats](https://learn.chatgpt.com/docs/enterprise/connect-to-a-gateway) under **Settings → Model Providers**. This setting controls model requests for local Codex work. It does not redirect ChatGPT cloud chats or provide phone synchronization.

Codex [requires Responses](https://learn.chatgpt.com/docs/enterprise/gateway-compatibility). The bundled CLI rejected `wire_api = "chat"`. Pointing it directly at Dotori's `/v1` sent `POST /v1/responses` and returned HTTP 404. Even an empty `tools` list returns HTTP 400 on the current Chat Completions route.

The optional [probe](../tests/codex_probe.py) runs this path in a temporary workspace.

```text
Codex CLI  →  POST /v1/responses  →  test adapter  →  POST /v1/chat/completions  →  Dotori
           ←  Responses events    ←                ←  Chat Completions chunks   ←
```

Build the server and set `MODEL` as described in [Get the model](../README.md#get-the-model). Run from the repository root with the CLI bundled in ChatGPT for macOS.

```sh
python3 tests/codex_probe.py build/dotori "$MODEL" \
  --codex /Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex
```

Omit `--codex` to use `codex` on `PATH`. The probe starts both servers on temporary loopback ports and uses a separate Codex home, model catalog and read-only sandbox. It leaves the desktop provider settings alone. The test configuration disables web search, plugins and apps.

1. Codex reads a random value from a disposable file. The test checks the command output and the model's answer.
2. Codex resumes that session. The model must repeat the value with a new prefix without reading the file again.
3. The model requests two subagents. The test checks distinct agent IDs, their results and the parent's combined answer. Both agents can be active while Dotori serves one generation at a time.

The adapter describes three tools in the prompt and converts validated JSON replies into Codex calls. It permits only `cat sample.txt`, `spawn_agent` and `wait_agent`. Codex runs the tools. The adapter streams plain text and buffers each tool list until it can validate the entire list.

The initial experiment used Codex 0.180.0-alpha.5.1 bundled with ChatGPT for macOS 26.1218.102019 and standalone Codex 0.180.0. It leaves the desktop UI, arbitrary tools, web search and cloud sessions untested. Model choices and Codex versions can affect results.

## Before using the desktop app directly

1. Add a Responses interface alongside Chat Completions. Start with stateless HTTP, streamed text, completion and error events, and replay of prior turns. Supply a [Codex model catalog](https://learn.chatgpt.com/docs/enterprise/roll-out-a-gateway#model-catalog-reference) matching the actual context limit.
2. Use the checkpoint's tool template. Preserve tool schemas, namespaces, call IDs and matching outputs across turns. Keep ordinary text separate from executable requests. Return explicit errors for unsupported features.
3. Run the same scenarios without translation. Add tests for cancellation, malformed requests, context limits and queue saturation. One active generation and two queued requests fill the current server. Check that the next request receives HTTP 429 and can retry.
4. Select the custom provider for a new local desktop chat and verify the route, file operation, resume and subagent workflow there. Test web search separately with a configured search service.

Codex exercises the request shapes it uses. Keep [HTTP contract tests](../tests/http_test.py) for cases a normal conversation will never generate.
