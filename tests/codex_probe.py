"""Optional local experiment with Codex and real Dotori weights. See docs/sessions.md."""
import argparse
from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
import time

from http_test import CHAT, HOST
from model_test import server


# This deliberately small prompt protocol is private to the probe. Never run model text as a command.
INSTRUCTIONS = (
    'You may call tools by outputting only a single JSON array of objects. Each object must have keys '
    '"name" and "arguments" (a JSON object). Do not use markdown fences. Call independent tools in '
    'the same array. When a tool result arrives continue until the user task is complete. When done, '
    'use plain text to reply. Never invent tool results. Available tools are listed below.'
)
TOOLS = {
    "exec_command": '{"cmd":"cat sample.txt"} reads sample.txt. Only this command is allowed.',
    "spawn_agent": ('{"message":"task for the agent"} launches one subagent. '
                    'Submit all spawns in one array. Use only by explicit request.'),
    "wait_agent": ('{"targets":["id1","id2"]} waits for any one of the given agent IDs. '
                   'Repeat on the remaining IDs as needed.'),
}


def translate(body):
    available = {}
    for tool in body["tools"]:
        for fn in tool.get("tools", [tool]):
            if fn.get("name") in TOOLS:
                available[fn["name"]] = tool["name"] if tool["type"] == "namespace" else None
    prompt = INSTRUCTIONS + "".join(f"\n{k}: {v}" for k, v in TOOLS.items() if k in available)
    messages = [dict(role="system", content=prompt)]
    if body.get("instructions"):
        messages.append(dict(role="system", content=body["instructions"]))
    calls = {}
    children = set()
    for item in body["input"]:
        kind = item["type"]
        if kind == "message":
            role = item["role"]
            content = item["content"]
            if isinstance(content, list):
                if any(p["type"] not in ("input_text", "output_text") for p in content):
                    raise ValueError("Expected text input")
                content = "\n".join(p["text"] for p in content)
            messages.append(dict(role="system" if role == "developer" else role, content=content))
        elif kind == "function_call":
            calls[item["call_id"]] = item["name"]
            call = dict(name=item["name"], arguments=json.loads(item["arguments"]))
            messages.append(dict(role="assistant", content=json.dumps([call])))
        elif kind == "function_call_output":
            name = calls[item["call_id"]]
            output = item["output"]
            if name == "spawn_agent":
                children.add(json.loads(output)["agent_id"])
            messages.append(dict(role="user", content=f"Tool result from {name}: {output}"))
        else:
            raise ValueError(f"Unexpected input item {kind}")
    if len(calls) > 5:
        raise ValueError("Too many tool calls in the probe")
    return messages, available, children, bool(calls)


def tool_items(text, available, children, used_tools):
    calls = json.loads(text)
    if not isinstance(calls, list) or not 1 <= len(calls) <= 2:
        raise ValueError("Expected one or two tool requests")
    items = []
    for call in calls:
        name, args = call["name"], call["arguments"]
        if name not in available or not isinstance(args, dict):
            raise ValueError("Unexpected tool")
        if name == "exec_command" and args == {"cmd": "cat sample.txt"} and not used_tools and len(calls) == 1:
            args = {"cmd": "cat sample.txt", "login": False}
        elif name == "spawn_agent" and set(args) == {"message"} and not used_tools:
            if not isinstance(args["message"], str):
                raise ValueError("Expected a plain text task")
        elif name == "wait_agent" and set(args) == {"targets"}:
            if not isinstance(args["targets"], list) or not args["targets"] or not set(args["targets"]) <= children:
                raise ValueError("Unknown subagent")
        else:
            raise ValueError("Tool arguments outside the probe's scope")
        item = dict(type="function_call", name=name, id="fc_" + secrets.token_hex(8),
                    call_id="call_" + secrets.token_hex(8), arguments=json.dumps(args))
        if available[name]:
            item["namespace"] = available[name]
        items.append(item)
    return items


class Probe(BaseHTTPRequestHandler):
    def emit(self, event, **fields):
        data = dict(type=event, sequence_number=self.seq, **fields)
        self.seq += 1
        self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())

    def do_POST(self):
        if self.path != "/v1/responses" or self.headers.get("Authorization"):
            self.send_error(400, "Expected a local provider without credentials")
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] != "dotori" or not body["stream"]:
            self.send_error(400, "Expected streaming Dotori request")
            return
        messages, *tools = translate(body)
        query = dict(model="dotori", messages=messages, max_tokens=1024, stream=True,
                     stream_options={"include_usage": True})
        with closing(HTTPConnection(HOST, self.server.dotori_port, timeout=300)) as conn:
            conn.request("POST", CHAT, json.dumps(query), {"Content-Type": "application/json"})
            with conn.getresponse() as reply:
                if reply.status != 200:
                    self.send_error(reply.status)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.stream(reply, tools)

    def stream(self, reply, tools):
        self.seq = 0
        response = dict(id="resp_" + secrets.token_hex(8), object="response", status="in_progress",
                        model="dotori", created_at=int(time.time()), output=[])
        self.emit("response.created", response=response)
        message = dict(id="msg_" + secrets.token_hex(8), type="message", role="assistant",
                       status="in_progress", content=[])
        part = dict(type="output_text", text="", annotations=[])
        position = dict(output_index=0, content_index=0, item_id=message["id"])
        pending = ""
        finish = None
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            packet = json.loads(line[6:])
            if "error" in packet:
                raise RuntimeError(packet["error"])
            if packet.get("usage"):
                u = packet["usage"]
                response["usage"] = dict(input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"],
                                         total_tokens=u["total_tokens"])
                continue
            choice = packet["choices"][0]
            finish = choice["finish_reason"]
            pending += choice["delta"].get("content", "")
            # Stream plain text immediately. Validate the entire tool list before emitting any call.
            if not part["text"]:
                if not pending.strip() or pending.lstrip().startswith("["):
                    continue
                self.emit("response.output_item.added", output_index=0, item=message)
                self.emit("response.content_part.added", **position, part=part)
            if pending:
                self.emit("response.output_text.delta", **position, delta=pending)
                part["text"] += pending
                pending = ""
        else:
            raise RuntimeError("Dotori stream ended before [DONE]")
        if finish != "stop" or "usage" not in response:
            raise RuntimeError("Incomplete Dotori reply")
        if part["text"]:
            self.emit("response.output_text.done", **position, text=part["text"])
            self.emit("response.content_part.done", **position, part=part)
            message["content"] = [part]
            items = [message]
        else:
            items = tool_items(pending, *tools)
        for index, item in enumerate(items):
            if item["type"] == "function_call":
                self.emit("response.output_item.added", output_index=index,
                          item=dict(item, status="in_progress", arguments=""))
                self.emit("response.function_call_arguments.delta", output_index=index,
                          item_id=item["id"], delta=item["arguments"])
                self.emit("response.function_call_arguments.done", output_index=index,
                          item_id=item["id"], arguments=item["arguments"])
            item["status"] = "completed"
            self.emit("response.output_item.done", output_index=index, item=item)
        response.update(status="completed", output=items)
        self.emit("response.completed", response=response)


def exercise(cli, port, root):
    home, work, scratch = root / "codex", root / "work", root / "tmp"
    for folder in (home, work, scratch):
        folder.mkdir()
    env = dict(HOME=str(root), CODEX_HOME=str(home), TMPDIR=str(scratch), PATH=os.environ["PATH"],
               LANG="en_US.UTF-8", TERM="dumb", NO_PROXY=HOST)
    catalog = dict(slug="dotori", display_name="Dotori", supported_reasoning_levels=[], priority=0,
                   base_instructions="You are a helpful, concise coding assistant.", shell_type="shell_command",
                   visibility="list", supported_in_api=True, support_verbosity=False, context_window=8192,
                   input_modalities=["text"], experimental_supported_tools=[],
                   truncation_policy=dict(mode="tokens", limit=2048))
    (home / "models.json").write_text(json.dumps({"models": [catalog]}))
    (home / "config.toml").write_text(f'''model = "dotori"
model_provider = "dotori"
model_catalog_json = {json.dumps(str(home / 'models.json'))}
web_search = "disabled"
check_for_update_on_startup = false
sandbox_mode = "read-only"
approval_policy = "never"
[analytics]
enabled = false
[features]
plugins = false
apps = false
[model_providers.dotori]
name = "Dotori"
base_url = "http://{HOST}:{port}/v1"
wire_api = "responses"
requires_openai_auth = false
request_max_retries = 0
stream_max_retries = 0
''')

    def run(*args):
        command = [cli, "exec", "--skip-git-repo-check", "--json", *args]
        p = subprocess.run(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE, text=True, timeout=300)
        if p.returncode:
            raise RuntimeError(p.stdout)
        events = [json.loads(line) for line in p.stdout.splitlines()]
        items = [e["item"] for e in events if e["type"] == "item.completed"]
        assert events[-1]["type"] == "turn.completed" and items[-1]["type"] == "agent_message"
        return events[0]["thread_id"], items, items[-1]["text"].strip()

    code = secrets.token_hex(5)
    (work / "sample.txt").write_text(code + "\n")
    thread, items, text = run("--no-subagents", "Read sample.txt using the tool. Reply with only its contents.")
    assert any(i["type"] == "command_execution" and i["exit_code"] == 0
               and i["aggregated_output"].strip() == code for i in items), items
    assert text == code, text
    print("Codex read the temporary file and Dotori returned its contents.", flush=True)
    resumed, items, text = run("resume", thread, "Repeat your previous answer with the prefix ACORN- "
                               "and no other commentary. Do not use tools.")
    assert resumed == thread and text == "ACORN-" + code and len(items) == 1, items
    print("Codex resumed the session and replayed its history.", flush=True)
    _, items, text = run("--ephemeral", "--subagents", "Run two subagents in parallel on 17 times 5 "
                         "and 23 times 5. Use wait_agent to collect both results. "
                         "Return their results separated by a comma.")
    agents = {agent for i in items if i.get("tool") == "spawn_agent" for agent in i["receiver_thread_ids"]}
    results = {agent: state["message"] for i in items if i.get("tool") == "wait"
               for agent, state in i["agents_states"].items() if state["status"] == "completed"}
    assert len(agents) == 2 and agents == results.keys() and set(results.values()) == {"85", "115"}, items
    assert text.replace(" ", "") == "85,115", text
    print("Two Codex subagents used Dotori and the parent combined their answers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--codex", default="codex")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, server(args, draft=False) as port:
        with ThreadingHTTPServer((HOST, 0), Probe) as bridge:
            bridge.dotori_port = port
            threading.Thread(target=bridge.serve_forever, daemon=True).start()
            try:
                exercise(args.codex, bridge.server_port, Path(tmp))
            finally:
                bridge.shutdown()
