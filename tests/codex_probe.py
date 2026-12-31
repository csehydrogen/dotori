"""Exercise a local Codex client directly against Dotori's native Responses endpoint."""
import argparse
from contextlib import nullcontext
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time

from http_test import HOST, request
from model_test import server


SUBAGENT_PROMPT = ("Please launch two subagents in parallel. Ask one to calculate 17 times 5 and the other "
                   "to calculate 23 times 5. Each should reply with digits only. Use wait_agent to collect "
                   "both answers, then report them together.")


def check_subagents(items, text):
    agents = set()
    results = {}
    for item in items:
        if item["type"] != "collab_tool_call":
            continue
        if item["tool"] == "spawn_agent":
            agent, = item["receiver_thread_ids"]
            assert item["status"] == "completed" and agent and agent not in agents, item
            agents.add(agent)
        elif item["tool"] == "wait":
            # The first wait can finish as soon as one child has a result.
            assert len(agents) == 2 and item["status"] == "completed", items
            for agent, state in item["agents_states"].items():
                if state["status"] == "completed":
                    assert agent in item["receiver_thread_ids"], item
                    results[agent] = state["message"].strip()
    assert len(agents) == 2 and agents == results.keys() and set(results.values()) == {"85", "115"}, items
    # The parent may report equations or use prose instead of a comma-separated pair.
    assert {"85", "115"} <= set(re.findall(r"\b\d+(?:\.\d+)?\b", text)), text


def exercise(cli, port, root, subagents_only=False, repeat=1):
    home, work, scratch = root / "codex", root / "work", root / "tmp"
    for folder in (home, work, scratch):
        folder.mkdir()
    env = dict(HOME=str(root), CODEX_HOME=str(home), TMPDIR=str(scratch), PATH=os.environ["PATH"],
               LANG="en_US.UTF-8", TERM="dumb", NO_PROXY=HOST)
    catalog = Path(__file__).resolve().parents[1] / "tools" / "codex-models.json"
    models = json.loads(catalog.read_text())
    models["models"][0]["context_window"] = 8192  # model_test.server uses the default context.
    (home / "models.json").write_text(json.dumps(models))
    (home / "config.toml").write_text(f'''model = "dotori"
model_provider = "dotori"
model_catalog_json = {json.dumps(str(home / 'models.json'))}
web_search = "disabled"
check_for_update_on_startup = false
sandbox_mode = "read-only"
approval_policy = "never"
cli_auth_credentials_store = "file"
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

    if not subagents_only:
        code = secrets.token_hex(5)
        (work / "sample.txt").write_text(code + "\n")
        thread, items, text = run("--no-subagents", "Run exactly cat sample.txt using exec_command. "
                                   "Reply with only its contents.")
        assert any(i["type"] == "command_execution" and i["exit_code"] == 0
                   and i["aggregated_output"].strip() == code for i in items), items
        assert text == code, text
        print("Codex read the temporary file and Dotori returned its contents.", flush=True)
        resumed, items, text = run("resume", thread, "Repeat your previous answer with the prefix ACORN- "
                                   "and no other commentary. Do not use tools.")
        assert resumed == thread and text == "ACORN-" + code and len(items) == 1, items
        print("Codex resumed the session and replayed its history.", flush=True)

    # Keep the working directory stable across fresh threads so its path can match the cached prefix.
    for i in range(repeat):
        print(f"Running the two-subagent desktop prompt through Codex CLI ({i+1}/{repeat}).", flush=True)
        start = time.perf_counter()
        _, items, text = run("--ephemeral", "--subagents", SUBAGENT_PROMPT)
        elapsed = time.perf_counter() - start
        check_subagents(items, text)
        print(f"Two Codex subagents returned 85 and 115. Parent answered {text!r} in {elapsed:.2f} s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?")
    parser.add_argument("model", nargs="?")
    parser.add_argument("--port", type=int, help="Reuse a Dotori server running on 127.0.0.1.")
    parser.add_argument("--subagents-only", action="store_true", help="Skip file read and session resume.")
    parser.add_argument("--repeat", type=int, default=1, help="Run the two-subagent prompt in N fresh threads.")
    parser.add_argument("--codex", default="codex")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive.")
    if args.port is not None:
        if args.binary or args.model or not 1 <= args.port <= 65535:
            parser.error("Use --port 1..65535 without binary or model paths.")
        try:
            status, _, data = request(args.port, "/v1/models")
            available = status == 200 and any(m["id"] == "dotori" for m in json.loads(data)["data"])
        except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
            parser.error(f"Could not verify Dotori at {HOST}:{args.port} ({error}).")
        if not available:
            parser.error(f"Expected Dotori at {HOST}:{args.port}.")
        endpoint = nullcontext(args.port)
    else:
        if not args.binary or not args.model:
            parser.error("Supply both binary and model paths or use --port.")
        endpoint = server(args, draft=False)
    with tempfile.TemporaryDirectory() as tmp, endpoint as port:
        exercise(args.codex, port, Path(tmp), args.subagents_only, args.repeat)
