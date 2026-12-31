"""Exercise a local Codex client directly against Dotori's native Responses endpoint."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile

from http_test import HOST
from model_test import server


def exercise(cli, port, root):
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
    _, items, text = run("--ephemeral", "--subagents", "Run two subagents in parallel on 17 times 5 "
                         "and 23 times 5. Tell each to answer only with digits. "
                         "Use wait_agent to collect both results. "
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
        exercise(args.codex, port, Path(tmp))
