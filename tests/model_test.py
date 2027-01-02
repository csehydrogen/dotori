"""Exercise the real GGUF and Metal graph via Chat Completions and Responses."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event
import time

from http_test import HOST, CHAT, RESPONSES, chat, request, response

CHECKPOINT_STEP = 32
SAMPLED_LIMIT = 97
LONG_LIMIT = 288  # Commit over a full page of decode state.
COUNT_PROMPT = "Count from 1 to 300. One integer per line."
DRAFT_NAME = "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"


@contextmanager
def server(args, draft, stderr=None, *, cache=True, context=None, batch=None, mtp_tokens=None):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command = [args.binary, "serve", "--port", str(port), "--model", args.model]
    if context is not None:
        command.extend(["--ctx", str(context)])
    if batch is not None:
        command.extend(["--batch", str(batch)])
    if not cache:
        command.append("--no-cache")
    if draft is False:
        command.append("--no-mtp")
    elif draft and args.mtp:
        command.extend(["--mtp", args.mtp])
    if mtp_tokens is not None:
        command.extend(["--mtp-tokens", str(mtp_tokens)])
    with subprocess.Popen(command, stderr=stderr) as process:
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("dotori exited during startup")
                try:
                    ready = request(port, "/health")[0] == 200
                except ConnectionRefusedError:
                    ready = False
                if ready:
                    yield port
                    return
                time.sleep(.1)
            raise TimeoutError("dotori failed to start")
        finally:
            process.terminate()


def sse_packets(data, *, chat_stream=False):
    lines = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
    if chat_stream:
        assert lines.pop() == "[DONE]"
    return [json.loads(line) for line in lines]


def ask(port, prompt, stream):
    body = chat(prompt, temperature=0, max_tokens=256, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    status, mime, data = request(port, CHAT, body, timeout=300)
    assert status == 200, data[:512]
    if stream:
        assert mime == "text/event-stream"
        packets = sse_packets(data, chat_stream=True)
        for packet in packets:
            assert "error" not in packet, packet
        usage = packets.pop()["usage"]
        choices = [packet["choices"][0] for packet in packets]
        text = "".join(choice["delta"].get("content", "") for choice in choices)
        blocks = [c["delta"]["reasoning_content"] for c in choices if "reasoning_content" in c["delta"]]
        finish = choices[-1]["finish_reason"]
    else:
        assert mime == "application/json"
        reply = json.loads(data)
        usage = reply["usage"]
        choice = reply["choices"][0]
        text = choice["message"]["content"]
        blocks = [choice["message"].get("reasoning_content")]
        finish = choice["finish_reason"]
    print(f"{mime} {usage} {finish} {text!r}", flush=True)
    assert finish == "stop" and text.strip()
    assert "[THINK]" not in text and "[/THINK]" not in text
    if usage.get("completion_tokens_details", {}).get("reasoning_tokens"):
        assert len(blocks) == 1 and isinstance(blocks[0], str) and blocks[0], "missing chat reasoning"
    assert 0 < usage["completion_tokens"] <= 256
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    return text, usage


def tool_roundtrip(port):
    tool = {"type": "function", "name": "get_temperature", "description": "Current temperature in Celsius.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
    history = [{"role": "user", "content": "Use get_temperature for Tokyo. Reply with the exact number only."}]

    def turn():
        body = response(history, tools=[tool], stream=True, temperature=0, max_output_tokens=256)
        status, mime, data = request(port, RESPONSES, body, timeout=300)
        assert status == 200 and mime == "text/event-stream", data[:512]
        events = sse_packets(data)
        assert events[-1]["type"] == "response.completed", events[-1]
        result = events[-1]["response"]
        assert [e["item"] for e in events if e["type"] == "response.output_item.done"] == result["output"]
        return result["output"], result["usage"]

    output, first_usage = turn()
    call, = [item for item in output if item["type"] == "function_call"]
    assert call["name"] == tool["name"] and json.loads(call["arguments"]) == {"city": "Tokyo"}, call
    # Only the tool output supplies this synthetic reading. Replay the exact model-generated call ID.
    history.extend(output)
    history.append({"type": "function_call_output", "call_id": call["call_id"],
                    "output": json.dumps({"temperature_c": 17.625})})
    reply, second_usage = turn()
    assert first_usage["input_tokens_details"]["cached_tokens"] == 0, first_usage
    cached = second_usage["input_tokens_details"]["cached_tokens"]
    assert cached == (first_usage["input_tokens"] - 1) // CHECKPOINT_STEP * CHECKPOINT_STEP, second_usage
    message, = [item for item in reply if item["type"] == "message"]
    text = message["content"][0]["text"]
    assert re.search(r"\b17\.625\b", text), reply
    history.extend(reply)
    history.append({"role": "user", "content": "Repeat your answer."})

    def input_tokens(**options):
        body = response(history, tools=[tool], temperature=0, max_output_tokens=1, **options)
        status, _, data = request(port, RESPONSES, body, timeout=300)
        assert status == 200, data[:512]
        return json.loads(data)["usage"]["input_tokens"]

    blocks = [item for item in history if item.get("type") == "reasoning"]
    assert blocks and all("encrypted_content" not in item and item["content"][0]["type"] == "reasoning_text"
                          and item["content"][0]["text"] for item in blocks)
    # Re-encoding generated text can change BPE boundaries. Verify replay
    # against the same history with reasoning omitted by the client.
    full = input_tokens()
    current = input_tokens(reasoning={"context": "current_turn"})
    history[:] = [item for item in history if item.get("type") != "reasoning"]
    assert current == input_tokens() and full >= current + 3 * len(blocks)
    print(f"Responses tool {call['name']}({call['arguments']}) returned {text!r}", flush=True)
    return call["arguments"], text, first_usage, second_usage


def greedy_response(port, prompt, limit):
    body = response(prompt, temperature=0, max_output_tokens=limit)
    status, _, data = request(port, RESPONSES, body, timeout=300)
    assert status == 200, data[:512]
    return json.loads(data)


def continuation_history(result):
    return [{"role": "user", "content": COUNT_PROMPT}, *result["output"],
            {"role": "user", "content": "Continue."}]


def continuation_replay(args, have_draft):
    # Match the single-row decode kernels during cold prefill. Larger
    # chunks can round differently and change later greedy selections.
    with server(args, False, batch=1) as port:
        original = greedy_response(port, COUNT_PROMPT, LONG_LIMIT)
        assert original["usage"]["output_tokens"] == LONG_LIMIT, original
        history = continuation_history(original)
        warm = greedy_response(port, history, 128)
        cached = warm["usage"]["input_tokens_details"]["cached_tokens"]
        assert cached == original["usage"]["total_tokens"] - 1, warm["usage"]
    with server(args, False, batch=1, cache=False) as port:
        cold = greedy_response(port, history, 128)
        assert cold["usage"]["input_tokens_details"]["cached_tokens"] == 0

    def comparable(result):
        # Only output IDs and cache usage should differ across engines.
        items = [{k: v for k, v in item.items() if k != "id"} for item in result["output"]]
        assert any(item["type"] == "message" and item["content"][0]["text"] for item in items), items
        usage = {k: v for k, v in result["usage"].items() if k != "input_tokens_details"}
        return result["status"], result["incomplete_details"], items, usage

    assert comparable(warm) == comparable(cold), "restored continuation changed the greedy response"
    if have_draft:
        # Exercise three-token drafting, including rejected proposals.
        # Replay exactly the same history used by the uncached target above.
        with TemporaryFile(mode="w+") as log:
            with server(args, True, log, batch=1, mtp_tokens=3) as port:
                speculative = greedy_response(port, COUNT_PROMPT, LONG_LIMIT)
                assert comparable(speculative) == comparable(original)
                resumed = greedy_response(port, history, 128)
            log.seek(0)
            first = next(line for line in log if line.startswith("prompt="))
            counts = re.search(r"\baccepted=(\d+)/(\d+)\b", first)
            assert counts and 0 < int(counts[1]) < int(counts[2]), "expected draft acceptance and rejection"
        assert resumed["usage"]["input_tokens_details"]["cached_tokens"] == cached, resumed["usage"]
        assert comparable(resumed) == comparable(cold), "speculative continuation changed the greedy response"


@contextmanager
def long_response(port):
    # Compare an isolated greedy generation with the same turn while other
    # sequences join and leave its decode batch.
    reference = greedy_response(port, COUNT_PROMPT, LONG_LIMIT)
    assert reference["usage"]["output_tokens"] == LONG_LIMIT, reference
    continuation = greedy_response(port, continuation_history(reference), 4)["usage"]
    assert continuation["input_tokens_details"]["cached_tokens"] == reference["usage"]["total_tokens"] - 1
    body = response(COUNT_PROMPT, temperature=0, max_output_tokens=LONG_LIMIT, stream=True)
    with closing(HTTPConnection(HOST, port, timeout=300)) as conn:
        conn.request("POST", RESPONSES, json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as stream:
            assert stream.status == 200 and stream.readline() == b"event: response.created\n"
            # Wait for real decode work before a peer can switch this
            # sequence from speculative verification to shared decoding.
            start = bytearray()
            for line in stream:
                start.extend(line)
                if line == b"event: response.output_text.delta\n":
                    break
            else:
                raise AssertionError("no visible tokens in the counting stream")
            yield
            events = sse_packets(start + stream.read())
    assert events[-1]["type"] == "response.incomplete", events[-1]
    result = events[-1]["response"]
    assert result["usage"] == reference["usage"], result["usage"]

    def contents(response):
        return [(item["type"], item.get("content")) for item in response["output"]]

    assert contents(result) == contents(reference)
    # The batched generation ended in target-only mode. Replaying all its
    # output can reuse the prompt and every decoded token except the last
    # sample, which has not been fed through the model yet.
    usage = greedy_response(port, continuation_history(result), 1)["usage"]
    assert usage["input_tokens_details"]["cached_tokens"] == result["usage"]["total_tokens"] - 1, usage


def secret_prompt(word, padding):
    return (f"The secret word is {word}. Ignore this padding:" + " red" * padding +
            "\nReply with the secret word only.")


def wide_prefill(args, draft):
    # One full chunk crosses from dense to sparse attention. The final row
    # uses decode scratch, both cold and after restoring the checkpoint.
    batch = 8192
    with server(args, draft, batch=batch) as port:
        prompt = secret_prompt("MAPLE", batch + 1 - 34)
        cold, usage = ask(port, prompt, False)
        assert "MAPLE" in cold.upper() and usage["prompt_tokens"] == batch + 1, usage
        warm, usage = ask(port, prompt, True)
        assert warm == cold and usage["prompt_tokens_details"]["cached_tokens"] == batch, usage


def prefix_cache(port, draft):
    # The distinguishing word is before the first checkpoint. A wrong hit would
    # carry the other request's recurrent state through the identical padding.
    def turn(text, word, expected=0, *, stream=False):
        answer, usage = ask(port, text, stream)
        assert word in answer.upper(), answer
        cached = usage.pop("prompt_tokens_details", {}).get("cached_tokens", 0)
        assert cached == expected < usage["prompt_tokens"], (cached, expected, usage)
        return answer, usage

    # Exercise sparse attention with a 32-token checkpoint tail, then a one-token tail.
    original, other = secret_prompt("MAPLE", 2142), secret_prompt("BIRCH", 127)
    cold = turn(original, "MAPLE")
    short = turn(other, "BIRCH")
    assert cold[1]["prompt_tokens"] == 2176 and short[1]["prompt_tokens"] == 161
    warm = turn(original, "MAPLE", 2176 - CHECKPOINT_STEP, stream=True)
    assert warm == cold, (warm, cold)
    assert turn(other, "BIRCH", 160, stream=True) == short
    # Mix sparse and dense attention, JSON and SSE, and both API routes.
    with long_response(port), ThreadPoolExecutor(max_workers=1) as pool:
        sparse = pool.submit(turn, original, "MAPLE", 2176 - CHECKPOINT_STEP, stream=True)
        assert turn(other, "BIRCH", 160) == short
        assert sparse.result() == cold
        # A new request must join the existing stream after both peers finish.
        assert turn(other, "BIRCH", 160, stream=True) == short
    # Extending the message replaces [/INST] at token 160, already read by the draft.
    extended = turn(other + " Use uppercase letters.", "BIRCH", 0 if draft else 160)
    return cold, short, extended


def cold_siblings(port):
    # Both requests arrive before a checkpoint exists. Only one computes the shared prefix.
    def sibling(number):
        prompt = " pad" * 256 + f"\nWhat is {number} times 5? Reply with the number only."
        answer, usage = ask(port, prompt, False)
        assert answer.strip() == str(number * 5), answer
        return usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(sibling, [17, 23])) == [0, 256]


def concurrent_compaction(port):
    # Identical history, tool name and cache hint. Different catalog lengths
    # identify which thread supplied the schemas without relying on generated text.
    history = [{"role": "user", "content": "Check this value." + " pad" * 96},
               {"type": "function_call", "name": "lookup", "arguments": "{}", "call_id": "c"},
               {"type": "function_call_output", "call_id": "c", "output": "42"}]
    summary = history + [{"role": "user", "content": "Summarize our progress."}]
    # Neither a session ID nor a thread ID alone identifies the right checkpoint.
    scopes = [dict(installation_id="local", session_id=s, thread_id=t, context_window_id="window")
              for s, t in (("first", "a"), ("first", "b"), ("second", "a"))]
    catalogs = [[dict(type="function", name="lookup", description=" description" * length)]
                for length in (1, 65, 129)]

    def run(messages, scope=None, kind="compaction", limit=1, **options):
        if scope:
            metadata = json.dumps(dict(scope, request_kind=kind))
            options["client_metadata"] = {"x-codex-turn-metadata": metadata}
        # Exercise concurrent prefill without changing the decode batching checks.
        body = response(messages, temperature=0, max_output_tokens=limit, prompt_cache_key="shared", **options)
        status, _, data = request(port, RESPONSES, body, timeout=300)
        assert status == 200, data[:512]
        result = json.loads(data)
        assert result["tools"] == options.get("tools", []), result
        usage = result["usage"]
        return usage["input_tokens"], usage["input_tokens_details"]["cached_tokens"]

    with ThreadPoolExecutor(max_workers=len(scopes)) as pool:
        turns = [pool.submit(run, history, scope, "turn", tools=tools)
                 for scope, tools in zip(scopes, catalogs)]
        sizes = [future.result() for future in turns]
        # Interleave compactions with omitted and explicitly empty catalogs.
        summaries = [pool.submit(run, summary, scope, **options)
                     for scope, options in zip(scopes, ({"tools": []}, {}, {"tools": []}))]
        compacted = [future.result() for future in summaries]

    assert all(b[0] - a[0] > CHECKPOINT_STEP for a, b in zip(sizes, sizes[1:])), sizes
    for (original, cold), (total, cached), tools in zip(sizes, compacted, catalogs):
        assert cold == 0 and cached == (original - 1) // CHECKPOINT_STEP * CHECKPOINT_STEP, (sizes, compacted)
        # Explicitly disabling tools keeps the same prompt for other clients.
        explicit, reused = run(summary, tools=tools, tool_choice="none")
        assert explicit == total and reused >= cached, (total, cached, explicit, reused)

    # A scope mismatch or a change before the checkpoint must never add a catalog.
    bare, miss = run(summary, dict(scopes[0], context_window_id="other"))
    assert miss == 0 and bare < compacted[0][0], (bare, miss, compacted)
    assert run(summary)[0] == bare
    for key in ("installation_id", "session_id", "thread_id"):
        assert run(summary, {**scopes[0], key: "other"})[0] == bare, key
    changed = [{"role": "user", "content": "Correction." + " pad" * 96}] + summary[1:]
    total, cached = run(changed, scopes[0])
    assert cached == 0 and total == run(changed)[0], (total, cached)

    # A second thread can hit all saved KV while presenting its own catalog.
    # An edit in the unsaved last batch must still prevent implicit replay.
    other = dict(scopes[0], thread_id="duplicate")
    assert run(history, other, "turn", tools=catalogs[0])[1] == compacted[0][1]
    edited = [history[0], history[1], dict(history[2], output="43"), summary[-1]]
    assert run(edited, other)[0] == run(edited)[0]
    assert run(summary, other)[0] == compacted[0][0]
    # Alternate between speculative and short turns in the same scope.
    # Even a full KV hit must rebind the catalog when the mode changes.
    for limit in (4, 1):
        run(history, other, "turn", limit=limit, tools=catalogs[0])
        assert run(summary, other)[0] == compacted[0][0]
    # Explicit replacement or removal supersedes any earlier definitions.
    assert run(summary, other, tools=catalogs[1])[0] == compacted[1][0]
    assert run(summary, other)[0] == compacted[1][0]
    run(summary, other, "turn", tools=[])
    assert run(summary, other)[0] == bare

    # Single-call guidance precedes the catalog and must survive both forms of text-only replay.
    original, cold = run(history, other, "turn", tools=catalogs[0], parallel_tool_calls=False)
    total, cached = run(summary, other, parallel_tool_calls=False)
    assert cold == 0 and cached == (original - 1) // CHECKPOINT_STEP * CHECKPOINT_STEP, (original, cold, cached)
    explicit, reused = run(summary, tools=catalogs[0], tool_choice="none", parallel_tool_calls=False)
    assert explicit == total and reused >= cached, (total, cached, explicit, reused)
    # A compaction may omit the flag too. Removing tools drops their guidance.
    assert run(summary, other)[0] == total
    original, _ = run(history, other, "turn", tools=[], parallel_tool_calls=False)
    total, cached = run(summary, other, parallel_tool_calls=False)
    assert total == bare and cached >= (original - 1) // CHECKPOINT_STEP * CHECKPOINT_STEP, (total, cached)
    print(f"Concurrent compaction (input, cached): {compacted}, no catalog: {bare}", flush=True)


def aligned_prefix(port):
    # The fourth page should be private while the first three stay shared.
    for cached in (0, 768):
        status, _, data = request(port, CHAT, chat(" green" * 754, max_tokens=1), timeout=300)
        assert status == 200, data[:512]
        usage = json.loads(data)["usage"]
        assert usage["prompt_tokens"] == 769, usage
        assert usage.get("prompt_tokens_details", {}).get("cached_tokens", 0) == cached, usage


def exercise(port, draft):
    english = "What is 6 times 7? Reply with the number only."
    korean = "다음 문장을 읽고 질문에 한국어 한 단어로 답하세요. 다람쥐가 도토리를 주웠어요. 다람쥐가 주운 것은 무엇인가요?"
    answer = ask(port, english, False)
    assert re.search(r"\b42\b", answer[0])
    second = ask(port, korean, True)
    assert "도토리" in second[0] and second[1]["prompt_tokens"] >= 32
    # State must reset across unrelated requests and transport modes.
    assert ask(port, english, True) == answer
    return answer, second, tool_roundtrip(port), prefix_cache(port, draft)


def context_limits(args, draft=False):
    # Exercise the true generation boundary cheaply, including hidden output.
    context = 47 if draft else 64
    with server(args, draft, context=context) as port:
        # Restore the 20-token catalog if explicit limits still fit. Omitted
        # limits use the context remaining after catalog restoration.
        history = [dict(role="user", content="Hello.")]

        def run(kind, limit=None, extra=0):
            scope = dict(installation_id="app", session_id="s", thread_id="t", context_window_id="w",
                         request_kind=kind)
            tools = [dict(type="function", name="lookup")] if kind == "turn" else []
            summary = history + [dict(role="assistant", content="Hi."),
                                 dict(role="user", content="Summarize." + " red" * extra)]
            body = response(history if tools else summary, tools=tools,
                            client_metadata={"x-codex-turn-metadata": json.dumps(scope)})
            if limit is not None:
                body.update(temperature=0, max_output_tokens=limit)
            status, _, data = request(port, RESPONSES, body, timeout=300)
            assert status == 200, data[:512]
            return json.loads(data)["usage"]

        available = context - 45
        # Start with a speculative turn before any target-only checkpoints exist.
        # Its short summary must build fresh KV without replacing the turn's catalog.
        turn_limits = (4, 1) if draft else (1,)
        for limit in turn_limits:
            assert run("turn", limit)["input_tokens"] == 37
            assert run("compaction", available + 1)["input_tokens"] == 25
            first = run("compaction", available)
            assert first["input_tokens"] == 45, first
            expected_cache = 0 if limit == 4 else CHECKPOINT_STEP
            assert first["input_tokens_details"]["cached_tokens"] == expected_cache, first
            # At context 47 the restored prompt leaves only two tokens, then one.
            for extra in (0, 1):
                usage = run("compaction", extra=extra)
                assert usage["input_tokens"] == 45 + extra and usage["total_tokens"] <= context, usage
                assert usage["input_tokens_details"]["cached_tokens"] == CHECKPOINT_STEP, usage

        status, _, data = request(port, RESPONSES, response(COUNT_PROMPT, temperature=0), timeout=300)
        result = json.loads(data)
        assert status == 200 and result["status"] == "incomplete", result
        assert result["usage"]["total_tokens"] == context, result
        assert result["incomplete_details"]["reason"] == "max_output_tokens", result
        status, _, data = request(port, CHAT, chat(" red" * 64))
        assert status == 400 and json.loads(data)["error"]["code"] == "context_length_exceeded", data


def cancel_prefill(port):
    headers = {"Content-Type": "application/json"}
    with closing(HTTPConnection(HOST, port, timeout=300)) as queued:
        with closing(HTTPConnection(HOST, port, timeout=300)) as active:
            # Admit a prompt beyond the former 32K limit, then cancel early.
            body = chat(" red" * 65536, stream=True)
            active.request("POST", CHAT, json.dumps(body), headers)
            with active.getresponse() as stream:
                # The role event confirms admission of the long request.
                assert stream.status == 200 and b'"role":"assistant"' in stream.readline()
                queued.request("POST", CHAT, json.dumps(chat(max_tokens=1)), headers)
        with queued.getresponse() as response:
            assert response.status == 200
            assert json.load(response)["usage"]["completion_tokens"] == 1


def check_batching(output):
    # Completion order and shared decode steps verify overlap without wall-clock thresholds.
    rows = [dict(re.findall(r"\b(\w+)=(\d+)\b", line)) for line in output.splitlines()]
    shared = [row for row in rows if int(row.get("batched_steps", 0))]
    assert len(shared) == 6 and int(shared[3]["generated"]) == LONG_LIMIT, shared
    assert max(int(row["peak_batch"]) for row in shared) == 3, shared
    assert all(int(row["peak_batch"]) == 2 for row in shared[4:]), shared


def check_mtp(output):
    counts = []
    transitioned = full_depth = False
    for line in output.splitlines():
        generated = re.search(r"\bgenerated=(\d+)\b", line)
        # Shared steps switch to target-only decoding.
        if not generated or int(generated[1]) < 3:
            continue
        counters = re.search(r"\baccepted=(\d+)/(\d+) proposals=(\d+) verified_steps=(\d+)\b", line)
        if "batched_steps=0 " not in line:
            if int(generated[1]) == LONG_LIMIT and counters:
                transitioned = True
            continue
        assert counters, f"missing MTP counters for {line}"
        accepted, tested, proposals, steps = map(int, counters.groups())
        # A mismatch skips comparisons. The final round can have fewer than three proposals.
        assert 0 < steps <= tested <= proposals <= 3 * steps, line
        assert 0 <= accepted <= tested and tested - accepted <= steps, line
        if int(generated[1]) == SAMPLED_LIMIT:
            full_depth = proposals > 2 * steps
        counts.append((accepted, tested))
    assert full_depth, "default sampling never proposed three tokens"
    assert transitioned, "no transition from speculation to shared decoding"
    assert any(accepted for accepted, _ in counts), "no MTP proposals accepted"
    assert any(accepted < tested for accepted, tested in counts), "no MTP proposals rejected"


def run_model(args, draft):
    lines = []
    disconnected = Event()

    def capture(fd):
        with os.fdopen(fd, encoding="utf-8", errors="replace") as log:
            for line in log:
                sys.stderr.write(line)
                lines.append(line)
                if line.startswith("cancelled prefill="):
                    disconnected.set()

    reader, writer = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as pool, os.fdopen(writer, "w") as log:
        capture_task = pool.submit(capture, reader)
        with server(args, draft, stderr=log) as port:
            status, _, data = request(port, "/v1/codex/models")
            info = json.loads(data)["models"][0]
            limit = info["max_context_window"]
            assert status == 200 and limit == 1048576, limit
            assert info["context_window"] == 262144, info
            status, _, data = request(port, RESPONSES, response(" red" * limit), timeout=60)
            assert status == 400 and json.loads(data)["error"]["code"] == "context_length_exceeded", data
            # Inside the model window but beyond this setup's entire physical
            # KV capacity. Waiting for another request could never help.
            status, _, data = request(port, RESPONSES, response(" red" * 1000000), timeout=60)
            error = json.loads(data)["error"]
            assert status == 400 and error["code"] == "context_length_exceeded" and "KV" in error["message"]
            answers = exercise(port, draft)
            # Omit both sampling controls so this exercises server defaults.
            sampled = response(COUNT_PROMPT, max_output_tokens=SAMPLED_LIMIT)
            status, _, data = request(port, RESPONSES, sampled, timeout=300)
            assert status == 200 and json.loads(data)["usage"]["output_tokens"] == SAMPLED_LIMIT, data
            cold_siblings(port)
            concurrent_compaction(port)
            aligned_prefix(port)
            cancel_prefill(port)
            # The short peer may finish before the disconnected sequence leaves its slot.
            assert disconnected.wait(timeout=30), "server did not report prefill cancellation"
    capture_task.result()
    output = "".join(lines)
    assert " | batch 2048 | slots 3 | " in output, "unexpected prefill or concurrency default"
    line = next(line for line in lines if line.startswith("Memory:"))
    memory = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    assert memory["budget"] == 56 << 30 and 262144 < memory["kv_positions"] < limit, memory
    assert memory["kv_bytes"] == memory["kv_positions"] * (9 if draft else 8) * 2560, memory
    assert str(memory["kv_positions"]) in error["message"]
    assert memory["kv_pages"] * 256 == memory["kv_positions"]
    page = os.sysconf("SC_PAGE_SIZE")
    scores = memory["kv_positions"] * 4 * (4 if draft else 1)
    assert memory["index_scratch"] == 2 * ((scores + page - 1) // page) * page, memory
    costs = ["fixed", "host_reserve", "index_scratch", "kv_bytes"]
    assert sum(memory[key] for key in costs) <= memory["budget"], memory
    # Count processed tokens so this check is independent of GPU speed.
    cancelled = re.search(r"cancelled prefill=(\d+)/(\d+)", output)
    assert cancelled and 0 < int(cancelled[1]) < int(cancelled[2]), "prefill ran to completion"
    assert int(cancelled[2]) > 65536, cancelled
    capacities = [int(n) for n in re.findall(r"kv_capacity=(\d+)", output)]
    assert min(capacities) == 256 and 2176 <= max(capacities) < 4096, capacities
    assert re.search(r"prompt=769 cached=768 .*kv_capacity=1024\b", output), output
    check_batching(output)
    if draft:
        assert "MTP draft_tokens=3" in output
        check_mtp(output)
    else:
        assert "MTP off" in output and "accepted=" not in output
    return answers


def kernel_compatibility(args):
    # A stale file can still export the expected kernel names with different
    # buffer bindings. Reject it during compilation, even on the decode path.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        cmd = [args.binary, "run", "--model", args.model, "--prompt", "Hi", "--max-tokens", "1",
               "--batch", "1", "--no-mtp", "--kernels", directory]
        for name in ("iq_tables.metal", "linear.metal", "nano.metal"):
            (root / name).write_bytes((Path("kernels") / name).read_bytes())
        for name in ("linear", "nano"):
            path = root / f"{name}.metal"
            source = path.read_text()
            marker = f"DOTORI_{name.upper()}_ABI"
            for version in ("", f"#define {marker} 999"):
                path.write_text(f"{source}\n#undef {marker}\n{version}\n")
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                assert result.returncode == 1 and f"Incompatible {path.name} ABI" in result.stderr, result
                assert "Metal:" not in result.stderr and not result.stdout, result
            path.write_text(source)


def draft_options(args):
    # A metadata-compatible GGUF with an empty tensor table must fail before
    # the first generation. This fixture also works with only the main model.
    from struct import pack

    def string(value):
        return pack("<Q", len(value)) + value.encode()

    metadata = {"block_count": 41, "embedding_length": 3072, "vocab_size": 262144, "expert_count": 512,
                "expert_used_count": 10, "attention.indexer.top_k": 2048, "attention.head_count": 16,
                "ssm.group_count": 24, "ssm.state_size": 128, "hyper_connection.count": 3,
                "context_length": 1048576}
    incomplete = b"GGUF" + pack("<IQQ", 3, 0, len(metadata) + 2)
    incomplete += string("general.architecture") + pack("<I", 8) + string("nemochonk")
    incomplete += string("nemochonk.expert_weights_scale") + pack("<If", 6, 3.16)
    for key, value in metadata.items():
        incomplete += string("nemochonk." + key) + pack("<II", 4, value)

    with TemporaryDirectory() as directory:
        main = Path(directory) / "main.gguf"
        main.symlink_to(Path(args.model).resolve())
        cmd = [args.binary, "run", "--model", str(main), "--prompt", "Hi", "--max-tokens", "1"]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=True)
        assert "MTP off" in result.stderr, result.stderr
        missing = str(main.with_name(DRAFT_NAME))
        for flags, message in ((["--batch", "49153"], "batch 1..49152"),
                               (["--mtp", missing], missing), (["--mtp-tokens", "4"], "--mtp-tokens"),
                               (["--no-mtp", "--mtp", missing], "cannot be combined"),
                               (["--mtp-tokens", "1", "--no-mtp"], "cannot be combined")):
            result = subprocess.run(cmd + flags, capture_output=True, text=True, timeout=300)
            assert result.returncode == 1 and message in result.stderr, result

        probe = argparse.Namespace(binary=args.binary, model=str(main))
        draft = main.with_name(DRAFT_NAME)
        for data, reason in ((b"corrupt", "expected a regular file with a header"),
                             (incomplete, "missing tensor token_embd.weight")):
            draft.write_bytes(data)
            required = subprocess.run(cmd + ["--mtp", str(draft)], capture_output=True, text=True, timeout=300)
            assert required.returncode == 1 and reason in required.stderr, required
            with (main.parent / "server.log").open("w+") as log:
                with server(probe, None, stderr=log):
                    pass  # The helper checks /health before yielding.
                log.seek(0)
                output = log.read()
            assert "ignoring auto-discovered draft" in output and reason in output and "MTP off" in output, output
            memory = next(line for line in output.splitlines() if line.startswith("Memory:"))
            fields = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", memory)}
            assert fields["kv_bytes"] == fields["kv_positions"] * 8 * 2560, fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--mtp")
    choice.add_argument("--no-mtp", action="store_true")
    args = parser.parse_args()
    kernel_compatibility(args)
    draft_options(args)
    expected = run_model(args, False)
    context_limits(args)
    have_draft = bool(args.mtp) or (not args.no_mtp and Path(args.model).with_name(DRAFT_NAME).is_file())
    wide_prefill(args, have_draft)
    continuation_replay(args, have_draft)
    if have_draft:
        context_limits(args, True)
        actual = run_model(args, True)
        assert actual == expected, "greedy output or token counts changed with MTP"
    print("Model API checks passed")
