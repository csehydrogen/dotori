"""Stream real Responses requests and reconcile each group with the Metal worker log."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from threading import Barrier, Event
from time import perf_counter

from http_test import HOST, RESPONSES


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signature(replies):
    # Keep completed reasoning, visible output, stop status and token counts.
    return fingerprint([(r["status"], r["usage"],
                         [{k: v for k, v in item.items() if k != "id"} for item in r["output"]])
                        for r in replies])


def read_stream(stream, start, visible):
    text_at = tool_at = None
    previous_text = max_gap = None
    done = []
    deltas = {}
    terminal = None
    sequence = 0
    for line in stream:
        if not line.startswith(b"data: "):
            continue
        elapsed = perf_counter() - start
        event = json.loads(line[6:])
        if terminal is not None or event["sequence_number"] != sequence:
            raise ValueError("Unexpected event order")
        sequence += 1
        kind = event["type"]
        if kind == "response.output_text.delta" and event["delta"]:
            key = (event["output_index"], event["content_index"])
            deltas.setdefault(key, []).append(event["delta"])
            if text_at is None:
                text_at = elapsed
                visible.set()
            if previous_text is not None:
                max_gap = max(max_gap or 0, elapsed - previous_text)
            previous_text = elapsed
        elif kind == "response.output_item.done":
            item = event["item"]
            if event["output_index"] != len(done):
                raise ValueError("Unexpected completed output index")
            for index, part in enumerate(item.get("content", [])):
                key = (event["output_index"], index)
                if part["type"] == "output_text" and "".join(deltas.pop(key, ())) != part["text"]:
                    raise ValueError(f"Streamed text differs from completed output at {key}")
            done.append(item)
            if item["type"] == "function_call" and tool_at is None:
                tool_at = elapsed
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            terminal = event["response"]
            if kind != "response." + terminal["status"] or terminal["error"]:
                raise RuntimeError(f"Generation failed: {terminal['error']}")
    if not terminal or done != terminal["output"]:
        raise ValueError("Missing terminal event or inconsistent output items")
    if deltas:
        raise ValueError("Unexpected text deltas outside completed output parts")
    return terminal, text_at, tool_at, max_gap


def send(port, payload, ready, visible, wait):
    with closing(HTTPConnection(HOST, port, timeout=900)) as conn:
        ready.wait(timeout=30)
        if wait and not visible.wait(timeout=900):
            raise TimeoutError("Background generation produced no text")
        start = perf_counter()
        try:
            conn.request("POST", RESPONSES, payload, {"Content-Type": "application/json"})
            with conn.getresponse() as stream:
                if stream.status != 200 or stream.getheader("Content-Type") != "text/event-stream":
                    raise RuntimeError(f"HTTP {stream.status}: {stream.read(512)!r}")
                result = read_stream(stream, start, visible)
            return start, perf_counter(), *result
        finally:
            # Also unblock a staggered peer if this request fails.
            visible.set()


def engine_rows(log, offset):
    # All responses have finished. Read only the corresponding log records,
    # without moving the file offset shared with the server process.
    fd = log.fileno()
    lines = os.pread(fd, os.fstat(fd).st_size - offset, offset).decode().splitlines()
    rows = []
    for line in lines:
        if not line.startswith("prompt="):
            continue
        row = {}
        for field in line.split():
            key, value = field.split("=")
            if key == "accepted":
                row["accepted"], row["tested"] = map(int, value.split("/"))
            else:
                row[key] = float(value) if key.endswith(("_s", "_tps")) else int(value)
        rows.append(row)
    return rows


def stage(port, log, requests, stagger=False):
    if stagger and len(requests) != 2:
        raise ValueError("Staggering requires a background and a foreground turn")
    payloads = [json.dumps({**body, "stream": True}).encode() for body in requests]
    ready, visible = Barrier(len(requests)), Event()
    offset = os.fstat(log.fileno()).st_size
    with ThreadPoolExecutor(len(requests)) as pool:
        futures = [pool.submit(send, port, data, ready, visible, stagger and i > 0)
                   for i, data in enumerate(payloads)]
        replies = [future.result() for future in futures]
    start = min(r[0] for r in replies)
    wall = max(r[1] for r in replies) - start
    # The log is in completion order, which need not match submission order.
    rows = engine_rows(log, offset)
    records, outputs = [], []
    for begin, end, response, text_at, tool_at, max_gap in replies:
        usage = response["usage"]
        prompt, generated = usage["input_tokens"], usage["output_tokens"]
        cached = usage["input_tokens_details"]["cached_tokens"]
        if not (0 <= cached < prompt and generated > 0 and usage["total_tokens"] == prompt + generated):
            raise ValueError(f"Invalid usage: {usage}")
        records.append({"start_s": begin - start, "elapsed_s": end - begin,
                        "first_text_s": text_at, "first_tool_s": tool_at, "max_text_gap_s": max_gap,
                        "prompt": prompt, "cached": cached, "generated": generated,
                        "reasoning": usage["output_tokens_details"]["reasoning_tokens"]})
        outputs.append(response)

    def counts(entries):
        return sorted((r["prompt"], r["cached"], r["generated"]) for r in entries)

    if counts(rows) != counts(records):
        raise ValueError(f"Engine and client token counts differ: {counts(rows)} vs {counts(records)}")
    return {"wall_s": wall, "requests": records, "engine": rows}, outputs
