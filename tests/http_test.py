"""Run with python3 tests/http_test.py /path/to/http_fixture."""
from contextlib import closing
from http.client import HTTPConnection
import json
import select
import socket
import subprocess
import sys
import time
import unittest

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
TEXT = '도토리🌰\n"'
REASONING = "Synthetic 🌰\n[/THINK][TOOL_CALLS]"
HOST = "127.0.0.1"
LOOKUP = {"type": "function", "name": "lookup", "description": "Look up a term.", "strict": False,
          "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}
SEARCH = {"type": "tool_search", "execution": "client", "description": "Find a tool.",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
AGENTS = {"type": "namespace", "name": "multi_agent_v1", "description": "Agent tools",
          "tools": [{"type": "function", "name": "spawn_agent", "description": "Launch an agent.",
                     "parameters": {"type": "object", "properties": {"message": {"type": "string"}}}}]}


def chat(prompt="hello", **options):
    return {"model": "dotori", "messages": [{"role": "user", "content": prompt}], **options}


def response(prompt="hello", **options):
    return {"model": "dotori", "input": prompt, **options}


def search_output(call, tools):
    return {"type": "tool_search_output", "execution": "client", "status": "completed",
            "call_id": call["call_id"], "tools": tools}


def request(port, path, body=None, content_type="application/json", timeout=4):
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        conn.request("GET" if data is None else "POST", path, data, {"Content-Type": content_type})
        response = conn.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()
    finally:
        conn.close()


class Fixture(unittest.TestCase):
    slots = 1

    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            cls.port = sock.getsockname()[1]
        args = [] if cls.slots == 1 else [str(cls.slots)]
        cls.process = subprocess.Popen([fixture, str(cls.port), *args], stdout=subprocess.PIPE)
        cls.addClassCleanup(cls.stop)
        for _ in range(200):
            if cls.process.poll() is not None:
                raise RuntimeError("HTTP fixture exited during startup")
            try:
                if request(cls.port, "/health")[0] == 200:
                    return
            except OSError:
                pass
            time.sleep(.01)
        raise RuntimeError("HTTP fixture did not start")

    @classmethod
    def stop(cls):
        cls.process.terminate()
        cls.process.wait(timeout=4)
        cls.process.stdout.close()

    def expect_engine_event(self, name):
        self.assertTrue(select.select([self.process.stdout], [], [], 3)[0], name)
        self.assertEqual(self.process.stdout.readline(), name + b"\n")

    def call(self, body=None, status=200, path=CHAT, **options):
        actual, mime, output = request(self.port, path, body, **options)
        self.assertEqual(actual, status, output[:250])
        self.assertEqual(mime, "application/json")
        result = json.loads(output)
        if actual >= 400:
            self.assertIn("message", result["error"])
        return result


class HttpTest(Fixture):
    def stream(self, **options):
        status, mime, output = request(self.port, CHAT, chat(stream=True, **options))
        self.assertEqual(status, 200)
        self.assertEqual(mime, "text/event-stream")
        frames = output.decode().split("\n\n")
        self.assertEqual(frames[-2:], ["data: [DONE]", ""])
        self.assertTrue(all(frame.startswith("data: ") for frame in frames[:-2]))
        return [json.loads(frame[6:]) for frame in frames[:-2]]

    def events(self, body, terminal="completed"):
        status, mime, data = request(self.port, RESPONSES, {**body, "stream": True})
        self.assertEqual(status, 200, data[:250])
        self.assertEqual(mime, "text/event-stream")
        frames = data.decode().split("\n\n")
        self.assertEqual(frames.pop(), "")
        events = []
        for frame in frames:
            label, payload = frame.splitlines()
            self.assertTrue(payload.startswith("data: "))
            event = json.loads(payload[6:])
            self.assertEqual(label, "event: " + event["type"])
            self.assertEqual(event["sequence_number"], len(events))
            events.append(event)
        lifecycle = [e["type"] for e in events if "response" in e]
        self.assertEqual(lifecycle[:2], ["response.created", "response.in_progress"])
        self.assertTrue(all(kind == "response.in_progress" for kind in lifecycle[2:-1]))
        self.assertEqual(lifecycle[-1], "response." + terminal)
        final = events[-1]["response"]
        self.assertEqual(final["status"], terminal)
        self.assertEqual(events[0]["response"]["id"], final["id"])
        return events

    def test_discovery(self):
        self.assertEqual(self.call(path="/health")["status"], "ok")
        models = self.call(path="/v1/models")
        self.assertEqual(models["object"], "list")
        self.assertEqual([m["id"] for m in models["data"]], ["dotori"])
        model, = self.call(path="/v1/codex/models?client_version=0.180.0")["models"]
        self.assertEqual(model["slug"], models["data"][0]["id"])
        self.assertEqual(model["context_window"], 8192)
        self.assertEqual(model["max_context_window"], 8192)
        self.assertNotIn("effective_context_window_percent", model)
        self.assertEqual(model["truncation_policy"], {"mode": "tokens", "limit": 10000})
        self.assertEqual(model["input_modalities"], ["text"])
        self.assertIs(model["supports_search_tool"], True)
        self.assertNotIn("base_instructions", model)
        template = model["model_messages"]["instructions_template"]
        self.assertIsInstance(template, str)
        self.assertTrue(template.strip())
        self.call(status=404, path="/missing")

    def test_chat(self):
        result = self.call(chat())
        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(result["model"], "dotori")
        self.assertEqual(result["choices"], [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": TEXT}}])
        n = len(TEXT.encode())
        self.assertEqual(result["usage"], {"prompt_tokens": 3, "completion_tokens": n,
                                            "total_tokens": 3 + n})
        self.assertEqual(self.call(chat("options"))["choices"][0]["message"]["content"],
                         "user:options low 1.000000 0.005000 262144")
        reasoning = self.call(chat("reasoning"))["usage"]
        self.assertEqual(reasoning["prompt_tokens_details"]["cached_tokens"], 2)
        self.assertEqual(reasoning["completion_tokens_details"]["reasoning_tokens"], 4)
        self.assertEqual(reasoning["total_tokens"], 8)
        body = chat("options", max_completion_tokens=10, reasoning_effort="max",
                    temperature=0.5, min_p=0, top_p=1)
        body["messages"].insert(0, {"role": "system", "content": "A"})
        self.assertEqual(self.call(body)["choices"][0]["message"]["content"],
                         "system:A max 0.500000 0.000000 10")
        limited = self.call(chat(max_tokens=3))
        self.assertEqual(limited["choices"][0]["finish_reason"], "length")
        self.assertEqual(limited["choices"][0]["message"]["content"], "도")
        self.assertEqual(limited["usage"]["completion_tokens"], 3)

    def test_sse(self):
        packets = self.stream(stream_options={"include_usage": True})
        self.assertEqual(len({p["id"] for p in packets}), 1)
        self.assertTrue(all(p["object"] == "chat.completion.chunk" for p in packets))
        self.assertEqual(packets[-1]["choices"], [])
        self.assertEqual(packets[-1]["usage"], self.call(chat())["usage"])
        choices = [p["choices"][0] for p in packets[:-1]]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), TEXT)
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        limited = self.stream(max_tokens=4)
        self.assertEqual(limited[-1]["choices"][0]["finish_reason"], "length")
        self.assertNotIn("usage", limited[-1])
        self.assertEqual(limited[-2]["choices"][0]["delta"]["content"], "\ufffd")

    def test_chat_reasoning_replay(self):
        prompt = "reasoning:text"
        message = self.call(chat(prompt))["choices"][0]["message"]
        self.assertEqual(message, {"role": "assistant", "content": "answer", "reasoning_content": REASONING})
        deltas = [p["choices"][0]["delta"] for p in self.stream(prompt=prompt)]
        streamed = {"role": deltas[0]["role"],
                    "content": "".join(d.get("content", "") for d in deltas),
                    "reasoning_content": "".join(d.get("reasoning_content", "") for d in deltas)}
        self.assertEqual(streamed, message)
        user = {"role": "user", "content": "reasoning:history"}
        history = chat(prompt)["messages"] + [streamed, user]
        reply = self.call(chat(messages=history))
        self.assertEqual(reply["choices"][0]["message"]["content"], "text")
        for invalid in ({**message, "reasoning_content": 12}, {**message, "reasoning_content": ""},
                        {**user, "reasoning_content": REASONING},
                        {**message, "reasoning_encrypted_content": "unsupported"}):
            self.call(chat(messages=[invalid, user]), 400)

    def test_output_limits(self):
        expected = "user:options low 1.000000 0.005000 262144"
        for key in ("max_tokens", "max_completion_tokens"):
            with self.subTest(key=key):
                result = self.call(chat("options", **{key: 262144}))
                self.assertEqual(result["choices"][0]["message"]["content"], expected)
                self.call(chat(**{key: 262145}), 400)
        result = self.call(response("options", max_output_tokens=262144), path=RESPONSES)
        self.assertEqual(result["output"][0]["content"][0]["text"], expected)
        over_limit = self.call(response(max_output_tokens=262145), 400, path=RESPONSES)
        self.assertIsNone(over_limit["error"]["code"])

    def test_payload_size(self):
        self.call(response("a" * (1 << 20)), path=RESPONSES)
        self.call(b"a" * ((16 << 20) + 1), 413)

    def test_context_overflow(self):
        for result in (self.call(chat("too-long"), 400), self.call(response("too-long"), 400, RESPONSES),
                       self.stream(prompt="too-long")[-1]):
            self.assertEqual(result["error"]["type"], "invalid_request_error")
            self.assertEqual(result["error"]["code"], "context_length_exceeded")
        failed = self.events(response("too-long"), "failed")[-1]["response"]
        self.assertEqual(failed["error"]["code"], "context_length_exceeded")

    def test_errors(self):
        for invalid in (b"{", b"{}", b"null", b"[" * 2000 + b"]" * 2000, b"\xff",
                        chat(model="wrong"), chat(messages=[]), chat(messages=[{"role": "user"}]),
                        chat(messages=[{"role": "user", "content": 10}]), chat(stream="yes"),
                        chat(stream=1), chat(stream_options={"include_usage": True}),
                        chat(stream=True, stream_options={"include_usage": 1}), chat(reasoning_effort="other"),
                        chat(max_tokens=1, max_completion_tokens=1), chat(max_tokens=0),
                        chat(max_tokens=True), chat(max_tokens=1.5), chat(max_tokens=2**64 - 1),
                        chat(temperature=-1), chat(temperature=True), chat(temperature=2.1),
                        chat(tools=[]), json.dumps(chat()).encode() + b"\0junk"):
            with self.subTest(invalid=repr(invalid)[:100]):
                self.call(invalid, 400)
        self.call(chat(), 415, content_type="text/plain")
        self.assertNotIn("Private", str(self.call(chat("fail"), 500)))
        self.assertEqual(self.stream(prompt="fail")[-1]["error"]["type"], "server_error")

    def test_sampling(self):
        for path, body in ((CHAT, chat), (RESPONSES, response)):
            for key, invalid in (("min_p", [-0.01, 1.01, True, "0.1"]), ("top_p", [0.99, True, "1"])):
                for value in invalid:
                    with self.subTest(path=path, key=key, value=value):
                        error = self.call(body(**{key: value}), 400, path)["error"]
                        self.assertIn(key, error["message"])
        for temperature, min_p in ((0, 1), (2, 0)):
            options = {"temperature": temperature, "min_p": min_p, "top_p": 1.0}
            events = self.events(response(**options))
            for event in (events[0], events[-1]):
                for key, value in options.items():
                    self.assertEqual(event["response"][key], value)

    def test_responses(self):
        result = self.call(response(), path=RESPONSES)
        self.assertEqual((result["object"], result["model"], result["status"]),
                         ("response", "dotori", "completed"))
        self.assertEqual((result["temperature"], result["min_p"], result["top_p"]), (1, 0.005, 1))
        item, = result["output"]
        self.assertEqual((item["type"], item["role"], item["status"]), ("message", "assistant", "completed"))
        self.assertEqual(item["content"][0]["text"], TEXT)
        n = len(TEXT.encode())
        self.assertEqual(result["usage"]["input_tokens"], 3)
        self.assertEqual(result["usage"]["output_tokens"], n)
        self.assertEqual(result["usage"]["total_tokens"], n + 3)
        body = response("options", instructions="A", max_output_tokens=10,
                        reasoning={"effort": "high"}, temperature=0.5, min_p=0.02)
        output = self.call(body, path=RESPONSES)["output"][0]
        self.assertEqual(output["content"][0]["text"], "system:A high 0.500000 0.020000 10")
        # The desktop client sends a summary preference even with the local model catalog.
        for level, expected in (("none", "low"), ("medium", "low"), ("xhigh", "max")):
            body = response("options", reasoning={"effort": level, "summary": "detailed"})
            result = self.events(body)[-1]["response"]
            self.assertEqual(result["output"][0]["content"][0]["text"],
                             f"user:options {expected} 1.000000 0.005000 262144")
        limited = self.call(response("reasoning"), path=RESPONSES)
        self.assertEqual(limited["status"], "incomplete")
        self.assertEqual(limited["incomplete_details"]["reason"], "max_output_tokens")
        self.assertEqual(limited["usage"]["input_tokens_details"]["cached_tokens"], 2)
        self.assertEqual(limited["usage"]["total_tokens"], 8)
        self.assertEqual(limited["usage"]["output_tokens_details"]["reasoning_tokens"], 4)

    def test_responses_stream(self):
        events = self.events(response())
        self.assertEqual([e["type"] for e in events if e["type"] != "response.output_text.delta"], [
            "response.created", "response.in_progress", "response.output_item.added",
            "response.content_part.added", "response.output_text.done", "response.content_part.done",
            "response.output_item.done", "response.completed"])
        item, = events[-1]["response"]["output"]
        self.assertEqual(events[2]["item"]["id"], item["id"])
        self.assertEqual(events[-2]["item"], item)
        deltas = [e for e in events if e["type"] == "response.output_text.delta"]
        self.assertTrue(all(e["item_id"] == item["id"] and e["output_index"] == e["content_index"] == 0
                            for e in deltas))
        self.assertEqual("".join(e["delta"] for e in deltas), TEXT)
        self.assertEqual(events[-4]["text"], TEXT)
        self.assertEqual(events[-3]["part"], item["content"][0])
        partial = self.events(response(max_output_tokens=4), "incomplete")
        self.assertEqual(partial[-1]["response"]["output"][0]["content"][0]["text"], "도\ufffd")

    def test_responses_reasoning_header(self):
        # Codex checks for the header's presence, so "false" must also be absent.
        for context in (None, "auto", "all_turns", "current_turn"):
            options = {"reasoning": {"context": context}} if context else {}
            expected = None if context == "current_turn" else "true"
            for stream in (False, True):
                conn = HTTPConnection(HOST, self.port, timeout=4)
                with self.subTest(context=context, stream=stream), closing(conn):
                    body = response("reasoning:text", stream=stream, **options)
                    conn.request("POST", RESPONSES, json.dumps(body), {"Content-Type": "application/json"})
                    with conn.getresponse() as reply:
                        self.assertEqual(reply.status, 200)
                        self.assertEqual(reply.getheader("x-reasoning-included"), expected)
                        self.assertIn(b'"reasoning_text"', reply.read())

    def test_responses_reasoning_replay(self):
        def generate(prompt, kind):
            body = response(prompt, tools=[LOOKUP])
            plain = self.call(body, path=RESPONSES)
            events = self.events(body)
            streamed = events[-1]["response"]
            for result in (plain, streamed):
                self.assertEqual(result["reasoning"]["context"], "all_turns")
                self.assertEqual(result["usage"]["output_tokens_details"]["reasoning_tokens"], 3)
                reasoning, visible = result["output"]
                self.assertEqual(reasoning["type"], "reasoning")
                self.assertTrue(reasoning["id"].startswith("rs_"))
                self.assertEqual(reasoning["status"], "completed")
                self.assertEqual(reasoning["summary"], [])
                self.assertEqual(reasoning["content"], [{"type": "reasoning_text", "text": REASONING}])
                self.assertNotIn("encrypted_content", reasoning)
                self.assertEqual(visible["type"], kind)
                if kind == "message":
                    self.assertEqual(visible["content"][0]["text"], "answer")
                else:
                    self.assertEqual((visible["name"], json.loads(visible["arguments"])),
                                     ("lookup", {"q": "test"}))
            done = [e for e in events if e["type"] == "response.output_item.done"]
            self.assertEqual([e["item"] for e in done], streamed["output"])
            self.assertEqual([e["output_index"] for e in done], [0, 1])
            first = next(e for e in events if e["type"] == "response.output_item.added")
            self.assertEqual(first["output_index"], 0)
            self.assertEqual(first["item"], {**done[0]["item"], "status": "in_progress", "content": []})
            for event in events:
                if "item_id" in event:
                    self.assertEqual(event["item_id"], streamed["output"][event["output_index"]]["id"])
            return plain["output"], streamed["output"]

        def replay(history, **options):
            result = self.call(response(history, tools=[LOOKUP], **options), path=RESPONSES)
            message, = result["output"]
            return message["content"][0]["text"]

        def tool_result(call):
            return {"type": "function_call_output", "call_id": call["call_id"],
                    "output": "reasoning:history"}

        user = {"role": "user", "content": "reasoning:history"}
        messages = generate("reasoning:text", "message")
        calls = generate("reasoning:call", "function_call")
        for text, tool in zip(messages, calls):
            result = tool_result(tool[1])
            history = [{"role": "user", "content": "First"}, *text, {"role": "user", "content": "Next"},
                       *tool, result]
            # The active turn includes tool continuations up to the next user message.
            self.assertEqual(replay(history), "textcall")
            self.assertEqual(replay(history, reasoning={"context": "auto"}), "textcall")
            self.assertEqual(replay(history, reasoning={"context": "current_turn"}), "call")
            self.assertEqual(replay(history + [user], reasoning={"context": "current_turn"}), "none")
            self.assertEqual(replay(history + [user], reasoning={"context": "all_turns"}), "textcall")
            self.assertEqual(replay([user, *text, *tool, result]), "textcall")

        # A rejected call cannot leave an orphaned reasoning item.
        rejected = self.events(response("reasoning:call"), "incomplete")
        self.assertEqual(rejected[-1]["response"]["output"], [])
        self.assertFalse(any("item" in event for event in rejected))

        reasoning, visible = messages[0]
        call = calls[0][1]
        minimal = {"type": "reasoning", "content": reasoning["content"]}
        self.assertEqual(replay([user, minimal, visible, user]), "text")
        # Codex drops status and adds an explicit null on replay, even when
        # it requests encrypted content via the include hint.
        codex = {**minimal, "id": reasoning["id"], "summary": [], "encrypted_content": None}
        self.assertEqual(replay([user, codex, visible, user], include=["reasoning.encrypted_content"]), "text")
        parts = [{"type": "reasoning_text", "text": text} for text in (REASONING[:4], REASONING[4:])]
        self.assertEqual(replay([user, {**minimal, "content": parts}, visible, user]), "text")
        for content in (None, REASONING, [], [{"type": "output_text", "text": REASONING}],
                        [{"type": "reasoning_text"}], [{"type": "reasoning_text", "text": ""}],
                        [{"type": "reasoning_text", "text": 42}]):
            self.call(response([user, {**minimal, "content": content}, visible]), 400, RESPONSES)
        for invalid in ([{**minimal, "encrypted_content": "unsupported"}, visible],
                        [{**minimal, "status": "in_progress"}, visible],
                        [{"type": "reasoning", "summary": []}, visible],
                        [reasoning, reasoning, visible],
                        [call, reasoning, tool_result(call)]):
            self.call(response([user, *invalid]), 400, RESPONSES)

    def test_interrupted_reasoning_replay(self):
        # Codex persists completed items. Interrupt the stream after the
        # first text delta, before the assistant message is complete.
        events = self.events(response("reasoning:text"))
        first = next(i for i, e in enumerate(events) if e["type"] == "response.output_text.delta")
        orphan, = [e["item"] for e in events[:first] if e["type"] == "response.output_item.done"]
        self.assertEqual(orphan["type"], "reasoning")
        user = {"role": "user", "content": "reasoning:history"}
        assistant = {"role": "assistant", "content": "Another response"}

        def replay(history, expected="none", **options):
            message, = self.call(response(history, **options), path=RESPONSES)["output"]
            self.assertEqual(message["content"][0]["text"], expected)

        replay([user, orphan])
        replay([user, orphan, user])
        replay([user, orphan, user], reasoning={"context": "current_turn"})
        for role in ("user", "developer", "system"):
            replay([user, orphan, {"role": role, "content": "Next"}, assistant, user])

        # Preserve earlier complete turns while dropping the orphan on compaction.
        turn = dict(installation_id="app", session_id="session", thread_id="thread",
                    context_window_id="window", request_kind="compaction")
        replay([user, *events[-1]["response"]["output"], user, orphan, user], "text",
               client_metadata={"x-codex-turn-metadata": json.dumps(turn)})

        self.call(response([orphan]), 400, RESPONSES)
        self.call(response([user, {**orphan, "status": "in_progress"}, user]), 400, RESPONSES)

    def test_responses_silent_prefill(self):
        events = self.events(response("silent"))
        start = next(i for i, e in enumerate(events) if e["type"] == "response.output_item.added")
        # Repeated progress events before the first text, each with a fresh
        # sequence number and the same response identity. No empty deltas.
        self.assertGreaterEqual(start, 4)
        self.assertLess(start, 35)
        for event in events[1:start]:
            self.assertEqual(event["type"], "response.in_progress")
            self.assertEqual(event["response"], events[0]["response"])
        self.assertEqual([e["delta"] for e in events if "delta" in e], ["ready"])
        self.assertEqual(events[-1]["response"]["usage"]["total_tokens"], 36)

    def test_disconnect_during_silent_prefill(self):
        conn = HTTPConnection(HOST, self.port, timeout=4)
        try:
            conn.request("POST", RESPONSES, json.dumps(response("silent", stream=True)),
                         {"Content-Type": "application/json"})
            with conn.getresponse() as stream:
                for line in stream:
                    if line.startswith(b"data: ") and json.loads(line[6:])["sequence_number"] == 2:
                        self.assertEqual(json.loads(line[6:])["type"], "response.in_progress")
                        break
                else:
                    self.fail("Missing progress event")
        finally:
            conn.close()
        self.expect_engine_event(b"cancelled")

    def test_codex_optional_cached_search(self):
        cached = {"type": "web_search", "external_web_access": False}
        body = response("specs", tools=[LOOKUP, cached])
        result = self.events(body)[-1]["response"]
        specs = json.loads(result["output"][0]["content"][0]["text"])
        self.assertEqual([s["function"]["name"] for s in specs], ["lookup"])
        for invalid in (response(tools=[cached], tool_choice="required"),
                        response(tools=[{**cached, "external_web_access": True}]),
                        response(tools=[{**cached, "external_web_access": 0}]),
                        response(tools=[{**cached, "filters": {}}])):
            self.call(invalid, 400, RESPONSES)

    def test_codex_compaction_scope(self):
        turn = dict(installation_id="app", session_id="root", thread_id="child",
                    context_window_id="window", request_kind="compaction")
        key = "x-codex-turn-metadata"
        metadata = {key: json.dumps(turn), "x-codex-installation-id": "app",
                    "session_id": "root", "thread_id": "child"}

        def scope(meta, **options):
            body = response("scope", client_metadata=meta, prompt_cache_key="shared", **options)
            message, = self.call(body, path=RESPONSES)["output"]
            return message["content"][0]["text"]

        ordinary = {**metadata, key: json.dumps({**turn, "request_kind": "turn"})}
        self.assertEqual(scope(ordinary, tools=[LOOKUP]), "auto app/root/child/window")
        for options in ({}, {"tools": []}, {"tools": [], "tool_choice": "none"}):
            self.assertEqual(scope(metadata, **options), "disabled compact app/root/child/window")
        # Explicit tools take precedence. Neither a compaction nor tool_choice=none grants calls.
        for options in ({"client_metadata": metadata}, {"tool_choice": "none"}):
            instructions = [{"role": "developer", "content": "Only instructions"}]
            self.call(response(instructions, tools=[LOOKUP], **options), 400, RESPONSES)
            self.call(response(instructions, tools=[], **options), path=RESPONSES)
            specs = self.call(response("specs", tools=[LOOKUP], **options), path=RESPONSES)
            catalog = json.loads(specs["output"][0]["content"][0]["text"])
            self.assertEqual(catalog[0]["function"]["name"], "lookup")
            denied = self.call(response("call:one", tools=[LOOKUP], **options), path=RESPONSES)
            self.assertEqual(denied["incomplete_details"]["reason"], "invalid_tool_call")
            self.assertEqual(denied["output"], [])
        self.assertEqual(scope(metadata, tools=[LOOKUP]), "disabled app/root/child/window")
        self.assertEqual(scope({}, tools=[LOOKUP], tool_choice="none"), "disabled")
        for choice in ("required", {"type": "function", "name": "lookup"}):
            self.call(response(tools=[LOOKUP], client_metadata=metadata, tool_choice=choice), 400, RESPONSES)

        # Incomplete, malformed or conflicting hints must never trigger catalog recovery.
        bad = [{}, {key: turn}, {key: "{"}, {key: " " * 16384 + json.dumps(turn)},
               {key: "[" * 100 + "]" * 100}, {key: json.dumps({**turn, "request_kind": "summary"})}]
        for field in turn:
            bad.append({key: json.dumps({k: v for k, v in turn.items() if k != field})})
        for field in ("session_id", "thread_id", "x-codex-installation-id", "context_window_id"):
            bad.append({**metadata, field: "wrong"})
        for value in ("", " ", "x" * 129, None, 1):
            bad.append({key: json.dumps({**turn, "context_window_id": value})})
        for meta in bad:
            with self.subTest(metadata=repr(meta)[:150]):
                self.assertEqual(scope(meta), "auto")

    def test_client_tool_search(self):
        history = [{"role": "user", "content": "call:search"}]
        body = response(history, tools=[SEARCH])
        item, = self.call(body, path=RESPONSES)["output"]
        events = self.events(body)
        streamed, = events[-1]["response"]["output"]
        for call in (item, streamed):
            self.assertEqual((call["type"], call["execution"], call["status"]),
                             ("tool_search_call", "client", "completed"))
            self.assertTrue(call["call_id"].startswith("call_"))
            self.assertEqual(call["arguments"], {"query": "lookup"})
        self.assertEqual([e["type"] for e in events[2:-1]],
                         ["response.output_item.added", "response.output_item.done"])
        self.assertEqual(events[2]["item"], {**streamed, "status": "in_progress"})
        self.assertEqual(events[3]["item"], streamed)

        # Search results are the only source of the lookup definition on replay.
        followup = {"role": "user", "content": "call:one"}
        unavailable = self.call(response([followup], tools=[SEARCH]), path=RESPONSES)
        self.assertEqual(unavailable["incomplete_details"]["reason"], "invalid_tool_call")
        self.assertEqual(unavailable["output"], [])
        result = search_output(streamed, [LOOKUP])
        replay = response(history + [streamed, result, followup], tools=[SEARCH])
        lookup, = self.call(replay, path=RESPONSES)["output"]
        self.assertEqual((lookup["type"], lookup["name"]), ("function_call", "lookup"))
        self.assertEqual(json.loads(lookup["arguments"]), {"q": "도토리"})

    def test_repeated_tool_search(self):
        # Codex can return the same deferred functions across multiple searches.
        agents = {**AGENTS, "tools": [{**AGENTS["tools"][0], "defer_loading": True}]}
        history = []
        for _ in range(2):
            history.append({"role": "user", "content": "call:search"})
            search, = self.call(response(history, tools=[SEARCH]), path=RESPONSES)["output"]
            history.extend([search, search_output(search, [LOOKUP, agents])])
        specs = response(history + [{"role": "user", "content": "specs"}], tools=[SEARCH])
        message, = self.call(specs, path=RESPONSES)["output"]
        tools = json.loads(message["content"][0]["text"])
        self.assertCountEqual([t["function"]["name"] for t in tools],
                              ["tool_search", "lookup", "multi_agent_v1.spawn_agent"])
        replay = response(history + [{"role": "user", "content": "call:parallel"}], tools=[SEARCH])
        lookup, spawn = self.events(replay)[-1]["response"]["output"]
        self.assertEqual(lookup["name"], "lookup")
        self.assertEqual((spawn["namespace"], spawn["name"]), ("multi_agent_v1", "spawn_agent"))
        replacement = {**LOOKUP, "parameters": {"type": "object"}}
        conflict = history[:-1] + [search_output(search, [replacement])]
        self.call(response(conflict, tools=[SEARCH]), 400, RESPONSES)

    def test_tool_search_history_without_active_search(self):
        history = [{"role": "user", "content": "call:search"}]
        search, = self.call(response(history, tools=[SEARCH]), path=RESPONSES)["output"]
        history.extend([search, search_output(search, [LOOKUP, AGENTS])])
        # Codex replays past searches when it asks for a summary with no tools.
        message, = self.call(response(history, tools=[]), path=RESPONSES)["output"]
        lines = message["content"][0]["text"].splitlines()
        self.assertIn(search["call_id"] + ':tool_search:{"query":"lookup"}', lines)
        self.assertIn(search["call_id"] + ':{"loaded_tools":["lookup","multi_agent_v1.spawn_agent"]}', lines)

        def replay(prompt, **options):
            return response(history + [{"role": "user", "content": prompt}], **options)

        # A text-only follow-up gets a reminder to answer directly. Leave live
        # tool turns and ordinary conversations unchanged.
        for body, role in ((replay("preceding-role", tools=[]), "system"),
                           (replay("preceding-role", tools=[SEARCH], tool_choice="none"), "system"),
                           (replay("preceding-role", tools=[SEARCH]), "tool"),
                           (response(history + [{"role": "user", "content": "Extra context"},
                                                {"role": "user", "content": "preceding-role"}]), "user"),
                           (response("preceding-role"), "none")):
            message, = self.call(body, path=RESPONSES)["output"]
            self.assertEqual(message["content"][0]["text"], role)

        # Preserve the same ordered catalog including loaded schemas when search is declared.
        def catalog(**options):
            result = self.call(replay("specs", tools=[SEARCH], **options), path=RESPONSES)
            return json.loads(result["output"][0]["content"][0]["text"])
        self.assertEqual(catalog(tool_choice="none"), catalog())

        ordinary = {"type": "function", "name": "tool_search"}
        for options in ({}, {"tools": []}, {"tools": [ordinary]}, {"tools": [SEARCH], "tool_choice": "none"}):
            with self.subTest(options=options):
                result = self.events(replay("Summarize this session.", **options))[-1]["response"]
                self.assertEqual(result["output"][0]["type"], "message")
                denied = self.events(replay("call:one", **options), "incomplete")[-1]["response"]
                self.assertEqual(denied["incomplete_details"]["reason"], "invalid_tool_call")
                self.assertEqual(denied["output"], [])

        # Only current declarations can satisfy tool_choice or supply schemas.
        self.call(replay("call:one", tools=[], tool_choice="required"), 400, RESPONSES)
        self.call(replay("call:one", tools=[ordinary], tool_choice={"type": "function", "name": "lookup"}),
                  400, RESPONSES)
        current = {**LOOKUP, "parameters": {"type": "object"}}
        message, = self.call(replay("specs", tools=[current]), path=RESPONSES)["output"]
        spec, = json.loads(message["content"][0]["text"])
        self.assertEqual(spec["function"]["parameters"], current["parameters"])

    def test_tool_search_validation(self):
        history = [{"role": "user", "content": "call:search"}]
        search, = self.call(response(history, tools=[SEARCH]), path=RESPONSES)["output"]
        output = search_output(search, [LOOKUP])
        function = {"type": "function", "name": "tool_search", "parameters": SEARCH["parameters"]}
        ordinary, = self.call(response(history, tools=[function]), path=RESPONSES)["output"]
        self.assertEqual((ordinary["type"], ordinary["name"]), ("function_call", "tool_search"))
        self.assertEqual(json.loads(ordinary["arguments"]), {"query": "lookup"})
        wrong_kind = {"type": "function_call_output", "call_id": search["call_id"], "output": "lookup"}
        for invalid in ([output], [search], [search, wrong_kind], [search, output, output],
                        [ordinary, search_output(ordinary, [LOOKUP])],
                        [search, {**output, "call_id": "unknown"}],
                        [{**search, "execution": "server"}, output],
                        [search, {**output, "execution": "server"}]):
            with self.subTest(invalid=invalid):
                replay = history + invalid + [{"role": "user", "content": "call:one"}]
                self.call(response(replay, tools=[SEARCH]), 400, RESPONSES)
        self.call(response(history, tools=[{**SEARCH, "execution": "server"}]), 400, RESPONSES)
        for tools in ({}, [SEARCH], [{**LOOKUP, "parameters": []}]):
            self.call(response(history + [search, search_output(search, tools)], tools=[]), 400, RESPONSES)
        self.call(response(history, tools=[SEARCH, function]), 400, RESPONSES)

    def test_responses_tools(self):
        tools = [LOOKUP, AGENTS]
        specs = self.call(response("specs", tools=tools), path=RESPONSES)
        definitions = json.loads(specs["output"][0]["content"][0]["text"])
        self.assertEqual([d["function"]["name"] for d in definitions],
                         ["lookup", "multi_agent_v1.spawn_agent"])
        self.assertEqual(definitions[0]["function"]["parameters"], LOOKUP["parameters"])
        literal = self.call(response("literal", tools=tools), path=RESPONSES)
        self.assertEqual(literal["output"][0]["content"][0]["text"], "[TOOL_CALLS]lookup[ARGS]{}")
        body = response("call:one", tools=tools, tool_choice={"type": "function", "name": "lookup"})
        first, = self.call(body, path=RESPONSES)["output"]
        self.assertEqual(first["name"], "lookup")
        self.assertEqual(json.loads(first["arguments"]), {"q": "도토리"})

        def message(role, text):
            return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}

        history = [message("developer", "Use the tools."), message("user", "call:parallel")]
        body = response(history, tools=tools, tool_choice="auto", parallel_tool_calls=True, store=False,
                        reasoning={"summary": "auto"}, include=["reasoning.encrypted_content"],
                        prompt_cache_key="test", client_metadata={})
        events = self.events(body)
        calls = events[-1]["response"]["output"]
        self.assertEqual([c["name"] for c in calls], ["lookup", "spawn_agent"])
        self.assertEqual(calls[1]["namespace"], "multi_agent_v1")
        self.assertEqual(len({c["call_id"] for c in calls}), 2)
        self.assertEqual(len({c["id"] for c in calls}), 2)
        for index, call in enumerate(calls):
            self.assertEqual((call["type"], call["status"]), ("function_call", "completed"))
            parts = [e for e in events if e.get("output_index") == index]
            self.assertEqual(parts[0]["type"], "response.output_item.added")
            self.assertEqual(parts[0]["item"]["id"], call["id"])
            self.assertEqual(parts[-1]["type"], "response.output_item.done")
            self.assertEqual(parts[-1]["item"], call)
            self.assertEqual(parts[-2]["type"], "response.function_call_arguments.done")
            self.assertEqual(parts[-2]["arguments"], call["arguments"])
            fragments = [p["delta"] for p in parts if p["type"] == "response.function_call_arguments.delta"]
            self.assertEqual("".join(fragments), call["arguments"])
        # Replay the exact output items. Parallel results may arrive in either order.
        results = [{"type": "function_call_output", "call_id": c["call_id"], "output": c["name"]}
                   for c in reversed(calls)]
        replay = self.call(response(history + calls + results, tools=tools), path=RESPONSES)
        echo = replay["output"][0]["content"][0]["text"].splitlines()
        for call, name in zip(calls, ("lookup", "multi_agent_v1.spawn_agent")):
            self.assertIn(f'{call["call_id"]}:{name}:{call["arguments"]}', echo)
            self.assertIn(f'{call["call_id"]}:{call["name"]}', echo)
        for invalid in (results[:1], results * 2, [{**results[0], "call_id": "unknown"}, results[1]]):
            self.call(response(history + calls + invalid, tools=tools), 400, RESPONSES)

    def test_responses_missing_call_marker(self):
        tools = [{"type": "function", "name": "exec_command"}, LOOKUP]
        body = response("bare:parallel", tools=tools)
        events = self.events(body)
        self.assertFalse(any("output_text" in e["type"] for e in events))
        self.assertEqual([e["output_index"] for e in events if e["type"] == "response.output_item.done"],
                         [0, 1])
        for result in (self.call(body, path=RESPONSES), events[-1]["response"]):
            item, second = result["output"]
            self.assertEqual((item["type"], item["name"]), ("function_call", "exec_command"))
            self.assertEqual(json.loads(item["arguments"]), {"cmd": "pwd"})
            self.assertEqual((second["type"], second["name"]), ("function_call", "lookup"))

        # An explicit opener after the possible name leaves the preceding text intact.
        events = self.events(response("bare:explicit", tools=tools))
        message, call = events[-1]["response"]["output"]
        self.assertEqual(message["content"][0]["text"], "exec_command")
        self.assertEqual(call["name"], "lookup")

        for prompt, text in (("bare:name", "exec_command"), ("bare:literal", "exec_command[ARGS]{}")):
            body = response(prompt, tools=tools)
            events = self.events(body)
            self.assertEqual("".join(e["delta"] for e in events if e["type"] == "response.output_text.delta"),
                             text)
            for result in (self.call(body, path=RESPONSES), events[-1]["response"]):
                item, = result["output"]
                self.assertEqual((item["type"], item["content"][0]["text"]), ("message", text))

        for body in (response("bare:call", tools=[LOOKUP]),
                     response("bare:call", tools=tools, tool_choice="none"),
                     response("bare:call", tools=tools, tool_choice={"type": "function", "name": "lookup"}),
                     response("bare:prose", tools=tools), response("bare:invalid", tools=tools),
                     response("bare:broken", tools=tools),
                     response("bare:parallel", tools=tools, parallel_tool_calls=False),
                     response("bare:cutoff", tools=tools)):
            with self.subTest(body=body):
                events = self.events(body, "incomplete")
                self.assertTrue(all(e["item"]["type"] == "message" for e in events if "item" in e))
                self.assertFalse(any("function_call_arguments" in e["type"] for e in events))
                reason = "max_output_tokens" if body["input"] == "bare:cutoff" else "invalid_tool_call"
                for result in (self.call(body, path=RESPONSES), events[-1]["response"]):
                    self.assertEqual(result["incomplete_details"]["reason"], reason)
                    self.assertTrue(all(item["type"] == "message" for item in result["output"]))

    def test_responses_invalid_output(self):
        tools = [LOOKUP, AGENTS]
        for body in (response("call:bad-args", tools=tools), response("call:broken", tools=tools),
                     response("call:undeclared", tools=tools), response("call:extra-marker", tools=tools),
                     response("call:one"),
                     response("call:one", tools=tools, tool_choice="none"),
                     response("literal", tools=tools, tool_choice="required"),
                     response("call:parallel", tools=tools, parallel_tool_calls=False)):
            with self.subTest(prompt=body["input"], choice=body.get("tool_choice")):
                events = self.events(body, "incomplete")
                self.assertTrue(all(e["item"]["type"] == "message" for e in events if "item" in e))
                self.assertFalse(any("function_call_arguments" in e["type"] for e in events))
                for result in (self.call(body, path=RESPONSES), events[-1]["response"]):
                    self.assertEqual(result["status"], "incomplete")
                    self.assertEqual(result["incomplete_details"]["reason"], "invalid_tool_call")
                    self.assertIsNone(result["error"])
                    self.assertGreater(result["usage"]["output_tokens"], 0)
                    if body["input"] == "literal":
                        item, = result["output"]
                        self.assertEqual((item["type"], item["status"]), ("message", "incomplete"))
                    else:
                        self.assertEqual(result["output"], [])
        partial = self.events(response("call:partial", tools=tools), "incomplete")
        self.assertEqual(partial[-1]["response"]["incomplete_details"]["reason"], "max_output_tokens")
        self.assertFalse(any(e.get("item", {}).get("type") == "function_call" for e in partial))

    def test_responses_errors(self):
        for body in (b"{", response(model="other"), response([]), response(42),
                     response([{"role": "user", "content": [{"type": "input_image"}]}]),
                     response(stream="true"), response(temperature=True), response(max_output_tokens=0),
                     response(store=True), response(previous_response_id="missing"),
                     response(reasoning={"summary": "invalid"}), response(reasoning={"effort": "invalid"}),
                     response(reasoning={"context": "invalid"}),
                     response(tools=[{**LOOKUP, "strict": True}]),
                     response([{"role": "developer", "content": "Only instructions"}], tools=[LOOKUP]),
                     response(tools=[LOOKUP, LOOKUP]), response(tools=[{"type": "web_search"}]),
                     response(tool_choice={"type": "function", "name": "undeclared"}, tools=[LOOKUP]),
                     response([{"type": "function_call_output", "call_id": "orphan", "output": "x"}])):
            with self.subTest(body=repr(body)[:100]):
                self.call(body, 400, RESPONSES)
        self.call(response(), 415, RESPONSES, content_type="text/plain")
        self.assertNotIn("Private", str(self.events(response("fail"), "failed")))


class QueueTest(Fixture):
    def test_queue_and_disconnect(self):
        def start(stream, path=CHAT):
            conn = HTTPConnection(HOST, self.port, timeout=4)
            self.addCleanup(conn.close)
            body = chat if path == CHAT else response
            conn.request("POST", path, json.dumps(body("hold", stream=stream)),
                         {"Content-Type": "application/json"})
            self.expect_engine_event(b"generating")
            return conn

        active = start(True)
        reply = active.getresponse()
        self.addCleanup(reply.close)
        # Read a real partial event while inference is still blocked.
        self.assertIn(b'"role":"assistant"', reply.readline())
        self.assertEqual(reply.readline(), b"\n")
        self.assertIn(b'"content":"ready"', reply.readline())
        # Both waiters must reach the engine while all compute slots are busy.
        # Only the engine knows which request can reuse the available pages.
        for _ in range(self.slots - 1):
            start(False, RESPONSES)
        waiter = start(False)
        start(False, RESPONSES)
        for path, body in ((CHAT, chat()), (RESPONSES, response(stream=True))):
            error = self.call(body, 429, path)["error"]
            self.assertEqual(error["type"], "rate_limit_error")
        self.assertEqual(self.call(path="/health")["status"], "ok")
        self.call(chat(model="unknown"), 400)
        waiter.close()
        self.expect_engine_event(b"cancelled")
        reply.close()
        active.close()
        self.expect_engine_event(b"cancelled")
        # Freed tickets are usable while other requests are still pending.
        self.call(chat())
        self.call(response(), path=RESPONSES)
        active = start(True, RESPONSES)
        with active.getresponse() as reply:
            for line in reply:
                if line.startswith(b"data: ") and json.loads(line[6:]).get("delta") == "ready":
                    break
            else:
                self.fail("Expected an incremental Responses text delta")
        active.close()
        self.expect_engine_event(b"cancelled")


class ConcurrentQueueTest(QueueTest):
    slots = 3

    def test_catalog_context(self):
        model, = self.call(path="/v1/codex/models")["models"]
        self.assertEqual(model["context_window"], 262144)
        self.assertEqual(model["max_context_window"], 1048576)
        self.assertNotIn("effective_context_window_percent", model)


if __name__ == "__main__":
    fixture = sys.argv.pop(1)
    unittest.main()
