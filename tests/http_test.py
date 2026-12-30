"""Run with python3 tests/http_test.py /path/to/http_fixture."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.client import HTTPConnection
import json
import select
import socket
import subprocess
import sys
import time
import unittest

CHAT = "/v1/chat/completions"
TEXT = '도토리🌰\n"'
HOST = "127.0.0.1"


def chat(prompt="hello", **options):
    return {"model": "dotori", "messages": [{"role": "user", "content": prompt}], **options}


def request(port, path, body=None, content_type="application/json", timeout=4):
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        conn.request("GET" if data is None else "POST", path, data, {"Content-Type": content_type})
        response = conn.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()
    finally:
        conn.close()


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind((HOST, 0))
            cls.port = sock.getsockname()[1]
        cls.process = subprocess.Popen([fixture, str(cls.port)], stdout=subprocess.PIPE)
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

    def call(self, body=None, status=200, path=CHAT, **options):
        actual, mime, output = request(self.port, path, body, **options)
        self.assertEqual(actual, status, output[:250])
        self.assertEqual(mime, "application/json")
        result = json.loads(output)
        if actual >= 400:
            self.assertIn("message", result["error"])
        return result

    def stream(self, **options):
        status, mime, output = request(self.port, CHAT, chat(stream=True, **options))
        self.assertEqual(status, 200)
        self.assertEqual(mime, "text/event-stream")
        frames = output.decode().split("\n\n")
        self.assertEqual(frames[-2:], ["data: [DONE]", ""])
        self.assertTrue(all(frame.startswith("data: ") for frame in frames[:-2]))
        return [json.loads(frame[6:]) for frame in frames[:-2]]

    def test_discovery(self):
        self.assertEqual(self.call(path="/health")["status"], "ok")
        models = self.call(path="/v1/models")
        self.assertEqual(models["object"], "list")
        self.assertEqual([m["id"] for m in models["data"]], ["dotori"])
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
                         "user:options low 0.000000 2048")
        reasoning = self.call(chat("reasoning"))["usage"]
        self.assertEqual(reasoning["completion_tokens_details"]["reasoning_tokens"], 4)
        self.assertEqual(reasoning["total_tokens"], 8)
        body = chat("options", max_completion_tokens=10, reasoning_effort="max", temperature=0.5)
        body["messages"].insert(0, {"role": "system", "content": "A"})
        self.assertEqual(self.call(body)["choices"][0]["message"]["content"], "system:A max 0.500000 10")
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

    def test_errors(self):
        for invalid in (b"{", b"{}", b"null", b"[" * 2000 + b"]" * 2000, b"\xff",
                        chat(model="wrong"), chat(messages=[]), chat(messages=[{"role": "user"}]),
                        chat(messages=[{"role": "user", "content": 10}]), chat(stream="yes"),
                        chat(stream=1), chat(stream_options={"include_usage": True}),
                        chat(stream=True, stream_options={"include_usage": 1}), chat(reasoning_effort="other"),
                        chat(max_tokens=1, max_completion_tokens=1), chat(max_tokens=0),
                        chat(max_tokens=True), chat(max_tokens=1.5), chat(max_tokens=2**64 - 1),
                        chat(temperature=-1), chat(temperature=True), chat(temperature=2.1),
                        chat(tools=[]), chat("too-long"), json.dumps(chat()).encode() + b"\0junk"):
            with self.subTest(invalid=repr(invalid)[:100]):
                self.call(invalid, 400)
        self.call(chat(), 415, content_type="text/plain")
        self.call(b"a" * (1024 * 1024 + 1), 413)
        self.assertNotIn("Private", str(self.call(chat("fail"), 500)))
        self.assertEqual(self.stream(prompt="fail")[-1]["error"]["type"], "server_error")
        self.assertEqual(self.stream(prompt="too-long")[-1]["error"]["type"], "invalid_request_error")

    def test_queue_and_disconnect(self):
        def start(stream):
            conn = HTTPConnection(HOST, self.port, timeout=4)
            self.addCleanup(conn.close)
            conn.request("POST", CHAT, json.dumps(chat("hold", stream=stream)),
                         {"Content-Type": "application/json"})
            self.assertTrue(select.select([self.process.stdout], [], [], 3)[0])
            self.assertEqual(self.process.stdout.readline(), b"generating\n")
            return conn

        active = start(True)
        response = active.getresponse()
        self.addCleanup(response.close)
        # Read a real partial event while inference is still blocked.
        self.assertIn(b'"role":"assistant"', response.readline())
        self.assertEqual(response.readline(), b"\n")
        self.assertIn(b'"content":"ready"', response.readline())
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(request, self.port, CHAT, chat()) for _ in range(3)]
            done, pending = wait(futures, timeout=3, return_when=FIRST_COMPLETED)
            self.assertEqual(len(done), 1)
            self.assertEqual(done.pop().result()[0], 429)
            self.assertEqual(self.call(path="/health")["status"], "ok")
            response.close()
            active.close()
            self.assertEqual([f.result()[0] for f in pending], [200, 200])
        start(False).close()
        self.assertEqual(self.call(chat("cancelled"))["choices"][0]["message"]["content"], "2")


if __name__ == "__main__":
    fixture = sys.argv.pop(1)
    unittest.main()
