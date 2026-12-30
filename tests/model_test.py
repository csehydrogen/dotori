"""Exercise the real GGUF and Metal graph via the local Chat Completions API."""
import argparse
from contextlib import closing, contextmanager
from http.client import HTTPConnection
import json
import re
import socket
import subprocess
import sys
import tempfile
import time

from http_test import HOST, CHAT, chat, request


@contextmanager
def server(args, draft, stderr=None):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    command = [args.binary, "serve", "--port", str(port), "--model", args.model]
    if draft:
        command.extend(["--mtp", args.mtp])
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


def ask(port, prompt, stream):
    body = chat(prompt, temperature=0, max_tokens=256, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    status, mime, data = request(port, CHAT, body, timeout=300)
    assert status == 200, data[:512]
    if stream:
        assert mime == "text/event-stream"
        lines = [line[6:] for line in data.decode().splitlines() if line.startswith("data: ")]
        assert lines.pop() == "[DONE]"
        packets = [json.loads(line) for line in lines]
        for packet in packets:
            assert "error" not in packet, packet
        usage = packets.pop()["usage"]
        choices = [packet["choices"][0] for packet in packets]
        text = "".join(choice["delta"].get("content", "") for choice in choices)
        finish = choices[-1]["finish_reason"]
    else:
        assert mime == "application/json"
        reply = json.loads(data)
        usage = reply["usage"]
        choice = reply["choices"][0]
        text = choice["message"]["content"]
        finish = choice["finish_reason"]
    print(f"{mime} {usage} {finish} {text!r}", flush=True)
    assert finish == "stop" and text.strip()
    assert "[THINK]" not in text and "[/THINK]" not in text
    assert 0 < usage["completion_tokens"] <= 256
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    return text, usage


def exercise(port):
    english = "What is 6 times 7? Reply with the number only."
    korean = "다음 문장을 읽고 질문에 한국어 한 단어로 답하세요. 다람쥐가 도토리를 주웠어요. 다람쥐가 주운 것은 무엇인가요?"
    answer = ask(port, english, False)
    assert re.search(r"\b42\b", answer[0])
    second = ask(port, korean, True)
    assert "도토리" in second[0] and second[1]["prompt_tokens"] >= 32
    # State must reset across unrelated requests and transport modes.
    assert ask(port, english, True) == answer
    return answer, second


def cancel_prefill(port):
    headers = {"Content-Type": "application/json"}
    with closing(HTTPConnection(HOST, port, timeout=300)) as queued:
        with closing(HTTPConnection(HOST, port, timeout=300)) as active:
            body = chat(" red" * 2048, stream=True)
            active.request("POST", CHAT, json.dumps(body), headers)
            with active.getresponse() as stream:
                # The role event confirms that the long request owns the generation slot.
                assert stream.status == 200 and b'"role":"assistant"' in stream.readline()
                queued.request("POST", CHAT, json.dumps(chat(max_tokens=1)), headers)
        with queued.getresponse() as response:
            assert response.status == 200
            assert json.load(response)["usage"]["completion_tokens"] == 1


def check_mtp(output):
    counts = [(int(accepted), int(tested))
              for accepted, tested in re.findall(r"\baccepted=(\d+)/(\d+)\b", output)]
    assert len(counts) == 3, f"expected MTP counters for all three requests, got {counts}"
    for accepted, tested in counts:
        assert tested > 0 and 0 <= accepted <= tested, f"invalid MTP counters {accepted}/{tested}"
    assert any(accepted for accepted, _ in counts), "no MTP proposals accepted"
    assert any(accepted < tested for accepted, tested in counts), "no MTP proposals rejected"


def run_model(args, draft):
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log:
        try:
            with server(args, draft, stderr=log) as port:
                answers = exercise(port)
                cancel_prefill(port)
        finally:
            log.seek(0)
            output = log.read()
            sys.stderr.write(output)
    # Count processed tokens so this check is independent of GPU speed.
    cancelled = re.search(r"cancelled prefill=(\d+)/(\d+)", output)
    assert cancelled and 0 < int(cancelled[1]) < int(cancelled[2]), "prefill ran to completion"
    if draft:
        check_mtp(output)
    return answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--mtp")
    args = parser.parse_args()
    expected = run_model(args, False)
    if args.mtp:
        actual = run_model(args, True)
        assert actual == expected, "greedy output or token counts changed with MTP"
    print("Model API checks passed")
