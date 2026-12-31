"""Check timing and replay invariants without loading the model."""
import json
from threading import Event
import unittest
from unittest.mock import patch

from bench_client import read_stream
from benchmark import Replay, normalize, score, validate


def stream(*events):
    return [b"data: " + json.dumps({"sequence_number": i, "type": "response." + kind, **data}).encode()
            for i, (kind, data) in enumerate(events)]


class BenchmarkTest(unittest.TestCase):
    def test_weighted_speedup(self):
        baseline = {"a": {"wall_s": 4}, "b": {"wall_s": 2}}
        candidate = {"a": {"wall_s": 1}, "b": {"wall_s": 8}}
        weights = {"a": .75, "b": .25}
        self.assertEqual(score(baseline, baseline, weights), 100)
        self.assertAlmostEqual(score(candidate, baseline, weights), 200)
        for invalid in ({"a": 1}, {"a": .75, "b": .5}):
            with self.assertRaises(ValueError):
                score(candidate, baseline, invalid)

    def test_only_quick_allows_a_length_cutoff(self):
        body = {"max_output_tokens": 128}
        row = {"prompt": 512, "generated": 128, "cached": 0}
        response = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
        validate(body, response, row, 512)
        with self.assertRaises(ValueError):
            validate(body, response, row, None)
        for change in ({"prompt": 511}, {"cached": 32}, {"generated": 127}):
            with self.assertRaises(ValueError):
                validate(body, response, {**row, **change}, 512)
        response["incomplete_details"]["reason"] = "invalid_tool_call"
        with self.assertRaises(ValueError):
            validate(body, response, row, 512)

    def test_normalize_calls(self):
        calls = [{"type": "function_call", "call_id": "abc", "id": "fc_1", "arguments": "{}"}]
        normalized = normalize(calls, 0)
        self.assertEqual(normalized, normalize([{**calls[0], "call_id": "xyz", "id": "fc_2"}], 0))
        self.assertNotEqual(normalized, normalize(calls, 1))
        self.assertEqual(calls[0]["call_id"], "abc")

    @patch("builtins.print")
    @patch("benchmark.stage")
    def test_replay(self, stage, _):
        row = {"prompt": 64, "generated": 8, "cached": 0, "reasoning": 3, "elapsed_s": 2, "start_s": 0}
        item = {"type": "message", "id": "msg_0", "content": [{"text": "ok"}]}
        response = {"status": "completed", "output": [item]}
        pair = {"wall_s": 3, "requests": [row, dict(row, start_s=1)], "engine": [{"peak_batch": 2}]}
        final = {"wall_s": 2, "requests": [row], "engine": [{"peak_batch": 1}]}
        stage.side_effect = [(pair, [response, response]), (final, [response])] * 3
        body = {"input": "test", "max_output_tokens": 128}

        def play(reference):
            run = Replay(None, None, "session", reference)
            run(body, body, stagger=True)
            run(body)
            return run.finish()

        reference = play(None)
        self.assertEqual(reference["wall_s"], 5)  # The peers overlap for one second.
        item["id"] = "msg_1"
        self.assertEqual(play(reference)["trace"], reference["trace"])
        item["content"][0]["text"] = "no"
        with self.assertRaises(ValueError):
            play(reference)

    def test_visible_and_executable_latency(self):
        message = {"type": "message"}
        call = {"type": "function_call", "status": "completed"}
        response = {"status": "completed", "error": None, "output": [message, call]}
        events = stream(("in_progress", {}), ("output_text.delta", {"delta": ""}),
                        ("output_text.delta", {"delta": "Hi"}), ("output_item.done", {"item": message}),
                        ("output_item.added", {"item": call}), ("output_item.done", {"item": call}),
                        ("completed", {"response": response}))
        visible = Event()
        with patch("bench_client.perf_counter", side_effect=range(11, 18)):
            self.assertEqual(read_stream(events, 10, visible), (response, 3, 6))
        self.assertTrue(visible.is_set())
        for invalid in (events[:-1], events[1:]):
            with self.assertRaises(ValueError):
                read_stream(invalid, 0, Event())
        failed = stream(("failed", {"response": {"status": "failed", "error": {"code": "server_error"}}}))
        with self.assertRaises(RuntimeError):
            read_stream(failed, 0, Event())


if __name__ == "__main__":
    unittest.main()
