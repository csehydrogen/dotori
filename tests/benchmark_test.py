"""Check timing and replay invariants without loading the model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

from bench_client import read_stream
from bench_mtp import check_decode, workloads
from bench_prefill import interruption, parse_args, report
from bench_sessions import background, long_session, subagents
from benchmark import Replay, default_reference, normalize, score, validate


def stream(*events):
    return [b"data: " + json.dumps({"sequence_number": i, "type": "response." + kind, **data}).encode()
            for i, (kind, data) in enumerate(events)]


def reply(text):
    return [{"type": "message", "content": [{"type": "output_text", "text": text}]}]


class BenchmarkTest(unittest.TestCase):
    def test_prefill_sweep_options(self):
        default = parse_args(["binary", "model"])
        self.assertEqual(default.batches, [32, 64, 128, 256])
        self.assertFalse(default.no_interruption)
        with patch("sys.stderr"):
            for batches in ([], ["0"], ["33"], ["128", "128"], ["49184"]):
                with self.subTest(batches=batches), self.assertRaises(SystemExit):
                    parse_args(["binary", "model", "--batches", *batches])

    @patch("builtins.print")
    @patch("bench_prefill.trial")
    def test_wide_sweep(self, trial, output):
        args = parse_args(["binary", "model", "--batches", "128", "49152", "--repeat", "2", "--no-interruption"])
        self.assertTrue(args.no_interruption)

        def result(trace):
            row = dict(prefill_s=1, prefill_tps=512)
            case = dict(groups=[dict(engine=[row])], trace=trace)
            return dict(memory=dict(index_scratch=0, kv_positions=8192), cases=dict(long_session=case))

        with TemporaryDirectory() as folder, patch("bench_prefill.ROOT", Path(folder)):
            trial.side_effect = [result(1), result(2), result(2), result(1)]
            report(args)
            self.assertEqual([call.args[1] for call in trial.call_args_list], [128, 49152, 49152, 128])
            self.assertIn("differ from batch 128", str(output.call_args_list))
            trial.side_effect = [result(1), result(2), result(3)]
            with self.assertRaisesRegex(ValueError, "across trials for batch 49152"):
                report(args)

    def test_session_references(self):
        self.assertEqual(default_reference("sessions", None), default_reference("sessions", 2048))
        self.assertEqual(default_reference("sessions", 4096), default_reference("sessions", 2048))
        for batch in (32, 128, 2048):
            baseline = json.loads(default_reference("sessions", batch).read_text())
            self.assertIn(f" | batch {batch} | ", baseline["engine"])
            self.assertEqual(baseline["profile"]["suite"], "sessions")
            self.assertEqual(baseline["score"], 100)
            self.assertEqual(sum(len(turn["outputs"]) for case in baseline["results"].values()
                                 for turn in case["trace"]), 17)
            self.assertEqual(default_reference("quick", batch), default_reference("quick", None))

    @patch("bench_prefill.stage")
    def test_prefill_during_decode(self, stage):
        count = {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"},
                 "output": reply("1\n2"), "usage": {}}
        answer = {"status": "completed", "output": reply("MAPLE")}
        counter = dict(prompt=28, cached=0, generated=384, max_text_gap_s=.12)
        arrival = dict(prompt=8192, cached=0)
        pair = {"requests": [counter, arrival], "engine": [dict(batched_steps=10), dict(batched_steps=10)]}

        def measure(text="1\n2"):
            stage.side_effect = [({}, [count]), (pair, [dict(count, output=reply(text)), answer])]
            return interruption(None, None)

        self.assertEqual(measure(), ({}, pair))
        self.assertTrue(stage.call_args.kwargs["stagger"])
        with self.assertRaises(ValueError):
            measure("different")
        arrival["cached"] = 32
        with self.assertRaises(ValueError):
            measure()
        arrival["cached"] = 0
        pair["engine"][0]["batched_steps"] = 0
        with self.assertRaises(ValueError):
            measure()

    def test_draft_workloads(self):
        cases = dict(workloads())
        self.assertEqual(list(cases), ["greedy-1", "default-1", "greedy-3", "default-3"])
        for name, bodies in cases.items():
            self.assertEqual(len(bodies), int(name[-1]))
            for body in bodies:
                self.assertNotIn("min_p", body)
                self.assertEqual(body.get("temperature"), 0 if name.startswith("greedy") else None)
        one = dict(peak_batch=1, batched_steps=0)
        three = dict(one, accepted=2, tested=4, proposals=6, verified_steps=2, verified_tokens=4)
        check_decode([one], 0)
        check_decode([three], 3)
        check_decode([dict(three, peak_batch=2, batched_steps=1), dict(peak_batch=2, batched_steps=1)], 3)
        for rows, depth in (([one], 1), ([three], 0), ([three], 1), ([one, one], 0),
                            ([dict(three, accepted=1)], 3), ([dict(three, proposals=4)], 3),
                            ([dict(three, verified_tokens=5)], 3)):
            with self.subTest(rows=rows, depth=depth), self.assertRaises(ValueError):
                check_decode(rows, depth)

    def test_digits_only_answer(self):
        def run(text):
            background(Mock(return_value=[reply("Review of clamp"), reply(text)]))

        run(" 42\n")
        for wrong in ("142", "420", "42 or 43"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                run(wrong)

    def test_failure_order(self):
        def run(text):
            long_session(Mock(side_effect=[[reply("test_backpressure")], [reply("test_reuse")],
                                           [reply(text)]]))

        run("test_backpressure\ntest_reuse\n")
        for wrong in ("test_reuse\ntest_backpressure", "test_backpressure\ntest_reuse_extra"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                run(wrong)

    def test_worker_results(self):
        def call(name):
            return [{"type": "function_call", "call_id": name, "name": name, "arguments": "{}"}]

        def run(text, left="85", right="115"):
            subagents(Mock(side_effect=[[call("launch_pair")],
                                        [reply(left), reply(right), call("wait_pair")], [reply(text)]]))

        run("1. 85\n2. 115")
        run("85, 115")
        for wrong in ("1. 115\n2. 85", "185, 115", "85, 115, 42"):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                run(wrong)
        with self.assertRaises(ValueError):
            run("85, 115", left="185")
        with self.assertRaises(ValueError):
            run("85, 115", right="1150")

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
        reasoning = {"id": "rs_1", "type": "reasoning", "summary": [],
                     "content": [{"type": "reasoning_text", "text": "Synthetic reasoning"}]}
        self.assertEqual(normalized, normalize([reasoning, *calls], 0))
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
        message = {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}
        call = {"type": "function_call", "status": "completed"}
        response = {"status": "completed", "error": None, "output": [message, call]}
        part = {"output_index": 0, "content_index": 0}
        events = stream(("in_progress", {}), ("output_text.delta", {**part, "delta": ""}),
                        ("output_text.delta", {**part, "delta": "Hi"}),
                        ("output_item.done", {"output_index": 0, "item": message}),
                        ("output_item.added", {"output_index": 1, "item": call}),
                        ("output_item.done", {"output_index": 1, "item": call}),
                        ("completed", {"response": response}))
        visible = Event()
        with patch("bench_client.perf_counter", side_effect=range(11, 18)):
            self.assertEqual(read_stream(events, 10, visible), (response, 3, 6, None))
        self.assertTrue(visible.is_set())
        for invalid in (events[:-1], events[1:]):
            with self.assertRaises(ValueError):
                read_stream(invalid, 0, Event())
        failed = stream(("failed", {"response": {"status": "failed", "error": {"code": "server_error"}}}))
        with self.assertRaises(RuntimeError):
            read_stream(failed, 0, Event())

    def test_streamed_text_matches_each_part(self):
        def message(*texts):
            return {"type": "message", "content": [{"type": "output_text", "text": t} for t in texts]}

        def replay(*pieces):
            outputs = [message("42", "!"), message("ok")]
            response = {"status": "completed", "error": None, "output": outputs}
            deltas = [("output_text.delta", {"output_index": i, "content_index": j, "delta": text})
                      for i, j, text in pieces]
            done = [("output_item.done", {"output_index": i, "item": item}) for i, item in enumerate(outputs)]
            return read_stream(stream(*deltas, *done, ("completed", {"response": response})), 0, Event())

        valid = [(0, 0, "4"), (0, 1, "!"), (0, 0, "2"), (1, 0, "ok")]
        with patch("bench_client.perf_counter", side_effect=[1, 3, 4, 8, 9, 10, 11]):
            self.assertEqual(replay(*valid)[3], 4)
        for invalid in (
            [], valid[1:], [(0, 0, "9"), *valid[1:]], [*valid, (0, 0, "2")],
            [*valid, (2, 0, "extra")], [(0, 1, "4"), *valid[1:]], [(1, 0, "4"), *valid[1:]],
        ):
            with self.subTest(pieces=invalid), self.assertRaises(ValueError):
                replay(*invalid)

    def test_no_visible_text(self):
        for output in ([], [{"type": "function_call"}],
                       [{"type": "message", "content": [{"type": "output_text", "text": ""}]}]):
            response = {"status": "completed", "error": None, "output": output}
            done = [("output_item.done", {"output_index": 0, "item": item}) for item in output]
            visible = Event()
            _, text_at, _, gap = read_stream(stream(*done, ("completed", {"response": response})), 0, visible)
            self.assertIsNone(text_at)
            self.assertIsNone(gap)
            self.assertFalse(visible.is_set())


if __name__ == "__main__":
    unittest.main()
