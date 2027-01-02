"""Sweep the prefill limit with cold prompts, a long session and an active decoder."""
import argparse
from datetime import datetime, timezone
import json
import re

import bench_quick
from bench_client import signature, stage
from bench_sessions import check_lines, long_session, turn, user
from benchmark import Replay, ROOT, batch_size, normalize, validate, warmup
from model_test import COUNT_PROMPT, server


def interruption(port, log):
    # Start a long prefill only after the counter's first visible text. Its
    # 28-token prompt is too short to restore a checkpoint from the solo run.
    count = dict(turn(user(COUNT_PROMPT)), max_output_tokens=384)
    question = turn(user("The secret word is MAPLE. Ignore this padding:" + " red" * (8192 - 34) +
                         "\nReply with the secret word only."))
    solo, reference = stage(port, log, [count])
    pair, replies = stage(port, log, [count, question], stagger=True)
    counter, arrival = pair["requests"]
    validate(count, replies[0], counter, 28)
    validate(question, replies[1], arrival, None)
    check_lines(normalize(replies[1]["output"], 0), "MAPLE")
    if signature(reference) != signature(replies[:1]):
        raise ValueError("Concurrent prefill changed the counting response")
    if (arrival["prompt"] != 8192 or arrival["cached"] or counter["max_text_gap_s"] is None
            or not all(row["batched_steps"] for row in pair["engine"])):
        raise ValueError(f"Expected a cold arrival during visible decoding: {pair}")
    return solo, pair


def trial(args, batch, path):
    cases = {}
    result = {"cases": cases}
    with path.open("w+b") as log, server(args, False, log, batch=batch) as port:
        warmup(port, log)
        # Longest first so the shared padding cannot hit a shorter checkpoint.
        for name, size, bodies in reversed(list(bench_quick.scenarios())):
            if size not in (512, 4096) or len(bodies) > 1:
                continue
            run = Replay(port, log, name, None, size)
            run(*bodies)
            cases[name] = run.finish()
        run = Replay(port, log, "long_session", None)
        long_session(run)
        cases["long_session"] = run.finish()
        cached = [group["requests"][0]["cached"] for group in run.groups]
        if cached != [0, 44448, 51424]:
            raise ValueError(f"Long-session checkpoint coverage changed: {cached}")
        if not args.no_interruption:
            result["solo"], result["overlap"] = interruption(port, log)
    lines = path.read_text().splitlines()
    engine = next(line for line in lines if line.startswith("Metal:"))
    if f" | batch {batch} | slots 3 | MTP off" not in engine:
        raise ValueError(f"Unexpected server configuration for batch {batch}: {engine}")
    memory = next(line for line in lines if line.startswith("Memory:"))
    result["engine"] = engine
    result["memory"] = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", memory)}
    return result


def report(args):
    folder = ROOT / "build" / "bench" / datetime.now(timezone.utc).strftime("prefill-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(f"Results: {folder}", flush=True)
    batches = args.batches
    traces = {}
    for i in range(args.repeat):
        shift = i % len(batches)
        for batch in batches[shift:] + batches[:shift]:
            print(f"Trial {i+1}/{args.repeat} · batch {batch}", flush=True)
            path = folder / f"trial-{i+1}-batch-{batch}"
            result = trial(args, batch, path.with_suffix(".log"))
            path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
            memory = result["memory"]
            print(f"  Index scratch {memory['index_scratch'] / 2**20:.1f} MiB · {memory['kv_positions']:,} KV positions")
            for name, case in result["cases"].items():
                first = case["groups"][0]["engine"][0]
                print(f"  {name:<14} {first['prefill_s']:7.3f}s to first token  {first['prefill_tps']:7.1f} tok/s")
            current = {k: v["trace"] for k, v in result["cases"].items()}
            if current != traces.setdefault(batch, current):
                raise ValueError(f"Output or token counts changed across trials for batch {batch}")
            if current != traces[batches[0]]:
                print(f"  Output or token counts differ from batch {batches[0]}. Compare cold prefill only.")
            if args.no_interruption:
                continue
            solo, pair = (result[key]["requests"][0] for key in ("solo", "overlap"))
            print(f"  Counter: {solo['elapsed_s']:.2f}s solo, {pair['elapsed_s']:.2f}s during prefill, "
                  f"longest text gap {1e3 * pair['max_text_gap_s']:.1f} ms", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--batches", type=batch_size, nargs="+", default=[32, 64, 128, 256],
                        help="Distinct multiples of 32 up to 49152. The first is the comparison reference.")
    parser.add_argument("--no-interruption", action="store_true", help="Skip the active decoder measurement.")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if len(set(args.batches)) != len(args.batches):
        parser.error("--batches must be distinct")
    if any(batch % 32 for batch in args.batches):
        parser.error("--batches must be multiples of 32 to preserve the long-session checkpoints")
    return args


if __name__ == "__main__":
    report(parse_args())
