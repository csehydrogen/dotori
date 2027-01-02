"""Measure a fixed token grid or replay checked, variable-length agent sessions."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import resource
import statistics
import subprocess
from time import perf_counter

import bench_quick
from bench_client import fingerprint, stage
from bench_sessions import SESSIONS, turn, user
from model_test import server

ROOT = Path(__file__).resolve().parents[1]


def batch_size(value):
    batch = int(value)
    if not 1 <= batch <= 49152:
        raise argparse.ArgumentTypeError("batch size must be 1..49152")
    return batch


def normalize(output, group):
    # Preserve the original baseline's prompt lengths and call IDs by
    # excluding reasoning before numbering the items that will be replayed.
    items = []
    for i, original in enumerate(item for item in output if item["type"] != "reasoning"):
        item = original.copy()
        item.pop("id", None)
        if "call_id" in item:
            item["call_id"] = f"call_{group}_{i}"
        items.append(item)
    return items


def validate(body, response, row, size):
    if size is not None:
        if (row["prompt"], row["generated"], row["cached"]) != (size, body["max_output_tokens"], 0):
            raise ValueError(f"Changed quick workload: {row}")
        if response["status"] == "incomplete" and response["incomplete_details"]["reason"] == "max_output_tokens":
            return
    if response["status"] != "completed" or not response["output"]:
        raise ValueError(f"Expected complete output: {response['status']} {response['incomplete_details']}")


class Replay:
    def __init__(self, port, log, name, reference, size=None):
        self.port, self.log = port, log
        self.name, self.size = name, size
        self.expected = reference["trace"] if reference else None
        self.groups, self.trace = [], []

    def __call__(self, *bodies, stagger=False):
        index = len(self.groups)
        label = f"{self.name}/{index + 1}"
        print(f"  {label}  {len(bodies)} request(s)", end="", flush=True)
        if self.expected is not None:
            if index >= len(self.expected) or len(self.expected[index]["outputs"]) != len(bodies):
                raise ValueError(f"{label}: changed session topology")
        group, responses = stage(self.port, self.log, bodies, stagger)
        rows = group["requests"]
        outputs = []
        for body, response, row in zip(bodies, responses, rows):
            validate(body, response, row, self.size)
            outputs.append(normalize(response["output"], index))
        # Keep the original ceilings so MTP can speculate through EOS. A change
        # to the actual natural lengths invalidates the comparison.
        limits = [r["generated"] for r in rows]
        trace = {"inputs": [r["prompt"] for r in rows], "outputs": limits,
                 "sha256": fingerprint([stagger, bodies, outputs, [r["reasoning"] for r in rows]])}
        if self.expected is not None and trace != self.expected[index]:
            raise ValueError(f"{label}: changed requests, output or token counts. Refusing a timing comparison.")
        if index == 0 and any(r["cached"] for r in rows):
            raise ValueError(f"{label}: unexpected reuse from another scenario")
        peak = max(r["peak_batch"] for r in group["engine"])
        if len(rows) > 1 and peak < len(rows):
            raise ValueError(f"{label}: expected {len(rows)} concurrent decodes, saw {peak}")
        print(f"  {group['wall_s']:7.2f}s  input {[r['prompt'] for r in rows]}  cached "
              f"{[r['cached'] for r in rows]}  output {limits}  peak {peak}", flush=True)
        self.trace.append(trace)
        self.groups.append(group)
        return outputs

    def finish(self):
        if self.expected is not None and len(self.groups) != len(self.expected):
            raise ValueError(f"{self.name}: session ended early")
        return {"wall_s": sum(g["wall_s"] for g in self.groups), "groups": self.groups, "trace": self.trace}


def warmup(port, log):
    print("Warming the model and sparse attention kernels…", flush=True)
    warm = turn(user("Ignore this padding:" + " blue" * 2050 + "\nWhat is 6 times 7? Answer briefly."))
    _, replies = stage(port, log, [warm])
    if replies[0]["status"] != "completed":
        raise ValueError("Warm-up failed")


def trial(args, reference, log):
    cases = {}
    with server(args, bool(args.mtp), log, cache=not args.quick, batch=args.batch) as port:
        warmup(port, log)
        if args.quick:
            for name, size, bodies in bench_quick.scenarios():
                run = Replay(port, log, name, reference[name] if reference else None, size)
                run(*bodies)
                cases[name] = run.finish()
        else:
            for session, _ in SESSIONS:
                name = session.__name__
                run = Replay(port, log, name, reference[name] if reference else None)
                session(run)
                cases[name] = run.finish()
    return cases


def summarize(trials):
    summary = {}
    for name, case in trials[0].items():
        times = [trial[name]["wall_s"] for trial in trials]
        groups = [g for trial in trials for g in trial[name]["groups"]]
        requests = [r for g in groups for r in g["requests"]]
        engine = [r for g in groups for r in g["engine"]]
        prompt = sum(r["prompt"] for r in requests)
        tested = sum(r.get("tested", 0) for r in engine)
        texts = [r["first_text_s"] for r in requests if r["first_text_s"] is not None]
        tools = [r["first_tool_s"] for r in requests if r["first_tool_s"] is not None]
        summary[name] = {
            "wall_s": statistics.median(times), "samples_s": times, "trace": case["trace"],
            "input_tokens": prompt // len(trials),
            "output_tokens": sum(r["generated"] for r in requests) // len(trials),
            "cache_fraction": sum(r["cached"] for r in requests) / prompt,
            "first_text_s": statistics.median(texts) if texts else None,
            "first_tool_s": statistics.median(tools) if tools else None,
            "peak_batch": max(r["peak_batch"] for r in engine),
            "prefill_tps": statistics.median(r["prefill_tps"] for r in engine),
            "decode_tps": statistics.median(r["decode_tps"] for r in engine if "decode_tps" in r),
            "acceptance": sum(r.get("accepted", 0) for r in engine) / tested if tested else None,
        }
        if name == "background":
            summary[name]["foreground_s"] = statistics.median(g["requests"][1]["elapsed_s"] for g in groups)
    return summary


def score(results, reference, weights):
    if results.keys() != reference.keys() or results.keys() != weights.keys():
        raise ValueError("Mismatched benchmark scenarios")
    if not math.isclose(sum(weights.values()), 1):
        raise ValueError("Weights must sum to one")
    return 100 * math.exp(sum(w * math.log(reference[name]["wall_s"] / results[name]["wall_s"])
                              for name, w in weights.items()))


def default_reference(suite, batch):
    # Prefill grouping affects greedy output lengths. Keep each session
    # score tied to its own checked trace, including the original 32 run.
    if suite == "sessions":
        if batch is None:
            batch = 2048
        if batch in (128, 2048):
            return ROOT / "benchmarks" / f"sessions-{batch}.json"
    return ROOT / "benchmarks" / f"{suite}.json"


def report(args):
    suite = "quick" if args.quick else "sessions"
    weights = {} if args.quick else {fn.__name__: w for fn, w in SESSIONS}
    model = Path(args.model)
    profile = {"suite": suite, "model": model.name, "model_bytes": model.stat().st_size, "weights": weights}
    reference = None
    if not args.record:
        path = args.baseline or default_reference(suite, args.batch)
        baseline = json.loads(path.read_text())
        if baseline["profile"] != profile:
            raise ValueError(f"Incompatible profile in {path}")
        reference = baseline["results"]
        print(f"Reference: {path}")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "build" / "bench" / f"{suite}-{timestamp}"
    folder.mkdir(parents=True)
    print(f"Results: {folder}", flush=True)
    metadata = {
        "profile": profile, "utc": timestamp, "mtp": Path(args.mtp).name if args.mtp else None,
        "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
        "memory_bytes": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        "macos": platform.mac_ver()[0],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
    }
    start = perf_counter()
    trials = []
    for i in range(args.repeat):
        print(f"{suite} {i+1}/{args.repeat} · {metadata['chip']} · MTP {metadata['mtp'] or 'off'}", flush=True)
        with (folder / f"server-{i+1}.log").open("w+b") as log:
            result = trial(args, reference or (trials[0] if trials else None), log)
            log.seek(0)
            metadata["engine"] = next(line for line in log.read().decode().splitlines() if line.startswith("Metal:"))
        trials.append(result)
        (folder / f"trial-{i+1}.json").write_text(json.dumps(result, indent=2) + "\n")
    results = summarize(trials)
    print(f"{'Scenario':<17} {'Wall':>9} {'Cache':>7} {'Prefill':>9} {'Decode':>9} {'Speedup':>9}")
    for name, r in results.items():
        speedup = f"{reference[name]['wall_s']/r['wall_s']:.3f}x" if reference else "record"
        print(f"{name:<17} {r['wall_s']:8.2f}s {r['cache_fraction']:6.1%} {r['prefill_tps']:9.1f} "
              f"{r['decode_tps']:9.1f} {speedup:>9}")
    metadata["results"] = results
    times = sorted(r["elapsed_s"] for trial in trials for case in trial.values()
                   for group in case["groups"] for r in group["requests"])
    metadata["request_p50_s"] = statistics.median(times)
    metadata["request_p95_s"] = times[math.ceil(len(times) * .95) - 1]
    print(f"Request latency: p50 {metadata['request_p50_s']:.2f}s · p95 {metadata['request_p95_s']:.2f}s")
    if weights:
        metadata["score"] = score(results, reference or results, weights)
        print(f"Foreground chat during review: {results['background']['foreground_s']:.2f}s")
        print(f"Session score: {metadata['score']:.2f} (reference 100)")
    metadata["duration_s"] = perf_counter() - start
    metadata["peak_child_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    (folder / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Total: {metadata['duration_s']:.1f}s · Results: {folder / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--mtp")
    parser.add_argument("--batch", type=batch_size, help="Override the server's maximum prefill chunk size.")
    parser.add_argument("--repeat", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", type=Path, help="Use a previous summary.json for comparison.")
    mode.add_argument("--record", action="store_true", help="Record a fresh reference without overwriting the checked-in one.")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    report(args)
