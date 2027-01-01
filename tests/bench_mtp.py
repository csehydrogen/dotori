"""Compare target-only decoding with one to three proposals per verification.

Run python3 tests/bench_mtp.py build/dotori "$MODEL" --mtp "$MTP" --repeat 3
from the repository root. Each configuration starts a fresh server without
prefix reuse. Decode rates are per request. Wall time covers the entire group.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import resource
from statistics import median

import bench_quick
from bench_client import fingerprint, stage
from benchmark import ROOT, validate
from model_test import server


def workloads():
    for _, size, requests in bench_quick.scenarios():
        if size != 512:
            continue
        greedy = [dict(body, max_output_tokens=256) for body in requests]
        yield f"greedy-{len(requests)}", greedy
        # Exercise actual server defaults, including temperature and min_p.
        yield f"default-{len(requests)}", [{k: v for k, v in body.items() if k not in ("temperature", "min_p")}
                                           for body in greedy]


def signature(replies):
    # Keep completed reasoning, visible output, stop status and token counts.
    return fingerprint([(r["status"], r["usage"],
                         [{k: v for k, v in item.items() if k != "id"} for item in r["output"]])
                        for r in replies])


def check_decode(rows, tokens):
    if any(r["peak_batch"] != len(rows) or (len(rows) > 1 and not r["batched_steps"]) for r in rows):
        raise ValueError("The concurrent requests did not share a decode step")
    for row in rows:
        accepted, tested = row.get("accepted", 0), row.get("tested", 0)
        proposals, steps = row.get("proposals", 0), row.get("verified_steps", 0)
        committed = row.get("verified_tokens", 0)
        # An accepted EOS can end the final pass without a bonus token.
        if not (0 <= accepted <= tested <= proposals <= tokens * steps and 0 <= steps <= tested
                and tested - accepted <= steps and tested <= committed <= steps + accepted
                and steps + accepted - committed <= 1):
            raise ValueError(f"Inconsistent speculation counters: {row}")
        if tokens and len(rows) == 1 and proposals <= (tokens - 1) * steps:
            raise ValueError(f"Expected {tokens}-token speculation in single decoding: {row}")


def trial(args, tokens, log_path):
    groups, hashes = {}, {}
    with log_path.open("w+b") as log:
        with server(args, bool(tokens), log, cache=False, mtp_tokens=tokens or None) as port:
            # The fixed workloads can exhaust their limits during reasoning.
            # Also compare a greedy request with an actual visible answer.
            warm = {"model": "dotori", "input": "What is 6 times 7? Reply with the number only.",
                    "temperature": 0, "max_output_tokens": 256}
            _, replies = stage(port, log, [warm])
            if replies[0]["status"] != "completed" or not any(
                    item["type"] == "message" and item["content"][0]["text"] for item in replies[0]["output"]):
                raise ValueError("Warmup failed to produce an answer")
            hashes["warmup"] = signature(replies)
            # Time the same short, naturally stopping reply after startup.
            group, replies = stage(port, log, [warm])
            check_decode(group["engine"], tokens)
            if signature(replies) != hashes["warmup"]:
                raise ValueError("The warm server changed the short greedy answer")
            groups["short-1"] = group
            code = {"model": "dotori", "temperature": 0, "max_output_tokens": 1024,
                    "input": "Write a self-contained Python function named lower_bound that returns the first "
                             "index i where a sorted list of integers is at least the target. Include type "
                             "hints, a docstring and five assert statements. Output code only."}
            group, replies = stage(port, log, [code])
            validate(code, replies[0], group["requests"][0], None)
            check_decode(group["engine"], tokens)
            hashes["code-1"] = signature(replies)
            groups["code-1"] = group
            for name, bodies in workloads():
                group, replies = stage(port, log, bodies)
                for body, response, row in zip(bodies, replies, group["requests"]):
                    validate(body, response, row, 512)
                check_decode(group["engine"], tokens)
                if name.startswith("greedy"):
                    hashes[name] = signature(replies)
                groups[name] = group
                print(f"  {name:<10} {group['wall_s']:.2f}s", flush=True)
        log.seek(0)
        lines = log.read().decode().splitlines()
    line = next(line for line in lines if line.startswith("Memory:"))
    memory = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", line)}
    # Unlike RSS, the engine's ledger includes the mapped GPU weights.
    page_bytes = memory["kv_bytes"] // memory["kv_pages"]
    memory["observed_kv_bytes"] = page_bytes * max(
        row["kv_committed"] for group in groups.values() for row in group["engine"])
    memory["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"engine": next(line for line in lines if line.startswith("Metal:")),
            "memory": memory, "greedy": hashes, "groups": groups}


def summarize(trials):
    summary = {}
    for name in trials[0]["groups"]:
        groups = [trial["groups"][name] for trial in trials]
        rows = [r for g in groups for r in g["engine"]]
        counts = {k: sum(r.get(k, 0) for r in rows)
                  for k in ("accepted", "tested", "proposals", "verified_steps", "verified_tokens", "batched_steps")}
        steps = counts["verified_steps"]
        summary[name] = {
            "wall_s": median(g["wall_s"] for g in groups),
            "request_s": median(r["elapsed_s"] for g in groups for r in g["requests"]),
            "decode_tps": median(r["decode_tps"] for r in rows),
            "output_tps": median(sum(r["generated"] for r in g["requests"]) / g["wall_s"] for g in groups),
            "acceptance": counts["accepted"] / counts["tested"] if counts["tested"] else None,
            "tokens_per_verification": counts["verified_tokens"] / steps if steps else None,
            **counts,
        }
    return summary


def report(args):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = ROOT / "build" / "bench" / f"mtp-{timestamp}"
    folder.mkdir(parents=True)
    print(f"Results: {folder}", flush=True)
    modes = [0, 1, 2, 3]
    trials = {tokens: [] for tokens in modes}
    reference = None
    for i in range(args.repeat):
        # Rotate the launch order to distribute warm-machine effects.
        shift = i % len(modes)
        for tokens in modes[shift:] + modes[:shift]:
            print(f"Trial {i+1}/{args.repeat} · MTP {tokens or 'off'}", flush=True)
            path = folder / f"trial-{i+1}-mtp-{tokens}"
            # macOS reports the largest child RSS in bytes over a parent's
            # lifetime. Isolate each server so its peak excludes earlier runs.
            with ProcessPoolExecutor(max_workers=1) as worker:
                result = worker.submit(trial, args, tokens, path.with_suffix(".log")).result()
            path.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
            if reference is None:
                reference = result["greedy"]
            if result["greedy"] != reference:
                raise ValueError(f"Greedy reply or token counts changed in {path}")
            trials[tokens].append(result)

    summary = {"model": Path(args.model).name, "draft": Path(args.mtp).name, "repeat": args.repeat,
               "greedy": reference, "modes": {}}
    for tokens, runs in trials.items():
        memory = runs[0]["memory"].copy()
        memory["peak_rss_bytes"] = max(run["memory"]["peak_rss_bytes"] for run in runs)
        results = summarize(runs)
        summary["modes"][tokens] = {"engine": runs[0]["engine"], "memory": memory, "results": results}
        print(f"MTP {tokens or 'off'} · fixed {memory['fixed']/2**30:.2f} GiB · "
              f"peak RSS {memory['peak_rss_bytes']/2**30:.2f} GiB · KV {memory['kv_positions']:,} positions")
        print("Workload      Wall    Decode   Output   Accepted/tested    Acceptance   Proposals   Steps   Tok/step")
        for name, r in results.items():
            rate = f"{r['acceptance']:.1%}" if r["acceptance"] is not None else "—"
            counts = f"{r['accepted']}/{r['tested']}"
            length = f"{r['tokens_per_verification']:.2f}" if r["verified_steps"] else "—"
            print(f"{name:<10} {r['wall_s']:7.2f}s {r['decode_tps']:8.1f} {r['output_tps']:8.1f} "
                  f"{counts:>17} {rate:>13} {r['proposals']:11} {r['verified_steps']:7} {length:>10}")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--mtp", required=True)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    report(args)
