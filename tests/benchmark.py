"""One local request at a time. Read prefill_tps and decode_tps in the server log."""
import argparse
import json

from http_test import CHAT, chat, request
from model_test import server


def send(port, prompt, limit):
    status, _, data = request(port, CHAT, chat(prompt, max_tokens=limit, temperature=0), timeout=300)
    if status != 200:
        raise RuntimeError(data[:512])
    return json.loads(data)


def measure(args, draft):
    # A fixed-size synthetic prompt for comparing kernel paths across changes.
    prompt = ("The following is a sequence of padding words." + " red" * 449 +
              "\nIgnore the padding. Write a detailed onboarding guide for a new contributor "
              "to an open source C++ inference engine on macOS. Include 12 numbered sections, "
              "with a paragraph in each section.")
    # This benchmark measures the full 512-token prefill on every trial.
    with server(args, draft, cache=False) as port:
        print("Warm-up", flush=True)
        send(port, "What is 6 times 7? Reply with the number only.", 128)
        for i in range(3):
            print(f"Trial {i + 1}", flush=True)
            result = send(port, prompt, 256)
            usage = result["usage"]
            if usage.get("prompt_tokens_details", {}).get("cached_tokens", 0):
                raise ValueError(f"Unexpected cache hit: {usage}")
            if (usage["prompt_tokens"], usage["completion_tokens"]) != (512, 256):
                raise ValueError(f"Unexpected workload size: {usage}")
            print(usage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--mtp")
    args = parser.parse_args()
    measure(args, False)
    if args.mtp:
        measure(args, True)
