"""Small reproducible agent sessions. Each run(*requests) is a fork followed by a join."""
import json
import re


def user(text):
    return {"role": "user", "content": text}


def turn(*items, tools=()):
    return {"model": "dotori", "input": list(items), "temperature": 0,
            "max_output_tokens": 2048, "tools": list(tools)}


def answer(items):
    if len(items) != 1 or items[0]["type"] != "message":
        raise ValueError(f"Expected an assistant message, got {items}")
    return "".join(part["text"] for part in items[0]["content"])


def check_contains(items, expected):
    if expected not in answer(items):
        raise ValueError(f"Missing {expected!r} in {items}")


def check_lines(items, *expected):
    lines = tuple(line.strip() for line in answer(items).strip().splitlines())
    if lines != expected:
        raise ValueError(f"Expected {expected!r}, got {lines!r}")


def result(items, name, arguments, output):
    calls = [item for item in items if item["type"] == "function_call"]
    if len(calls) != 1 or calls[0]["name"] != name or json.loads(calls[0]["arguments"]) != arguments:
        raise ValueError(f"Expected {name}({arguments}), got {items}")
    return {"type": "function_call_output", "call_id": calls[0]["call_id"], "output": output}


def function(name, description, **properties):
    return {"type": "function", "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": list(properties)}}


def conversation(run):
    notes = "".join(f"Day {i}: meet at platform {1 + i % 6} at 09:00. Pack a lunch and bring the trail map.\n"
                    for i in range(1, 41))
    history = [user("My group is planning a walking tour. Here is our draft itinerary.\n" + notes +
                    "Change day 12 to meet at the museum at 10:30. Write a short message to the group.")]
    reply, = run(turn(*history))
    check_contains(reply, "10:30")
    history.extend([*reply, user("Now write a packing checklist for that day, in five short bullet points.")])
    reply, = run(turn(*history))
    history.extend([*reply, user("Remind me of the new meeting time on day 12. Use HH:MM only.")])
    reply, = run(turn(*history))
    check_lines(reply, "10:30")


def test_cases(count):
    return "".join(f"    assert clamp({i}, 0, 100) == {min(i, 100)}\n" for i in range(count))


def coding(run):
    tools = [function("read_file", "Read a project file.", path={"type": "string"})]
    history = [user("These are the existing tests for a Python utility.\n" + test_cases(384) +
                    "Read limits.py using read_file, then read test_limits.py using read_file. "
                    "Do this in order, one tool call at a time. Then identify the bug and give the "
                    "corrected clamp function in a Python code block.")]
    for path, contents in (
        ("limits.py", "def clamp(x, low, high):\n    return min(high, min(low, x))\n"),
        ("test_limits.py", "def test_clamp():\n" + test_cases(192) + "    assert clamp(-1, 0, 100) == 0\n"),
    ):
        reply, = run(turn(*history, tools=tools))
        history.extend([*reply, result(reply, "read_file", {"path": path}, contents)])
    reply, = run(turn(*history, tools=tools))
    check_contains(reply, "max(")
    history.extend([*reply, user("Write one new assert statement covering a nonzero lower bound. No tools.")])
    reply, = run(turn(*history, tools=tools))
    check_contains(reply, "assert")


def build_log(start, end):
    return "".join(f"tests/test_worker.py::test_replay[worker-{i % 16:02d}-case-{i:05d}] "
                   f"PASSED in {i % 30 + 1} ms\n" for i in range(start, end))


def long_session(run):
    history = [user("Review this continuous integration log.\n" + build_log(0, 1850) +
                    "FAILED tests/test_worker.py::test_backpressure - AssertionError: queue was full\n"
                    "Which test failed? Reply with only its function name.")]
    reply, = run(turn(*history))
    check_lines(reply, "test_backpressure")
    history.extend([*reply, user("Here is the next part of the same log.\n" + build_log(1850, 2140) +
                                 "FAILED tests/test_cache.py::test_reuse - wrong cache key\n"
                                 "Give the name of the new failure only.")])
    reply, = run(turn(*history))
    check_lines(reply, "test_reuse")
    history.extend([*reply, user("List both failed test names in order, one per line.")])
    reply, = run(turn(*history))
    check_lines(reply, "test_backpressure", "test_reuse")


def subagents(run):
    tools = [function("launch_pair", "Launch two arithmetic workers in parallel."),
             function("wait_pair", "Wait for both workers and return their results.")]
    history = [user("Call launch_pair, then call wait_pair, then report the two results in order. "
                    "You must use both tools, one at a time.")]
    launch, = run(turn(*history, tools=tools))
    shared = "Here is a price list.\n" + "".join(f"Item {i} costs {i} credits per unit.\n" for i in range(149))
    history.extend([*launch, result(launch, "launch_pair", {}, shared + "Both workers are running. Call wait_pair.")])
    workers = [turn(user(shared + f"How much for 5 units of item {i}? Reply with digits only.")) for i in (17, 23)]
    left, right, wait = run(*workers, turn(*history, tools=tools))
    check_lines(left, "85")
    check_lines(right, "115")
    results = json.dumps([answer(left), answer(right)])
    history.extend([*wait, result(wait, "wait_pair", {}, results)])
    reply, = run(turn(*history, tools=tools))
    # The parent can format the two results as a numbered list.
    text = re.sub(r"^[ \t]*[12][.)][ \t]+", "", answer(reply), flags=re.MULTILINE)
    if re.findall(r"-?\d+", text) != ["85", "115"]:
        raise ValueError(f"Expected worker results 85 then 115, got {answer(reply)!r}")


def background(run):
    job = turn(user("Review these regression tests.\n" + test_cases(180) +
                    "Write a detailed review in four short paragraphs about testing clamp."))
    question = turn(user("What is 6 times 7? Reply with the number only."))
    review, reply = run(job, question, stagger=True)
    check_contains(review, "clamp")
    check_lines(reply, "42")


SESSIONS = [(conversation, 0.20), (coding, 0.35), (long_session, 0.20), (subagents, 0.15), (background, 0.10)]
