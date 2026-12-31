"""Fixed-length Responses requests for measuring prefill and decode without prefix reuse."""


def scenarios():
    """Yield a name, per-request input token count and requests to submit together."""
    for size, limit, colors in (
        (512, 256, ("red",)),
        (2048, 128, ("red",)),
        (4096, 128, ("red",)),
        (512, 128, ("red", "green", "blue")),
    ):
        requests = []
        for color in colors:
            # Tekken v15 uses 63 tokens for the template and instructions,
            # plus one per padding word. The first case matches the original bench.
            prompt = ("The following is a sequence of padding words." + (" " + color) * (size - 63) +
                      "\nIgnore the padding. Write a detailed onboarding guide for a new contributor "
                      "to an open source C++ inference engine on macOS. Include 12 numbered sections, "
                      "with a paragraph in each section.")
            requests.append({"model": "dotori", "input": prompt, "temperature": 0, "max_output_tokens": limit})
        prefix = f"{len(requests)}x" if len(requests) > 1 else ""
        yield f"{prefix}{size}x{limit}", size, requests
