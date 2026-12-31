#include "dotori/nano.hpp"
#include <iostream>
#include <stdexcept>

using namespace dotori;

int main(int argc, char** argv) try {
    if (argc != 2) {
        std::cerr << "usage: engine_test MODEL.gguf\n";
        return 2;
    }
    Options options;
    options.model = argv[1];
    options.batch = 16;
    Nano model(options);
    Request request;
    request.messages = {{"user", "What is 6 times 7? Reply with the number only."}};
    request.max_tokens = 128;

    // The 29-token prompt saves its first chunk before notifying the text sink.
    auto prefill = model.generate(request, [](std::string_view) { return false; });
    if (prefill.prompt_tokens != 16 || prefill.completion_tokens || prefill.cached_tokens ||
        prefill.reasoning_tokens || prefill.stopped)
        throw std::runtime_error("incorrect usage at prefill cancellation");

    // The cached chunk leaves just one final batch, so every callback now
    // represents a generated token, including the hidden reasoning.
    auto full = model.generate(request, [](std::string_view) { return true; });
    int delivered = 0;
    bool visible = false;
    auto partial = model.generate(request, [&](std::string_view piece) {
        ++delivered;
        visible = !piece.empty();
        return !visible;
    });
    if (!visible || partial.prompt_tokens != 29 || partial.cached_tokens != 16 ||
        partial.completion_tokens != delivered || partial.completion_tokens >= full.completion_tokens ||
        !full.reasoning_tokens || partial.reasoning_tokens != full.reasoning_tokens || partial.stopped)
        throw std::runtime_error("incorrect usage at first visible token cancellation");
    std::cout << "Engine callback and cancellation checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
