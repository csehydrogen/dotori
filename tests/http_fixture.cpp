// Test-only engine. Exercise the production HTTP routes without weights or Metal.
#include "dotori/http.hpp"

#include <chrono>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
dotori::Stats generate(const dotori::Request& request, const dotori::Sink& sink) {
    static std::mutex active;
    std::unique_lock lock(active, std::try_to_lock);
    if (!lock) throw std::logic_error("Concurrent inference");

    static int cancelled = 0;
    const auto& prompt = request.messages.back().content;
    if (prompt == "too-long") throw std::invalid_argument("Prompt exceeds the context.");
    if (prompt == "fail") throw std::runtime_error("Private engine details");
    if (prompt == "hold") {
        std::cout << "generating" << std::endl;
        sink("ready");
        // A bounded wait also makes failures in the disconnect check visible.
        for (int i = 0; i < 600; ++i) {
            if (!sink("")) {
                ++cancelled;
                return {3, 1, false};
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        throw std::runtime_error("Missing cancellation");
    }
    if (prompt == "cancelled") {
        sink(std::to_string(cancelled));
        return {3, 1, true};
    }
    if (prompt == "reasoning") return {3, 5, false, 4};
    if (prompt == "options") {
        sink(request.messages.front().role + ":" + request.messages.front().content + " " +
             request.reasoning_effort + " " + std::to_string(request.temperature) + " " +
             std::to_string(request.max_tokens));
        return {3, 1, true};
    }
    // Deliberately split Korean code points and an emoji across callbacks.
    const std::string text = "도토리🌰\n\"";
    dotori::Stats stats{3, 0, false};
    for (char c : text) {
        if (stats.completion_tokens == request.max_tokens || !sink({&c, 1})) return stats;
        ++stats.completion_tokens;
    }
    stats.stopped = true;
    return stats;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    dotori::serve(std::stoi(argv[1]), generate);
}
