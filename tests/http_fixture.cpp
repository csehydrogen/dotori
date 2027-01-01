// Test-only engine. Exercise the production HTTP routes without weights or Metal.
#include "dotori/http.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace {
dotori::Stats generate(const dotori::Request& request, const dotori::Sink& sink) {
    static std::atomic<int> cancelled{0};
    const auto& prompt = request.messages.back().content;
    if (prompt == "too-long") throw dotori::ContextWindowExceeded("Prompt exceeds the context.");
    if (prompt == "fail") throw std::runtime_error("Private engine details");
    if (prompt == "silent") {
        // Model prefill polls the sink without emitting text.
        for (int i = 0; i < 35; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (!sink("")) {
                ++cancelled;
                return {i, 0, false};
            }
        }
        sink("ready");
        return {35, 1, true};
    }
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
        sink(std::to_string(cancelled.load()));
        return {3, 1, true};
    }
    if (prompt == "reasoning") return {3, 5, false, 4, 2};
    if (prompt == "options") {
        sink(request.messages.front().role + ":" + request.messages.front().content + " " +
             request.reasoning_effort + " " + std::to_string(request.temperature) + " " +
             std::to_string(request.min_p) + " " + std::to_string(request.max_tokens));
        return {3, 1, true};
    }
    if (prompt == "preceding-role") {
        const auto n = request.messages.size();
        sink(n > 1 ? request.messages[n - 2].role : "none");
        return {3, 1, true};
    }
    if (prompt == "scope") {
        std::string text = request.disable_tools ? "disabled" : "auto";
        if (request.compaction) text += " compact";
        if (const auto& s = request.tool_scope)
            text += " " + s->installation + "/" + s->session + "/" + s->thread + "/" + s->window;
        sink(text);
        return {3, 1, true};
    }
    constexpr int hidden[] = {123456, 65432, 222222};
    if (prompt == "reasoning:history") {
        // Check exact synthetic IDs locally and expose only where the block landed.
        std::string seen;
        for (const auto& message : request.messages) {
            if (message.reasoning.empty()) continue;
            if (message.role != "assistant" || !std::ranges::equal(message.reasoning, hidden))
                throw std::runtime_error("incorrect replayed reasoning");
            seen += message.tool_calls.empty() ? "text" : "call";
        }
        sink(seen.empty() ? "none" : seen);
        return {3, 1, true};
    }
    if (request.messages.back().role == "tool") {
        // Echo the actual history passed to the engine, including the call/result pairing.
        for (const auto& message : request.messages) {
            for (const auto& call : message.tool_calls)
                sink(call.id + ":" + call.name + ":" + call.arguments + "\n");
            if (message.role == "tool") sink(message.tool_call_id + ":" + message.content + "\n");
        }
        return {3, 1, true};
    }
    if (prompt == "specs" || prompt == "literal") {
        sink(prompt == "specs" ? request.tools_json : "[TOOL_CALLS]lookup[ARGS]{}");
        return {3, 1, true};
    }
    auto call = [&](std::string_view name, std::string_view arguments) {
        return sink.marker(dotori::ToolMarker::call) && sink(name) &&
               sink.marker(dotori::ToolMarker::arguments) && sink(arguments);
    };
    if (prompt == "reasoning:text" || prompt == "reasoning:call") {
        if (!sink.reasoning || !sink.reasoning(hidden)) return {3, 5, false, 3};
        bool done = prompt == "reasoning:text" ? sink("answer") : call("lookup", R"({"q":"test"})");
        return {3, 9, done, 3};
    }
    if (prompt.starts_with("bare:")) {
        if (prompt == "bare:prose") sink("Use ");
        sink("exec");
        sink("_command");
        if (prompt == "bare:name") return {3, 3, true};
        if (prompt == "bare:explicit") return {3, 7, call("lookup", R"({"q":"test"})")};
        if (prompt == "bare:literal") {
            sink("[ARGS]{}");
            return {3, 6, true};
        }
        if (!sink.marker(dotori::ToolMarker::arguments)) return {3, 3, false};
        sink(prompt == "bare:invalid" ? "[]" : R"({"cmd":"pwd"})");
        if (prompt == "bare:parallel") call("lookup", R"({"q":"test"})");
        if (prompt == "bare:broken") call("lookup", "{");
        return {3, 8, prompt != "bare:cutoff"};
    }
    if (prompt.starts_with("call:")) {
        if (prompt == "call:partial") {
            call("lookup", "{");
            return {3, 4, false};
        }
        if (prompt == "call:search") {
            call("tool_search", R"({"query":"lookup"})");
        } else if (prompt == "call:bad-args") {
            call("lookup", "[]");
        } else if (call("lookup", R"({"q":"도토리"})")) {
            if (prompt == "call:parallel") call("multi_agent_v1.spawn_agent", R"({"message":"hello"})");
            if (prompt == "call:undeclared") call("unknown", "{}");
            if (prompt == "call:broken") call("lookup", "{");
            if (prompt == "call:extra-marker") return {3, 8, sink.marker(dotori::ToolMarker::arguments)};
        }
        return {3, 8, true};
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
    if (argc == 3) {
        dotori::serve(std::stoi(argv[1]), generate, std::stoul(argv[2]));
    } else if (argc == 2) {
        std::mutex active;
        dotori::serve(
            std::stoi(argv[1]),
            [&](const auto& request, const auto& sink) {
                std::unique_lock lock(active, std::try_to_lock);
                if (!lock) throw std::logic_error("Concurrent inference");
                return generate(request, sink);
            },
            1, 8192, std::chrono::milliseconds(100));
    } else {
        return 2;
    }
}
