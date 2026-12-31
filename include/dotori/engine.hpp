#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace dotori {
struct ToolCall {
    std::string id, name, arguments;
};
struct Message {
    std::string role, content;
    std::vector<ToolCall> tool_calls = {};
    std::string tool_call_id = {};
};
struct Request {
    std::vector<Message> messages;
    int max_tokens = 2048;
    float temperature = 0;
    std::string reasoning_effort = "low";
    // Serialized Mistral function definitions, or empty for text-only generation.
    std::string tools_json = {};
};
struct Stats {
    int prompt_tokens = 0, completion_tokens = 0;
    bool stopped = false;
    int reasoning_tokens = 0;
    int cached_tokens = 0;
};
enum class ToolMarker { call, arguments };
struct Sink {
    // Empty pieces poll for cancellation during prefill and hidden reasoning.
    // Returning false from either callback stops generation.
    std::function<bool(std::string_view)> text;
    // Only real control token IDs reach this callback. Literal marker text stays text.
    std::function<bool(ToolMarker)> marker = {};
    bool operator()(std::string_view piece) const { return text(piece); }
};
using Generate = std::function<Stats(const Request&, const Sink&)>;
} // namespace dotori
