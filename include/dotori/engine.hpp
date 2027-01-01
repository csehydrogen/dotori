#pragma once

#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace dotori {
inline constexpr unsigned max_context_tokens = 1u << 20;
inline constexpr unsigned max_output_tokens = 1u << 18;
inline constexpr unsigned default_input_tokens = 1u << 18;

struct ContextWindowExceeded : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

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
    int max_tokens = max_output_tokens;
    float temperature = 1;
    std::string reasoning_effort = "low";
    // Serialized Mistral function definitions, or empty for text-only generation.
    std::string tools_json = {};
    double min_p = 0.005;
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

    Sink() = default;
    template <class F>
        requires std::is_invocable_r_v<bool, F&, std::string_view>
    Sink(F text, std::function<bool(ToolMarker)> marker = {})
        : text(std::move(text)), marker(std::move(marker)) {}
    bool operator()(std::string_view piece) const { return text(piece); }
};
using Generate = std::function<Stats(const Request&, const Sink&)>;
} // namespace dotori
