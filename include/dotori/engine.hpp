#pragma once

#include <chrono>
#include <functional>
#include <optional>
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
    // Replay as ordinary text between native delimiters.
    std::string reasoning = {};
};
// Local cache identity only. Tool permissions always come from the current request.
struct ToolScope {
    std::string installation, session, thread, window;
    bool operator==(const ToolScope&) const = default;
};
struct Request {
    std::vector<Message> messages;
    int max_tokens = max_output_tokens;
    float temperature = 1;
    std::string reasoning_effort = "low";
    // Prompt-visible Mistral definitions. A text-only request can still present them.
    std::string tools_json = {};
    double min_p = 0.005;
    std::optional<ToolScope> tool_scope = {};
    bool compaction = false; // A summary that omitted the catalog and can request its recovery.
    bool disable_tools = false;
    bool parallel_tool_calls = true;
    bool default_compaction_limit = false; // Derive the available output after restoring omitted tools.
};
struct Stats {
    int prompt_tokens = 0, completion_tokens = 0;
    bool stopped = false;
    int reasoning_tokens = 0;
    int cached_tokens = 0;
    unsigned peak_batch = 1;
    unsigned kv_stalls = 0;
};
enum class ToolMarker { call, arguments };
struct Sink {
    // Empty pieces poll for cancellation during prefill and hidden reasoning.
    // Returning false from any callback stops generation.
    std::function<bool(std::string_view)> text;
    // Only real control token IDs reach this callback. Literal marker text stays text.
    std::function<bool(ToolMarker)> marker = {};
    // One completed leading THINK block, separate from visible output.
    std::function<bool(std::string_view)> reasoning = {};
    // Optional deadline for an empty text callback while the worker is silent.
    std::function<std::chrono::steady_clock::time_point()> next_poll = {};

    Sink() = default;
    template <class F>
        requires std::is_invocable_r_v<bool, F&, std::string_view>
    Sink(F text, std::function<bool(ToolMarker)> marker = {})
        : text(std::move(text)), marker(std::move(marker)) {}
    bool operator()(std::string_view piece) const { return text(piece); }
};
using Generate = std::function<Stats(const Request&, const Sink&)>;
} // namespace dotori
