#include "responses.hpp"

#include <atomic>
#include <cstdint>
#include <ctime>
#include <stdexcept>

namespace dotori {
namespace {
using Json = nlohmann::json;

std::string id(const char* prefix) {
    static std::atomic<std::uint64_t> next{0};
    return prefix + std::to_string(std::time(nullptr)) + "_" + std::to_string(++next);
}

Json usage(const Stats& stats) {
    return {{"input_tokens", stats.prompt_tokens},
            {"input_tokens_details", {{"cached_tokens", stats.cached_tokens}}},
            {"output_tokens", stats.completion_tokens},
            {"output_tokens_details", {{"reasoning_tokens", stats.reasoning_tokens}}},
            {"total_tokens", stats.prompt_tokens + stats.completion_tokens}};
}

// Only the tokenizer can emit markers. Literal marker text cannot initiate a call.
struct Calls {
    struct Call {
        std::string name, args;
    };
    std::vector<Call> list;
    bool arguments = false;

    bool start(ToolMarker marker) {
        if (marker == ToolMarker::call) {
            if (!list.empty() && !arguments) return false;
            list.emplace_back();
            arguments = false;
        } else {
            if (list.empty() || arguments) return false;
            arguments = true;
        }
        return true;
    }

    void append(std::string_view piece) {
        auto& call = list.back();
        (arguments ? call.args : call.name).append(piece);
    }

    // A client can execute a call as soon as it receives output_item.done.
    // Validate the entire group before making any of it visible.
    bool valid(const ResponseRequest& input) const {
        if (!input.required.empty() && list.empty()) return false;
        if (!input.request.parallel_tool_calls && list.size() > 1) return false;
        for (const auto& call : list) {
            if (!input.tools.contains(call.name) || !valid_arguments(call.args)) return false;
        }
        return true;
    }
};

struct Output {
    using Clock = std::chrono::steady_clock;
    const ResponseRequest& input;
    const EventSink& send;
    Clock::time_point last_event;
    Json response;
    int sequence = 0;
    bool connected = true;
    std::string reasoning, message_id, text;
    std::size_t sent = 0;
    Calls calls;

    Output(const ResponseRequest& input, const EventSink& events)
        : input(input), send(events), response(input.echo) {
        response.update({{"object", "response"},
                         {"model", "dotori"},
                         {"id", id("resp_")},
                         {"status", "in_progress"},
                         {"created_at", std::time(nullptr)},
                         {"completed_at", nullptr},
                         {"error", nullptr},
                         {"incomplete_details", nullptr},
                         {"output", Json::array()},
                         {"usage", nullptr},
                         {"store", false}});
    }

    void emit(const char* type, Json event) {
        if (!send || !connected) return;
        event["type"] = type;
        event["sequence_number"] = sequence++;
        connected = send(event);
        last_event = Clock::now();
    }

    // Never emit an orphaned reasoning item on a length cutoff or malformed
    // tool call. Wait until a message or validated call can follow it.
    void finish_reasoning() {
        if (reasoning.empty()) return;
        Json item = {{"id", id("rs_")}, {"type", "reasoning"}, {"status", "in_progress"},
                     {"summary", Json::array()}, {"content", Json::array()}};
        if (send) emit("response.output_item.added", {{"output_index", 0}, {"item", item}});
        item["status"] = "completed";
        item["content"].push_back({{"type", "reasoning_text"}, {"text", std::exchange(reasoning, {})}});
        if (send) emit("response.output_item.done", {{"output_index", 0}, {"item", item}});
        response["output"].push_back(std::move(item));
    }

    void delta(std::string_view piece, bool flush = false) {
        text.append(piece);
        if (!send) return;
        // The first name can arrive without [TOOL_CALLS]. Delay streaming only
        // while the entire message is still a prefix of an allowed tool name.
        if (!flush && !sent) {
            auto it = input.tools.lower_bound(text);
            if (it != input.tools.end() && it->first.starts_with(text)) return;
        }
        const auto pending = std::string_view(text).substr(sent);
        const auto n = flush ? pending.size() : complete_prefix(pending);
        if (!n) return;
        finish_reasoning();
        const auto index = response["output"].size();
        if (message_id.empty()) {
            message_id = id("msg_");
            Json item = {{"id", message_id},
                         {"type", "message"},
                         {"role", "assistant"},
                         {"status", "in_progress"},
                         {"content", Json::array()}};
            emit("response.output_item.added", {{"output_index", index}, {"item", item}});
            Json part = {{"type", "output_text"}, {"text", ""}, {"annotations", Json::array()}};
            emit("response.content_part.added",
                 {{"item_id", message_id}, {"output_index", index}, {"content_index", 0}, {"part", part}});
        }
        emit("response.output_text.delta", {{"item_id", message_id},
                                            {"output_index", index},
                                            {"content_index", 0},
                                            {"delta", text.substr(sent, n)}});
        sent += n;
    }

    bool marker(ToolMarker marker) {
        if (calls.list.empty()) {
            // Only a native [ARGS] after an exact, authorized name can supply
            // the missing opener. Validate the whole group as usual.
            if (marker == ToolMarker::arguments && !sent && input.tools.contains(text))
                calls.list.push_back({std::exchange(text, {}), {}});
            else if (sent < text.size())
                delta({}, true);
        }
        return calls.start(marker);
    }

    void finish_message(bool stopped) {
        delta({}, true);
        if (text.empty()) return;
        finish_reasoning();
        if (message_id.empty()) message_id = id("msg_");
        Json part = {{"type", "output_text"}, {"text", text}, {"annotations", Json::array()}};
        Json item = {{"id", message_id},
                     {"type", "message"},
                     {"role", "assistant"},
                     {"status", stopped ? "completed" : "incomplete"},
                     {"content", Json::array({part})}};
        if (send) {
            const auto index = response["output"].size();
            emit("response.output_text.done",
                 {{"item_id", message_id}, {"output_index", index}, {"content_index", 0}, {"text", text}});
            emit("response.content_part.done",
                 {{"item_id", message_id}, {"output_index", index}, {"content_index", 0}, {"part", part}});
            emit("response.output_item.done", {{"output_index", index}, {"item", item}});
        }
        response["output"].push_back(std::move(item));
    }

    void finish_call(const Calls::Call& call) {
        finish_reasoning();
        const auto& [ns, name, search] = input.tools.at(call.name);
        const auto index = response["output"].size();
        if (search) {
            // Search arguments are an object, not a streamed function argument string.
            Json item = {{"id", id("ts_")}, {"type", "tool_search_call"}, {"call_id", id("call_")},
                         {"execution", "client"}, {"arguments", Json::parse(call.args)},
                         {"status", "in_progress"}};
            if (send) emit("response.output_item.added", {{"output_index", index}, {"item", item}});
            item["status"] = "completed";
            if (send) emit("response.output_item.done", {{"output_index", index}, {"item", item}});
            response["output"].push_back(std::move(item));
            return;
        }
        const auto item_id = id("fc_");
        Json item = {{"id", item_id}, {"type", "function_call"}, {"call_id", id("call_")},
                     {"name", name},  {"arguments", ""},         {"status", "in_progress"}};
        if (!ns.empty()) item["namespace"] = ns;
        if (send) {
            emit("response.output_item.added", {{"output_index", index}, {"item", item}});
            emit("response.function_call_arguments.delta",
                 {{"output_index", index}, {"item_id", item_id}, {"delta", call.args}});
            emit("response.function_call_arguments.done",
                 {{"output_index", index}, {"item_id", item_id}, {"name", name}, {"arguments", call.args}});
        }
        item["arguments"] = call.args;
        item["status"] = "completed";
        if (send) emit("response.output_item.done", {{"output_index", index}, {"item", item}});
        response["output"].push_back(std::move(item));
    }

    void fail(const char* code, const char* message) {
        response["status"] = "failed";
        response["error"] = {{"code", code}, {"message", message}};
        emit("response.failed", {{"response", response}});
    }
};
} // namespace

nlohmann::json generate_response(const ResponseRequest& input, const Generate& generate,
                                 const std::function<bool()>& writable, const EventSink& send,
                                 std::chrono::milliseconds progress_interval) {
    Output out(input, send);
    auto& response = out.response;
    if (send) {
        out.emit("response.created", {{"response", response}});
        out.emit("response.in_progress", {{"response", response}});
        if (!out.connected) return nullptr;
    }
    try {
        // Codex resets its idle timeout on SSE events, but ignores comments.
        // Prefill, reasoning and buffered tool arguments can all be silent.
        auto poll = [&] {
            out.connected = out.connected && writable();
            if (out.connected && send && progress_interval.count() > 0 &&
                Output::Clock::now() - out.last_event >= progress_interval)
                out.emit("response.in_progress", {{"response", response}});
            return out.connected;
        };
        Sink sink;
        if (send && progress_interval.count() > 0)
            sink.next_poll = [&] { return out.last_event + progress_interval; };
        sink.reasoning = [&](std::string_view block) {
            if (!poll()) return false;
            if (!out.reasoning.empty() || !out.text.empty() || !out.calls.list.empty())
                throw std::logic_error("Expected a single leading reasoning block.");
            out.reasoning = block;
            return true;
        };
        sink.text = [&](std::string_view piece) {
            if (!poll()) return false;
            if (!piece.empty()) {
                if (out.calls.list.empty())
                    out.delta(piece);
                else
                    out.calls.append(piece);
            }
            return out.connected;
        };
        bool malformed = false;
        sink.marker = [&](ToolMarker marker) {
            if (!out.marker(marker)) malformed = true;
            return !malformed && poll();
        };
        auto stats = generate(input.request, sink);
        if (!out.connected || !writable()) return nullptr;
        response["usage"] = usage(stats);
        const bool invalid_call = malformed || (stats.stopped && !out.calls.valid(input));
        const bool complete = stats.stopped && !invalid_call;
        out.finish_message(complete);
        if (complete) {
            for (const auto& call : out.calls.list)
                out.finish_call(call);
            response["status"] = "completed";
            response["completed_at"] = std::time(nullptr);
            if (send) out.emit("response.completed", {{"response", response}});
        } else {
            // Retrying deterministic invalid output as a server error repeats the same calls.
            // A length cutoff can leave even syntactically valid arguments unfinished.
            response["status"] = "incomplete";
            const auto reason = invalid_call ? "invalid_tool_call" : "max_output_tokens";
            response["incomplete_details"] = {{"reason", reason}};
            if (send) out.emit("response.incomplete", {{"response", response}});
        }
    } catch (const ContextWindowExceeded& e) {
        if (!send) throw;
        out.fail("context_length_exceeded", e.what());
    } catch (const std::invalid_argument& e) {
        if (!send) throw;
        out.fail("invalid_request_error", e.what());
    } catch (...) {
        if (!send) throw;
        out.fail("server_error", "Generation failed.");
    }
    if (!out.connected) return nullptr;
    return std::move(response);
}
} // namespace dotori
