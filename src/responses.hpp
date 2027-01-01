#pragma once
#include "dotori/engine.hpp"
#include <nlohmann/json.hpp>

#include <chrono>
#include <map>
#include <utility>

namespace dotori {
struct ResponseRequest {
    Request request;
    bool stream = false, parallel = true;
    // The model has a flat tool list. Keep wire names for Responses output and authorization.
    struct Tool {
        std::string ns, name;
        bool search;
    };
    std::map<std::string, Tool> tools;
    std::string required; // Empty for optional calls, "*" for any tool, otherwise the selected tool.
    nlohmann::json echo = nlohmann::json::object();
};

void parse_sampling(const nlohmann::json& body, Request& request);
ResponseRequest parse_response_request(const std::string& body);
bool valid_arguments(const std::string& arguments);

using EventSink = std::function<bool(const nlohmann::json&)>;

// The same output items drive the JSON result and the optional incremental event stream.
// A disconnected caller receives a null result.
nlohmann::json generate_response(const ResponseRequest&, const Generate&,
                                 const std::function<bool()>& writable, const EventSink& send = {},
                                 std::chrono::milliseconds progress_interval = {});

// Keep a partial code point until the next token. Malformed sequences and
// truncated output at end-of-stream are handled by encode().
inline std::size_t complete_prefix(std::string_view text) {
    std::size_t pos = text.size();
    while (pos && text.size() - pos < 4) {
        const auto c = static_cast<unsigned char>(text[--pos]);
        if ((c & 0xc0) == 0x80) continue;
        const unsigned width = c < 0xc2 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : c < 0xf5 ? 4 : 1;
        if (text.size() - pos < width) return pos;
        break;
    }
    return text.size();
}
} // namespace dotori
