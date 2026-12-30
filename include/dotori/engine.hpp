#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace dotori {
struct Message {
    std::string role, content;
};
struct Request {
    std::vector<Message> messages;
    int max_tokens = 2048;
    float temperature = 0;
    std::string reasoning_effort = "low";
};
struct Stats {
    int prompt_tokens = 0, completion_tokens = 0;
    bool stopped = false;
    int reasoning_tokens = 0;
};
// Returning false from the sink cancels generation at the next token boundary.
using Sink = std::function<bool(std::string_view)>;
using Generate = std::function<Stats(const Request&, const Sink&)>;
} // namespace dotori
