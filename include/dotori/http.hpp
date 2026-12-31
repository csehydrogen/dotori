#pragma once

#include "dotori/engine.hpp"
#include <chrono>

namespace dotori {
// Blocks while serving the loopback interface. Up to slots calls can enter
// generate concurrently. Two additional requests can wait for a free slot.
// Responses streams repeat their progress event after this much silence.
void serve(int port, Generate generate, unsigned slots = 1, unsigned context = max_context_tokens,
           std::chrono::milliseconds progress_interval = std::chrono::seconds(15));
} // namespace dotori
