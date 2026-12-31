#pragma once

#include "dotori/engine.hpp"

namespace dotori {
// Blocks while serving the loopback interface. Up to slots calls can enter
// generate concurrently. Two additional requests can wait for a free slot.
void serve(int port, Generate generate, unsigned slots = 1, unsigned context = max_context_tokens);
} // namespace dotori
