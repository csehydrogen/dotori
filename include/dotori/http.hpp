#pragma once

#include "dotori/engine.hpp"

namespace dotori {
// Blocks while serving the loopback interface. Calls to generate are serialized.
void serve(int port, Generate generate);
} // namespace dotori
