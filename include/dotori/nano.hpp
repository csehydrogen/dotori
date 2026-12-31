#pragma once
#include "dotori/engine.hpp"
#include <memory>

namespace dotori {
struct Options {
    std::string model, mtp;
    std::string kernels = "kernels";
    unsigned context = max_context_tokens;
    unsigned batch = 32;
    bool cache = true;
    unsigned slots = 1;
};

// Concurrent callers share one Metal worker. Each caller runs its own sink.
class Nano {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit Nano(const Options&);
    ~Nano();
    Stats generate(const Request&, const Sink&);
};
} // namespace dotori
