#pragma once
#include "dotori/engine.hpp"
#include <cstddef>
#include <memory>

namespace dotori {
struct Options {
    std::string model, mtp;
    std::string kernels = "kernels";
    unsigned context = max_context_tokens;
    unsigned batch = 32;
    bool cache = true;
    unsigned slots = 1;
    std::size_t prefix_budget = 1ull << 30; // Bytes for shared, copied checkpoints.
};

// Concurrent callers share one Metal worker. Each caller runs its own sink.
class Nano {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit Nano(const Options&);
    ~Nano();
    unsigned context_limit() const;
    Stats generate(const Request&, const Sink&);
};
} // namespace dotori
