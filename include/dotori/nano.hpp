#pragma once
#include "dotori/engine.hpp"
#include <cstddef>
#include <memory>
#include <optional>

namespace dotori {
struct Options {
    std::string model, mtp;
    std::string kernels = "kernels";
    unsigned context = max_context_tokens;
    unsigned batch = 2048; // Maximum prompt tokens per prefill step, independent of slots.
    bool cache = true;
    unsigned slots = 1;
    unsigned kv_pages = 0; // Optional lower cap for testing constrained pools.
    bool wait_for_first_batch = false; // Tests can queue one request per slot before the first admission.
    unsigned mtp_tokens = 3;           // Zero disables discovery and speculation.
    std::optional<unsigned> seed;      // Repeatable sampling for engine comparisons.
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
