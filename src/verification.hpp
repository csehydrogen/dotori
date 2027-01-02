#pragma once
#include <cassert>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace dotori {
struct Verification {
    unsigned committed = 0, tested = 0, accepted = 0;
    bool invalid_draft = false;
};

// The target contributes one extra row after the last proposal. Rows after
// a mismatch or stop depend on uncommitted tokens and must never be checked.
inline Verification verify_draft(std::span<const uint32_t> target, std::span<const uint32_t> proposals,
                                 uint32_t vocab, auto is_stop) {
    assert(target.size() == proposals.size() + 1);
    Verification result;
    for (auto token : target) {
        if (token >= vocab) throw std::runtime_error("non-finite model logits");
        ++result.committed;
        if (result.tested == proposals.size()) break;
        auto proposal = proposals[result.tested++];
        if (proposal != token) {
            result.invalid_draft = proposal >= vocab;
            break;
        }
        ++result.accepted;
        if (is_stop(token)) break;
    }
    return result;
}
} // namespace dotori
