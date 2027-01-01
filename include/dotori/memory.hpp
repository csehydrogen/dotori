#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

namespace dotori {
// KV positions held (including reserved prefill) and worst-case total demand.
struct KvClaim {
    unsigned held = 0, limit = 0;
    unsigned growth() const { return limit > held ? limit - held : 0; }
};

// A job that can finish while its peers pause can only improve their situation
// by releasing its own KV. Try the smallest outstanding growth first.
template <std::size_t N>
bool can_finish(std::array<KvClaim, N> claims, unsigned available) {
    for (auto claim : claims) {
        if (claim.held > available) return false;
        available -= claim.held;
    }
    std::sort(claims.begin(), claims.end(), [](auto a, auto b) { return a.growth() < b.growth(); });
    for (auto claim : claims) {
        if (claim.growth() > available) return false;
        available += claim.held;
    }
    return true;
}
} // namespace dotori
