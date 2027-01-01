#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>

namespace dotori {
inline constexpr unsigned max_kv_pages = 4096; // 1,048,576 tokens at 256 tokens per page.

// Counts include private reservations for unallocated prompt pages and copied
// tails. Each materialized page ID occurs at most once per claim.
struct KvClaim {
    unsigned held = 0, limit = 0;
    std::span<const std::uint32_t> pages = {};
    unsigned growth() const { return limit > held ? limit - held : 0; }
};

// Finishing any job can only reduce the union of pinned pages. Thus, if any
// completion order works, finishing the smallest remaining growth first works.
// Scan that order backwards to accumulate each suffix's union exactly once.
template <std::size_t N>
bool can_finish(const std::array<KvClaim, N>& claims, unsigned capacity, unsigned* incremental = nullptr) {
    static_assert(N > 0);
    std::array<std::size_t, N> order;
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](auto a, auto b) { return claims[a].growth() > claims[b].growth(); });
    std::bitset<max_kv_pages> pinned;
    std::size_t reserved = 0;
    for (auto i : order) {
        const auto& claim = claims[i];
        if (claim.pages.size() > claim.held) return false;
        reserved += claim.held - claim.pages.size();
        for (auto id : claim.pages) {
            if (id >= capacity || id >= max_kv_pages) return false;
            pinned[id] = true;
        }
        if (reserved + pinned.count() + claim.growth() > capacity) return false;
    }
    if (incremental) {
        // The final array element is the admission candidate. Only a hit
        // already pinned by a running job avoids consuming capacity.
        for (std::size_t i = 0; i + 1 < N; ++i)
            for (auto id : claims[i].pages)
                pinned[id] = false;
        *incremental = claims.back().held - claims.back().pages.size() + pinned.count();
    }
    return true;
}

inline constexpr unsigned max_bypasses = 4;
struct KvCandidate {
    unsigned reusable = 0, incremental = 0, bypasses = 0;
};

// Compare eligible requests in arrival order, retaining the first on ties.
inline bool better_candidate(KvCandidate a, KvCandidate b) {
    if (b.bypasses >= max_bypasses) return false;
    if (a.bypasses >= max_bypasses) return true;
    if (a.reusable != b.reusable) return a.reusable > b.reusable;
    return a.incremental < b.incremental;
}
} // namespace dotori
