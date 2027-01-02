#include "../src/kv_pool.hpp"
#include "dotori/memory.hpp"
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>

using namespace dotori;

namespace {
using Claims = std::array<KvClaim, 3>;

void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

void prefill_segments() {
    // A 32,000-token MTP prompt checkpoints at 31,968. Its six snapshot
    // pages and the copied tail cross the 128-page segment boundary.
    check(KvPool::prefill_resident(125, 31968, 6, 256) == 144, "missed MTP checkpoint segment");
    check(KvPool::prefill_resident(125, 0, 6, 256) == 128, "charged checkpoint with caching disabled");
    check(KvPool::prefill_resident(125, 31968, 6, 130) == 130, "ignored short final segment");
    check(KvPool::prefill_resident(125, 31968, 6, 8) == 8, "exceeded a constrained pool");
    // Ten live pages and six snapshot pages fit exactly until a partial
    // checkpoint forces the live request to copy its last page.
    check(KvPool::prefill_resident(10, 2304, 6, 256) == 16, "copied a complete checkpoint page");
    check(KvPool::prefill_resident(10, 2336, 6, 256) == 32, "missed the private checkpoint tail");
}

void memory_claims() {
    // Two 400-page requests may each need 600 pages. Allow both starts,
    // then protect the last 100 pages needed for one request to finish.
    auto fits = [](KvClaim a, KvClaim b, KvClaim c = {}) { return can_finish(std::array{a, b, c}, 1000); };
    if (!fits({400, 600}, {400, 600}) || !fits({500, 600}, {400, 600}) || fits({500, 600}, {401, 600}) ||
        fits({500, 600}, {500, 600}) || !fits({600, 600}, {400, 600}) || !fits({0, 0}, {600, 600}))
        throw std::runtime_error("unsafe KV growth or unnecessary eviction");
    // Finishing the smallest job first must unlock a real completion order.
    if (!fits({200, 1000}, {400, 750}, {200, 350}) || fits({200, 1000}, {400, 850}, {200, 350}) ||
        fits({1001, 1001}, {}) || fits({1, 1001}, {}))
        throw std::runtime_error("incorrect KV admission under contention");
}

void shared_pages() {
    std::array<std::uint32_t, 500> common, unrelated;
    std::iota(common.begin(), common.end(), 0);
    std::iota(unrelated.begin(), unrelated.end(), 500);
    KvClaim a{800, 1200, common}, b{700, 1100}, c{700, 900, common};
    unsigned extra = 0;
    check(!can_finish(Claims{a, {}, b}, 1600), "accepted two jobs that cannot grow");
    check(can_finish(Claims{a, {}, c}, 1600, &extra) && extra == 200, "double counted a shared prefix");
    check(!can_finish(Claims{a, c, b}, 1600), "overcommitted a third job");
    c.pages = unrelated;
    check(!can_finish(Claims{a, {}, c}, 1600), "ignored newly pinned pages");
    check(can_finish(Claims{a, {}, c}, 1700, &extra) && extra == 700, "wrong candidate footprint");

    // A can finish immediately, but all its pages remain pinned by B. The
    // final job cannot rely on those pages being released twice.
    const std::array<std::uint32_t, 2> shared{1, 0};
    const Claims pinned{KvClaim{2, 2, shared}, KvClaim{2, 3, shared}, KvClaim{1, 2}};
    check(!can_finish(pinned, 3) && can_finish(pinned, 4), "released a page with another owner");
    const std::array<std::uint32_t, 1> last{max_kv_pages - 1};
    check(can_finish(std::array{KvClaim{1, 1, last}}, max_kv_pages), "last page is inaccessible");
    check(!can_finish(std::array{KvClaim{1, 1, last}}, max_kv_pages - 1), "accepted invalid page ID");
    check(!can_finish(std::array{KvClaim{1, 1, shared}}, 2), "accepted inconsistent reservation");
}

void ranking() {
    KvCandidate first{128, 2}, hot{512, 3}, small{128, 1}, old{0, 10, max_bypasses};
    check(better_candidate(hot, small), "ignored reusable tokens");
    check(better_candidate(small, first), "ignored incremental footprint");
    check(!better_candidate(first, first), "broke FIFO tie");
    check(better_candidate(old, hot) && !better_candidate(hot, old) && !better_candidate(old, old),
          "bypassed a request at its age limit");
    --old.bypasses;
    check(better_candidate(hot, old), "stopped backfilling too early");
}

unsigned used(std::span<const KvClaim> jobs) {
    std::set<std::uint32_t> pinned;
    unsigned reserved = 0;
    for (auto job : jobs) {
        pinned.insert(job.pages.begin(), job.pages.end());
        reserved += job.held - job.pages.size();
    }
    return reserved + pinned.size();
}

bool brute_force(const Claims& jobs, unsigned capacity) {
    std::array<unsigned, 3> order{0, 1, 2};
    do {
        Claims remaining = jobs;
        bool fits = true;
        for (auto i : order) {
            if (used(remaining) + remaining[i].growth() > capacity) {
                fits = false;
                break;
            }
            remaining[i] = {};
        }
        if (fits) return true;
    } while (std::next_permutation(order.begin(), order.end()));
    return false;
}

void compare_orders() {
    std::mt19937 rng(1205);
    for (unsigned trial = 0; trial < 10000; ++trial) {
        std::array<std::vector<std::uint32_t>, 3> pages;
        Claims jobs;
        for (unsigned i = 0; i < jobs.size(); ++i) {
            for (unsigned p = 0; p < 8; ++p)
                if (rng() % 2) pages[i].push_back(p);
            std::shuffle(pages[i].begin(), pages[i].end(), rng);
            unsigned held = pages[i].size() + rng() % 5;
            unsigned limit = held + rng() % 10;
            jobs[i] = {held, limit, pages[i]};
        }
        unsigned capacity = 8 + rng() % 20, extra = 0;
        bool fits = can_finish(jobs, capacity, &extra);
        check(fits == brute_force(jobs, capacity), "safety check disagrees with all completion orders");
        if (fits)
            check(extra == used(jobs) - used(std::span(jobs).first(2)), "candidate cost differs from union");
    }
}
} // namespace

int main() try {
    prefill_segments();
    memory_claims();
    shared_pages();
    ranking();
    compare_orders();
    std::cout << "Shared KV admission and ranking checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
