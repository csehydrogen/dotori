#pragma once
#include "dotori/gpu.hpp"
#include "dotori/memory.hpp"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

namespace dotori {
// Single owner: the Metal worker, between completed command buffers. Every
// physical page contains one slice per attention layer, including optional MTP.
class KvPool {
    using U = std::uint32_t;
    struct Segment {
        Buffer buffer;
        U free = 0, active = 0;
        uint64_t address = 0;
        std::byte* data = nullptr;
    };
    struct Page {
        U refs = 0;
    };
    GPU& gpu;
    std::vector<Segment> segments;
    std::vector<Page> pages;
    std::vector<Buffer> active;
    U available = 0, committed = 0;
    bool dirty = false;
    size_t bytes = 0;

    U count(U i) const { return std::min(segment_pages, capacity() - i * segment_pages); }
    U mask(U i) const { return (1u << count(i)) - 1; }

  public:
    static constexpr U tokens = 256;
    static constexpr U segment_pages = 16;
    static constexpr size_t layer_bytes = tokens * (256 + 256 + 128) * sizeof(float);
    // Saving the prompt prefix pins its partial tail, so finishing the
    // prompt may need a private copy as well as the recurrent snapshot.
    static constexpr U prefill_resident(U live, U checkpoint, U snapshot, U limit) {
        if (checkpoint) live += snapshot + (checkpoint % tokens != 0);
        return std::min(limit, (live + segment_pages - 1) / segment_pages * segment_pages);
    }
    explicit KvPool(GPU& device) : gpu(device) {}
    void configure(U limit, U layers) {
        assert(pages.empty() && limit && limit <= max_kv_pages && layers);
        bytes = layer_bytes * layers;
        pages.resize(limit);
        segments.resize((limit + segment_pages - 1) / segment_pages);
        active.reserve(segments.size());
        for (U i = 0; i < segments.size(); ++i)
            segments[i].free = mask(i);
        available = limit;
    }
    U capacity() const { return U(pages.size()); }
    U free_pages() const { return available; }
    U committed_pages() const { return committed; }
    size_t page_bytes() const { return bytes; }
    bool shared(U id) const { return pages[id].refs > 1; }
    uint64_t address(U id) const {
        return segments[id / segment_pages].address + (id % segment_pages) * bytes;
    }
    std::byte* data(U id) const { return segments[id / segment_pages].data + (id % segment_pages) * bytes; }
    Buffer layer(U id, U index) const {
        return segments[id / segment_pages].buffer.slice((id % segment_pages) * bytes + index * layer_bytes,
                                                         layer_bytes);
    }
    // Fill holes in committed segments before growing the pool. The final
    // segment can be short. No allocation can extend beyond the budget.
    U take(bool pin) {
        assert(available);
        U best = U(segments.size());
        for (U i = 0; i < segments.size(); ++i) {
            auto& seg = segments[i];
            if (!seg.free) continue;
            if (best == segments.size() || seg.buffer.bytes) best = i;
            if (seg.buffer.bytes && seg.free != mask(i)) break;
        }
        auto& seg = segments[best];
        if (!seg.buffer.bytes) {
            gpu.resize(seg.buffer, count(best) * bytes);
            seg.address = gpu.address(seg.buffer);
            seg.data = static_cast<std::byte*>(gpu.host(seg.buffer));
            committed += count(best);
        }
        U id = best * segment_pages + std::countr_zero(seg.free);
        seg.free &= seg.free - 1;
        --available;
        retain(id, pin);
        return id;
    }
    void retain(U id, bool pin) {
        ++pages[id].refs;
        if (pin) {
            auto& seg = segments[id / segment_pages];
            if (++seg.active == 1) dirty = true;
        }
    }
    void release(U id, bool pin) {
        auto& seg = segments[id / segment_pages];
        assert(pages[id].refs && (!pin || seg.active));
        if (pin && --seg.active == 0) dirty = true;
        if (!--pages[id].refs) {
            seg.free |= 1u << (id % segment_pages);
            ++available;
        }
    }
    // Only pinned segments are reachable from a live GPU page table.
    void bind() {
        if (!dirty) return;
        active.clear();
        for (auto& seg : segments)
            if (seg.active) active.push_back(seg.buffer);
        gpu.use_segments(active);
        dirty = false;
    }
    void trim() {
        bind();
        for (U i = 0; i < segments.size(); ++i) {
            auto& seg = segments[i];
            if (seg.buffer.bytes && seg.free == mask(i)) {
                gpu.resize(seg.buffer, 0);
                committed -= count(i);
                seg.data = nullptr;
                seg.address = 0;
            }
        }
    }
};
} // namespace dotori
