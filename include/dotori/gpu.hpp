#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>

namespace dotori {

struct Buffer {
    size_t index = 0, offset = 0, bytes = 0;
    Buffer slice(size_t start, size_t length) const;
};
struct Grid {
    uint32_t x, y = 1, z = 1;
};
struct Arg {
    Buffer buffer{};
    std::array<uint32_t, 4> data{};
    size_t n = 0;
    Arg(Buffer b) : buffer(b) {}
    Arg(uint32_t x) : data{x}, n(4) {}
    Arg(uint32_t x, uint32_t y) : data{x, y}, n(8) {}
    Arg(uint32_t x, uint32_t y, uint32_t z, uint32_t w) : data{x, y, z, w}, n(16) {}
};

// One ordered Metal command stream. Views last until resize() or GPU destruction.
// bind() borrows a mapped file, whose owner must outlive the GPU.
class GPU {
    struct Impl;
    std::unique_ptr<Impl> impl;
    void begin_encoder(bool concurrent);
    void end_encoder() noexcept;

  public:
    explicit GPU(const std::string& source);
    ~GPU();
    Buffer allocate(size_t bytes);
    // Between command buffers only. Pass a default or whole allocated buffer.
    // Copy the specified prefix into the replacement. Zero bytes frees storage.
    void resize(Buffer& buffer, size_t bytes, size_t preserve = 0);
    Buffer bind(const void* page_aligned_base, size_t size);
    void* host(Buffer);
    // Addresses include the view's byte offset. Keep all buffers reached
    // through active KV tables resident until their last dispatch completes.
    uint64_t address(Buffer) const;
    void use_segments(std::span<const Buffer> buffers);
    // A failed launch discards all pending dispatches. Call discard() on failures between launches.
    void launch(const char* op, Grid groups, uint32_t width, std::initializer_list<Arg> args);
    // Only group independent launches. They may read common inputs, but no
    // launch may access another's output until this encoder ends.
    void parallel(bool enabled, auto encode) {
        if (!enabled) return encode();
        end_encoder();
        try {
            begin_encoder(true);
            encode();
            end_encoder();
        } catch (...) {
            discard();
            throw;
        }
    }
    void discard() noexcept;
    void finish();
    std::string name() const;
    size_t allocated_bytes() const;
    size_t recommended_working_set() const;
    static size_t allocation_size(size_t bytes);
    size_t buffer_bytes() const;
};
} // namespace dotori
