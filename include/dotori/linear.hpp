#pragma once
#include "gpu.hpp"
#include <stdexcept>

namespace dotori {
struct Dispatch {
    const char* kernel;
    Grid groups;
};

// Each 128-thread group has four SIMD groups. A group of lanes can
// reuse one input vector across R output rows. Up to four dense tokens
// can share one unpack of each weight row.
constexpr bool decode_format(uint32_t type) {
    switch (type) {
    case 12: // Q4_K
    case 16: // IQ2_XXS
    case 18: // IQ3_XXS
    case 21: // IQ3_S
    case 22: // IQ2_S
    case 23: // IQ4_XS
    case 39: // MXFP4
        return true;
    default:
        return false;
    }
}

constexpr Dispatch vector_projection(uint32_t cols, uint32_t rows, uint32_t tokens, uint32_t type,
                                     uint32_t routes) {
    // Keep the four-row kernel for the large vocabulary projection.
    if (tokens == 1 && !routes && rows < 262144 && rows % 2 == 0) {
        const Grid one{(rows + 3) / 4}, two{(rows + 7) / 8};
        if (type == 8) {
            switch (cols) {
            case 768:
                return {"dotori_q8_768", one};
            case 3072:
                return {"dotori_q8_3072", one};
            case 4096:
                return {"dotori_q8_4096", one};
            case 12288:
                return {"dotori_q8_12288", one};
            }
        }
        if (cols == 3072 && type == 30) return {"dotori_bf16_3072", one};
        if (cols == 3072 && type == 0) return {"dotori_f32_3072", one};
        if (decode_format(type)) {
            switch (cols) {
            case 1536:
                return {"dotori_packed_1536", two};
            case 3072:
                return {"dotori_packed_3072", two};
            case 4096:
                return {"dotori_packed_4096", two};
            }
        }
    }
    uint32_t experts = routes ? routes : 1;
    // The four-token verification kernels also share loads of Q8 and
    // floating-point matrices. Keep the existing one-to-three-token paths.
    const bool plain4 = !routes && tokens == 4 && (type == 0 || type == 1 || type == 8 || type == 30);
    if (tokens >= 1 && (routes || tokens <= 4) && (decode_format(type) || plain4) && cols % 256 == 0 &&
        rows % 4 == 0 && (tokens > 1 || routes || rows >= 3072)) {
        constexpr const char* two[] = {"dotori_decode21", "dotori_decode22", "dotori_decode23",
                                       "dotori_decode24"};
        constexpr const char* four[] = {"dotori_decode41", "dotori_decode42", "dotori_decode43",
                                        "dotori_decode44"};
        // Routed vectors have independent expert IDs, so each needs its own grid slice.
        const uint32_t vectors = routes ? 1 : tokens;
        const uint32_t slices = routes ? tokens : 1;
        if (routes && tokens >= 2 && rows % 8 == 0)
            return {"dotori_decode81", {(rows + 31) / 32, experts, slices}};
        if (rows >= 4096) return {four[vectors - 1], {(rows + 15) / 16, experts, slices}};
        return {two[vectors - 1], {(rows + 7) / 8, experts, slices}};
    }
    return {"dotori_gemv", {(rows + 3) / 4, experts, tokens}};
}

// A GGUF router can store BF16 weights in an F32 tensor. Only drop the
// low bits if this preserves every coefficient, including signed zeros.
inline Buffer exact_bf16(GPU& gpu, Buffer f32) {
    if (f32.offset % alignof(uint32_t) || f32.bytes % sizeof(uint32_t)) return {};
    const auto* src = static_cast<const uint32_t*>(gpu.host(f32));
    const size_t count = f32.bytes / sizeof(uint32_t);
    uint32_t bits = 0;
    for (size_t i = 0; i < count; ++i)
        bits |= src[i];
    if (bits & 0xffffu) return {};
    auto packed = gpu.allocate(count * sizeof(uint16_t));
    auto* dest = static_cast<uint16_t*>(gpu.host(packed));
    for (size_t i = 0; i < count; ++i)
        dest[i] = src[i] >> 16;
    return packed;
}

constexpr uint32_t packed_min_rows = 512;

// Probe the actual cooperative matrix layout before relying on lane shuffles.
inline bool register_experts(GPU& gpu, Buffer workspace) {
    gpu.launch("dotori_expert_layout", {1}, 32, {workspace});
    gpu.finish();
    return *static_cast<const uint32_t*>(gpu.host(workspace)) == 1;
}

// Reuse an idle activation buffer for one dense projection. Quantized
// weights are normally unpacked by every 32-token tile. With enough rows
// it pays to unpack once and let MPP stream both matrices from device memory.
inline bool packed_projection(GPU& gpu, Buffer weights, Buffer x, Buffer y, Buffer scratch, uint32_t cols,
                              uint32_t rows, uint32_t n, uint32_t type) {
    // Q4_K uses the same FP16 inputs and FP32 accumulation as IQ and Q8.
    if (n < packed_min_rows || cols % 256 || rows % 64 || (type != 8 && !decode_format(type))) return false;
    const size_t bytes = size_t(rows + n) * cols * sizeof(uint16_t);
    if (bytes > scratch.bytes) return false;
    if (x.bytes < 4ull * n * cols || y.bytes < 4ull * n * rows)
        throw std::logic_error("projection scratch buffer too small");
    auto packed = scratch.slice(0, bytes);
    Arg p(cols, rows, n, type);
    gpu.launch("dotori_pack_dense", {(cols + 1023) / 1024, rows + n}, 128, {weights, x, packed, p});
    gpu.launch("dotori_gemm_half", {rows / 64, (n + 63) / 64}, 128, {packed, y, p});
    return true;
}

struct MixerProjection {
    Buffer weights, output;
    uint32_t rows = 0, type = 0;
};

// The first six projections read the normalized hidden vector. The last
// two read the pre-mixer shortcut. Empty slots occupy no threadgroups.
inline void mixer_projections(GPU& gpu, Buffer x, Buffer shortcut, std::array<MixerProjection, 8> jobs,
                              uint32_t tokens = 1) {
    constexpr const char* kernels[] = {"dotori_mixer", "dotori_mixer2", "dotori_mixer3", "dotori_mixer4"};
    const auto input_bytes = 3072 * sizeof(float) * tokens;
    if (!tokens || tokens > 4 || !jobs[0].rows || x.bytes < input_bytes ||
        ((jobs[6].rows || jobs[7].rows) && shortcut.bytes < input_bytes))
        throw std::logic_error("invalid mixer inputs");
    uint32_t end[8], groups = 0;
    for (unsigned i = 0; i < jobs.size(); ++i) {
        auto& job = jobs[i];
        if (job.rows) {
            const uint32_t tile = decode_format(job.type) ? 8 : 4;
            if (job.rows % tile || job.output.bytes < job.rows * sizeof(float) * tokens)
                throw std::logic_error("invalid mixer projection");
            groups += job.rows / tile;
        } else {
            // Metal requires valid bindings even for omitted projections.
            job.weights = jobs[0].weights;
            job.output = jobs[0].output;
        }
        end[i] = groups;
    }
    Arg end0(end[0], end[1], end[2], end[3]), end1(end[4], end[5], end[6], end[7]);
    Arg type0(jobs[0].type, jobs[1].type, jobs[2].type, jobs[3].type);
    Arg type1(jobs[4].type, jobs[5].type, jobs[6].type, jobs[7].type);
    gpu.launch(kernels[tokens - 1], {groups}, 128,
               {jobs[0].weights,
                jobs[1].weights,
                jobs[2].weights,
                jobs[3].weights,
                jobs[4].weights,
                jobs[5].weights,
                jobs[6].weights,
                jobs[7].weights,
                jobs[0].output,
                jobs[1].output,
                jobs[2].output,
                jobs[3].output,
                jobs[4].output,
                jobs[5].output,
                jobs[6].output,
                jobs[7].output,
                x,
                shortcut,
                end0,
                end1,
                type0,
                type1});
}
} // namespace dotori
