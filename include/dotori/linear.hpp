#pragma once
#include "gpu.hpp"

namespace dotori {
struct Dispatch {
    const char* kernel;
    Grid groups;
};

// Each 128-thread group has four SIMD groups. A group of lanes can
// reuse one input vector across R output rows. Up to three dense tokens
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
    uint32_t experts = routes ? routes : 1;
    if (tokens >= 1 && (routes || tokens <= 3) && decode_format(type) && cols % 256 == 0 && rows % 4 == 0 &&
        (tokens > 1 || routes || rows >= 3072)) {
        constexpr const char* two[] = {"dotori_decode21", "dotori_decode22", "dotori_decode23"};
        constexpr const char* four[] = {"dotori_decode41", "dotori_decode42", "dotori_decode43"};
        // Routed vectors have independent expert IDs, so each needs its own grid slice.
        const uint32_t vectors = routes ? 1 : tokens;
        const uint32_t slices = routes ? tokens : 1;
        if (routes && tokens >= 4 && rows % 8 == 0)
            return {"dotori_decode81", {(rows + 31) / 32, experts, slices}};
        if (rows >= 4096) return {four[vectors - 1], {(rows + 15) / 16, experts, slices}};
        return {two[vectors - 1], {(rows + 7) / 8, experts, slices}};
    }
    return {"dotori_gemv", {(rows + 3) / 4, experts, tokens}};
}
} // namespace dotori
