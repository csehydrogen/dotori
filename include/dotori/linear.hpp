#pragma once
#include "gpu.hpp"

namespace dotori {
struct Dispatch {
    const char* kernel;
    Grid groups;
};

// Each 128-thread group has four SIMD groups. A group of lanes can
// reuse one input vector across R output rows. With two dense tokens it
// can also share one unpack of the weight row across both vectors.
constexpr bool decode_format(uint32_t type) {
    switch (type) {
    case 12: // Q4_K
    case 18: // IQ3_XXS
    case 21: // IQ3_S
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
    if (tokens <= 2 && decode_format(type) && cols % 256 == 0 && rows % 4 == 0 &&
        (tokens == 2 || routes || rows >= 3072)) {
        bool pair = tokens == 2 && !routes;
        if (rows >= 4096)
            return {pair ? "dotori_decode42" : "dotori_decode41",
                    {(rows + 15) / 16, experts, pair ? 1u : tokens}};
        return {pair ? "dotori_decode22" : "dotori_decode21", {(rows + 7) / 8, experts, pair ? 1u : tokens}};
    }
    return {"dotori_gemv", {(rows + 3) / 4, experts, tokens}};
}
} // namespace dotori
