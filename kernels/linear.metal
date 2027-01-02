// Dense and routed projections over row-major GGUF blocks.
// Load iq_tables.metal before this file. All dispatches use 128 threads.
// P = (columns, rows, tokens, GGUF type), E = (routes per token or 0, input routed).
// Rows in the packed bank are [expert][output][input]. Only temporaries are expanded.
#define DOTORI_LINEAR_ABI 3
#if DOTORI_HOST_ABI != DOTORI_LINEAR_ABI
#error Incompatible linear.metal ABI. Use the kernels shipped with this binary.
#endif
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

namespace dotlinear {

enum Format : uint {
    F32=0, F16=1, Q8=8, Q4K=12, IQ2XXS=16, IQ3XXS=18,
    IQ3S=21, IQ2S=22, IQ4XS=23, BF16=30, MXFP4=39
};

inline uint stride(uint cols, uint format) {
    switch (format) {
        case F32: return cols * 4;
        case F16: case BF16: return cols * 2;
        case Q8: return (cols / 32) * 34;
        case MXFP4: return (cols / 32) * 17;
        case Q4K: return (cols / 256) * 144;
        case IQ2XXS: return (cols / 256) * 66;
        case IQ3XXS: return (cols / 256) * 98;
        case IQ3S: return (cols / 256) * 110;
        case IQ2S: return (cols / 256) * 82;
        case IQ4XS: return (cols / 256) * 136;
        default: return 0;
    }
}

inline uint read16(device const uchar *p) {
    return uint(*reinterpret_cast<device const ushort *>(p));
}
inline float scale16(device const uchar *p) {
    return float(*reinterpret_cast<device const half *>(p));
}

struct Octet { float4 lo, hi; };

// Expand the IQ3 codebooks once at compile time. Every magnitude is an
// integer below 64, exactly representable in half. Apply scales in FP32.
template <size_t N>
constexpr auto iq3_quads(constant uint (&grid)[N]) {
    array<half4, N> quads{};
    for (uint i = 0; i < N; ++i) {
        uint x = grid[i];
        quads[i] = half4(x & 255, (x >> 8) & 255, (x >> 16) & 255, x >> 24);
    }
    return quads;
}
constant constexpr auto iq3s = iq3_quads(dotori_iq3s_grid);
constant constexpr auto iq3xxs = iq3_quads(dotori_iq3xxs_grid);

inline Octet iq3_values(half4 lo, half4 hi, uint signs, float scale) {
    const uint4 masks(1u, 2u, 4u, 8u);
    return {float4(select(lo, -lo, (masks & signs) != 0u)) * scale,
            float4(select(hi, -hi, ((masks << 4) & signs) != 0u)) * scale};
}

inline Octet signed_values(uchar4 lo, uchar4 hi, uint sign, float scale) {
    const uint4 masks(1u, 2u, 4u, 8u);
    return {
        select(float4(lo), -float4(lo), (masks & sign) != 0u) * scale,
        select(float4(hi), -float4(hi), ((masks << 4u) & sign) != 0u) * scale
    };
}

inline Octet two_bit(ulong code, uint sign, float scale) {
    return signed_values(as_type<uchar4>(uint(code)), as_type<uchar4>(uint(code >> 32u)), sign, scale);
}

inline float4 levels(uchar4 v) {
    return float4(dotori_kvalues_iq4nl[v.x], dotori_kvalues_iq4nl[v.y],
                  dotori_kvalues_iq4nl[v.z], dotori_kvalues_iq4nl[v.w]);
}

constant float e2m1[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, 0, -.5f, -1, -1.5f, -2, -3, -4, -6};
inline float4 minifloat(uchar4 v) {
    return float4(e2m1[v.x], e2m1[v.y], e2m1[v.z], e2m1[v.w]);
}

// Decode eight contiguous coefficients. The lane index in an IQ superblock
// selects a 32-value group and an 8-value part of that group.
inline Octet unpack(device const uchar *row, uint col, uint cols, uint format) {
    if (format == F32 || format == BF16 || format == F16) {
        Octet result = {float4(0), float4(0)};
        if (col + 8 <= cols && (cols & 7u) == 0) {
            if (format == F32) {
                device const float4 *p = reinterpret_cast<device const float4 *>(row) + col / 4;
                return {p[0], p[1]};
            }
            if (format == BF16) {
                device const ushort4 *p = reinterpret_cast<device const ushort4 *>(row) + col / 4;
                return {as_type<float4>(uint4(p[0]) << 16u), as_type<float4>(uint4(p[1]) << 16u)};
            }
            device const half4 *p = reinterpret_cast<device const half4 *>(row) + col / 4;
            return {float4(p[0]), float4(p[1])};
        }
        // Tiny projections can have unaligned row lengths.
        for (uint j = 0; j < 8 && col + j < cols; ++j) {
            const uint c = col + j;
            const float w = format == F32 ? reinterpret_cast<device const float *>(row)[c] :
                (format == F16 ? scale16(row + 2*c) : as_type<float>(read16(row + 2*c) << 16));
            if (j < 4) result.lo[j] = w; else result.hi[j-4] = w;
        }
        return result;
    }
    if (format == Q8) {
        device const uchar *p = row + (col / 32) * 34;
        const float d = scale16(p);
        device const packed_char4 *a = reinterpret_cast<device const packed_char4 *>(p + 2 + (col & 31u));
        return {d * float4(char4(a[0])), d * float4(char4(a[1]))};
    }
    if (format == MXFP4) {
        device const uchar *p = row + (col / 32) * 17;
        const float d = as_type<float>(p[0] ? uint(p[0]) << 23 : 0x00400000u);
        device const packed_uchar4 *a = reinterpret_cast<device const packed_uchar4 *>(p + 1 + (col & 15u));
        const uchar shift = uchar((col & 16) / 4);
        return {d * minifloat((uchar4(a[0]) >> shift) & uchar(15)),
                d * minifloat((uchar4(a[1]) >> shift) & uchar(15))};
    }
    const uint block = col / 256;
    const uint lane = (col & 255u) / 8;
    const uint group = lane / 4;
    const uint part = lane & 3u;
    if (format == IQ3S) {
        device const uchar *p = row + block * 110;
        const uint hi = p[66 + group] >> (2 * part);
        const uint byte_pair = read16(p + 2 + 2*lane);
        const uint a = (byte_pair & 255) | ((hi & 1) << 8);
        const uint b = (byte_pair >> 8) | ((hi & 2) << 7);
        const uint factor = (p[106 + group/2] >> (4 * (group & 1))) & 15;
        return iq3_values(iq3s[a], iq3s[b], p[74 + lane], scale16(p) * float(2*factor + 1));
    }
    if (format == IQ3XXS || format == IQ2XXS) {
        const bool three = format == IQ3XXS;
        device const uchar *p = row + block * (three ? 98 : 66);
        device const uchar *meta = p + (three ? 66 + group * 4 : 6 + group * 8);
        const uint bits = read16(meta) | (read16(meta + 2) << 16);
        const uint seven = (bits >> (7 * part)) & 127;
        // 7 explicit signs plus the even parity bit.
        const uint signs = seven | ((popcount(seven) & 1u) << 7u);
        const float d = scale16(p) * float(1 + 2*(bits >> 28));
        if (three) {
            const uint byte_pair = read16(p + 2 + 2*lane);
            return iq3_values(iq3xxs[byte_pair & 255], iq3xxs[byte_pair >> 8], signs, d * 0.25f);
        }
        return two_bit(dotori_iq2xxs_grid[p[2 + group*8 + part]], signs, d * 0.125f);
    }
    if (format == IQ2S) {
        device const uchar *p = row + block * 82;
        const uint code = p[2 + lane] | (((p[66 + group] >> (2 * part)) & 3) << 8);
        const uint factor = (p[74 + group] >> (4 * (part / 2))) & 15;
        return two_bit(dotori_iq2s_grid[code], p[34 + lane],
                       scale16(p) * (float(factor) + 0.5f) * 0.25f);
    }
    if (format == IQ4XS) {
        device const uchar *p = row + block * 136;
        const int low = (p[4 + group/2] >> (4 * (group & 1))) & 15;
        const int high = (read16(p + 2) >> (2 * group)) & 3;
        const float d = scale16(p) * float(low + 16*high - 32);
        device const uchar4 *a = reinterpret_cast<device const uchar4 *>(p + 8 + group*16 + (part & 1)*8);
        const uchar shift = uchar((part / 2) * 4);
        return {d * levels((a[0] >> shift) & uchar(15)), d * levels((a[1] >> shift) & uchar(15))};
    }
    if (format == Q4K) {
        device const uchar *p = row + block * 144;
        device const uchar *s = p + 4;
        const uint f = group < 4 ? s[group] & 63 :
            (s[group + 4] & 15) | ((s[group-4] >> 6) << 4);
        const uint z = group < 4 ? s[group + 4] & 63 :
            (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
        const float d = scale16(p) * f;
        const float offset = scale16(p + 2) * z;
        device const uchar4 *a = reinterpret_cast<device const uchar4 *>(p + 16 + (group/2)*32 + part*8);
        const uchar shift = uchar((group & 1) * 4);
        return {float4((a[0] >> shift) & uchar(15)) * d - offset,
                float4((a[1] >> shift) & uchar(15)) * d - offset};
    }
    return {float4(0), float4(0)};
}

inline Octet read_input(device const float *x, uint col, uint cols) {
    if ((cols & 7u) == 0) {
        device const float4 *p = reinterpret_cast<device const float4 *>(x + col);
        return {p[0], p[1]};
    }
    Octet y = {float4(0), float4(0)};
    for (uint k = 0; k < 8 && col + k < cols; k++) {
        if (k < 4) y.lo[k] = x[col+k]; else y.hi[k-4] = x[col+k];
    }
    return y;
}

// Select the packed format before the K loop so the compiler specializes
// the byte access pattern for every lane.
template <Format F>
inline float partial_dot(device const uchar *w, device const float *x, uint cols, uint lane) {
    float acc = 0;
    for (uint k = lane * 8; k < cols; k += 256) {
        Octet v = unpack(w, k, cols, uint(F));
        Octet a = read_input(x, k, cols);
        acc += dot(v.lo, a.lo) + dot(v.hi, a.hi);
    }
    return acc;
}

inline void project_row(device const uchar *w, device const float *x, device float *y,
                        uint4 p, uint2 e, uint flat, uint expert, uint row, uint lane) {
    const uint cols = p.x;
    const uint token = e.y == 0 ? flat / max(1u, e.x) : flat;
    const ulong weight_offset = (ulong(expert) * p.y + row) * stride(cols, p.w);
    w += weight_offset;
    x += ulong(token) * cols;
    float acc = 0;
    switch (p.w) {
        case F32: acc = partial_dot<F32>(w, x, cols, lane); break;
        case F16: acc = partial_dot<F16>(w, x, cols, lane); break;
        case BF16: acc = partial_dot<BF16>(w, x, cols, lane); break;
        case Q8: acc = partial_dot<Q8>(w, x, cols, lane); break;
        case MXFP4: acc = partial_dot<MXFP4>(w, x, cols, lane); break;
        case Q4K: acc = partial_dot<Q4K>(w, x, cols, lane); break;
        case IQ3S: acc = partial_dot<IQ3S>(w, x, cols, lane); break;
        case IQ3XXS: acc = partial_dot<IQ3XXS>(w, x, cols, lane); break;
        case IQ2S: acc = partial_dot<IQ2S>(w, x, cols, lane); break;
        case IQ2XXS: acc = partial_dot<IQ2XXS>(w, x, cols, lane); break;
        case IQ4XS: acc = partial_dot<IQ4XS>(w, x, cols, lane); break;
    }
    float product = simd_sum(acc);
    if (lane == 0) y[ulong(flat)*p.y + row] = product;
}

} // namespace dotlinear

kernel void dotori_embed(device const uchar *w [[buffer(0)]], device const uint *ids [[buffer(1)]],
                         device float *out [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                         uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint col = (g.x*128 + tid) * 8;
    if (col >= p.x || g.y >= p.z) return;
    // Verification is queued before the host can see a failed proposal.
    // Embed a valid placeholder for discarded rows and keep the sentinel in ids.
    const uint id = ids[g.y] < p.y ? ids[g.y] : 0;
    auto v = dotlinear::unpack(w + ulong(id)*dotlinear::stride(p.x, p.w), col, p.x, p.w);
    out += ulong(g.y)*p.x + col;
    for (uint i = 0; i < 8 && col+i < p.x; ++i) out[i] = i < 4 ? v.lo[i] : v.hi[i-4];
}

kernel void dotori_gemv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]], constant uint2 &e [[buffer(5)]],
                        uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = g.x*4 + simd;
    if (row >= p.y || g.z >= p.z) return;
    const uint flat = g.z * max(e.x, 1u) + g.y;
    dotlinear::project_row(w, x, y, p, e, flat, e.x ? ids[flat] : 0, row, lane);
}

// Specialized GEMV for K divisible by 256 and rows divisible by R.
// Dispatch ceil(rows/(4*R)) x max(routes,1) x tokens/T, 128 threads.
// R consecutive rows share each activation load. For T>1, dense
// input vectors also share the same decoded coefficients. Routed calls
// always use T=1 so independent token-specific expert IDs are preserved.
namespace dotlinear {
template <Format F, uint R, uint T>
inline void decode_rows(device const uchar *w, device const float4 *x, device float *y,
                        uint4 p, uint token, uint flat, uint expert, uint row, uint lane) {
    uint step = stride(p.x, F);
    w += (ulong(expert) * p.y + row) * step;
    x += token * (p.x / 4);
    y += flat * p.y + row;
    float acc[R][T] = {};
    for (uint k = lane*8; k < p.x; k += 256) {
        Octet a[T];
        for (uint j = 0; j < T; j++) {
            uint src = (k + p.x*j) / 4;
            a[j] = {x[src], x[src+1]};
        }
        for (uint r = 0; r < R; r++) {
            auto b = unpack(w + step*r, k, p.x, F);
            for (uint j = 0; j < T; j++)
                acc[r][j] += dot(a[j].lo, b.lo) + dot(a[j].hi, b.hi);
        }
    }
    for (uint r = 0; r < R; r++)
        for (uint j = 0; j < T; j++) {
            float value = simd_sum(acc[r][j]);
            if (!lane) y[r + p.y*j] = value;
        }
}
}
template <uint R, uint T>
kernel void proj_decode(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]], constant uint2 &e [[buffer(5)]],
                        uint3 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]]) {
    using namespace dotlinear;
    uint row = (g.x*4 + simd) * R;
    if (row >= p.y) return;
    uint flat = g.z * max(e.x, 1u) + g.y;
    uint token = e.y ? flat : g.z;
    uint id = e.x ? ids[flat] : 0;
    if constexpr (T == 4) {
        switch (p.w) {
            case F32: return decode_rows<F32,R,T>(w,x,y,p,token,flat,id,row,lane);
            case F16: return decode_rows<F16,R,T>(w,x,y,p,token,flat,id,row,lane);
            case BF16: return decode_rows<BF16,R,T>(w,x,y,p,token,flat,id,row,lane);
            case Q8: return decode_rows<Q8,R,T>(w,x,y,p,token,flat,id,row,lane);
        }
    }
    switch (p.w) {
        case IQ2XXS: decode_rows<IQ2XXS,R,T>(w,x,y,p,token,flat,id,row,lane); break;
        case IQ2S: decode_rows<IQ2S,R,T>(w,x,y,p,token,flat,id,row,lane); break;
        case IQ3S: decode_rows<IQ3S,R,T>(w,x,y,p,token,flat,id,row,lane); break;
        case IQ3XXS: decode_rows<IQ3XXS,R,T>(w,x,y,p,token,flat,id,row,lane); break;
        case IQ4XS: decode_rows<IQ4XS,R,T>(w,x,y,p,token,flat,id,row,lane); break;
        case Q4K: decode_rows<Q4K,R,T>(w,x,y,p,token,flat,id,row,lane); break;
        case MXFP4: decode_rows<MXFP4,R,T>(w,x,y,p,token,flat,id,row,lane); break;
    }
}
template [[host_name("dotori_decode21")]] kernel decltype(proj_decode<2,1>) proj_decode<2,1>;
template [[host_name("dotori_decode22")]] kernel decltype(proj_decode<2,2>) proj_decode<2,2>;
template [[host_name("dotori_decode23")]] kernel decltype(proj_decode<2,3>) proj_decode<2,3>;
template [[host_name("dotori_decode24")]] kernel decltype(proj_decode<2,4>) proj_decode<2,4>;
template [[host_name("dotori_decode41")]] kernel decltype(proj_decode<4,1>) proj_decode<4,1>;
template [[host_name("dotori_decode42")]] kernel decltype(proj_decode<4,2>) proj_decode<4,2>;
template [[host_name("dotori_decode43")]] kernel decltype(proj_decode<4,3>) proj_decode<4,3>;
template [[host_name("dotori_decode44")]] kernel decltype(proj_decode<4,4>) proj_decode<4,4>;
template [[host_name("dotori_decode81")]] kernel decltype(proj_decode<8,1>) proj_decode<8,1>;

// Fixed widths let Metal issue independent loads across adjacent blocks.
// A multi-token mixer reuses the same unpack across all verification rows.
namespace dotlinear {
template <Format F, uint K, uint R, uint T = 1>
inline void fixed_rows(device const uchar *w, device const float4 *x, device float *y,
                       uint row, uint lane, uint groups = 0) {
    if constexpr (T > 1) {
        const uint4 shape(K, groups * 4 * R, T, uint(F));
        return decode_rows<F,R,T>(w,x,y,shape,0,0,0,row,lane);
    }
    const uint step = stride(K, F);
    w += ulong(row) * step;
    float acc[R] = {};
    constexpr uint unroll = F == Q8 ? 4 : 2;
    #pragma clang loop unroll_count(unroll)
    for (uint k = lane * 8; k < K; k += 256) {
        Octet a = {x[k/4], x[k/4+1]};
        for (uint r = 0; r < R; ++r) {
            Octet b = unpack(w + r * step, k, K, F);
            acc[r] += dot(a.lo, b.lo) + dot(a.hi, b.hi);
        }
    }
    for (uint r = 0; r < R; ++r) {
        float value = simd_sum(acc[r]);
        if (!lane) y[row + r] = value;
    }
}

template <uint K, uint T = 1>
inline void packed_rows(device const uchar *w, device const float4 *x, device float *y,
                        uint format, uint row, uint lane, uint groups = 0) {
    switch (format) {
#define PACKED(F) case F: return fixed_rows<F,K,2,T>(w,x,y,row,lane,groups)
        PACKED(Q4K);
        PACKED(IQ2XXS);
        PACKED(IQ3XXS);
        PACKED(IQ3S);
        PACKED(IQ2S);
        PACKED(IQ4XS);
        PACKED(MXFP4);
#undef PACKED
    }
}
}

template <uint K, uint R, dotlinear::Format F = dotlinear::F32>
kernel void single_projection(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]],
                              device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = gid / 32 * R;
    if (row >= p.y) return;
    if (R == 1) dotlinear::fixed_rows<F,K,1>(w,x,y,row,lane);
    else dotlinear::packed_rows<K>(w,x,y,p.w,row,lane);
}
#define SINGLE(NAME, ...) template [[host_name(NAME)]] kernel decltype(single_projection<__VA_ARGS__>) single_projection<__VA_ARGS__>
SINGLE("dotori_q8_768", 768,1,dotlinear::Q8);
SINGLE("dotori_q8_3072", 3072,1,dotlinear::Q8);
SINGLE("dotori_q8_4096", 4096,1,dotlinear::Q8);
SINGLE("dotori_q8_12288", 12288,1,dotlinear::Q8);
SINGLE("dotori_bf16_3072", 3072,1,dotlinear::BF16);
SINGLE("dotori_f32_3072", 3072,1,dotlinear::F32);
SINGLE("dotori_packed_1536", 1536,2);
SINGLE("dotori_packed_3072", 3072,2);
SINGLE("dotori_packed_4096", 4096,2);

// Rank draft candidates by recent target logits. The running maximum
// decays by half a logit per token. Keep one snapshot per verification
// row so the next pass starts at the last committed row, or resets at prefill.
kernel void draft_ranks(device const float* logits [[buffer(0)]], device float* ranks [[buffer(1)]],
                        constant uint4& cfg [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float score = cfg.y ? ranks[(cfg.y - 1) * cfg.z + i] : -INFINITY;
    for (uint t = 0; t < cfg.x; ++t) {
        uint j = t * cfg.z + i;
        score = max(logits[j], score - 0.5f);
        ranks[j] = score;
    }
}

// Score every low-rank Tekken token and one candidate per remaining bucket.
// Each SIMD group owns all logits in its bucket, including the masked ones.
kernel void draft_vocab(device const uchar* w [[buffer(0)]], device const float4* x [[buffer(1)]],
                        device float* out [[buffer(2)]], device const float* ranks [[buffer(3)]],
                        constant uint2& cfg [[buffer(4)]], uint tid [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint row = tid / 32;
    if (row >= cfg.x) {
        uint j = cfg.x + (row - cfg.x) * cfg.y + lane;
        float score = lane < cfg.y && isfinite(ranks[j]) ? ranks[j] : -INFINITY;
        float peak = simd_max(score);
        row = simd_min(lane < cfg.y && score == peak ? j : 0xffffffffu);
        if (lane < cfg.y && j != row) out[j] = -INFINITY;
    }
    dotlinear::fixed_rows<dotlinear::Q8,3072,1>(w, x, out, row, lane);
}
#undef SINGLE

// Each threadgroup belongs to exactly one matrix. Repeated endpoints
// skip absent inputs, including the two unused slots in attention layers.
template <uint T>
kernel void mixer_kernel(device const uchar *w0 [[buffer(0)]], device const uchar *w1 [[buffer(1)]],
                         device const uchar *w2 [[buffer(2)]], device const uchar *w3 [[buffer(3)]],
                         device const uchar *w4 [[buffer(4)]], device const uchar *w5 [[buffer(5)]],
                         device const uchar *w6 [[buffer(6)]], device const uchar *w7 [[buffer(7)]],
                         device float *y0 [[buffer(8)]], device float *y1 [[buffer(9)]],
                         device float *y2 [[buffer(10)]], device float *y3 [[buffer(11)]],
                         device float *y4 [[buffer(12)]], device float *y5 [[buffer(13)]],
                         device float *y6 [[buffer(14)]], device float *y7 [[buffer(15)]],
                         device const float4 *x [[buffer(16)]], device const float4 *shortcut [[buffer(17)]],
                         constant uint4 &end0 [[buffer(18)]], constant uint4 &end1 [[buffer(19)]],
                         constant uint4 &type0 [[buffer(20)]], constant uint4 &type1 [[buffer(21)]],
                         uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    using namespace dotlinear;
    device const uchar *w[] = {w0,w1,w2,w3,w4,w5,w6,w7};
    device float *y[] = {y0,y1,y2,y3,y4,y5,y6,y7};
    uint m = uint(g >= end0.x) + uint(g >= end0.y) + uint(g >= end0.z) + uint(g >= end0.w)
           + uint(g >= end1.x) + uint(g >= end1.y) + uint(g >= end1.z);
    const uint start = !m ? 0 : m <= 4 ? end0[m-1] : end1[m-5];
    // Every group projects four (plain) or eight (packed) output channels.
    // The resulting count is the output stride between verification tokens.
    const uint groups = (m < 4 ? end0[m] : end1[m-4]) - start;
    uint type = m < 4 ? type0[m] : type1[m-4];
    uint i = (g - start) * 4 + simd;
    device const float4 *a = m < 6 ? x : shortcut;
    switch (type) {
        case F32:  return fixed_rows<F32,3072,1,T>(w[m],a,y[m],i,lane,groups);
        case F16:  return fixed_rows<F16,3072,1,T>(w[m],a,y[m],i,lane,groups);
        case BF16: return fixed_rows<BF16,3072,1,T>(w[m],a,y[m],i,lane,groups);
        case Q8:   return fixed_rows<Q8,3072,1,T>(w[m],a,y[m],i,lane,groups);
        default:   return packed_rows<3072,T>(w[m],a,y[m],type,i*2,lane,groups);
    }
}
template [[host_name("dotori_mixer")]]  kernel decltype(mixer_kernel<1>) mixer_kernel<1>;
template [[host_name("dotori_mixer2")]] kernel decltype(mixer_kernel<2>) mixer_kernel<2>;
template [[host_name("dotori_mixer3")]] kernel decltype(mixer_kernel<3>) mixer_kernel<3>;
template [[host_name("dotori_mixer4")]] kernel decltype(mixer_kernel<4>) mixer_kernel<4>;

// Each routing record holds an expert, a row count and M token-route slots.
// A compact record may also consume the following record of the same expert.
// The final store restores caller order after the unordered scatter.
// Dispatch one group of 128 threads. Scratch (uint32 words):
// 1 + (M + 2) * min(assignments, 512 + ceil(assignments / M)).
// The compact record's first word packs the expert in bits 0–8, a
// singleton flag in bit 9 and the half-row offset in the upper 22 bits.
// Even 49,152 tokens × 10 routes × two half rows fit in 20 bits.
template <uint M, bool compact = false>
kernel void group_routes(constant uint4 &p [[buffer(3)]],
                         device const uint *ids [[buffer(4)]], constant uint2 &e [[buffer(5)]],
                         device uint *map [[buffer(6)]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[512];
    threadgroup uint start[512];
    threadgroup atomic_uint tiles, slots;
    const uint n = p.z * e.x;
    for (uint i = t; i < 512; i += 128) atomic_store_explicit(counts+i, 0u, memory_order_relaxed);
    if (t == 0) atomic_store_explicit(&tiles, 0u, memory_order_relaxed);
    if (compact && t == 0) atomic_store_explicit(&slots, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < n; i += 128)
        atomic_fetch_add_explicit(counts + ids[i], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint id = t; id < 512; id += 128) {
        uint m = atomic_load_explicit(counts + id, memory_order_relaxed);
        if (m == 0) continue;
        uint first = atomic_fetch_add_explicit(&tiles, (m + M - 1) / M, memory_order_relaxed);
        start[id] = first;
        // Compact tiles reserve consecutive half rows for both passes.
        // A true singleton keeps its FP32 intermediate in two half rows.
        uint base = 0;
        if constexpr (compact)
            base = atomic_fetch_add_explicit(&slots, max(2u, m), memory_order_relaxed);
        for (uint j = 0; j < m; j += M) {
            uint offset = 1 + (first + j / M) * (M + 2);
            map[offset] = id | (compact ? (uint(m == 1) << 9) | ((base + j) << 10) : 0u);
            uint count = min(m - j, M);
            if constexpr (compact) {
                // Pair 32-row records when the second would also need
                // staged weights. Its IDs stay in place for the scatter.
                static_assert(M == 32);
                if (j % 64 == 0 && m - j > 48) count = min(m - j, 64u);
                if (j % 64 == 32 && count > 16) count = 0;
            }
            map[offset + 1] = count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) map[0] = atomic_load_explicit(&tiles, memory_order_relaxed);
    for (uint i = t; i < n; i += 128) {
        uint id = ids[i];
        uint j = atomic_fetch_sub_explicit(counts + id, 1u, memory_order_relaxed) - 1;
        map[3 + (start[id] + j / M) * (M + 2) + j % M] = i;
    }
}
template [[host_name("dotori_group_routes")]] kernel decltype(group_routes<16>) group_routes<16>;
template [[host_name("dotori_group_routes32")]] kernel decltype(group_routes<32>) group_routes<32>;
template [[host_name("dotori_group_compact")]] kernel decltype(group_routes<32,true>) group_routes<32,true>;

namespace dotlinear {

// Dense 32x32 tiles need no gather, padding or scatter. Two consecutive
// half-precision panels fit in the same 8 KiB as one float panel.
template <Format F, typename T>
inline void full_tile(device const uchar *w, device const float *x, device float *y,
                      uint4 p, uint row, uint first, uint tid, threadgroup float *arena) {
    using namespace mpp::tensor_ops;
    constexpr uint panels = sizeof(float) / sizeof(T);
    constexpr uint tile = 32 * 32;
    const uint step = stride(p.x, F);
    auto scratch = reinterpret_cast<threadgroup T *>(arena);
    auto out = tensor(y, dextents<int,2>(p.y,p.z)).slice(row,first);
    using Input = decltype(tensor(scratch, dextents<int,2>(32,32)));
    constexpr auto problem = matmul2d_descriptor(32,32,32,false,true,false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<problem, execution_simdgroups<4>> op;
    auto partial = op.template get_destination_cooperative_tensor<Input,Input,float>();
    w += ulong(row) * step;
    x += ulong(first) * p.x;
    for (uint k = 0; k < p.x; k += 32*panels) {
        #pragma unroll
        for (uint i = tid; i < 128*panels; i += 128) {
            const uint r = i / (4*panels);
            const uint part = (i % 4) * 8;
            const uint panel = (i / 4) % panels;
            const uint col = k + 32*panel + part;
            auto dst = scratch + 2*tile*panel + 32*r + part;
            auto weights = reinterpret_cast<threadgroup vec<T,4> *>(dst);
            auto inputs = reinterpret_cast<threadgroup vec<T,4> *>(dst + tile);
            auto in = reinterpret_cast<device const float4 *>(x + r*p.x + col);
            Octet v = unpack(w + r*step, col, p.x, F);
            weights[0] = vec<T,4>(v.lo);
            weights[1] = vec<T,4>(v.hi);
            inputs[0] = vec<T,4>(in[0]);
            inputs[1] = vec<T,4>(in[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < panels; i++) {
            auto b = tensor(scratch + 2*tile*i, dextents<int,2>(32,32));
            auto a = tensor(scratch + 2*tile*i + tile, dextents<int,2>(32,32));
            op.run(a, b, partial);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    partial.store(out);
}

// Decode each 32x32 weight tile once for a full dense batch (M=32).
// Routed tiles retain the 16 assignment layout of the grouping pass.
template <uint M, Format F, typename T>
inline void matmul(device const uchar *w, device const float *x, device float *y, uint4 p, uint2 e,
                   uint expert, uint row, uint first, uint n, device const uint *scatter, uint tid,
                   threadgroup float *arena) {
    using namespace mpp::tensor_ops;
    if constexpr (M == 32) {
        if (n == M && row + 32 <= p.y && p.x % 64 == 0)
            return full_tile<F,T>(w, x, y, p, row, first, tid, arena);
    }
    threadgroup T *weights = reinterpret_cast<threadgroup T *>(arena);
    threadgroup T *inputs = weights + 1024;
    // The barrier after the last K step frees the input tile for the result.
    threadgroup float *outputs = arena;
    const uint r = tid / 4;
    const uint part = 8 * (tid % 4);
    const uint step = stride(p.x, F);
    const uint origin = (r < n) ? (e.x ? scatter[r] : first + r) : 0;
    const uint vec = e.y ? origin : (origin / max(e.x, 1u));
    const ulong offset = (ulong(expert)*p.y + row + r)*step;

    auto a = tensor(inputs, dextents<int,2>(32,M));
    auto b = tensor(weights, dextents<int,2>(32,32));
    auto c = tensor(outputs, dextents<int,2>(32,M));
    constexpr auto problem = matmul2d_descriptor(M,32,32,false,true,false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<problem, execution_simdgroups<4>> op;
    auto partial = op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for (uint step_k = 0; step_k < p.x; step_k += 32) {
        uint col = step_k + part;
        Octet v = {float4(0), float4(0)};
        if (row + r < p.y && col < p.x) v = unpack(w + offset, col, p.x, F);
        uint dst = tid*8;
        for (uint j = 0; j < 4; ++j) {
            weights[dst+j] = T(v.lo[j]);
            weights[dst+4+j] = T(v.hi[j]);
        }
        if (r < M) {
            Octet q = {float4(0), float4(0)};
            if (r < n && col < p.x) q = read_input(x + ulong(vec)*p.x, col, p.x);
            for (uint j = 0; j < 4; ++j) {
                inputs[dst+j] = T(q.lo[j]);
                inputs[dst+4+j] = T(q.hi[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(a, b, partial);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    partial.store(c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint channel = row + tid % 32;
    for (uint r_out = tid / 32; r_out < n; r_out += 4) {
        const uint slot = e.x ? scatter[r_out] : first + r_out;
        if (channel < p.y) y[ulong(slot)*p.y + channel] = outputs[r_out*32 + tid%32];
    }
}

// Dispatch outside the K loop so each unpack uses a fixed block layout.
template <uint M>
inline void panel(device const uchar *w, device const float *x, device float *y, uint4 p, uint2 e,
                  uint expert, uint row, uint first, uint n, device const uint *scatter, uint tid,
                  threadgroup float *arena) {
#define PANEL(F, T) case F: return matmul<M,F,T>(w, x, y, p, e, expert, row, first, n, scatter, tid, arena)
    switch (p.w) {
        PANEL(F32, float);
        PANEL(BF16, float);
        PANEL(Q4K, float);
        PANEL(F16, half);
        PANEL(Q8, half);
        PANEL(IQ3S, half);
        PANEL(IQ3XXS, half);
        PANEL(IQ2XXS, half);
        PANEL(IQ2S, half);
        PANEL(IQ4XS, half);
        PANEL(MXFP4, half);
    }
#undef PANEL
}

// F32 and BF16 need no unpacking. MPP handles edge tiles using the full
// tensor extents, including the narrow recurrent and routing projections.
template <typename T>
inline void dense(device const uchar *w, device const float *x, device float *y,
                  uint4 p, uint row, uint first) {
    using namespace mpp::tensor_ops;
    // MPP requires unqualified tensor element types even for its two read operands.
    auto inputs = const_cast<device float *>(x);
    auto weights = reinterpret_cast<device T *>(const_cast<device uchar *>(w));
    auto a = tensor(inputs, dextents<int,2>(p.x,p.z)).slice(0,first);
    auto b = tensor(weights, dextents<int,2>(p.x,p.y)).slice(0,row);
    auto c = tensor(y, dextents<int,2>(p.y,p.z)).slice(row,first);
    constexpr auto problem = matmul2d_descriptor(32,32,static_cast<int>(dynamic_extent),false,true,false);
    matmul2d<problem, execution_simdgroups<4>> op;
    op.run(a, b, c);
}

inline float routed_activation(float value) {
    float a = 16.f * tanh(max(value, 0.f) / 16.f);
    return a * a;
}

inline auto expert_product() {
    using namespace mpp::tensor_ops;
    constexpr auto problem = matmul2d_descriptor(16,32,32,false,true,false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    return matmul2d<problem, execution_simdgroup>();
}

// MPP owns the register layout. Check both operands and the lane exchange
// once at startup so a different compiler or GPU can use the staged path.
template <typename T>
inline bool expert_layout(thread T& operand, uint col, uint row, uint half_tile) {
    if (operand.get_capacity() != 2 * half_tile) return false;
    for (ushort i = 0; i < operand.get_capacity(); ++i) {
        if (!operand.is_valid_element(i)) return false;
        auto pos = operand.get_multidimensional_index(i);
        if (uint(pos[0]) != col + 16 * (i / half_tile) + i % 4 ||
            uint(pos[1]) != row + 8 * ((i % half_tile) / 4)) return false;
    }
    return true;
}

[[host_name("dotori_expert_layout")]]
kernel void dotori_expert_layout(device uint* result [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
    auto op = expert_product();
    auto a = op.get_left_input_cooperative_tensor<half,half,float>();
    auto b = op.get_right_input_cooperative_tensor<half,half,float>();
    const auto pos = a.get_multidimensional_index(ushort(0));
    uint col = pos[0], row = pos[1];
    uint other_col = simd_shuffle_xor(col, 1), other_row = simd_shuffle_xor(row, 1);
    bool valid = row < 8 && (col & ~12u) == 0 && other_col == (col ^ 4) && other_row == row &&
                 expert_layout(a, col, row, 8) && expert_layout(b, col, row, 16);
    bool compatible = simd_all(valid);
    if (lane == 0) result[0] = compatible;
}

// M5 assigns each lane four adjacent values in each half of K32. A pair
// of adjacent lanes unpacks two octets and exchanges the middle two quads
// so the multiply sees the original K order. Each SIMD group owns a
// 16x32 result, without a shared activation or weight panel.
template <Format F, bool Down>
inline void register_tile(device const uchar *w, device const float *x, device float *y,
                          device const uint *tile, uint row) {
    using namespace mpp::tensor_ops;
    constexpr uint K = Down ? 4096 : 768, N = Down ? 768 : 4096;
    const uint expert = tile[0] & 511, base = tile[0] >> 10, count = tile[1];
    auto op = expert_product();
    auto a = op.template get_left_input_cooperative_tensor<half,half,float>();
    auto b = op.template get_right_input_cooperative_tensor<half,half,float>();
    auto c = op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i)
        if (c.is_valid_element(i)) c[i] = 0.f;
    const auto ij = a.get_multidimensional_index(ushort(0));
    const uint col = ij[0], r = ij[1];
    const bool odd = col & 4;
    const uint step = stride(K, F);
    w += (ulong(expert)*N + row + r)*step;
    uint src[2];
    for (uint i = 0; i < 2; ++i) {
        const uint j = min(r + i*8, count - 1);
        src[i] = (Down ? base + j : tile[2+j] / 10) * K + col;
    }
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < K; k += 32) {
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const Octet v = unpack(w + i*8*step, k + (col & 8) + (col & 4)*4, K, F);
            const half4 lo = half4(v.lo), hi = half4(v.hi);
            const half4 other = simd_shuffle_xor(odd ? lo : hi, 1);
            for (uint j = 0; j < 4; ++j) {
                b[4*i+j] = odd ? other[j] : lo[j];
                b[16+4*i+j] = odd ? hi[j] : other[j];
            }
        }
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            for (uint h = 0; h < 2; ++h) {
                const uint offset = src[i] + k + h*16;
                const half4 v = Down ? reinterpret_cast<device const half4 *>(x)[offset/4]
                                     : half4(reinterpret_cast<device const float4 *>(x)[offset/4]);
                for (uint j = 0; j < 4; ++j) a[h*8 + i*4 + j] = v[j];
            }
        }
        op.run(a,b,c);
    }
    #pragma unroll
    for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto pos = c.get_multidimensional_index(i);
        if (uint(pos[1]) >= count) continue;
        const uint channel = row + pos[0];
        if (Down) y[ulong(tile[2 + pos[1]])*N + channel] = c[i];
        else reinterpret_cast<device half *>(y)[ulong(base + pos[1])*N + channel] =
            half(routed_activation(c[i]));
    }
}

// The second half of a 64-row tile skips the next record's two header words.
inline uint route_slot(uint i) {
    return 2 + i + 2 * (i / 32);
}

// The staged kernels share two K32 weight panels among 16, 32 or 64 rows.
// Only the wider tiles handle the pair of expert projections together.
template <Format F, uint M = 16, bool Compact = false>
inline void iq_tile(device const uchar *w, device const float *x, device float *y, uint4 p, uint2 e,
                    device const uint *tile, uint row, uint tid, bool single, threadgroup float *arena) {
    using namespace mpp::tensor_ops;
    constexpr uint N = M == 16 ? 32 : 64;
    const uint expert = tile[0] & 511, base = tile[0] >> 10;
    const uint n = tile[1];
    if (single) {
        const uint flat = tile[2];
        const uint token = e.y ? (Compact ? 0 : flat) : flat / e.x;
        const uint dest = Compact && !e.y ? 0 : flat;
        if (Compact && e.y) x += ulong(base)*(p.x/2);
        if (Compact && !e.y) y += ulong(base)*(p.y/2);
        // Both directions of a true singleton use FP32 inputs. Keep that
        // row in full precision even when the other experts use half panels.
        for (uint offset = 0; offset < N; offset += 32) {
            const uint first = row + offset + (tid/32)*8;
            decode_rows<F,8,1>(w, reinterpret_cast<device const float4 *>(x), y, p, token, dest,
                               expert, first, tid%32);
            if (M == 32 && !e.y && tid%32 == 0) {
                auto out = y + ulong(dest)*p.y + first;
                for (uint i = 0; i < 8; ++i) out[i] = routed_activation(out[i]);
            }
        }
        return;
    }

    const uint r = tid / 8;
    const uint part = 8 * (tid % 4);
    const uint panel = (tid / 4) % 2;
    uint tokens[M / 16];
    for (uint j = 0; j < M / 16; ++j) {
        const uint index = r + j * 16;
        const uint flat = index < n ? tile[route_slot(index)] : 0;
        tokens[j] = e.y ? (Compact ? base + index : flat) : flat / e.x;
    }
    const uint step = stride(p.x, F);
    w += (ulong(expert)*p.y + row + r)*step;
    // Two panels occupy 6, 12 or 16 KiB respectively.
    auto scratch = reinterpret_cast<threadgroup half *>(arena);
    constexpr uint weight_count = N * 32;
    constexpr uint span = weight_count + M * 32;
    constexpr uint half_rows = 16 * 32 / 4; // 16 rows in half4 units
    auto dst = reinterpret_cast<threadgroup half4 *>(scratch + panel*span + r*32 + part);
    auto input = dst + weight_count / 4;
    auto a0 = tensor(scratch + weight_count, dextents<int,2>(32,M));
    auto b0 = tensor(scratch, dextents<int,2>(32,N));
    auto a1 = tensor(scratch + span + weight_count, dextents<int,2>(32,M));
    auto b1 = tensor(scratch + span, dextents<int,2>(32,N));
    constexpr auto problem = matmul2d_descriptor(M,N,32,false,true,false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<problem, execution_simdgroups<4>> op;
    auto partial = op.template get_destination_cooperative_tensor<decltype(a0),decltype(b0),float>();
    #pragma clang loop unroll_count(2)
    for (uint k = 0; k < p.x; k += 64) {
        const uint col = k + panel*32 + part;
        for (uint j = 0; j < N / 16; j++) {
            const Octet v = unpack(w + j*16*step, col, p.x, F);
            dst[j*half_rows] = half4(v.lo);
            dst[j*half_rows + 1] = half4(v.hi);
        }
        for (uint j = 0; j < M / 16; ++j) {
            auto src = x + ulong(tokens[j])*(Compact && e.y ? p.x/2 : p.x);
            auto dest = input + j*half_rows;
            const bool valid = r + j*16 < n;
            if (M >= 32 && e.y) {
                auto in = reinterpret_cast<device const half4 *>(src) + col/4;
                dest[0] = valid ? in[0] : half4(0);
                dest[1] = valid ? in[1] : half4(0);
            } else {
                auto in = reinterpret_cast<device const float4 *>(src + col);
                dest[0] = valid ? half4(in[0]) : half4(0);
                dest[1] = valid ? half4(in[1]) : half4(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(a0, b0, partial);
        op.run(a1, b1, partial);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if constexpr (M >= 32) {
        // Only the compact path keeps activated rows in expert order.
        // Both paths restore the caller's order in the down projection.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < partial.get_capacity(); ++i) {
            if (!partial.is_valid_element(i)) continue;
            auto ij = partial.get_multidimensional_index(i);
            if (uint(ij[1]) >= n) continue;
            const uint dest = Compact && !e.y ? base + ij[1] : tile[route_slot(ij[1])];
            auto out = y + ulong(dest)*(Compact && !e.y ? p.y/2 : p.y);
            const uint channel = row + ij[0];
            if (e.y) out[channel] = partial[i];
            else reinterpret_cast<device half *>(out)[channel] = half(routed_activation(partial[i]));
        }
    } else {
        auto c = tensor(arena, dextents<int,2>(32,16));
        partial.store(c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid/32; j < n; j += 4)
            y[ulong(tile[2+j])*p.y + row + tid%32] = arena[j*32 + tid%32];
    }
}

// For short tails two SIMD groups suffice. Larger tiles benefit from
// sharing operands across all four SIMD groups in the staged kernel.
template <bool Down>
kernel void register_experts(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                             device const uint *map [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= map[0]) return;
    // Visit adjacent records for the same 64 output channels before
    // advancing to the next channels. Leave the partial band in row order.
    constexpr uint group = 8;
    const uint begin = (g.y/group)*group;
    if (begin + group <= map[0]) {
        const uint linear = (g.y - begin)*(p.y / 64) + g.x;
        g.x = linear/group;
        g.y = begin + linear%group;
    }
    alignas(8) threadgroup float arena[4096];
    device const uint *tile = map + 1 + 34*g.y;
    const uint row = 64*g.x;
    if (!tile[1]) return; // Already processed by its paired record.
    const bool single = tile[0] & 512;
    const bool small = !single && tile[1] <= 16;
    if (small && tid >= 64) return;
    #define REGISTER(F) case F: \
        if (small) return register_tile<F,Down>(w,x,y,tile,row+32*(tid/32)); \
        if (tile[1] > 32) return iq_tile<F,64,true>(w,x,y,p,uint2(10,Down),tile,row,tid,false,arena); \
        return iq_tile<F,32,true>(w,x,y,p,uint2(10,Down),tile,row,tid,single,arena)
    switch (p.w) {
        REGISTER(IQ3S);
        REGISTER(IQ3XXS);
        REGISTER(IQ2S);
        REGISTER(IQ2XXS);
    }
    #undef REGISTER
}
template [[host_name("dotori_register_up")]] kernel decltype(register_experts<false>) register_experts<false>;
template [[host_name("dotori_register_down")]] kernel decltype(register_experts<true>) register_experts<true>;

// Give the compiler constant strides, loop bounds and routing mode for Nano's
// two expert projections. Other shapes use the same arithmetic with runtime sizes.
template <Format F>
inline void routed_iq(device const uchar *w, device const float *x, device float *y, uint4 p, uint2 e,
                      device const uint *tile, uint row, uint tid, bool single, threadgroup float *arena) {
    if (p.x == 768 && p.y == 4096 && e.x == 10 && e.y == 0)
        return iq_tile<F>(w, x, y, uint4(768,4096,p.z,p.w), uint2(10,0), tile, row, tid, single, arena);
    if (p.x == 4096 && p.y == 768 && e.x == 10 && e.y == 1)
        return iq_tile<F>(w, x, y, uint4(4096,768,p.z,p.w), uint2(10,1), tile, row, tid, single, arena);
    return iq_tile<F>(w, x, y, p, e, tile, row, tid, single, arena);
}

} // namespace dotlinear

// Expand a quantized weight matrix once for the whole prompt chunk. Store the
// activations directly after it. Q4_K uses FP16 here and FP32 in full_tile.
kernel void dotori_pack_dense(device const uchar *w [[buffer(0)]], device const float4 *x [[buffer(1)]],
                              device half4 *out [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                              uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint col = (g.x * 128 + tid) * 8;
    if (col >= p.x) return;
    const uint i = (g.y * p.x + col) / 4;
    if (g.y >= p.y) {
        const uint j = i - (p.x * p.y) / 4;
        out[i] = half4(x[j]);
        out[i+1] = half4(x[j+1]);
    } else {
        auto v = dotlinear::unpack(w + g.y * dotlinear::stride(p.x, p.w), col, p.x, p.w);
        out[i] = half4(v.lo);
        out[i+1] = half4(v.hi);
    }
}

kernel void dotori_gemm_half(device half *w [[buffer(0)]], device float *y [[buffer(1)]],
                             constant uint4 &p [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    auto x = w + p.x*p.y;
    auto a = tensor(x, dextents<int,2>(p.x,p.z)).slice(0,g.y*64);
    auto b = tensor(w, dextents<int,2>(p.x,p.y)).slice(0,g.x*64);
    auto c = tensor(y, dextents<int,2>(p.y,p.z)).slice(g.x*64,g.y*64);
    constexpr auto problem = matmul2d_descriptor(64,64,static_cast<int>(dynamic_extent),false,true,false);
    matmul2d<problem, execution_simdgroups<4>> op;
    op.run(a, b, c);
}

// Grid shape (ceil(rows / 32), ceil(tokens / 32), max(routes, 1)).
// If the caller skips grouping, routed rows can involve different experts.
kernel void dotori_gemm(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                        device const uint *ids [[buffer(4)]], constant uint2 &e [[buffer(5)]],
                        uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup float arena[2048];
    if (g.x * 32 >= p.y || g.y * 32 >= p.z) return;
    if (!e.x && p.z > 1024) {
        // Visit token tiles first within each 1024-token band. Successive
        // output tiles can then reuse the same band of input activations.
        // Transpose only the live grid, including a shorter final band.
        const uint band = g.y / 32 * 32;
        const uint height = min(32u, (p.z + 31) / 32 - band);
        const uint tile = (g.y - band) * ((p.y + 31) / 32) + g.x;
        g.x = tile / height;
        g.y = band + tile % height;
    }
    const uint row = g.x * 32;
    const uint first = g.y * 32;
    const uint n = min(32u, p.z - first);
    if (e.x) {
        for (uint i = 0; i < n; i++) {
            uint flat = (first + i)*e.x + g.z;
            for (uint j = tid / 32; j < 32 && row+j < p.y; j += 4)
                dotlinear::project_row(w, x, y, p, e, flat, ids[flat], row+j, tid%32);
        }
        return;
    }
    if (p.w == dotlinear::F32) return dotlinear::dense<float>(w, x, y, p, row, first);
    if (p.w == dotlinear::BF16) return dotlinear::dense<bfloat>(w, x, y, p, row, first);
    dotlinear::panel<32>(w, x, y, p, e, 0, row, first, n, ids, tid, arena);
}

// Grid shape (ceil(rows / 32), routing map tile capacity, 1).
kernel void dotori_gemm_routed(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                               device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                               constant uint2 &e [[buffer(5)]], device const uint *map [[buffer(6)]],
                               uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= map[0]) return;
    alignas(8) threadgroup float arena[1536];
    device const uint *tile = map + 1 + 18*g.y;
    const uint row = 32*g.x;
    // Each expert has consecutive tiles. All its rows must use the same
    // precision, even when atomic scatter leaves a one-row tail at 16k+1.
    // Only an expert with exactly one assignment can use the vector path.
    const bool single = tile[1] == 1 && (g.y == 0 || map[1 + 18 * (g.y - 1)] != tile[0]);
    if (row + 32 <= p.y && p.x % 256 == 0) {
        using namespace dotlinear;
        switch (p.w) {
            case IQ3S: return routed_iq<IQ3S>(w,x,y,p,e,tile,row,tid,single,arena);
            case IQ3XXS: return routed_iq<IQ3XXS>(w,x,y,p,e,tile,row,tid,single,arena);
            case IQ2S: return routed_iq<IQ2S>(w,x,y,p,e,tile,row,tid,single,arena);
            case IQ2XXS: return routed_iq<IQ2XXS>(w,x,y,p,e,tile,row,tid,single,arena);
        }
    }
    if (single) {
        for (uint j = tid / 32; j < 32 && row+j < p.y; j += 4)
            dotlinear::project_row(w, x, y, p, e, tile[2], tile[0], row+j, tid%32);
        return;
    }
    dotlinear::panel<16>(w, x, y, p, e, tile[0], row, 0, tile[1], tile+2, tid, arena);
}

// Nano prefill uses this kernel for both projections with one routing map.
// A one-row remainder of a busy expert still consumes half activations.
kernel void dotori_expert_pair(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                               device float *y [[buffer(2)]], constant uint4 &p [[buffer(3)]],
                               constant uint2 &e [[buffer(5)]], device const uint *map [[buffer(6)]],
                               uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (g.y >= map[0]) return;
    using namespace dotlinear;
    alignas(8) threadgroup float arena[3072];
    device const uint *tile = map + 1 + 34*g.y;
    const bool single = tile[1] == 1 && (g.y == 0 || tile[0] != tile[-34]);
    const uint row = 64*g.x;
    switch (p.w) {
        case IQ3S:   return iq_tile<IQ3S,32>(w,x,y,p,e,tile,row,tid,single,arena);
        case IQ3XXS: return iq_tile<IQ3XXS,32>(w,x,y,p,e,tile,row,tid,single,arena);
        case IQ2S:   return iq_tile<IQ2S,32>(w,x,y,p,e,tile,row,tid,single,arena);
        case IQ2XXS: return iq_tile<IQ2XXS,32>(w,x,y,p,e,tile,row,tid,single,arena);
    }
}
