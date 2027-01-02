// NemoChonk Nano text graph. All sequence and activation tensors are token-major.
// A reduction here always uses 256 threads, eight SIMD groups on Apple GPUs.
#define DOTORI_NANO_ABI 3
#if DOTORI_HOST_ABI != DOTORI_NANO_ABI
#error Incompatible nano.metal ABI. Use the kernels shipped with this binary.
#endif
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <typename T>
inline T total256(T a, uint i, threadgroup T* tmp) {
    T s = simd_sum(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(i & 31)) tmp[i / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum((i & 31) < 8 ? tmp[i & 31] : T(0.f));
}
template <typename T>
inline T max256(T a, uint i, threadgroup T* tmp) {
    T s = simd_max(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(i & 31)) tmp[i / 32] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_max((i & 31) < 8 ? tmp[i & 31] : T(-INFINITY));
}

kernel void hc_init(device const float* x [[buffer(0)]], device float* s [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    s[3 * i] = s[3 * i + 1] = s[3 * i + 2] = x[i];
}
kernel void hc_read(device const float* s [[buffer(0)]], device const float* w [[buffer(1)]],
                    device const float* norm [[buffer(2)]], device float* out [[buffer(3)]],
                    uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    float vec[12], ss = 0;
    for (uint j = 0; j < 12; ++j) {
        uint p = 3 * (t * 3072 + j * 256 + i);
        float x = s[p] * w[0] + s[p + 1] * w[1] + s[p + 2] * w[2];
        vec[j] = x;
        ss += x * x;
    }
    float inv = rsqrt(total256(ss, i, tmp) / 3072.f + 1e-5f);
    for (uint j = 0; j < 12; ++j)
        out[t * 3072 + j * 256 + i] = vec[j] * inv * norm[j * 256 + i];
}
kernel void hc_write(device float* s [[buffer(0)]], device const float* mix [[buffer(1)]],
                     device const float* w [[buffer(2)]], device const float* update [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    float3 v = float3(s[3 * i], s[3 * i + 1], s[3 * i + 2]);
    for (uint j = 0; j < 3; j++)
        s[3 * i + j] = dot(v, float3(mix[3 * j], mix[3 * j + 1], mix[3 * j + 2])) + w[j] * update[i];
}
// Consume the updated streams in registers, before the next layer would
// have to fetch them again. Routed layers also need a second, independently
// normalized read of this exact state for the router and latent projection.
kernel void hc_transition(device float* s [[buffer(0)]], device const float* mix [[buffer(1)]],
                          device const float* gain [[buffer(2)]], device const float* update [[buffer(3)]],
                          device const float* w [[buffer(4)]], device const float* norm [[buffer(5)]],
                          device float* out [[buffer(6)]], device const float* aux [[buffer(7)]],
                          device const float* scale [[buffer(8)]], device float* shortcut [[buffer(9)]],
                          constant uint& dual [[buffer(10)]], uint t [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]]) {
    threadgroup float2 tmp[8];
    float2 values[12], ss = 0;
    for (uint j = 0; j < 12; ++j) {
        uint k = t * 3072 + j * 256 + i;
        device float* p = s + 3 * k;
        float3 v(p[0], p[1], p[2]), next;
        for (uint c = 0; c < 3; ++c) {
            uint a = 3 * c;
            next[c] = dot(v, float3(mix[a], mix[a + 1], mix[a + 2])) + gain[c] * update[k];
            p[c] = next[c];
        }
        float2 x(next.x * w[0] + next.y * w[1] + next.z * w[2], 0);
        if (dual) x.y = next.x * aux[0] + next.y * aux[1] + next.z * aux[2];
        values[j] = x;
        ss += x * x;
    }
    float2 inv = rsqrt(total256(ss, i, tmp) / 3072.f + 1e-5f);
    for (uint j = 0; j < 12; ++j) {
        uint k = j * 256 + i;
        out[t * 3072 + k] = values[j].x * inv.x * norm[k];
        if (dual) shortcut[t * 3072 + k] = values[j].y * inv.y * scale[k];
    }
}

// width is always a multiple of 256 except index keys, which use 128.
kernel void norm_rows(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device float* y [[buffer(3)]],
                      constant uint2& cfg [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint i [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    uint d = cfg.x, p = row * d;
    float mean = 0, ss = 0;
    if (cfg.y) {
        for (uint j = i; j < d; j += 256)
            mean += x[p + j];
        mean = total256(mean, i, tmp) / float(d);
    }
    for (uint j = i; j < d; j += 256) {
        float z = x[p + j] - mean;
        ss += z * z;
    }
    float r = rsqrt(total256(ss, i, tmp) / float(d) + (cfg.y ? 1e-6f : 1e-5f));
    for (uint j = i; j < d; j += 256)
        y[p + j] = (x[p + j] - mean) * r * w[j] + (cfg.y ? bias[j] : 0.f);
}
kernel void sum_rows2(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                      device float* z [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    z[i] = x[i] + y[i];
}
kernel void concat_pair(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                        device float* z [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint p = (i / 3072) * 6144 + i % 3072;
    z[p] = x[i];
    z[p + 3072] = y[i];
}
kernel void sqrelu(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float a = 16.f * tanh(max(x[i], 0.f) / 16.f);
    x[i] = a * a;
}

// Each routed layer selects ten experts using corrected scores. Only the
// uncorrected sigmoid scores contribute to the mixture.
kernel void route10(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
                    uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    threadgroup uint picks[8];
    float x[2], score[2], sum = 0;
    for (uint j = 0; j < 2; j++) {
        uint k = i + 256 * j;
        x[j] = 1.f / (1.f + exp(-logits[t * 512 + k]));
        score[j] = x[j] + bias[k];
    }
    for (uint a = 0; a < 10; a++) {
        float best = max256(max(score[0], score[1]), i, tmp);
        uint idx = score[0] == best ? i : (score[1] == best ? i + 256 : 512);
        uint first = simd_min(idx);
        if (!(i & 31)) picks[i / 32] = first;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        first = simd_min((i & 31) < 8 ? picks[i & 31] : 512u);
        if (first % 256 == i && first < 512) {
            ids[t * 10 + a] = first;
            weights[t * 10 + a] = x[first / 256];
            sum += x[first / 256];
            score[first / 256] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum = total256(sum, i, tmp);
    threadgroup_barrier(mem_flags::mem_device);
    if (i < 10) weights[t * 10 + i] *= 3.16f / max(sum, 0x1p-14f);
}
kernel void merge10(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float v = 0;
    for (uint j = 0; j < 10; j++)
        v += w[(i / 768) * 10 + j] * x[((i / 768) * 10 + j) * 768 + i % 768];
    out[i] = v;
}

// Each time tile can reconstruct its incoming history directly from the
// projections. Only tile zero accesses the persistent state, both for the
// incoming history and for the final three inputs of the entire span.
inline float3 conv_history(device const float* x, uint stride, uint end) {
    return float3(x[(end - 3) * stride], x[(end - 2) * stride], x[(end - 1) * stride]);
}
kernel void causal_conv(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]], device const float* w [[buffer(3)]],
                        device float* history [[buffer(4)]], device float* features [[buffer(5)]],
                        constant uint4& cfg [[buffer(6)]], device float* saved0 [[buffer(7)]],
                        device float* saved1 [[buffer(8)]], device float* saved2 [[buffer(9)]],
                        uint2 tid [[thread_position_in_grid]]) {
    const uint j = tid.x, begin = tid.y * cfg.w, end = min(cfg.x, begin + cfg.w);
    device const float* input = j < 3072 ? q + j : j < 12288 ? k + (j - 3072) : v + (j - 12288);
    const uint stride = j < 3072 ? 3072 : j < 12288 ? 9216 : 4608;
    float3 h = 0.f;
    if (begin) h = conv_history(input, stride, begin);
    else if (cfg.y) h = float3(history[3 * j], history[3 * j + 1], history[3 * j + 2]);
    const float4 filter = float4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
    for (uint t = begin; t < end; t++) {
        float x = input[t * stride];
        float u = dot(float4(h, x), filter);
        features[t * 16896 + j] = u / (1.f + exp(-u));
        h = float3(h.yz, x);
        if (cfg.z && t + 1 < cfg.x) {
            device float* saved = t == 0 ? saved0 : t == 1 ? saved1 : saved2;
            saved[3 * j] = h.x;
            saved[3 * j + 1] = h.y;
            saved[3 * j + 2] = h.z;
        }
    }
    if (begin) return;
    if (end < cfg.x) h = conv_history(input, stride, cfg.x);
    history[3 * j] = h.x;
    history[3 * j + 1] = h.y;
    history[3 * j + 2] = h.z;
}
kernel void head_l2(device float* features [[buffer(0)]], device float* alpha [[buffer(1)]],
                    device float* beta [[buffer(2)]], device const float* a [[buffer(3)]],
                    device const float* dt [[buffer(4)]], uint row [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint head = row / 32;
    uint p = (head / 96) * 16896 + (head % 96) * 128 + 4 * lane;
    float4 x = float4(features[p], features[p + 1], features[p + 2], features[p + 3]);
    x *= rsqrt(simd_sum(dot(x, x)) + 1.e-6f);
    for (uint j = 0; j < 4; j++)
        features[p + j] = x[j];

    // Transform each scalar once before all 64 value channels read it.
    // Use the first three SIMD groups of each token's 96 groups.
    uint t = head / 96, i = row % (96 * 32);
    if (i < 24) {
        float z = alpha[t * 24 + i] + dt[i];
        alpha[t * 24 + i] = exp(a[i] * (max(z, 0.f) + log(1.f + exp(-abs(z)))));
    } else if (i < 96) {
        uint idx = t * 72 + i - 24;
        beta[idx] = 1.f / (1.f + exp(-beta[idx]));
    }
}

// Eight tokens give 24 key updates and eight query reads. Columns are
// [projection][token] so each projection is one contiguous 8x8 tile.
struct DeltaBlock {
    float prefix[8];
    float transform[24][32];
};

inline device const float* delta_vectors(device const float* f, uint h, uint p) {
    return f + 128 * (p == 3 ? h : h + 24 * (p + 1));
}

// For an incoming state S let r_i = v_i - prefix_i * S k_i. The actual
// update u_i is beta_i times (r_i minus the contribution of preceding
// updates, weighted by the intervening decays and k_j dot k_i).
// Solve this triangular system for every basis vector of r at once.
// Only keys, queries and scalar gates enter, so all blocks are independent.
inline void delta_solve(device const float* f, device const float* decay, device const float* beta,
                        device DeltaBlock& block, threadgroup float gram[24][32],
                        uint h, uint lane, uint sg) {
    simdgroup_float8x8 prod[3];
    for (uint i = 0; i < 3; i++) prod[i] = simdgroup_float8x8(0.f);
    for (uint d = 0; d < 128; d += 8) {
        simdgroup_float8x8 b;
        simdgroup_load(b, delta_vectors(f, h, sg) + d, 16896, ulong2(0), true);
        for (uint i = 0; i < 3; i++) {
            simdgroup_float8x8 a;
            simdgroup_load(a, delta_vectors(f, h, i) + d, 16896);
            simdgroup_multiply_accumulate(prod[i], a, b, prod[i]);
        }
    }
    for (uint i = 0; i < 3; i++) simdgroup_store(prod[i], &gram[i * 8][sg * 8], 32);

    // Multiply decays directly. A zero decay must reset the state without
    // a division by a vanishing prefix. The query lane adds, keys subtract.
    uint token = lane % 8;
    float alpha = decay[token * 24 + h];
    float factor = lane < 24 ? -beta[token * 72 + (lane / 8) * 24 + h] : 1.f;
    float prefix = 1.f, suffix = 1.f;
    for (uint i = 0; i < 8; i++) {
        float a = simd_shuffle(alpha, i);
        if (i <= token) prefix *= a;
        else suffix *= a;
    }
    if (!sg && lane < 8) block.prefix[lane] = prefix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = sg; row < 24; row += 4) {
        float coeff = factor;
        for (uint i = 0; i < 8; i++) {
            float a = simd_shuffle(alpha, i);
            if (i > row % 8 && i <= token) coeff *= a;
        }
        bool later = token > row % 8 || (token == row % 8 && lane > row);
        gram[row][lane] = later ? gram[row][lane] * coeff : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each SIMD group solves six basis rows. Broadcast solved columns in
    // chronological order, then fold the decay to block end into each update.
    float row[6];
    for (uint i = 0; i < 6; i++) row[i] = lane == sg * 6 + i ? -factor : 0.f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 24; j++) {
        uint k = (j % 3) * 8 + j / 3;
        float x = gram[k][lane];
        for (uint i = 0; i < 6; i++) row[i] = fma(x, simd_shuffle(row[i], k), row[i]);
    }
    for (uint i = 0; i < 6; i++)
        block.transform[sg * 6 + i][lane] = row[i] * (lane < 24 ? suffix : 1.f);
}

// Scan the already solved span [cfg.x, cfg.y) while other threadgroups
// solve the following span. Four SIMD groups share eight value channels,
// each holding a separate 32-column stripe of the state in registers.
kernel void delta_block(device const float* features [[buffer(0)]], device const float* decay [[buffer(1)]],
                        device const float* beta [[buffer(2)]], device DeltaBlock* blocks [[buffer(3)]],
                        device float* state [[buffer(4)]], device const float* gate [[buffer(5)]],
                        device float* out [[buffer(6)]], constant uint4& cfg [[buffer(7)]],
                        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float gram[24][32];
    threadgroup float partial[4][4][64], residual[4][64], result[4][64];
    uint h = group.y;
    if (group.x >= cfg.w) {
        uint t = cfg.y + 8 * (group.x - cfg.w);
        delta_solve(features + t * 16896, decay + t * 24, beta + t * 72, blocks[t / 8 * 24 + h],
                    gram, h, lane, sg);
        return;
    }

    uint r = 64 * h + group.x * 8;
    state += r * 128 + sg * 32;
    simdgroup_float8x8 s[4];
    for (uint d = 0; d < 4; d++) {
        s[d] = simdgroup_float8x8(0.f);
        if (cfg.z) simdgroup_load(s[d], state + d * 8, 128);
    }
    for (uint t = cfg.x; t < cfg.y; t += 8) {
        device const DeltaBlock& block = blocks[t / 8 * 24 + h];
        device const float* f = features + t * 16896;
        // Project the incoming state onto all 24 keys and eight queries.
        #pragma clang loop unroll(full)
        for (uint p = 0; p < 4; p++) {
            simdgroup_float8x8 x = simdgroup_float8x8(0.f);
            for (uint d = 0; d < 4; d++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, delta_vectors(f, h, p) + sg * 32 + d * 8, 16896, ulong2(0), true);
                simdgroup_multiply_accumulate(x, s[d], b, x);
            }
            simdgroup_store(x, partial[sg][p], 8, ulong2(0), true);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = lane; c < 64; c += 32) {
            float x = (partial[0][sg][c] + partial[1][sg][c]) + (partial[2][sg][c] + partial[3][sg][c]);
            x *= block.prefix[c / 8];
            residual[sg][c] = sg == 3 ? x : f[(c / 8) * 16896 + 12288 + sg * 1536 + r + c % 8] - x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // r * transform yields both the 24 corrections and the part of
        // each query read due to those corrections.
        simdgroup_float8x8 z = simdgroup_float8x8(0.f);
        if (sg == 3) simdgroup_load(z, residual[3], 8, ulong2(0), true);
        for (uint p = 0; p < 3; p++) {
            simdgroup_float8x8 x, coeff;
            simdgroup_load(x, residual[p], 8, ulong2(0), true);
            simdgroup_load(coeff, &block.transform[p * 8][sg * 8], 32);
            simdgroup_multiply_accumulate(z, x, coeff, z);
        }
        simdgroup_store(z, result[sg], 8, ulong2(0), true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 3) {
            for (uint c = lane; c < 64; c += 32) {
                uint idx = (t + c / 8) * 1536 + r + c % 8;
                float g = gate[idx];
                out[idx] = result[3][c] * rsqrt(128.f) * g / (1.f + exp(-g));
            }
        }

        // S' = prefix[7] * S + sum_i correction_i * k_i^T.
        simdgroup_float8x8 correction[3];
        for (uint p = 0; p < 3; p++) simdgroup_load(correction[p], result[p], 8, ulong2(0), true);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; d++) {
            for (uint c = 0; c < 2; c++) s[d].thread_elements()[c] *= block.prefix[7];
            for (uint p = 0; p < 3; p++) {
                simdgroup_float8x8 b;
                simdgroup_load(b, delta_vectors(f, h, p) + sg * 32 + d * 8, 16896);
                simdgroup_multiply_accumulate(s[d], correction[p], b, s[d]);
            }
        }
    }
    for (uint d = 0; d < 4; d++) simdgroup_store(s[d], state + d * 8, 128);
}

// One SIMD group owns one value channel of one head's rectangular 64 x 128 state.
// Each token applies decay once, then three successive delta updates.
kernel void delta_product(device const float* features [[buffer(0)]], device const float* decay [[buffer(1)]],
                          device const float* beta [[buffer(2)]], device float4* state [[buffer(3)]],
                          device const float* gate [[buffer(4)]], device float* out [[buffer(5)]],
                          constant uint4& cfg [[buffer(6)]], device float4* saved0 [[buffer(7)]],
                          device float4* saved1 [[buffer(8)]], device float4* saved2 [[buffer(9)]],
                          uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint r = i / 32, h = r / 64;
    float4 s = cfg.y ? state[i] : float4(0.f);
    for (uint t = 0; t < cfg.x; t++) {
        uint p = t * 16896;
        s *= decay[t * 24 + h];
        for (uint j = 0; j < 3; j++) {
            uint head = j * 24 + h;
            float4 k = ((device const float4*)features)[(p + 3072) / 4 + head * 32 + lane];
            float v = features[p + 12288 + head * 64 + r % 64];
            float b = beta[t * 72 + head];
            s += k * (b * (v - simd_sum(dot(k, s))));
        }
        if (cfg.z && t + 1 < cfg.x) {
            device float4* saved = t == 0 ? saved0 : t == 1 ? saved1 : saved2;
            saved[i] = s;
        }
        float4 q = ((device const float4*)features)[p / 4 + h * 32 + lane];
        float y = simd_sum(dot(q, s)) * rsqrt(128.f);
        if (!lane) {
            float g = gate[t * 1536 + r];
            out[t * 1536 + r] = y * g / (1.f + exp(-g));
        }
    }
    state[i] = s;
}

// Normalize each head independently. There is a distinct learned weight for
// every (head, channel) pair, shared across tokens.
kernel void gdp_rms(device float2* y [[buffer(0)]], device const float2* w [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    float2 x=y[i];
    float mean_square=simd_sum(dot(x,x)) / 64.f;
    y[i]=x*rsqrt(mean_square+1e-5f)*w[i % (24*32)];
}

// Each table entry points to one attention layer inside a 256-token page.
// The physical page may be shared or reside in any one of the KV segments.
struct KVLayer {
    float k[256][256];
    float v[256][256];
    float4 index[256][32];
};
struct KVPage {
    device KVLayer* layer;
};
static_assert(sizeof(KVLayer) == 256 * 640 * sizeof(float));
static_assert(sizeof(KVPage) == 8);

// Scatter a projected batch spanning pages without splitting the projections.
kernel void store_kv(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                     device const float4* index [[buffer(2)]], device const KVPage* table [[buffer(3)]],
                     constant uint& offset [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                     uint i [[thread_index_in_threadgroup]]) {
    uint j = offset + t;
    device KVLayer* layer = table[j >> 8].layer;
    layer->k[j & 255][i] = k[t * 256 + i];
    layer->v[j & 255][i] = v[t * 256 + i];
    if (i < 32) layer->index[j & 255][i] = index[t * 32 + i];
}

// Lightning indexer. One SIMD group per (query token, cached key).
inline float index_score(device const float4* q, device const float* gates, float4 key) {
    float score = 0;
    for (uint h = 0; h < 4; h++) {
        float v = simd_sum(dot(q[h * 32], key));
        score += max(0.f, v) * gates[h];
    }
    return score;
}
kernel void index_scores(device const float4* q [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                         device const float* gates [[buffer(2)]], device float* scores [[buffer(3)]],
                         constant uint2& cfg [[buffer(4)]], uint2 pos [[threadgroup_position_in_grid]],
                         uint i [[thread_index_in_threadgroup]]) {
    uint j = pos.x * 8 + i / 32, t = pos.y;
    if (j > cfg.x + t) return;
    float4 key = table[j >> 8].layer->index[j & 255][i % 32];
    float score = index_score(q + 128 * t + i % 32, gates + t * 4, key);
    if (i % 32 == 0) scores[t * cfg.y + j] = score;
}
// One SIMD group evaluates four heads for a 16-query by 32-key tile.
// The key tile is wholly inside one physical page. The host bounds the
// score matrix by processing stripes of queries in the idle FFN workspace.
kernel void index_tiles(device float* q [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                        device const float* gates [[buffer(2)]], device float* scores [[buffer(3)]],
                        constant uint4& shape [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    uint row = group.y * 16, key = group.x * 128 + sg * 32;
    uint end = min(row + 16, shape.z);
    if (key >= shape.x + end || shape.x + end <= 2048) return;
    constexpr auto desc = matmul2d_descriptor(16, 32, 128, false, true, false,
                                               matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> mm;
    device auto* data = table[key >> 8].layer->index[key & 255];
    auto k = tensor(reinterpret_cast<device float*>(data), extents<int, 128, 32>());
    auto query = [&](uint h) {
        auto src = tensor(q + h * 128, dextents<int, 2>(128, shape.z), array<int, 2>{1, 512});
        return src.slice(0, row);
    };
    auto acc = mm.get_destination_cooperative_tensor<decltype(query(0)), decltype(k), float>();
    auto sum = mm.get_destination_cooperative_tensor<decltype(query(0)), decltype(k), float>();
    #pragma clang loop unroll(disable)
    for (uint h = 0; h < 4; ++h) {
        auto x = query(h);
        mm.run(x, k, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            auto cell = acc.get_multidimensional_index(i);
            uint t = row + cell[1], j = key + cell[0];
            if (t >= end || j > shape.x + t) continue;
            sum[i] = (h ? sum[i] : 0.f) + max(0.f, acc[i]) * gates[4 * t + h];
            if (h == 3) scores[t * shape.y + j] = sum[i];
        }
    }
}

inline uint float_rank(float a) {
    uint u = as_type<uint>(a);
    if ((u << 1) == 0) return 0x80000000u; // Rank -0 and +0 equally.
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}
// Exclusive prefix sum across eight SIMD groups, with the total in every lane.
template <typename T>
inline T prefix256(T x, uint i, threadgroup T* groups, thread T& total) {
    T prefix = simd_prefix_exclusive_sum(x);
    T sum = simd_sum(x);
    if (i % 32 == 0) groups[i / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T part = (i % 32) < 8 ? groups[i % 32] : T(0);
    T add = simd_prefix_exclusive_sum(part);
    total = simd_sum(part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return prefix + simd_shuffle(add, ushort(i / 32));
}
// Find the kth score one byte at a time. Each pass counts only ranks with
// the chosen prefix, so even a million keys need just 256 histogram bins.
struct IndexScratch {
    uint counts[8];
    atomic_uint hist[256];
    uint3 cutoff;
};
// Return the cutoff prefix, its mask, and the number of ties to retain.
template <typename Scores>
inline uint3 index_cutoff(Scores scores, uint n, uint i, threadgroup IndexScratch& scratch,
                          uint k = 2048) {
    threadgroup auto* hist = scratch.hist;
    threadgroup auto& cutoff = scratch.cutoff;
    uint rank = 0, mask = 0;
    for (uint bits = 32; bits != 0; bits -= 8) {
        uint shift = bits - 8;
        atomic_store_explicit(hist + i, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = i; j < n; j += 256) {
            uint s = float_rank(scores(j));
            if ((s & mask) == rank)
                atomic_fetch_add_explicit(hist + ((s >> shift) & 255), 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Scan bins in descending order. Exactly one contains the kth key.
        uint digit = 255 - i;
        uint count = atomic_load_explicit(hist + digit, memory_order_relaxed);
        uint total;
        uint above = prefix256(count, i, scratch.counts, total);
        if (above < k && above + count >= k)
            cutoff = uint3(rank | (digit << shift), k - above, count);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        rank = cutoff.x;
        k = cutoff.y;
        mask |= 255u << shift;
        // A unique prefix already fixes the cutoff and both sides of it.
        if (cutoff.z == 1) break;
    }
    return uint3(rank, mask, k);
}
template <typename Score, typename Position>
inline void emit_selected(Score score, Position position, device uint* keys, uint n, uint i,
                          threadgroup IndexScratch& scratch, threadgroup uint2* groups) {
    uint3 choice = index_cutoff(score, n, i, scratch);
    uint rank = choice.x, mask = choice.y, k = choice.z;
    // k keys tied at the cutoff are needed. Fill both groups in position
    // order in a single pass, with ties after the strictly higher scores.
    uint2 base = uint2(0, 2048 - k);
    // One prefix sum per 2,048 positions. Each lane owns eight consecutive
    // positions and emits the low bits first to preserve the value-sum order.
    for (uint block = 0; block < n; block += 2048) {
        uint start = block + 8 * i;
        uint2 keep = 0;
        for (uint a = 0; a < 8; ++a) {
            uint j = start + a;
            uint s = j < n ? float_rank(score(j)) & mask : 0u;
            keep |= uint2(j < n && s > rank, j < n && s == rank) << a;
        }
        uint2 sum;
        uint2 dst = base + prefix256(popcount(keep), i, groups, sum);
        while (keep.x) {
            keys[dst.x++] = position(start + ctz(keep.x));
            keep.x &= keep.x - 1;
        }
        while (keep.y && dst.y < 2048) {
            keys[dst.y++] = position(start + ctz(keep.y));
            keep.y &= keep.y - 1;
        }
        base += sum;
        if (base.x == 2048 - k && base.y >= 2048) return;
    }
}

kernel void select_keys(device const float* scores [[buffer(0)]], device uint* keys [[buffer(1)]],
                        constant uint2& cfg [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                        uint i [[thread_index_in_threadgroup]]) {
    uint n = cfg.x + t + 1;
    if (n <= 2048) return;
    scores += t * cfg.y;
    keys += t * 2048;
    threadgroup IndexScratch scratch;
    threadgroup uint2 groups[8];
    emit_selected([&](uint j) { return scores[j]; }, [](uint j) { return j; }, keys, n, i, scratch, groups);
}

// Estimate a conservative threshold from one score per complete 32-key
// interval. The sample affects cost only: a usable shortlist contains
// every score >= the threshold, in position order, including every tie.
kernel void shortlist_keys(device const float* scores [[buffer(0)]], device uint* keys [[buffer(1)]],
                           constant uint2& cfg [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                           uint i [[thread_index_in_threadgroup]]) {
    uint n = cfg.x + t + 1;
    if (n <= 2048) return;
    scores += t * cfg.y;
    keys += t * 2048;
    threadgroup IndexScratch scratch;
    threadgroup uint2 groups[8];
    constexpr uint capacity = 3712;
    threadgroup float values[capacity];
    threadgroup uint positions[capacity];
    if (n > 6144) {
        auto sample = [&](uint j) { return scores[32 * j + ((j * 13 + t) & 31)]; };
        uint3 bound = index_cutoff(sample, n / 32, i, scratch, 90);
        uint kept = 0;
        for (uint block = 0; block < n; block += 2048) {
            uint first = block + i * 8;
            uint mask = 0;
            for (uint j = 0; j < 8 && first + j < n; ++j)
                if (float_rank(scores[first + j]) >= bound.x) mask |= 1u << j;
            uint count;
            uint dst = kept + prefix256(popcount(mask), i, scratch.counts, count);
            kept += count;
            if (kept > capacity) break;
            while (mask) {
                uint j = first + ctz(mask);
                values[dst] = scores[j];
                positions[dst++] = j;
                mask &= mask - 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kept >= 2048 && kept <= capacity) {
            emit_selected([&](uint j) { return values[j]; }, [&](uint j) { return positions[j]; },
                          keys, kept, i, scratch, groups);
            return;
        }
    }
    emit_selected([&](uint j) { return scores[j]; }, [](uint j) { return j; }, keys, n, i, scratch, groups);
}

// One query per threadgroup. Score each visible key once, retaining at
// most 2048 previous winners and a block of new scores, all on chip.
kernel void prefill_select_keys(device const float4* q [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                                device const float* gates [[buffer(2)]], device uint* keys [[buffer(3)]],
                                constant uint& offset [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                                uint i [[thread_index_in_threadgroup]]) {
    uint n = offset + t + 1;
    if (n <= 2048) return;
    q += t * 128 + i % 32;
    gates += t * 4;
    keys += t * 2048;
    // 20 pages initially, then 12 pages alongside the 2048 retained scores.
    // With positions and radix scratch this fits in 32 KiB per threadgroup.
    threadgroup float scores[5120];
    threadgroup uint positions[2048];
    threadgroup IndexScratch scratch;
    threadgroup uint2 groups[8];
    for (uint start = 0; start < n;) {
        uint kept = start ? 2048 : 0;
        uint count = min(5120u - kept, n - start);
        // Load eight independent keys per SIMD group before the dot products.
        for (uint page = start; page < start + count; page += 256) {
            device auto* layer = table[page >> 8].layer;
            uint valid = min(256u, start + count - page);
            for (uint j = i / 32; j < valid; j += 64) {
                float4 key[8];
                for (uint b = 0; b < 8; b++)
                    key[b] = layer->index[min(j + b * 8, valid - 1)][i % 32];
                for (uint b = 0; b < 8; b++) {
                    float score = index_score(q, gates, key[b]);
                    if (i % 32 == 0 && j + b * 8 < valid)
                        scores[kept + page - start + j + b * 8] = score;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint size = kept + count;
        uint3 choice = index_cutoff([&](uint j) { return scores[j]; }, size, i, scratch);
        uint2 base = uint2(0, 2048 - choice.z);
        // The cutoff can only rise. Old cutoff ties either stay ties or
        // disappear, so the two stable partitions preserve position order.
        for (uint block = 0; block < size; block += 2048) {
            uint begin = block + 8 * i;
            uint2 keep = 0;
            float value[8];
            uint id[8];
            for (uint a = 0; a < 8; ++a) {
                uint j = begin + a;
                value[a] = j < size ? scores[j] : 0.f;
                id[a] = j < kept ? positions[j] : start + j - kept;
                uint s = float_rank(value[a]) & choice.y;
                keep |= uint2(j < size && s > choice.x, j < size && s == choice.x) << a;
            }
            // The prefix scan synchronizes all reads before overwriting
            // the first 2048 entries in place.
            uint2 sum;
            uint2 dst = base + prefix256(popcount(keep), i, groups, sum);
            for (uint b = 0; b < 2; ++b) {
                while (keep[b] && dst[b] < 2048) {
                    uint a = ctz(keep[b]), d = dst[b]++;
                    if (start + count == n) {
                        keys[d] = id[a];
                    } else {
                        scores[d] = value[a];
                        positions[d] = id[a];
                    }
                    keep[b] &= keep[b] - 1;
                }
            }
            base += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        start += count;
    }
}

// Multi-query attention: 16 query heads share one K/V head. No rotary encoding.
// Preserve the reduction order across prefill, single-token and batched decode.
template <typename T>
inline T mqa_softmax(threadgroup T* logits, uint n, uint i, threadgroup T* tmp) {
    // Four heads fill the entire 32 KiB. Save the first row of scores in
    // registers so both reductions can borrow the first eight slots.
    constexpr bool packed = is_same_v<T, float4>;
    constexpr uint start = packed ? 256 : 0;
    T first = -INFINITY;
    if constexpr (packed) {
        if (i < n) first = logits[i];
    }
    T high = first, sum = 0;
    for (uint a = i + start; a < n; a += 256)
        high = max(high, logits[a]);
    high = max256(high, i, tmp);
    if constexpr (packed) {
        first = exp(first - high);
        sum = first;
    }
    for (uint a = i + start; a < n; a += 256) {
        T u = exp(logits[a] - high);
        logits[a] = u;
        sum += u;
    }
    sum = total256(sum, i, tmp);
    if constexpr (packed) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < n) logits[i] = first;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return sum;
}

// A few queries have only 16 heads each. Spread their keys across the GPU:
// one SIMD group scores one key against all heads, sharing each key load.
kernel void decode_scores(device const float* queries [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                          device const uint* chosen [[buffer(2)]], device float* scores [[buffer(3)]],
                          constant uint& base [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]]) {
    uint a = group.x * 8 + i / 32, pos = base + group.y;
    if (a >= min(pos + 1, 2048u)) return;
    queries += group.y * 4096;
    scores += group.y * 16 * 2048;
    uint j = pos < 2048 ? a : chosen[group.y * 2048 + a];
    device const float* keys = table[j >> 8].layer->k[j & 255];
    float accum[16] = {};
    for (uint d = i % 32; d < 256; d += 32) {
        float key = keys[d];
        for (uint h = 0; h < 16; ++h)
            accum[h] += queries[h * 256 + d] * key;
    }
    for (uint h = 0; h < 16; ++h) {
        float score = simd_sum(accum[h]) * 0.0625f;
        if (i % 32 == 0) scores[h * 2048 + a] = score;
    }
}

// Resolve row addresses alongside the scores so the value loop can issue
// independent loads without waiting for a page lookup in device memory.
kernel void decode_values(device const float* scores [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                          device const uint* chosen [[buffer(2)]], device float* result [[buffer(3)]],
                          constant uint& base [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]]) {
    threadgroup float logits[2048], tmp[8];
    device const float* threadgroup values[2048];
    uint h = group.x + group.y * 16, pos = base + group.y;
    uint n = min(pos + 1, 2048u);
    for (uint a = i; a < n; a += 256) {
        logits[a] = scores[h * 2048 + a];
        uint j = pos < 2048 ? a : chosen[group.y * 2048 + a];
        values[a] = table[j >> 8].layer->v[j & 255];
    }
    float sum = mqa_softmax(logits, n, i, tmp);
    float acc = 0;
    #pragma clang loop unroll_count(32)
    for (uint a = 0; a < n; ++a)
        acc += logits[a] * values[a][i];
    result[h * 256 + i] = acc / sum;
}

// Prefill shares each KV read across four adjacent query heads.
// Keep the scalar reduction order in each component, including the value sum.
template <typename T>
inline void mqa_head(device const float* queries, device const KVPage* table,
                     device const uint* chosen, device float* result,
                     uint pos, uint2 tile, uint i, threadgroup T* logits, threadgroup T* tmp) {
    constexpr bool grouped = is_same_v<T, float4>;
    uint t = tile.y, n = min(pos + 1, 2048u);
    uint qidx = (16 * t + tile.x * (grouped ? 4 : 1)) * 256;
    uint l = i % 32;
    T query[8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 8; ++d) {
        uint p = qidx + l + 32 * d;
        query[d] = queries[p];
        if constexpr (grouped)
            query[d].yzw = float3(queries[p + 256], queries[p + 512], queries[p + 768]);
    }
    for (uint a = i / 32; a < n; a += 8) {
        uint j = pos < 2048 ? a : chosen[t * 2048 + a];
        device const float* keys = table[j >> 8].layer->k[j & 255];
        T accum = 0;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d)
            accum += query[d] * keys[l + 32 * d];
        T score = simd_sum(accum) * 0.0625f;
        if (l == 0) logits[a] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    T sum = mqa_softmax(logits, n, i, tmp);
    T acc = 0;
    #pragma clang loop unroll_count(8)
    for (uint a = 0; a < n; a++) {
        uint j = pos < 2048 ? a : chosen[t * 2048 + a];
        acc += logits[a] * table[j >> 8].layer->v[j & 255][i];
    }
    if constexpr (grouped) {
        result[qidx + i] = acc.x / sum.x;
        result[qidx + 256 + i] = acc.y / sum.y;
        result[qidx + 512 + i] = acc.z / sum.z;
        result[qidx + 768 + i] = acc.w / sum.w;
    } else {
        result[qidx + i] = acc / sum;
    }
}

kernel void prefill_mqa(device const float* queries [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                        device const uint* chosen [[buffer(2)]], device float* result [[buffer(3)]],
                        constant uint& offset [[buffer(4)]],
                        uint2 tile [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float4 logits[2048];
    mqa_head(queries, table, chosen, result, offset + tile.y, tile, i, logits, logits);
}

// One group evaluates all 16 heads of a prompt row. Blocks of 256 selected
// positions share the page lookup and have independent QK matrix products.
kernel void prefill_mqa_tiled(device float* queries [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                              device const uint* chosen [[buffer(2)]], device float* result [[buffer(3)]],
                              constant uint& offset [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                              uint i [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int block = 256, depth = 32;
    constexpr auto score = matmul2d_descriptor(16, 32, depth, false, true, false,
                                               matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto values = matmul2d_descriptor(16, 32, depth, false, false, false,
                                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score, execution_simdgroup> qk;
    matmul2d<values, execution_simdgroup> pv;
    device const float* threadgroup keys[block];
    device const float* threadgroup vals[block];
    threadgroup float logits[16 * block], scale[16], norm[16];
    uint n = min(offset + t + 1, 2048u);
    queries += t * 4096;
    chosen += t * 2048;

    auto weights = [&](uint a) {
        return tensor(logits + a, extents<int, depth, 16>(), array<int, 2>{1, block});
    };
    auto query = [&](uint d) {
        return tensor(queries + d, extents<int, depth, 16>(), array<int, 2>{1, 256});
    };
    auto v = pv.get_right_input_cooperative_tensor<float, float, float>();
    auto partial = pv.get_destination_cooperative_tensor<decltype(weights(0)), decltype(v), float>();
    #pragma unroll
    for (ushort e = 0; e < partial.get_capacity(); ++e)
        if (partial.is_valid_element(e)) partial[e] = 0.f;
    float2 high = -INFINITY, sum = 0.f;
    for (uint base = 0; base < n; base += block) {
        uint count = min(n - base, uint(block));
        // Keep every gather valid. Padded columns receive zero weight below.
        uint a = base + min(i, count - 1);
        uint j = offset + t < 2048 ? a : chosen[a];
        device const KVLayer* page = table[j >> 8].layer;
        keys[i] = page->k[j & 255];
        vals[i] = page->v[j & 255];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto k = qk.get_right_input_cooperative_tensor<float, float, float>();
        auto dots = qk.get_destination_cooperative_tensor<decltype(query(0)), decltype(k), float>();
        #pragma unroll
        for (ushort e = 0; e < dots.get_capacity(); ++e)
            if (dots.is_valid_element(e)) dots[e] = 0.f;
        #pragma clang loop unroll(disable)
        for (uint d = 0; d < 256; d += depth) {
            #pragma unroll
            for (ushort e = 0; e < k.get_capacity(); ++e) {
                if (!k.is_valid_element(e)) continue;
                auto xy = k.get_multidimensional_index(e);
                k[e] = keys[sg * 32 + xy[1]][d + xy[0]];
            }
            auto input = query(d);
            qk.run(input, k, dots);
        }
        auto output = tensor(logits + sg * 32, extents<int, 32, 16>(), array<int, 2>{1, block});
        dots.store(output);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Every SIMD group now owns two complete softmax rows. Track both
        // sums and update the maximum before multiplying this tile by V.
        float2 row[8], peak = high;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint a = lane + 32 * j;
            uint p = sg * block + a;
            row[j] = a < count ? float2(logits[p], logits[p + 8 * block]) * 0.0625f : float2(-INFINITY);
            peak = max(peak, row[j]);
        }
        peak = simd_max(peak);
        float2 keep = exp(high - peak), add = 0.f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint p = sg * block + lane + 32 * j;
            float2 weight = exp(row[j] - peak);
            logits[p] = weight.x;
            logits[p + 8 * block] = weight.y;
            add += weight;
        }
        sum = sum * keep + simd_sum(add);
        high = peak;
        if (!lane) {
            scale[sg] = keep.x;
            scale[sg + 8] = keep.y;
            norm[sg] = sum.x;
            norm[sg + 8] = sum.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group owns 32 output channels of every head. Rescale
        // its running numerator to match the new softmax reference.
        #pragma unroll
        for (ushort e = 0; e < partial.get_capacity(); ++e)
            if (partial.is_valid_element(e)) partial[e] *= scale[partial.get_multidimensional_index(e)[1]];
        #pragma clang loop unroll(disable)
        for (uint a = 0; a < block; a += depth) {
            #pragma unroll
            for (ushort e = 0; e < v.get_capacity(); ++e) {
                if (!v.is_valid_element(e)) continue;
                auto xy = v.get_multidimensional_index(e);
                v[e] = vals[a + xy[1]][sg * 32 + xy[0]];
            }
            auto p = weights(a);
            pv.run(p, v, partial);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort e = 0; e < partial.get_capacity(); ++e) {
        if (!partial.is_valid_element(e)) continue;
        auto xy = partial.get_multidimensional_index(e);
        result[t * 4096 + xy[1] * 256 + sg * 32 + xy[0]] = partial[e] / norm[xy[1]];
    }
}

kernel void causal_mqa(device const float* queries [[buffer(0)]], device const KVPage* table [[buffer(1)]],
                       device const uint* chosen [[buffer(2)]], device float* result [[buffer(3)]],
                       constant uint& offset [[buffer(4)]],
                       uint2 tile [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float logits[2048], tmp[8];
    mqa_head(queries, table, chosen, result, offset + tile.y, tile, i, logits, tmp);
}

// Independent decode rows can attend in parallel without copying their KV histories.
kernel void batched_mqa(device const float* queries [[buffer(0)]], device const uint* chosen [[buffer(1)]],
                        device float* result [[buffer(2)]], constant uint4& positions [[buffer(3)]],
                        device const KVPage* table0 [[buffer(4)]], device const KVPage* table1 [[buffer(5)]],
                        device const KVPage* table2 [[buffer(6)]],
                        uint2 tile [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float logits[2048], tmp[8];
    uint t = tile.y;
    device const KVPage* table = t == 0 ? table0 : (t == 1 ? table1 : table2);
    mqa_head(queries, table, chosen, result, positions[t], tile, i, logits, tmp);
}

// Only native tool control tokens are forbidden. Literal marker text is ordinary BPE.
kernel void mask_tool_tokens(device float* logits [[buffer(0)]], constant uint2& ids [[buffer(1)]]) {
    logits[ids.x] = -INFINITY;
    logits[ids.y] = -INFINITY;
}

// argmax in two passes. The FP32 logits stay on device in greedy mode.
kernel void best_block(device const float* logits [[buffer(0)]], device uint* best [[buffer(1)]],
                       uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    uint idx = row * 256 + i;
    float v = isfinite(logits[idx]) ? logits[idx] : -INFINITY;
    float peak = max256(v, i, tmp);
    uint result = simd_min(isfinite(v) && v == peak ? idx : 0xffffffffu);
    threadgroup uint choices[8];
    if (!(i & 31)) choices[i / 32] = result;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint winner = simd_min((i & 31) < 8 ? choices[i & 31] : 0xffffffffu);
    if (!i) best[row] = winner;
}
kernel void best_token(device const float* logits [[buffer(0)]], device const uint* best [[buffer(1)]],
                       device uint* out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint i [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    threadgroup uint choices[8];
    uint arg = 0xffffffffu;
    float v = -INFINITY;
    for (uint a = i; a < 1024; a += 256) {
        uint j = best[row * 1024 + a];
        if (j != 0xffffffffu && (logits[j] > v || (logits[j] == v && j < arg))) {
            v = logits[j];
            arg = j;
        }
    }
    float peak = max256(v, i, tmp);
    uint result = simd_min(v == peak ? arg : 0xffffffffu);
    if (!(i & 31)) choices[i / 32] = result;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint winner = simd_min((i & 31) < 8 ? choices[i & 31] : 0xffffffffu);
    if (!i) out[row] = winner == 0xffffffffu ? winner : winner % 262144;
}

// Reduce the 262144 unperturbed scores to 256 peaks before sampling in place.
// Disabled tool tokens are already masked and must not influence the cutoff.
kernel void sample_peaks(device const float* logits [[buffer(0)]], device float* peaks [[buffer(1)]],
                         uint block [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[8];
    float v = -INFINITY;
    for (uint j = i; j < 1024; j += 256) {
        float x = logits[block * 1024 + j];
        if (isfinite(x)) v = max(v, x);
    }
    float peak = max256(v, i, tmp);
    if (!i) peaks[block] = peak;
}

// Apply min-p to the temperature-scaled distribution before Gumbel-max.
// The RNG here is used for sampling only.
kernel void sample_logits(device float* logits [[buffer(0)]], constant uint2& cfg [[buffer(1)]],
                          device const float* peaks [[buffer(2)]], constant float& offset [[buffer(3)]],
                          uint i [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    if (offset != -INFINITY) {
        threadgroup float tmp[8];
        float peak = max256(peaks[lane], lane, tmp);
        if (logits[i] < peak + offset) {
            logits[i] = -INFINITY;
            return;
        }
    }
    uint x = cfg.x + i * 747796405u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    float u = (float(x >> 9) + .5f) * (1.f / 8388608.f);
    logits[i] -= as_type<float>(cfg.y) * log(-log(u));
}
