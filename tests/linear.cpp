// Compile with src/gpu.mm and run from the repository root or pass the kernel directory.
// Fixtures cover the target, its draft, and f16, with no model download.
#include "../src/shaders.hpp"
#include "dotori/gpu.hpp"
#include "dotori/linear.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace dotori;
using U = uint32_t;
constexpr U width = 512, rows = 35, experts = 7, count = 37, routes = 3;
struct Format {
    U type, span, bytes, checksum;
};

// FNV-1a over signed fixed-point values with 12 fractional bits. Reference
// checksums were calculated offline via gguf 0.19.0 dequantize on these bytes.
// The tests themselves need only the Metal runner and the local kernels.
constexpr Format formats[] = {
    {0, 1, 4, 0x36f5cf05},      {1, 1, 2, 0x8186ec85},     {8, 32, 34, 0x06f13545},
    {12, 256, 144, 0x0a7bd1e5}, {16, 256, 66, 0x7ef7cbbd}, {18, 256, 98, 0x696f9e55},
    {21, 256, 110, 0xa2eb3905}, {22, 256, 82, 0xc15d0ac1}, {23, 256, 136, 0x220b0fc5},
    {30, 1, 2, 0x8186ec85},     {39, 32, 17, 0x222cbfc5},
};

static unsigned char randbyte(U i) {
    U v = (i + 13u) * 0x77777777u;
    v = (v ^ (v >> 16)) * 0x7414aca3u;
    return static_cast<unsigned char>(v ^ (v >> 12));
}

static void make_fixture(unsigned char* data, Format f, U size) {
    for (U i = 0; i < size / f.span * f.bytes; i++)
        data[i] = randbyte(i);
    for (U i = 0; i < size / f.span; i++) {
        auto* p = data + i * f.bytes;
        const float v = (int(*p) - 128) / 128.f;
        switch (f.type) {
        case 0:
            std::memcpy(p, &v, 4);
            break;
        case 1: {
            _Float16 h = v;
            std::memcpy(p, &h, 2);
            break;
        }
        case 30: {
            uint16_t h = std::bit_cast<U>(v) >> 16;
            std::memcpy(p, &h, 2);
            break;
        }
        case 39:
            p[0] = p[0] % 5 + 122;
            break;
        default:
            p[0] = 0;
            p[1] = 0x20 + (i % 4) * 4;
            if (f.type == 12) {
                p[2] = 0;
                p[3] = 0x28;
            }
        }
    }
}

static void check(GPU& gpu, Format f) {
    const U samples = experts * rows * width;
    const U cap = routes * count;
    Buffer w = gpu.allocate(samples / f.span * f.bytes);
    Buffer ids = gpu.allocate(std::max(rows * experts, cap) * sizeof(U));
    Buffer decoded = gpu.allocate(samples * sizeof(float));
    auto* raw = static_cast<unsigned char*>(gpu.host(w));
    auto* index = static_cast<U*>(gpu.host(ids));
    auto* weights = static_cast<float*>(gpu.host(decoded));
    make_fixture(raw, f, samples);
    std::iota(index, index + rows * experts, 0u);
    gpu.launch("dotori_embed", {(width + 1023) / 1024, rows * experts}, 128,
               {w, ids, decoded, Arg(width, rows * experts, rows * experts, f.type)});
    gpu.finish();
    U hash = 2166136261u;
    for (U i = 0; i < samples; i++) {
        if (!std::isfinite(weights[i])) throw std::runtime_error("non-finite weight");
        hash = (hash ^ U(int32_t(weights[i] * 4096))) * 16777619u;
    }
    if (hash != f.checksum) {
        std::cerr << "type " << f.type << " checksum " << std::hex << hash << " expected " << f.checksum
                  << std::dec << "\n";
        throw std::runtime_error("embedding disagrees with dequantization reference");
    }

    // Downstream draft and target kernels run before the host checks for
    // invalid proposals. They need a defined embedding and the original ID.
    index[0] = UINT32_MAX;
    auto placeholder = gpu.allocate(width * sizeof(float));
    std::fill_n(static_cast<float*>(gpu.host(placeholder)), width, std::numeric_limits<float>::quiet_NaN());
    gpu.launch("dotori_embed", {1, 1}, 128, {w, ids, placeholder, Arg(width, rows * experts, 1, f.type)});
    gpu.finish();
    if (index[0] != UINT32_MAX || std::memcmp(gpu.host(placeholder), weights, placeholder.bytes))
        throw std::runtime_error("invalid draft ID did not preserve the sentinel and embed row zero");

    constexpr U dense_size = 65;
    const U output_size = std::max(cap * rows, dense_size * dense_size) + 1;
    Buffer x = gpu.allocate(cap * width * sizeof(float));
    Buffer y = gpu.allocate(output_size * sizeof(float));
    Buffer map = gpu.allocate((1 + 18 * cap) * sizeof(U));
    auto* a = static_cast<float*>(gpu.host(x));
    auto* b = static_cast<float*>(gpu.host(y));
    for (U i = 0; i < cap * width; i++)
        a[i] = (int(randbyte(i + 50000)) - 128) / 128.f;
    // Expert 0 has a one-row tail after a full tile. Expert 5 has just
    // three assignments, and expert 6 is a true singleton.
    for (U i = 0; i < count; i++) {
        index[i * routes + 0] = i < 17 ? 0 : 1 + (i + 1) % 3;
        index[i * routes + 1] = 1 + i % 3;
        index[i * routes + 2] = i == 31 ? 6 : (i < 3 ? 5 : 4);
    }
    double peak = 0;
    auto project = [&](U n, U channels, U mode, U cols = width) {
        const U nr = mode ? routes : 1;
        const U tiles = (channels + 31) / 32;
        const Arg p(cols, channels, n, f.type), e(mode ? routes : 0, mode == 2);
        for (U path = 0; path < (mode ? 3u : 2u); path++) {
            std::fill_n(b, output_size, std::numeric_limits<float>::quiet_NaN());
            if (!path) {
                gpu.launch("dotori_gemv", {(channels + 3) / 4, nr, n}, 128, {w, x, y, p, ids, e});
            } else if (path == 1) {
                gpu.launch("dotori_gemm", {tiles, (n + 31) / 32, nr}, 128, {w, x, y, p, ids, e});
            } else {
                gpu.launch("dotori_group_routes", {1}, 128, {w, x, y, p, ids, e, map});
                gpu.launch("dotori_gemm_routed", {tiles, cap}, 128, {w, x, y, p, ids, e, map});
            }
            gpu.finish();
            if (path == 2) {
                const std::vector<float> first(b, b + n * nr * channels);
                for (int repeat = 0; repeat < 3; repeat++) {
                    gpu.launch("dotori_group_routes", {1}, 128, {w, x, y, p, ids, e, map});
                    gpu.launch("dotori_gemm_routed", {tiles, cap}, 128, {w, x, y, p, ids, e, map});
                    gpu.finish();
                    if (!std::equal(first.begin(), first.end(), b))
                        throw std::runtime_error("routing changed precision across repeated runs");
                }
            }
            for (U i = n * nr * channels; i < output_size; ++i)
                if (!std::isnan(b[i])) throw std::runtime_error("projection wrote past output");
            for (U i = 0; i < n * nr; i++) {
                U expert = mode ? index[i] : 0;
                auto input = a + (mode == 2 ? i : i / nr) * cols;
                for (U r = 0; r < channels; r++) {
                    auto ref = weights + (expert * channels + r) * cols;
                    double sum = 0, norm = 0;
                    for (U k = 0; k < cols; k++) {
                        double term = double(ref[k]) * input[k];
                        sum += term;
                        norm += std::abs(term);
                    }
                    double actual = b[i * channels + r];
                    double err = std::abs(actual - sum) / std::max(1., norm);
                    peak = std::max(peak, err);
                    if (!(err < 0.0001)) {
                        std::cerr << "type " << f.type << " mode " << mode << " path " << path << " route "
                                  << i << " row " << r << " expected " << sum << " got " << actual << "\n";
                        throw std::runtime_error("projection mismatch");
                    }
                }
            }
        }
    };
    // An aligned tile exercises direct device loads and full singleton rows.
    // The larger shape also covers partial tiles in both dimensions.
    for (U mode = 0; mode <= 2; mode++) {
        project(32, 32, mode);
        project(count, rows, mode);
    }
    // Exercise full tiles at nonzero offsets beside one-row and one-token tails.
    project(dense_size, dense_size, 0);
    // Three Q8_0 blocks leave an unpaired panel even with a full output tile.
    if (f.type == 8) project(32, 32, 0, 96);
    if (dotori::decode_format(f.type)) {
        // Reinterpret the fixture as smaller experts. The 24-row case
        // leaves one SIMD group inactive in the eight-row kernel.
        for (U mode = 0; mode <= 2; ++mode) {
            const U nr = mode ? routes : 1;
            for (U n : {1u, 2u, 3u, 4u, 31u}) {
                if (!mode && (n == 1 || n > 4)) continue;
                const U d = n == 4 ? 24 : 32;
                const Arg p(width, d, n, f.type), e(mode ? routes : 0, mode == 2);
                gpu.launch("dotori_gemv", {d / 4, nr, n}, 128, {w, x, y, p, ids, e});
                gpu.finish();
                const std::vector<float> expected(b, b + n * d * nr);
                for (U r : {2u, 4u, 8u}) {
                    if ((r == 8) != (mode && n >= 2)) continue;
                    // Only the four-row kernel requires a larger nominal shape.
                    auto op = vector_projection(width, r == 4 ? 4096u : d, n, f.type, mode ? routes : 0);
                    const auto name = "dotori_decode" + std::to_string(r) + std::to_string(mode ? 1 : n);
                    if (op.kernel != name) throw std::runtime_error("expected " + name);
                    if (r == 4) op.groups.x = (d + 4 * r - 1) / (4 * r);
                    std::fill_n(b, expected.size() + 1, std::numeric_limits<float>::quiet_NaN());
                    gpu.launch(op.kernel, op.groups, 128, {w, x, y, p, ids, e});
                    gpu.finish();
                    if (!std::equal(expected.begin(), expected.end(), b))
                        throw std::runtime_error(name + " differs from GEMV");
                    if (!std::isnan(b[expected.size()])) throw std::runtime_error(name + " exceeded output");
                }
            }
        }
    }
    // Compare the same input in a full dense tile and its one-token remainder.
    // Multiples of 1/128 alone would conceal a change in activation precision.
    for (U i = 0; i < width; ++i)
        a[32 * width + i] = a[i] + 1.f / 4096;
    std::copy_n(a + 32 * width, width, a);
    gpu.launch("dotori_gemm", {1, 2}, 128, {w, x, y, Arg(width, 32u, 33u, f.type), ids, Arg(0u, 0u)});
    gpu.finish();
    if (!std::equal(b, b + 32, b + 32 * 32))
        throw std::runtime_error("full dense tile and remainder differ in precision");
    if (f.type == 16 || f.type == 18 || f.type == 21 || f.type == 22) {
        // The input rounds to 1 in half precision. The true singleton keeps
        // the extra bit, while the 17th row of expert 0 must still use half.
        constexpr U n = 32, d = 32;
        constexpr float value = 1.f + 1.f / 4096;
        std::fill_n(a, n * width, 0.f);
        for (U i = 0; i < n; ++i)
            a[i * width] = value;
        const Arg p(width, d, n, f.type), e(routes, 0);
        gpu.launch("dotori_group_routes", {1}, 128, {w, x, y, p, ids, e, map});
        gpu.launch("dotori_gemm_routed", {1, cap}, 128, {w, x, y, p, ids, e, map});
        gpu.finish();
        for (U i = 0; i < n * routes; ++i)
            for (U r = 0; r < d; ++r) {
                const float weight = weights[(index[i] * d + r) * width];
                if (b[i * d + r] != weight * (index[i] == 6 ? value : 1.f))
                    throw std::runtime_error("wrong precision for routed expert");
            }
    }
    std::cout << "GGUF type " << f.type << " OK, max normalized absolute error " << peak << "\n";
}

// Slices of at most 1024 tokens use the original dense tile order. Align each
// split to a tile so both launches take the same arithmetic path at the edges.
static void check_dense_bands(GPU& gpu, Format f, U k, U channels, U tokens, U padding = 0) {
    constexpr U band = 1024, guard = 32, poison = 0x7fc00001u;
    const U input = k * sizeof(float), output = channels * sizeof(float);
    auto w = gpu.allocate(k * channels / f.span * f.bytes), x = gpu.allocate(tokens * input);
    auto ref = gpu.allocate(tokens * output);
    auto storage = gpu.allocate(ref.bytes + 2 * guard * sizeof(U));
    auto y = storage.slice(guard * sizeof(U), ref.bytes);
    make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, k * channels);
    auto* a = static_cast<float*>(gpu.host(x));
    auto* b = static_cast<U*>(gpu.host(storage));
    for (U i = 0; i < tokens * k; ++i)
        a[i] = (int(randbyte(i + 713)) - 128) / 127.f;
    std::fill_n(b, tokens * channels + 2 * guard, poison);
    auto project = [&](Buffer dest, U start, U n, U extra = 0) {
        gpu.launch("dotori_gemm", {(channels + 31) / 32 + extra, (n + 31) / 32 + extra}, 128,
                   {w, x.slice(start * input, n * input), dest.slice(start * output, n * output),
                    Arg(k, channels, n, f.type), x, Arg(0, 0)});
    };
    for (U t = 0; t < tokens; t += band)
        project(ref, t, std::min(band, tokens - t));
    // A padded dispatch must still transpose only the live tiles.
    project(y, 0, tokens, padding);
    gpu.finish();
    for (U i = 0; i < guard; ++i)
        if (b[i] != poison || b[guard + tokens * channels + i] != poison)
            throw std::runtime_error("dense projection exceeded output");
    if (std::memcmp(gpu.host(ref), gpu.host(y), ref.bytes))
        throw std::runtime_error("dense projection differs from slices for type " + std::to_string(f.type) +
                                 " at " + std::to_string(tokens) + " tokens");
}

// Exercise a partial input panel, a partial token tile and a short workspace.
static void check_packed(GPU& gpu, Format f) {
    constexpr U k = 1536, channels = 192, n = 537;
    auto w = gpu.allocate(k * channels / f.span * f.bytes), x = gpu.allocate(n * k * 4);
    auto y = gpu.allocate(n * channels * 4), ref = gpu.allocate(y.bytes);
    auto work = gpu.allocate((channels + n) * k * 2);
    make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, k * channels);
    if (f.type == 12) {
        // Non-power-of-two scales exercise rounding on the weight side as well.
        auto* data = static_cast<unsigned char*>(gpu.host(w));
        for (U i = 0; i < k * channels / f.span; ++i) {
            data[i * f.bytes] = randbyte(i);
            data[i * f.bytes + 2] = randbyte(i + 1);
        }
    }
    auto* a = static_cast<float*>(gpu.host(x));
    for (U i = 0; i < n * k; ++i)
        a[i] = (int(randbyte(i + 21)) - 128) / 127.f;
    auto run = [&](Buffer b, U tokens) {
        return packed_projection(gpu, w, x, y, b, k, channels, tokens, f.type);
    };
    if (run(work.slice(0, work.bytes - 1), n)) throw std::runtime_error("packed workspace overrun");
    if (run(work, 511)) throw std::runtime_error("packed projection below threshold");
    const bool eligible = f.type == 8 || f.type == 12 || f.type == 16 || f.type == 18 || f.type == 21 ||
                          f.type == 22 || f.type == 23 || f.type == 39;
    for (U tokens : {512u, 513u, n}) {
        if (run(work, tokens) != eligible) throw std::runtime_error("wrong packed projection dispatch");
        if (!eligible) continue;
        gpu.launch("dotori_gemm", {channels / 32, (tokens + 31) / 32}, 128,
                   {w, x, ref, Arg(k, channels, tokens, f.type), x, Arg(0, 0)});
        gpu.finish();
        if (f.type == 12) {
            // Q4_K rounds both operands once. Check the error over all
            // channels, including cancellation near zero, against FP32.
            const auto* actual = static_cast<const float*>(gpu.host(y));
            const auto* expected = static_cast<const float*>(gpu.host(ref));
            double error = 0, signal = 0, max_error = 0, peak = 0;
            for (U i = 0; i < tokens * channels; ++i) {
                const double d = double(actual[i]) - expected[i];
                error += d * d;
                signal += double(expected[i]) * expected[i];
                max_error = std::max(max_error, std::abs(d));
                peak = std::max(peak, std::abs(double(expected[i])));
            }
            if (!(error < 1e-6 * signal && max_error < 1e-3 * peak))
                throw std::runtime_error("packed Q4_K exceeds 0.1% relative RMS or peak error");
            continue;
        }
        if (std::memcmp(gpu.host(y), gpu.host(ref), tokens * channels * sizeof(float)))
            throw std::runtime_error("packed projection changed type " + std::to_string(f.type));
    }
}

// Compare each single-token specialization with the original GEMV, including
// partially occupied threadgroups and dimensions used by the latent projections.
static void check_single(GPU& gpu, Format f) {
    constexpr U channels = 10;
    for (U k : {768u, 1536u, 3072u, 4096u, 12288u}) {
        auto op = vector_projection(k, channels, 1, f.type, 0);
        bool packed = decode_format(f.type) && (k == 1536 || k == 3072 || k == 4096);
        bool active = packed || (f.type == 8 && k != 1536) || (k == 3072 && (f.type == 0 || f.type == 30));
        if (!active) continue;
        if (std::string_view(op.kernel) == "dotori_gemv") throw std::runtime_error("missing specialization");
        auto w = gpu.allocate(k * channels / f.span * f.bytes);
        make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, k * channels);
        auto x = gpu.allocate(k * 4), ref = gpu.allocate(channels * 4), y = gpu.allocate((channels + 1) * 4);
        auto* a = static_cast<float*>(gpu.host(x));
        auto* b = static_cast<float*>(gpu.host(y));
        for (U i = 0; i < k; ++i)
            a[i] = (int(randbyte(i)) - 128) / 127.f;
        std::fill_n(b, channels + 1, std::numeric_limits<float>::quiet_NaN());
        Arg p(k, channels, 1, f.type), e(0, 0);
        gpu.launch("dotori_gemv", {(channels + 3) / 4}, 128, {w, x, ref, p, x, e});
        gpu.launch(op.kernel, op.groups, 128, {w, x, y, p, x, e});
        gpu.finish();
        if (std::memcmp(gpu.host(ref), b, ref.bytes) || !std::isnan(b[channels]))
            throw std::runtime_error(std::string(op.kernel) + " differs from GEMV or exceeded output");
    }
}

// Compare a speculative verification block with four independent decode
// dispatches. Inputs in steps of 1/127 expose changes in reduction order.
static void check_verify(GPU& gpu, Format f, U k, U channels) {
    constexpr U n = 4;
    auto one = vector_projection(k, channels, 1, f.type, 0);
    auto all = vector_projection(k, channels, n, f.type, 0);
    if (std::string_view(all.kernel) != (channels >= 4096 ? "dotori_decode44" : "dotori_decode24"))
        throw std::runtime_error("missing four-token verification specialization");
    const U input = k * sizeof(float), output = channels * sizeof(float);
    auto w = gpu.allocate(k * channels / f.span * f.bytes);
    auto x = gpu.allocate(n * input), ref = gpu.allocate(n * output), y = gpu.allocate(n * output + 4);
    make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, k * channels);
    auto* a = static_cast<float*>(gpu.host(x));
    auto* b = static_cast<float*>(gpu.host(y));
    for (U i = 0; i < k * n; ++i)
        a[i] = (int(randbyte(i)) - 128) / 127.f;
    std::fill_n(b, channels * n + 1, std::numeric_limits<float>::quiet_NaN());
    for (U i = 0; i < n; ++i)
        gpu.launch(one.kernel, one.groups, 128,
                   {w, x.slice(i * input, input), ref.slice(i * output, output), Arg(k, channels, 1, f.type),
                    x, Arg(0, 0)});
    gpu.launch(all.kernel, all.groups, 128, {w, x, y, Arg(k, channels, n, f.type), x, Arg(0, 0)});
    gpu.finish();
    if (std::memcmp(gpu.host(ref), b, ref.bytes) || !std::isnan(b[channels * n]))
        throw std::runtime_error(std::string(all.kernel) +
                                 " differs from single-token decode or exceeded output");
}

static void check_draft_vocab(GPU& gpu) {
    constexpr U k = 3072, vocab = 512, prefix = 64, group = 16;
    constexpr U candidates = prefix + (vocab - prefix) / group;
    constexpr Format q8 = formats[2];
    static_assert(q8.type == 8 && vocab % 256 == 0 && candidates % 4 == 0);
    auto w = gpu.allocate(vocab * k / q8.span * q8.bytes), x = gpu.allocate(k * sizeof(float));
    auto logits = gpu.allocate(2 * vocab * sizeof(float)), ref = gpu.allocate(vocab * sizeof(float));
    auto ranks = gpu.allocate((2 * vocab + 1) * sizeof(float)),
         out = gpu.allocate((vocab + 1) * sizeof(float));
    make_fixture(static_cast<unsigned char*>(gpu.host(w)), q8, vocab * k);
    auto* a = static_cast<float*>(gpu.host(x));
    auto* scores = static_cast<float*>(gpu.host(logits));
    auto* actual = static_cast<float*>(gpu.host(ranks));
    auto* y = static_cast<float*>(gpu.host(out));
    const auto* full = static_cast<const float*>(gpu.host(ref));
    for (U i = 0; i < k; ++i)
        a[i] = (int(randbyte(i)) - 128) / 127.f;
    gpu.launch("dotori_q8_3072", {vocab / 4}, 128, {w, x, ref, Arg(k, vocab, 1, q8.type)});

    // Rejection must not commit the score of the next row. Exercise both
    // rollback and acceptance, then reset an occupied slot at prefill.
    constexpr float poison = std::numeric_limits<float>::quiet_NaN();
    std::fill_n(scores + vocab, vocab, 1000.f);
    std::fill_n(actual, vocab, 100.f);
    actual[2 * vocab] = poison;
    std::array<float, vocab> expected{};
    for (U step = 0; step < 4; ++step) {
        const U committed = step == 3 ? 0 : step;
        std::fill_n(scores, vocab, -8.f);
        for (U i = prefix; i < vocab; i += group) {
            // Include ties at nonzero indices and a winner at the very last token.
            if (step == 0)
                scores[i + 3] = scores[i + group - 1] = -2.f;
            else if (step == 1)
                scores[i + group - 1] = (i / group) % 2 ? -2.25f : -3.f;
        }
        for (U i = 0; i < vocab; ++i) {
            if (committed == 2) expected[i] = 1000.f;
            expected[i] = !committed ? scores[i] : std::max(scores[i], expected[i] - .5f);
        }
        std::fill_n(y, vocab + 1, poison);
        gpu.launch("draft_ranks", {vocab / 256}, 256, {logits, ranks, Arg(2, committed, vocab, 0)});
        gpu.launch("draft_vocab", {candidates / 4}, 128, {w, x, out, ranks, Arg(prefix, group)});
        gpu.finish();
        if (std::memcmp(actual, expected.data(), ref.bytes) || !std::isnan(actual[2 * vocab]) ||
            !std::isnan(y[vocab]))
            throw std::runtime_error("incorrect draft ranks or buffer overrun");
        std::array<float, vocab> selected;
        selected.fill(-std::numeric_limits<float>::infinity());
        std::copy_n(full, prefix, selected.begin());
        for (U i = prefix; i < vocab; i += group) {
            auto first = expected.begin() + i;
            auto best = std::max_element(first, first + group) - expected.begin();
            selected[best] = full[best];
        }
        if (std::memcmp(y, selected.data(), ref.bytes))
            throw std::runtime_error("draft shortlist differs from masked Q8 projection");
    }
}

static void check_mixer(GPU& gpu) {
    constexpr U k = 3072, tokens = 4, input = k * sizeof(float);
    auto x = gpu.allocate(tokens * input), shortcut = gpu.allocate(tokens * input);
    for (U i = 0; i < k * tokens; ++i) {
        static_cast<float*>(gpu.host(x))[i] = (int(randbyte(i)) - 128) / 127.f;
        static_cast<float*>(gpu.host(shortcut))[i] = (int(randbyte(i + k * tokens)) - 128) / 128.f;
    }
    static_cast<float*>(gpu.host(shortcut))[0] = -0.f;
    auto packed = exact_bf16(gpu, shortcut);
    if (!packed.bytes || exact_bf16(gpu, x).bytes ||
        exact_bf16(gpu, shortcut.slice(2, shortcut.bytes - 4)).bytes)
        throw std::runtime_error("incorrect BF16 eligibility");
    for (U i = 0; i < k * tokens; ++i)
        if (U(static_cast<uint16_t*>(gpu.host(packed))[i]) << 16 !=
            std::bit_cast<U>(static_cast<float*>(gpu.host(shortcut))[i]))
            throw std::runtime_error("BF16 packing changed a weight");

    // Full recurrent group, attention with and without index keys, and no router.
    for (U mask : {0xffu, 0xcfu, 0xc7u, 0x3fu}) {
        std::array<MixerProjection, 8> jobs{};
        Buffer ref[8];
        for (U i = 0; i < jobs.size(); ++i) {
            if (!(mask & (1u << i))) continue;
            // Compare an exactly representable BF16 router to the original FP32 weights.
            bool pack = mask == 0xff && i == 6;
            Format f = pack ? formats[0] : formats[(i + mask) % std::size(formats)];
            const U n = (i + 1) * 8;
            auto w = gpu.allocate(n * k / f.span * f.bytes);
            make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, n * k);
            ref[i] = gpu.allocate(n * tokens * sizeof(float));
            auto y = gpu.allocate(ref[i].bytes + sizeof(float));
            jobs[i] = {pack ? exact_bf16(gpu, w) : w, y, n, pack ? 30u : f.type};
            gpu.launch("dotori_gemv", {n / 4, 1, tokens}, 128,
                       {w, i < 6 ? x : shortcut, ref[i], Arg(k, n, tokens, f.type), x, Arg(0, 0)});
        }
        // Compare independent single-token dispatches and every verification
        // width bit for bit against the same GEMV reference.
        for (U n = 1; n <= tokens; ++n) {
            for (auto& job : jobs)
                if (job.rows)
                    std::fill_n(static_cast<float*>(gpu.host(job.output)), job.rows * tokens + 1,
                                std::numeric_limits<float>::quiet_NaN());
            if (n == 1) {
                for (U t = 0; t < tokens; ++t) {
                    auto one = jobs;
                    for (auto& job : one) {
                        if (!job.rows) continue;
                        const auto bytes = job.rows * sizeof(float);
                        job.output = job.output.slice(t * bytes, bytes);
                    }
                    mixer_projections(gpu, x.slice(t * input, input), shortcut.slice(t * input, input), one);
                }
            } else {
                mixer_projections(gpu, x, shortcut, jobs, n);
            }
            gpu.finish();
            for (U i = 0; i < jobs.size(); ++i) {
                if (!jobs[i].rows) continue;
                const auto values = (n == 1 ? tokens : n) * jobs[i].rows;
                auto* b = static_cast<float*>(gpu.host(jobs[i].output));
                if (std::memcmp(gpu.host(ref[i]), b, values * sizeof(float)) || !std::isnan(b[values]))
                    throw std::runtime_error("mixer projection differs from GEMV or exceeded output");
            }
        }
    }
}

// Use the actual projection shapes and ten routes, but just two weight banks.
// One-hot inputs make the comparison with the vector projection exact.
static void check_expert_shape(GPU& gpu, Format f, bool down) {
    constexpr U top = 10, tokens = 3, assignments = top * tokens;
    const U k = down ? 4096 : 768, channels = down ? 768 : 4096;
    const U samples = 2 * channels * k, outputs = assignments * channels;
    const U inputs = down ? assignments : tokens;
    auto w = gpu.allocate(samples / f.span * f.bytes), x = gpu.allocate(inputs * k * sizeof(float));
    auto y = gpu.allocate(outputs * sizeof(float)), ids = gpu.allocate(assignments * sizeof(U));
    auto map = gpu.allocate((1 + 18 * assignments) * sizeof(U));
    make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, samples);
    auto* a = static_cast<float*>(gpu.host(x));
    auto* b = static_cast<float*>(gpu.host(y));
    auto* index = static_cast<U*>(gpu.host(ids));
    std::fill_n(a, inputs * k, 0.f);
    for (U i = 0; i < inputs; ++i)
        a[i * k + i * (k - 1) / (inputs - 1)] = 1.f;
    std::fill_n(index, assignments, 0u);
    index[0] = 1; // One singleton and two tiles for the other expert.
    const Arg p(k, channels, tokens, f.type), e(top, down);
    gpu.launch("dotori_gemv", {channels / 4, top, tokens}, 128, {w, x, y, p, ids, e});
    gpu.finish();
    const std::vector<float> expected(b, b + outputs);
    std::fill_n(b, outputs, std::numeric_limits<float>::quiet_NaN());
    gpu.launch("dotori_group_routes", {1}, 128, {w, x, y, p, ids, e, map});
    gpu.launch("dotori_gemm_routed", {channels / 32, assignments}, 128, {w, x, y, p, ids, e, map});
    gpu.finish();
    if (!std::equal(expected.begin(), expected.end(), b))
        throw std::runtime_error("specialized expert projection differs from GEMV");
}

// Compare both expert projections together. One true singleton keeps its
// FP32 input. A one-row remainder, full tile and partial tile use FP16.
static void check_expert_pair(GPU& gpu, Format up, Format down, std::array<U, 4> counts) {
    constexpr U top = 10;
    const U assignments = std::accumulate(counts.begin(), counts.end(), 0u);
    const U tokens = assignments / top;
    if (assignments % top || std::gcd(assignments, 13u) != 1)
        throw std::logic_error("invalid expert fixture");
    auto tiles = [&](U size) {
        U total = 0;
        for (U count : counts) total += (count + size - 1) / size;
        return total;
    };
    const U cap = tiles(32), reference = tiles(16);
    constexpr U dim = 768, hidden = 4096, samples = 4 * dim * hidden;
    auto weights = [&](Format f) {
        auto w = gpu.allocate(samples / f.span * f.bytes);
        make_fixture(static_cast<unsigned char*>(gpu.host(w)), f, samples);
        return w;
    };
    auto w1 = weights(up), w2 = weights(down);
    auto x = gpu.allocate(tokens * dim * sizeof(float)), ids = gpu.allocate(assignments * sizeof(U));
    auto h = gpu.allocate(assignments * hidden * sizeof(float));
    auto y = gpu.allocate(assignments * dim * sizeof(float));
    auto map = gpu.allocate((1 + std::max(34 * cap, 18 * reference)) * sizeof(U));
    auto inputs = static_cast<float*>(gpu.host(x));
    auto experts = static_cast<U*>(gpu.host(ids));
    for (U i = 0; i < tokens * dim; ++i)
        inputs[i] = (int(randbyte(i)) - 128) / 503.f;
    U position = 0;
    for (U expert = 0; expert < counts.size(); ++expert)
        for (U i = 0; i < counts[expert]; ++i)
            experts[(position++ * 13) % assignments] = expert;
    const Arg p(dim, hidden, tokens, up.type), q(hidden, dim, tokens, down.type);
    const Arg a(top, 0u), b(top, 1u);
    gpu.launch("dotori_group_routes", {1}, 128, {w1, x, h, p, ids, a, map});
    gpu.launch("dotori_gemm_routed", {hidden / 32, reference}, 128, {w1, x, h, p, ids, a, map});
    gpu.launch("sqrelu", {assignments * hidden / 256}, 256, {h});
    gpu.launch("dotori_gemm_routed", {dim / 32, reference}, 128, {w2, h, y, q, ids, b, map});
    gpu.finish();
    auto output = static_cast<float*>(gpu.host(y));
    const std::vector<float> expected(output, output + assignments * dim);
    std::memset(gpu.host(h), 0xff, h.bytes);
    std::memset(output, 0xff, y.bytes);
    gpu.launch("dotori_group_routes32", {1}, 128, {w1, x, h, p, ids, a, map});
    gpu.launch("dotori_expert_pair", {hidden / 64, cap}, 128, {w1, x, h, p, ids, a, map});
    gpu.launch("dotori_expert_pair", {dim / 64, cap}, 128, {w2, h, y, q, ids, b, map});
    gpu.finish();
    if (std::memcmp(output, expected.data(), y.bytes))
        throw std::runtime_error("paired routed projections changed the result");
    if (!register_experts(gpu, map)) {
        std::cout << "Register layout unavailable, using staged expert projections\n";
        return;
    }
    std::memset(gpu.host(h), 0xff, h.bytes);
    std::memset(output, 0xff, y.bytes);
    gpu.launch("dotori_group_compact", {1}, 128, {w1, x, h, p, ids, a, map});
    // Like the host, overdispatch both projections. Inactive groups must
    // return before remapping the last partial band or reading its records.
    const U limit = std::min(assignments, 512 + (assignments + 31) / 32);
    gpu.launch("dotori_register_up", {hidden / 64, limit}, 128, {w1, x, h, p, ids, a, map});
    gpu.launch("dotori_register_down", {dim / 64, limit}, 128, {w2, h, y, q, ids, b, map});
    gpu.finish();
    if (std::memcmp(output, expected.data(), y.bytes))
        throw std::runtime_error("register routed projections changed the result");

    // Two unpaired tiles would also give the right answer. Check that the
    // grouping pass actually combines them and skips the second record.
    const auto* records = static_cast<const U*>(gpu.host(map));
    if (records[0] != cap) throw std::runtime_error("wrong compact routing map size");
    std::array<U, 4> pairs{};
    for (U i = 0; i < cap; ++i) {
        const auto* tile = records + 1 + 34 * i;
        if (tile[1] <= 32) continue;
        if (i + 1 == cap || (tile[0] & 511) != (tile[34] & 511) || tile[35])
            throw std::runtime_error("invalid paired routing records");
        ++pairs.at(tile[0] & 511);
    }
    for (U i = 0; i < counts.size(); ++i)
        if (pairs[i] != counts[i] / 64 + (counts[i] % 64 > 48))
            throw std::runtime_error("wrong number of paired routing records");
}

// Exercise all 512 expert indices, a partial K tile, a four-row projection,
// both sides of the 16-vector tile boundary, and an overprovisioned grid.
static void check_routing(GPU& gpu) {
    constexpr U k = 24, r = 4, n = 512, top = 10, limit = 49152;
    constexpr U words = 1 + 18 * (n + (limit * top + 15) / 16);
    auto w = gpu.allocate(n * r * k * 4), x = gpu.allocate(limit * k * 4),
         y = gpu.allocate(limit * top * r * 4);
    auto ids = gpu.allocate(limit * top * 4), map = gpu.allocate((words + 1) * 4);
    auto weights = static_cast<float*>(gpu.host(w));
    auto inputs = static_cast<float*>(gpu.host(x));
    auto outputs = static_cast<float*>(gpu.host(y));
    auto routes_in = static_cast<U*>(gpu.host(ids));
    auto scratch = static_cast<U*>(gpu.host(map));
    for (U i = 0; i < n * r * k; i++)
        weights[i] = (int(randbyte(i)) - 128) / 256.f;
    for (U i = 0; i < limit * k; i++)
        inputs[i] = (int(randbyte(i + 713)) - 128) / 256.f;
    for (U i = 0; i < limit * top; i++)
        routes_in[i] = (i + 511) % n;
    for (U tokens : {1u, 2u, 32u, 64u, 128u, 256u, 512u, 832u, 8192u, limit}) {
        const U cap = std::min(tokens * top, n + (tokens * top + 15) / 16);
        const Arg p(k, r, tokens, 0u), e(top, 0u);
        std::fill(scratch, scratch + words + 1, 0xfeedfaceu);
        std::fill(outputs, outputs + limit * top * r, std::numeric_limits<float>::quiet_NaN());
        gpu.launch("dotori_group_routes", {1}, 128, {w, x, y, p, ids, e, map});
        gpu.launch("dotori_gemm_routed", {1, cap}, 128, {w, x, y, p, ids, e, map});
        gpu.finish();
        // Round-robin assignments fill a tile per expert every 16 rounds.
        const U tiles = n * (tokens * top / (16 * n)) + std::min(tokens * top % (16 * n), n);
        if (scratch[0] != tiles || scratch[1 + 18 * cap] != 0xfeedfaceu)
            throw std::runtime_error("routing map exceeded its capacity or lost a tile");
        for (U i = 0; i < tokens * top; i++)
            for (U j = 0; j < r; j++) {
                const float* v = weights + (routes_in[i] * r + j) * k;
                const float* u = inputs + (i / top) * k;
                const float want = std::inner_product(v, v + k, u, 0.f);
                if (outputs[i * r + j] != want) throw std::runtime_error("sparse expert output mismatch");
            }
    }
    std::cout << "Grouped routing and partial tiles OK\n";
}

int main(int argc, char** argv) try {
    GPU gpu(shaders(argc > 1 ? argv[1] : "kernels"));
    std::cout << gpu.name() << "\n";
    check_expert_pair(gpu, formats[6], formats[5], {1, 33, 32, 14});
    check_expert_pair(gpu, formats[7], formats[4], {2, 16, 17, 45});
    // Exercise both sides of record pairing, a full band and a partial band.
    check_expert_pair(gpu, formats[5], formats[7], {48, 49, 64, 79});
    check_expert_pair(gpu, formats[4], formats[6], {1, 62, 128, 129});
    check_expert_pair(gpu, formats[6], formats[5], {65, 47, 63, 65});
    check_expert_pair(gpu, formats[6], formats[5], {129, 47, 113, 991}); // 128 tokens
    for (auto f : formats) {
        check(gpu, f);
        check_packed(gpu, f);
        if (f.type == 21) {
            check_dense_bands(gpu, f, 256, 1057, 1025, 1); // 34 output tiles and a single-token tail.
            check_dense_bands(gpu, f, 256, 65, 2115);      // Three token tiles in the last band.
        }
        if (f.type == 30) {
            check_dense_bands(gpu, f, 64, 67, 1087);
            check_dense_bands(gpu, f, 32, 65, 49152);
        }
        if (f.type == 8) check_dense_bands(gpu, f, 96, 96, 8192);
        check_single(gpu, f);
        check_verify(gpu, f, 3072, 24);
        // Use a narrower fixture for large outputs, including the Q4_K vocabulary grid.
        check_verify(gpu, f, 256, f.type == 12 ? 262144 : 4096);
        if (f.type == 16 || f.type == 18 || f.type == 21 || f.type == 22) {
            check_expert_shape(gpu, f, false);
            check_expert_shape(gpu, f, true);
        }
    }
    check_draft_vocab(gpu);
    check_mixer(gpu);
    check_routing(gpu);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
