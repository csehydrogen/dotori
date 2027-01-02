// Scalar references for the fixed NemoChonk Nano graph. No GGUF file needed.
#include "../src/kv_pool.hpp"
#include "../src/shaders.hpp"
#include "../src/verification.hpp"
#include "dotori/gpu.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace dotori;
using U = std::uint32_t;

namespace {
constexpr U rows = 3;
std::mt19937 rng(1205);
float sample() {
    return (int(rng() % 65537) - 32768) / 32768.f;
}

template <typename T = float> struct Array {
    Buffer buf;
    T* data;
    U size;

    Array(GPU& gpu, U n) : buf(gpu.allocate(n * sizeof(T))), data(static_cast<T*>(gpu.host(buf))), size(n) {
        if constexpr (std::is_same_v<float, T>)
            std::generate_n(data, n, sample);
        else
            std::fill_n(data, n, std::numeric_limits<T>::max());
    }
    T& operator[](U i) const { return data[i]; }
    operator Arg() const { return buf; }
    Arg row(U t, U count = rows, U length = 1) const {
        const auto stride = buf.bytes / count;
        return buf.slice(t * stride, length * stride);
    }
};

double worst = 0;
void check(const char* name, U i, double got, double want, double tolerance = 2e-5) {
    const double err = std::abs(got - want) / std::max(1., std::abs(want));
    if (!(err <= tolerance)) {
        std::cerr << name << "[" << i << "] got " << got << ", expected " << want << "\n";
        throw std::runtime_error("Metal output differs from scalar reference");
    }
    worst = std::max(worst, err);
}

double sigmoid(double x) {
    return 1. / (1. + std::exp(-x));
}

void residual(GPU& g) {
    constexpr U d = 3072, n = rows * d;
    Array x(g, n), s(g, 3 * n), w(g, 3), mix(g, 9), update(g, n), gamma(g, d), out(g, n);
    g.launch("hc_init", {n / 256}, 256, {x, s});
    g.finish();
    for (U i = 0; i < 3 * n; ++i)
        check("hc_init", i, s[i], x[i / 3], 0);

    // Use distinct channels so a transposed or in-place mixing error is visible.
    std::generate_n(s.data, s.size, sample);
    std::vector<float> before(s.data, s.data + s.size);
    g.launch("hc_write", {n / 256}, 256, {s, mix, w, update});
    g.launch("hc_read", {rows}, 256, {s, w, gamma, out});
    g.finish();
    for (U t = 0; t < rows; ++t) {
        double sum = 0;
        std::vector<double> ref(d);
        for (U j = 0; j < d; ++j) {
            U i = t * d + j;
            for (U c = 0; c < 3; ++c) {
                double y = double(w[c]) * update[i];
                for (U k = 0; k < 3; ++k)
                    y += double(before[3 * i + k]) * mix[3 * c + k];
                check("hc_write", 3 * i + c, s[3 * i + c], y);
                ref[j] += w[c] * y;
            }
            sum += ref[j] * ref[j];
        }
        for (U j = 0; j < d; ++j)
            check("hc_read", t * d + j, out[t * d + j], ref[j] * gamma[j] / std::sqrt(sum / d + 1e-5));
    }
    Array other(g, 3), scale(g, d), aux(g, n), stream(g, 3 * n), result(g, n), second(g, n);
    g.launch("hc_read", {rows}, 256, {s, other, scale, aux});
    g.finish();
    for (U dual : {0u, 1u}) {
        std::copy(before.begin(), before.end(), stream.data);
        std::fill_n(second.data, second.size, -1.f);
        g.launch("hc_transition", {rows}, 256,
                 {stream, mix, w, update, w, gamma, result, other, scale, second, dual});
        g.finish();
        for (U i = 0; i < stream.size; ++i)
            check("hc_transition.state", i, stream[i], s[i], 0);
        for (U i = 0; i < n; ++i) {
            check("hc_transition.normalized", i, result[i], out[i], 0);
            check("hc_transition.shortcut", i, second[i], dual ? aux[i] : -1.f, 0);
        }
    }
    Array concat(g, 2 * n);
    g.launch("concat_pair", {n / 256}, 256, {x, update, concat});
    g.launch("sum_rows2", {n / 256}, 256, {x, update, out});
    g.launch("sqrelu", {n / 256}, 256, {out});
    g.finish();
    for (U i = 0; i < n; ++i) {
        U p = (i / d) * 2 * d + i % d;
        check("concat_pair", p, concat[p], x[i], 0);
        check("concat_pair", p + d, concat[p + d], update[i], 0);
        double a = 16 * std::tanh(std::max(0., double(x[i]) + update[i]) / 16);
        check("sum + sqrelu", i, out[i], a * a);
    }
}

void norm(GPU& g) {
    for (U d : {128u, 3072u})
        for (U center : {0u, 1u}) {
            Array x(g, rows * d), w(g, d), bias(g, d), y(g, rows * d);
            std::fill_n(x.data, d, 0.f);
            g.launch("norm_rows", {rows}, 256, {x, w, bias, y, Arg(d, center)});
            g.finish();
            for (U t = 0; t < rows; ++t) {
                auto p = x.data + t * d;
                double mean = center ? std::accumulate(p, p + d, 0.) / d : 0.;
                double ss = 0;
                for (U k = 0; k < d; ++k)
                    ss += (p[k] - mean) * (p[k] - mean);
                double rms = std::sqrt(ss / d + (center ? 1e-6 : 1e-5));
                for (U k = 0; k < d; ++k)
                    check("norm_rows", t * d + k, y[t * d + k],
                          (p[k] - mean) * w[k] / rms + (center ? bias[k] : 0));
            }
        }
}

void moe(GPU& g) {
    Array logits(g, rows * 512), bias(g, 512), weights(g, rows * 10), x(g, rows * 10 * 768),
        out(g, rows * 768);
    Array<U> ids(g, rows * 10);
    // The two lane-local candidates can both win. For the first row all
    // uncorrected scores tie, so selecting with bias and weighting without it matter.
    std::fill_n(logits.data, 512, 0.f);
    // Exercise the denominator floor with ten tiny but nonzero scores.
    std::fill_n(logits.data + 512, 512, -15.f);
    bias[17] = bias[273] = 2;
    g.launch("route10", {rows}, 256, {logits, bias, ids, weights});
    g.launch("merge10", {rows * 3}, 256, {x, weights, out});
    g.finish();
    for (U t = 0; t < rows; ++t) {
        std::vector<U> rank(512);
        std::iota(rank.begin(), rank.end(), 0u);
        auto score = [&](U j) { return sigmoid(logits[t * 512 + j]); };
        std::stable_sort(rank.begin(), rank.end(),
                         [&](U a, U b) { return score(a) + bias[a] > score(b) + bias[b]; });
        double sum = 0;
        for (U j = 0; j < 10; ++j) {
            check("route10.id", t * 10 + j, ids[t * 10 + j], rank[j], 0);
            sum += score(rank[j]);
        }
        double scale[10];
        for (U j = 0; j < 10; ++j) {
            scale[j] = 3.16 * score(rank[j]) / std::max(sum, 0x1p-14);
            check("route10.weight", t * 10 + j, weights[t * 10 + j], scale[j]);
        }
        for (U k = 0; k < 768; ++k) {
            double ref = 0;
            for (U j = 0; j < 10; ++j)
                ref += x[(t * 10 + j) * 768 + k] * scale[j];
            check("merge10", t * 768 + k, out[t * 768 + k], ref);
        }
    }
}

constexpr U width = 16896, heads = 24, channels = heads * 64, state_size = channels * 128;

void conv(GPU& g, U n) {
    constexpr U history = 3 * width;
    Array q(g, n * 3072), k(g, n * 9216), v(g, n * 4608), filter(g, 4 * width);
    Array state(g, history), step(g, history), outputs(g, n * width), split(g, n * width);
    Array<> saved[] = {{g, history}, {g, history}, {g, history}};
    for (U t = n - 1; t < 3; ++t)
        std::fill_n(saved[t].data, history, -123.f);
    g.launch("causal_conv", {width / 256}, 256,
             {q, k, v, filter, state, outputs, Arg(n, 0, 1, n), saved[0], saved[1], saved[2]});
    for (U t = 0; t < n; ++t) {
        g.launch("causal_conv", {width / 256}, 256,
                 {q.row(t, n), k.row(t, n), v.row(t, n), filter, step, split.row(t, n), Arg(1, t, 0, 1),
                  saved[0], saved[1], saved[2]});
    }
    g.finish();
    for (U i = 0; i < width; ++i) {
        double hist[4] = {};
        for (U t = 0; t < n; ++t) {
            hist[3] = i < 3072    ? q[t * 3072 + i]
                      : i < 12288 ? k[t * 9216 + i - 3072]
                                  : v[t * 4608 + i - 12288];
            double a = std::inner_product(hist, hist + 4, filter.data + 4 * i, 0.);
            U p = t * width + i;
            check("causal_conv", p, outputs[p], a * sigmoid(a));
            check("causal_conv.step", p, split[p], outputs[p]);
            for (U j = 0; j < 3; ++j) {
                hist[j] = hist[j + 1];
                if (t + 1 < n) check("conv.saved", i * 3 + j, saved[t][i * 3 + j], hist[j], 0);
            }
        }
        for (U j = 0; j < 3; ++j) {
            check("conv.state", i * 3 + j, state[i * 3 + j], hist[j], 0);
            check("conv.step.state", i * 3 + j, step[i * 3 + j], hist[j], 0);
        }
    }
    // Replay the suffix from every possible rollback point without taking
    // any further checkpoints.
    for (U t = 1; t < n; ++t) {
        std::swap(step, saved[t - 1]);
        g.launch("causal_conv", {width / 256}, 256,
                 {q.row(t, n, n - t), k.row(t, n, n - t), v.row(t, n, n - t), filter, step,
                  split.row(t, n, n - t), Arg(n - t, t, 0, n), saved[0], saved[1], saved[2]});
    }
    g.finish();
    for (U i = 0; i < history; ++i) {
        check("conv.replay", i, step[i], state[i], 0);
        for (U t = 0; t < 3; ++t)
            check("conv.rollback", i, saved[t][i], t + 1 < n ? state[i] : -123.f, 0);
    }
    // Include a low-norm query where the stabilizer changes the scale.
    for (U j = 0; j < 128; ++j)
        outputs[j] = split[j] = 1.e-4f;
    // Only the Q and K heads get normalized. V must not be touched.
    Array alpha(g, n * heads), beta(g, n * 3 * heads), a(g, heads), dt(g, heads);
    g.launch("head_l2", {n * 96 * 32 / 256}, 256, {outputs, alpha, beta, a, dt});
    g.finish();
    for (U t = 0; t < n; ++t)
        for (U h = 0; h < width / 128; ++h) {
            U p = t * width + h * 128;
            double ss = 0;
            for (U j = 0; j < 128; ++j)
                ss += double(split[p + j]) * split[p + j];
            double length = h < 96 ? std::sqrt(ss + 1e-6) : 1.;
            for (U j = 0; j < 128; ++j)
                check("head_l2", p + j, outputs[p + j], split[p + j] / length);
        }
}

void tiled_conv(GPU& g) {
    // The last tile has just one row, so its output and final history both
    // need projected inputs from the preceding tile.
    constexpr U tile = 128, n = 2 * tile + 1;
    Array q(g, n * 3072), k(g, n * 9216), v(g, n * 4608), filter(g, 4 * width);
    Array state(g, 3 * width), reference(g, 3 * width), out(g, n * width), serial(g, n * width);
    std::copy_n(state.data, state.size, reference.data);
    for (U pos : {0u, n}) {
        g.launch("causal_conv", {width / 256, 3}, 256,
                 {q, k, v, filter, state, out, Arg(n, pos, 0, tile), state, state, state});
        g.launch("causal_conv", {width / 256}, 256,
                 {q, k, v, filter, reference, serial, Arg(n, pos, 0, n), reference, reference, reference});
        g.finish();
        for (U i = 0; i < out.size; ++i)
            check("causal_conv.tiled", i, out[i], serial[i], 0);
        for (U i = 0; i < state.size; ++i)
            check("causal_conv.tiled.state", i, state[i], reference[i], 0);
    }
}

void delta_blocks(GPU& g) {
    // Two full scans, one block, then a partial block on the serial path.
    constexpr U full = 264, n = full + 7;
    Array f(g, n * width), decay(g, n * heads), beta(g, n * 3 * heads), a(g, heads), dt(g, heads);
    Array gate(g, n * channels), out(g, n * channels), ref(g, n * channels);
    Array state(g, state_size), serial(g, state_size), scratch(g, full * 2328);
    for (U h = 0; h < heads; ++h)
        a[h] = -std::abs(a[h]);
    a[0] = 0.f;
    a[1] = -1.e-6f;
    a[2] = -1.f;
    for (U t = 0; t < n; ++t) {
        // A hard reset inside some blocks and three coincident keys in
        // another head stress both the decay factors and the update order.
        decay[t * heads + 2] = t % 13 == 5 ? 200.f : -200.f;
        auto key = f.data + t * width + 3072;
        std::copy_n(key, 128, key + 3072);
        std::copy_n(key, 128, key + 6144);
    }
    std::fill_n(state.data, state_size, std::numeric_limits<float>::quiet_NaN());
    g.launch("head_l2", {n * 96 * 32 / 256}, 256, {f, decay, beta, a, dt});
    constexpr Grid grid{state_size / (4 * 256)};
    for (U pos : {0u, n}) {
        g.launch("delta_product", grid, 256,
                 {f, decay, beta, serial, gate, ref, Arg(n, pos, 0, 0), serial, serial, serial});
        auto run = [&](U begin, U end, U solves) {
            U scans = begin == end ? 0 : 8;
            g.launch("delta_block", {scans + solves, heads}, 128,
                     {f, decay, beta, scratch, state, gate, out, Arg(begin, end, pos + begin, scans)});
        };
        run(0, 0, 16);
        run(0, 128, 16);
        run(128, 256, 1);
        run(256, full, 0);
        g.launch("delta_product", grid, 256,
                 {f.row(full, n, 7), decay.row(full, n, 7), beta.row(full, n, 7), state, gate.row(full, n, 7),
                  out.row(full, n, 7), Arg(7, pos + full, 0, 0), state, state, state});
        g.finish();
        for (U i = 0; i < out.size; ++i)
            check("delta_block.out", i, out[i], ref[i]);
        for (U i = 0; i < state_size; ++i)
            check("delta_block.state", i, state[i], serial[i]);
    }
}

void delta(GPU& g, U n) {
    Array f(g, n * width), alpha(g, n * heads), beta(g, n * 3 * heads), a(g, heads), dt(g, heads);
    Array gate(g, n * channels), state(g, state_size), step(g, state_size);
    Array<> saved[] = {{g, state_size}, {g, state_size}, {g, state_size}};
    Array out(g, n * channels), split(g, n * channels);
    for (U h = 0; h < heads; ++h)
        a[h] = -std::abs(a[h]);
    alpha[0] = 100.f;
    alpha[1] = -100.f;
    std::vector<float> raw_alpha(alpha.data, alpha.data + alpha.size);
    std::vector<float> raw_beta(beta.data, beta.data + beta.size);
    constexpr Grid grid{state_size / (4 * 256)};
    std::vector<double> ref(state.data, state.data + state_size);
    std::copy_n(state.data, state_size, step.data);
    for (U t = n - 1; t < 3; ++t)
        std::fill_n(saved[t].data, state_size, -123.f);
    g.launch("head_l2", {n * 96 * 32 / 256}, 256, {f, alpha, beta, a, dt});
    g.launch("delta_product", grid, 256,
             {f, alpha, beta, state, gate, out, Arg(n, 1, 1, 0), saved[0], saved[1], saved[2]});
    for (U t = 0; t < n; ++t) {
        g.launch("delta_product", grid, 256,
                 {f.row(t, n), alpha.row(t, n), beta.row(t, n), step, gate.row(t, n), split.row(t, n),
                  Arg(1, 1, 0, 0), saved[0], saved[1], saved[2]});
    }
    g.finish();
    for (U i = 0; i < alpha.size; ++i) {
        double z = raw_alpha[i] + double(dt[i % heads]);
        check("head_l2.decay", i, alpha[i], std::exp(a[i % heads] * std::log1p(std::exp(z))));
    }
    for (U i = 0; i < beta.size; ++i)
        check("head_l2.beta", i, beta[i], sigmoid(raw_beta[i]));
    auto advance = [&](U t, const float* output, const float* snapshot) {
        for (U r = 0; r < channels; ++r) {
            U h = r / 64;
            double* s = ref.data() + r * 128;
            double z = raw_alpha[t * heads + h] + double(dt[h]);
            double decay = std::exp(a[h] * std::log1p(std::exp(z)));
            for (U j = 0; j < 128; ++j)
                s[j] *= decay;
            for (U b = 0; b < 3; ++b) {
                U head = b * heads + h;
                auto key = f.data + t * width + 3072 + head * 128;
                double value = f[t * width + 12288 + head * 64 + r % 64];
                double error = value - std::inner_product(s, s + 128, key, 0.);
                double correction = sigmoid(raw_beta[t * 72 + head]) * error;
                for (U j = 0; j < 128; ++j)
                    s[j] += key[j] * correction;
            }
            double read = std::inner_product(s, s + 128, f.data + t * width + h * 128, 0.);
            double zgate = gate[t * channels + r];
            check("delta_product.out", t * channels + r, output[r],
                  read * zgate * sigmoid(zgate) / std::sqrt(128.));
            for (U j = 0; j < 128; ++j)
                check("delta_product.state", r * 128 + j, snapshot[r * 128 + j], s[j]);
        }
    };
    for (U t = 0; t < n; ++t) {
        advance(t, out.data + t * channels, t + 1 == n ? state.data : saved[t].data);
        for (U j = t * channels; j < (t + 1) * channels; ++j)
            check("delta_product.step", j, split[j], out[j]);
    }
    for (U i = 0; i < state_size; ++i)
        check("delta_product.step.state", i, step[i], state[i]);

    // The same accepted prefix must yield the same state after replay.
    for (U t = 1; t < n; ++t) {
        std::swap(step, saved[t - 1]);
        g.launch("delta_product", grid, 256,
                 {f.row(t, n, n - t), alpha.row(t, n, n - t), beta.row(t, n, n - t), step,
                  gate.row(t, n, n - t), split.row(t, n, n - t), Arg(n - t, 1, 0, 0), saved[0], saved[1],
                  saved[2]});
    }
    g.finish();
    for (U i = 0; i < state_size; ++i) {
        check("delta_product.replay", i, step[i], state[i]);
        for (U t = 0; t < 3; ++t)
            check("delta_product.rollback", i, saved[t][i], t + 1 < n ? state[i] : -123.f);
    }

    // Fresh context with poisoned state, exactly one update.
    std::fill(ref.begin(), ref.end(), 0.);
    g.launch("delta_product", grid, 256,
             {f, alpha, beta, state, gate, out, Arg(1, 0, 0, 0), saved[0], saved[1], saved[2]});
    g.finish();
    advance(0, out.data, state.data);
}

std::vector<std::vector<U>> select_keys(GPU& g, U offset, U stride, const Array<>& score, Array<U>& chosen) {
    g.launch("select_keys", {rows}, 256, {score, chosen, Arg(offset, stride)});
    g.finish();
    std::vector<std::vector<U>> selected(rows);
    for (U t = 0; t < rows; ++t) {
        auto& keys = selected[t];
        keys.resize(offset + t + 1);
        std::iota(keys.begin(), keys.end(), 0u);
        if (keys.size() <= 2048) continue;
        auto p = score.data + t * stride;
        std::partial_sort(keys.begin(), keys.begin() + 2048, keys.end(),
                          [&](U a, U b) { return p[a] == p[b] ? a < b : p[a] > p[b]; });
        keys.resize(2048);
        // The value sum depends on order. Higher scores come first in position
        // order, followed by the earliest positions tied at the cutoff.
        float cutoff = p[keys.back()];
        auto tied = std::find_if(keys.begin(), keys.end(), [&](U j) { return p[j] == cutoff; });
        std::sort(keys.begin(), tied);
        const auto* actual = chosen.data + t * 2048;
        for (U i = 0; i < 2048; ++i)
            check("select_keys", t * 2048 + i, actual[i], keys[i], 0);
    }
    return selected;
}

// Exercise the full score stride without allocating a full layer of K/V tensors.
void long_selection(GPU& g) {
    constexpr U stride = 1u << 20, offset = stride - rows;
    Array score(g, rows * stride);
    Array<U> chosen(g, rows * 2048);
    Array<U> shortlist(g, rows * 2048);
    auto compare = [&](U pos) {
        g.launch("shortlist_keys", {rows}, 256, {score, shortlist, Arg(pos, stride)});
        select_keys(g, pos, stride, score, chosen);
        for (U i = 0; i < chosen.size; ++i)
            check("shortlist_keys", i, shortlist[i], chosen[i], 0);
    };
    // Random rows just past 32K, with spare capacity after each row.
    compare(32768);
    // The sample overestimates the cutoff. There are too few candidates.
    for (U t = 0; t < rows; ++t)
        for (U j = 0; j < 1024; ++j)
            score[t * stride + 32 * j + ((j * 13 + t) & 31)] = 2.f + j;
    compare(32768);
    for (U k = 0; k < stride; ++k) {
        score[k] = k % 2 ? 0.f : -0.f;                       // Equal scores must prefer earlier positions.
        score[stride + k] = float((k * 11) % 1021) - 1021.f; // Negative cutoff with ties.
        score[2 * stride + k] = float(k);                    // Winners include the very last position.
    }
    for (U t = 0; t < rows; ++t)
        for (U k = offset + t + 1; k < stride; ++k)
            score[t * stride + k] = std::numeric_limits<float>::infinity();
    compare(offset);
}

// Interleave logical pages in reverse order across independently allocated
// segments. Keep the host views for a check independent of shader indexing.
Buffer page_table(GPU& g, U tokens, std::vector<Buffer>& segments, std::vector<Buffer>& pages) {
    constexpr size_t bytes = 256 * 640 * sizeof(float);
    const U n = (tokens + 255) / 256, count = std::min(3u, n);
    const auto first = segments.size();
    for (U i = 0; i < count; ++i)
        segments.push_back(g.allocate((1 + (n - i - 1) / count) * bytes));
    auto table = g.allocate(n * sizeof(uint64_t));
    auto entries = static_cast<uint64_t*>(g.host(table));
    for (U i = 0; i < n; ++i) {
        U slot = n - 1 - i;
        auto page = segments[first + slot % count].slice((slot / count) * bytes, bytes);
        pages.push_back(page);
        entries[i] = g.address(page);
    }
    return table;
}

void tiled_index(GPU& g) {
    // A partial SIMD tile in both dimensions, with the final key alone in a new page.
    constexpr U n = 19, end = 8193, offset = end - n, stride = end + 3;
    Array iq(g, n * 512), gates(g, n * 4), score(g, n * stride), ref(g, n * stride);
    Array<U> chosen(g, n * 2048), shortlist(g, n * 2048);
    std::vector<Buffer> segments, pages;
    auto table = page_table(g, end, segments, pages);
    for (auto page : pages)
        std::generate_n(static_cast<float*>(g.host(page)) + 256 * 512, 256 * 128, sample);
    g.use_segments(segments);
    std::fill_n(score.data, score.size, -999.f);
    g.launch("index_scores", {(end + 7) / 8, n}, 256, {iq, table, gates, ref, Arg(offset, stride)});
    g.launch("index_tiles", {(end + 127) / 128, (n + 15) / 16}, 128,
             {iq, table, gates, score, Arg(offset, stride, n, 0)});
    g.launch("select_keys", {n}, 256, {score, chosen, Arg(offset, stride)});
    g.launch("shortlist_keys", {n}, 256, {score, shortlist, Arg(offset, stride)});
    g.finish();
    for (U j = 0; j < score.size; ++j) {
        if (j % stride <= offset + j / stride)
            check("index_tiles", j, score[j], ref[j]);
        else
            check("index_tiles.future", j, score[j], -999., 0);
    }
    for (U j = 0; j < chosen.size; ++j)
        check("shortlist.order", j, shortlist[j], chosen[j], 0);

    // Exactly representable scores with a wide tie across the kth key.
    // Compare both scoring and selection against the single-query path.
    std::fill_n(iq.data, iq.size, 0.f);
    for (U t = 0; t < n; ++t) {
        iq[t * 512] = 1;
        gates[t * 4] = t % 2 ? -1.f : 1.f;
    }
    for (U j = 0; j < end; ++j)
        static_cast<float*>(g.host(pages[j / 256]))[256 * 512 + (j % 256) * 128] = j % 31;
    g.launch("index_scores", {(end + 7) / 8, n}, 256, {iq, table, gates, ref, Arg(offset, stride)});
    g.launch("index_tiles", {(end + 127) / 128, (n + 15) / 16}, 128,
             {iq, table, gates, score, Arg(offset, stride, n, 0)});
    g.launch("select_keys", {n}, 256, {ref, chosen, Arg(offset, stride)});
    g.launch("shortlist_keys", {n}, 256, {score, shortlist, Arg(offset, stride)});
    g.finish();
    for (U j = 0; j < chosen.size; ++j)
        check("index_tiles.tie", j, shortlist[j], chosen[j], 0);
    g.use_segments({});
}

void fused_selection(GPU& g) {
    constexpr U stride = 1u << 20, distinct = 65536 + 13;
    Array iq(g, rows * 4 * 128), gates(g, rows * 4), score(g, rows * stride);
    Array<U> chosen(g, rows * 2048), fused(g, rows * 2048);
    std::vector<Buffer> segments, pages;
    Buffer table = page_table(g, distinct, segments, pages);
    for (U p = 0; p < pages.size(); ++p) {
        auto index = static_cast<float*>(g.host(pages[p])) + 256 * 512;
        std::generate_n(index, 256 * 128, sample);
        for (U j = 0; j < 256; ++j) {
            U pos = p * 256 + j;
            index[j * 128] = 1.f + pos % 23;
            index[j * 128 + 1] = 1.f + pos * std::numeric_limits<float>::epsilon();
        }
    }
    g.use_segments(segments);
    auto compare = [&](U offset) {
        std::fill_n(chosen.data, chosen.size, UINT32_MAX);
        std::fill_n(fused.data, fused.size, UINT32_MAX);
        g.launch("index_scores", {(offset + rows + 7) / 8, rows}, 256,
                 {iq, table, gates, score, Arg(offset, stride)});
        g.launch("prefill_select_keys", {rows}, 256, {iq, table, gates, fused, offset});
        // Check the two-pass result against the scalar reference, including
        // the order in which attention later sums values.
        select_keys(g, offset, stride, score, chosen);
        for (U i = 0; i < chosen.size; ++i)
            check("prefill_select_keys", i, fused[i], chosen[i], 0);
    };
    compare(2047); // The dense first row must stay untouched.
    compare(4094); // Cross a page boundary with a one-key tail.
    compare(5118); // First merge with just one new candidate in the last row.
    compare(distinct - rows);

    // All ties, a negative cutoff with ties, and strictly increasing scores
    // one FP32 step apart. The last row must select keys beyond position 65535.
    std::fill_n(iq.data, iq.size, 0.f);
    std::fill_n(gates.data, gates.size, 0.f);
    iq[512] = iq[1024 + 1] = 1.f;
    gates[4] = -1.f;
    gates[8] = 1.f;
    compare(distinct - rows);

    // Reuse read-only pages to exercise a full 1M scan without 2.5 GiB of KV.
    table = g.allocate(stride / 256 * sizeof(uint64_t));
    auto entries = static_cast<uint64_t*>(g.host(table));
    for (U i = 0; i < stride / 256; ++i)
        entries[i] = g.address(pages[i % pages.size()]);
    compare(stride - rows);
    g.use_segments({});
    for (auto& segment : segments)
        g.resize(segment, 0);
}

// Check the lightning indexer independently of top-k so floating-point
// differences near the cutoff cannot conceal a tie-breaking error.
void attention(GPU& g, U offset) {
    const U stride = offset + rows;
    Array iq(g, rows * 4 * 128), ik(g, stride * 128), gates(g, rows * 4), score(g, rows * stride);
    Array q(g, rows * 16 * 256), keys(g, stride * 256), values(g, stride * 256), out(g, q.size);
    std::vector<Buffer> segments, pages;
    Buffer table = page_table(g, stride, segments, pages);
    g.use_segments(segments);
    // Split before a page boundary. The second scatter crosses into the next
    // physical buffer and must leave the first scatter's prefix untouched.
    for (U start = 0; start < stride;) {
        U n = std::min(251u, stride - start);
        auto part = [&](Array<>& data, U width) {
            return data.buf.slice(start * width * sizeof(float), n * width * sizeof(float));
        };
        g.launch("store_kv", {n}, 256, {part(keys, 256), part(values, 256), part(ik, 128), table, start});
        start += n;
    }
    std::fill_n(score.data, score.size, -999.f);
    g.launch("index_scores", {(stride + 7) / 8, rows}, 256, {iq, table, gates, score, Arg(offset, stride)});
    g.finish();
    for (U j = 0; j < stride; ++j) {
        const auto page = static_cast<const float*>(g.host(pages[j / 256]));
        const U row = j % 256;
        auto verify = [&](const Array<>& data, U base, U width) {
            const float* start = page + base + row * width;
            if (!std::equal(start, start + width, data.data + j * width))
                throw std::runtime_error("incorrect KV scatter or page address");
        };
        verify(keys, 0, 256);
        verify(values, 256 * 256, 256);
        verify(ik, 256 * 512, 128);
    }
    for (U t = 0; t < rows; ++t) {
        for (U k = 0; k < stride; ++k) {
            U pos = t * stride + k;
            if (k > offset + t) {
                check("index_scores.future", pos, score[pos], -999., 0);
                continue;
            }
            double sum = 0;
            for (U h = 0; h < 4; ++h) {
                auto q = iq.data + (t * 4 + h) * 128;
                double d = std::inner_product(q, q + 128, ik.data + k * 128, 0.);
                sum += std::max(0., d) * gates[t * 4 + h];
            }
            check("index_scores", pos, score[pos], sum);
            // All tied, large tie groups at a negative cutoff, and unique scores.
            score[pos] = !t ? 1.f : t == 1 ? float((k * 11) % 17) - 12.f : -float(k ^ 127);
        }
    }
    Array<U> chosen(g, rows * 2048);
    auto selected = select_keys(g, offset, stride, score, chosen);
    Array prefilled(g, q.size), decoded(g, q.size), scores(g, rows * 16 * 2048);
    Array tiled(g, q.size);
    g.launch("causal_mqa", {16, rows}, 256, {q, table, chosen, out, offset});
    g.launch("prefill_mqa", {4, rows}, 256, {q, table, chosen, prefilled, offset});
    g.launch("prefill_mqa_tiled", {rows}, 256, {q, table, chosen, tiled, offset});
    g.launch("decode_scores", {(std::min(stride, 2048u) + 7) / 8, rows}, 256,
             {q, table, chosen, scores, offset});
    g.launch("decode_values", {16, rows}, 256, {scores, table, chosen, decoded, offset});
    g.finish();
    g.use_segments({});
    for (auto& segment : segments)
        g.resize(segment, 0);
    for (U i = 0; i < q.size; ++i) {
        check("prefill_mqa", i, prefilled[i], out[i], 0);
        check("decode_mqa", i, decoded[i], out[i], 0);
    }
    for (U t = 0; t < rows; ++t)
        for (U h = 0; h < 16; ++h) {
            const U base = (16 * t + h) * 256;
            auto query = q.data + base;
            std::vector<double> logits;
            for (U j : selected[t])
                logits.push_back(std::inner_product(query, query + 256, keys.data + 256 * j, 0.) / 16.);
            double peak = *std::max_element(logits.begin(), logits.end());
            double denom = 0, accum[256] = {};
            for (U i = 0; i < logits.size(); ++i) {
                double weight = std::exp(logits[i] - peak);
                denom += weight;
                auto v = values.data + 256 * selected[t][i];
                for (U j = 0; j < 256; ++j)
                    accum[j] += weight * v[j];
            }
            for (U j = 0; j < 256; ++j) {
                check("causal_mqa", base + j, out[base + j], accum[j] / denom);
                check("prefill_mqa_tiled", base + j, tiled[base + j], accum[j] / denom, 2e-6);
            }
        }
}

void tiled_attention_limits(GPU& g) {
    // Spread the 2048 selected rows across the entire context, including
    // the last slot. Only eight physical pages are needed for this pattern.
    constexpr U context = 1u << 20;
    Array<uint64_t> table(g, context / 256);
    Array<U> chosen(g, 2048);
    Array q(g, 16 * 256), out(g, q.size);
    std::vector<Buffer> segments, pages;
    page_table(g, 2048, segments, pages);
    std::fill_n(table.data, table.size, g.address(pages.front()));
    for (U p = 0; p < 8; ++p) {
        U logical = p * (table.size - 1) / 7;
        table[logical] = g.address(pages[p]);
        std::iota(chosen.data + p * 256, chosen.data + (p + 1) * 256, logical * 256);
    }

    // Opposite query signs move the maximum to different tiles. A naive
    // exp(logit) would overflow in both cases.
    constexpr double logits[] = {-128, -127, 0, 126, 124, 125, 128, 127};
    for (U p = 0; p < 8; ++p) {
        auto k = static_cast<float*>(g.host(pages[p]));
        std::fill_n(k, 256 * 256, 0.f);
        for (U r = 0; r < 256; ++r)
            k[r * 256] = float(logits[p]);
        std::fill_n(k + 256 * 256, 256 * 256, float(p) / 8.f);
    }
    std::fill_n(q.data, q.size, 0.f);
    for (U h = 0; h < 16; ++h)
        q[h * 256] = h % 2 ? -16.f : 16.f;
    g.use_segments(segments);
    g.launch("prefill_mqa_tiled", {1}, 256, {q, table, chosen, out, context - 1});
    g.finish();
    g.use_segments({});
    for (auto& segment : segments)
        g.resize(segment, 0);

    for (U h = 0; h < 16; ++h) {
        double total = 0, denom = 0;
        for (U p = 0; p < 8; ++p) {
            double w = std::exp((h % 2 ? -logits[p] : logits[p]) - 128.);
            total += w * p / 8.;
            denom += w;
        }
        for (U j = 0; j < 256; ++j)
            check("prefill_mqa_tiled.limits", h * 256 + j, out[h * 256 + j], total / denom);
    }
}

void batched_attention(GPU& g) {
    constexpr U context = 3072, dim = 16 * 256;
    constexpr U pos[rows] = {37, 2179, context - 1};
    Array q(g, rows * dim), single(g, q.size), batch(g, q.size);
    Array keys(g, rows * context * 256), values(g, keys.size);
    Array<U> chosen(g, rows * 2048);
    Buffer tables[rows];
    std::vector<Buffer> segments, pages;
    for (auto& table : tables)
        table = page_table(g, context, segments, pages);
    g.use_segments(segments);
    // A short dense sequence and two sparse sequences with distinct KV and selected keys.
    for (U t = 0; t < rows; ++t) {
        for (U i = 0; i < 2048; ++i)
            chosen[t * 2048 + i] = (pos[t] + context - i) % context;
        g.launch("store_kv", {context}, 256, {keys.row(t), values.row(t), keys.row(t), tables[t], 0u});
        g.launch("causal_mqa", {16}, 256, {q.row(t), tables[t], chosen.row(t), single.row(t), pos[t]});
    }
    g.finish();
    for (U n : {2u, 3u}) {
        std::fill_n(batch.data, batch.size, -5.f);
        g.launch("batched_mqa", {16, n}, 256,
                 {q, chosen, batch, Arg(pos[0], pos[1], pos[2], 0), tables[0], tables[1], tables[2]});
        g.finish();
        for (U i = 0; i < batch.size; ++i)
            check("batched_mqa", i, batch[i], i < n * dim ? single[i] : -5.f, 0);
    }
    g.use_segments({});
    for (auto& segment : segments)
        g.resize(segment, 0);
}

void remap_page(GPU& g) {
    // Touch the last possible row with a single physical page. Map it to a
    // different segment between dispatches and verify that writes move too.
    constexpr U pos = (1u << 20) - 1;
    Array<uint64_t> table(g, (pos + 1) / 256);
    Array k(g, 256), v(g, 256), ik(g, 128);
    Buffer pages[2] = {g.allocate(256 * 640 * sizeof(float)), g.allocate(256 * 640 * sizeof(float))};
    for (U i = 0; i < 2; ++i) {
        k[0] = float(i + 1);
        table[pos / 256] = g.address(pages[i]);
        g.use_segments({pages + i, 1});
        g.launch("store_kv", {1}, 256, {k, v, ik, table, pos});
        try {
            g.use_segments({});
            throw std::runtime_error("remapped KV during encoding");
        } catch (const std::logic_error&) {
        }
        g.finish();
        try {
            g.resize(pages[i], 0);
            throw std::runtime_error("released a bound KV segment");
        } catch (const std::logic_error&) {
        }
        g.use_segments({});
    }
    for (U i = 0; i < 2; ++i) {
        const auto data = static_cast<const float*>(g.host(pages[i]));
        check("remapped KV", i, data[255 * 256], i + 1, 0);
        g.resize(pages[i], 0);
    }
}

void head_norm(GPU& g) {
    Array x(g, rows * 1536), w(g, 1536);
    for (U i = 0; i < x.size; i++)
        x[i] *= (1 + (i / 64) % 24);
    std::vector<float> input(x.data, x.data + x.size);
    g.launch("gdp_rms", {rows * 3}, 256, {x, w});
    g.finish();
    for (U a = 0; a < x.size; a += 64) {
        double sum = 0;
        for (U j = 0; j < 64; j++)
            sum += double(input[a + j]) * input[a + j];
        for (U j = 0; j < 64; j++)
            check("gdp_rms", a + j, x[a + j], input[a + j] * w[(a + j) % 1536] / std::sqrt(sum / 64 + 1e-5));
    }
}

void greedy(GPU& g) {
    constexpr U vocab = 262144;
    Array logits(g, vocab * rows);
    Array<U> blocks(g, rows * 1024), tokens(g, rows);
    // Within-block ties, across-block ties, and uniformly negative scores.
    logits[37] = logits[49] = logits[vocab - 1] = 4;
    logits[2 * vocab - 1] = 9;
    std::fill_n(logits.data + 2 * vocab, vocab, -15.f);
    g.launch("best_block", {rows * 1024}, 256, {logits, blocks});
    g.launch("best_token", {rows}, 256, {logits, blocks, tokens});
    g.finish();
    for (U i = 0; i < rows * 1024; ++i) {
        auto p = logits.data + i * 256;
        check("best_block", i, blocks[i], std::max_element(p, p + 256) - logits.data, 0);
    }
    for (U t = 0; t < rows; ++t) {
        auto p = logits.data + t * vocab;
        check("best_token", t, tokens[t], std::max_element(p, p + vocab) - p, 0);
    }

    // Only the middle request has tools disabled. Use synthetic control IDs
    // in different blocks to catch hardcoded IDs and row-offset mistakes.
    constexpr U call = 15, args = 261, text = 37;
    for (U t = 0; t < rows; ++t) {
        logits[t * vocab + call] = 13;
        logits[t * vocab + args] = 12;
        logits[t * vocab + text] = 11;
    }
    std::vector<float> expected(logits.data, logits.data + logits.size);
    expected[vocab + call] = expected[vocab + args] = -std::numeric_limits<float>::infinity();
    g.launch("mask_tool_tokens", {1}, 1, {logits.row(1), Arg(call, args)});
    g.launch("best_block", {rows * 1024}, 256, {logits, blocks});
    g.launch("best_token", {rows}, 256, {logits, blocks, tokens});
    g.finish();
    if (!std::equal(expected.begin(), expected.end(), logits.data))
        throw std::runtime_error("tool mask must exclude exactly the two selected logits");
    for (U t = 0; t < rows; ++t)
        check("masked_token", t, tokens[t], t == 1 ? text : call, 0);

    std::fill_n(logits.data, vocab, std::numeric_limits<float>::quiet_NaN());
    g.launch("best_block", {1024}, 256, {logits, blocks});
    g.launch("best_token", {1}, 256, {logits, blocks, tokens});
    g.finish();
    if (tokens[0] != UINT32_MAX) throw std::runtime_error("invalid logits became a valid token");
}

void draft_verification() {
    constexpr U vocab = 100, invalid = UINT32_MAX;
    auto verify = [](std::array<U, 4> target, std::array<U, 3> proposals) {
        return verify_draft(target, proposals, vocab, [](U token) { return token == 0; });
    };
    // Neither the invalid draft nor the invalid target in a discarded suffix matters.
    auto mismatch = verify({7, invalid, invalid, invalid}, {8, invalid, invalid});
    if (mismatch.committed != 1 || mismatch.tested != 1 || mismatch.accepted || mismatch.invalid_draft)
        throw std::runtime_error("checked an invalid row after a mismatch");
    auto stop = verify({7, 0, invalid, invalid}, {7, 0, invalid});
    if (stop.committed != 2 || stop.tested != 2 || stop.accepted != 2 || stop.invalid_draft)
        throw std::runtime_error("checked an invalid row after EOS");
    auto fallback = verify({7, 9, invalid, invalid}, {7, invalid, invalid});
    if (fallback.committed != 2 || fallback.tested != 2 || fallback.accepted != 1 || !fallback.invalid_draft)
        throw std::runtime_error("lost the target token at an invalid proposal");
    try {
        verify({7, invalid, 9, 10}, {7, invalid, 9});
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid target was accepted");
}

void parallel_projections(GPU& g) {
    Array x(g, 256), input(g, 256), left(g, 256), right(g, 256), output(g, 256);
    std::iota(x.data, x.data + x.size, 1.f);
    g.launch("sum_rows2", {1}, 256, {x, x, input});
    g.parallel(true, [&] {
        g.launch("sum_rows2", {1}, 256, {x, input, left});
        g.launch("sum_rows2", {1}, 256, {input, input, right});
    });
    g.launch("sum_rows2", {1}, 256, {left, right, output});
    g.parallel(true, [&] {
        g.launch("sum_rows2", {1}, 256, {x, output, left});
        g.launch("sum_rows2", {1}, 256, {input, output, right});
    });
    // finish() still has work when the last encoder has already ended.
    g.finish();
    for (U i = 0; i < x.size; ++i) {
        check("parallel.left", i, left[i], 8 * x[i], 0);
        check("parallel.right", i, right[i], 9 * x[i], 0);
    }
}

void failed_batch(GPU& g) {
    Array x(g, 1), abandoned(g, 1), next(g, 1);
    x[0] = 2;
    abandoned[0] = next[0] = 0;
    g.launch("sum_rows2", {1}, 1, {x, x, abandoned});
    try {
        g.launch("sum_rows2", {0}, 1, {x, x, next});
        throw std::runtime_error("invalid grid was accepted");
    } catch (const std::invalid_argument&) {
        // The earlier write must be discarded along with the invalid launch.
    }
    g.launch("sum_rows2", {1}, 1, {x, x, next});
    g.finish();
    check("abandoned write", 0, abandoned[0], 0, 0);
    check("next write", 0, next[0], 4, 0);
}

void failed_parallel_batch(GPU& g) {
    struct CallbackFailure {};
    Array x(g, 1), serial(g, 1), parallel(g, 1), next(g, 1);
    x[0] = 2;
    serial[0] = parallel[0] = next[0] = 0;
    g.launch("sum_rows2", {1}, 1, {x, x, serial});
    try {
        g.parallel(true, [&] {
            g.launch("sum_rows2", {1}, 1, {x, x, parallel});
            // Fail outside launch() so only parallel() can discard this batch.
            throw CallbackFailure{};
        });
        throw std::runtime_error("parallel callback failure was swallowed");
    } catch (const CallbackFailure&) {
    }
    g.launch("sum_rows2", {1}, 1, {x, x, next});
    g.finish();
    check("abandoned serial write", 0, serial[0], 0, 0);
    check("abandoned parallel write", 0, parallel[0], 0, 0);
    check("write after failed callback", 0, next[0], 4, 0);
}

void resize_buffer(GPU& g) {
    Buffer cache;
    g.resize(cache, 256 * sizeof(float));
    const auto slot = cache.index;
    auto data = static_cast<float*>(g.host(cache));
    std::iota(data, data + 256, 1.f);
    g.launch("sum_rows2", {1}, 256, {cache, cache, cache});
    try {
        g.resize(cache, 0);
        throw std::runtime_error("released a buffer during encoding");
    } catch (const std::logic_error&) {
    }
    g.finish();
    g.resize(cache, 4096 * sizeof(float), cache.bytes);
    data = static_cast<float*>(g.host(cache));
    for (U i = 0; i < 256; ++i)
        check("retained KV", i, data[i], 2 * (i + 1), 0);
    try {
        g.resize(cache, 1, 2);
        throw std::runtime_error("accepted a copy beyond the new buffer");
    } catch (const std::invalid_argument&) {
    }
    g.resize(cache, 0);
    check("released buffer", 0, cache.bytes, 0, 0);
    g.resize(cache, sizeof(float));
    check("reused buffer slot", 0, cache.index, slot, 0);

    // A cleared handle can still leave every growth allocation retained by
    // Metal until thread exit. Check device usage while this thread is alive.
    const size_t baseline = g.allocated_bytes();
    constexpr size_t mib = 1u << 20;
    for (size_t step = 1; step <= 6; ++step) {
        g.resize(cache, step * mib, cache.bytes);
        g.use_segments({&cache, 1});
        if (!g.address(cache)) throw std::runtime_error("missing GPU address");
        g.use_segments({});
        static_cast<float*>(g.host(cache))[0] = float(step);
        if (g.allocated_bytes() > baseline + cache.bytes + mib)
            throw std::runtime_error("Metal retained old buffers during growth");
    }
    g.resize(cache, 0);
    if (g.allocated_bytes() > baseline + mib)
        throw std::runtime_error("Metal retained the released slot");
}

void pool_lifecycle(GPU& g) {
    Array<uint64_t> table(g, 2);
    Array keys(g, 512), values(g, 512), index(g, 256);
    const auto baseline = g.buffer_bytes();
    KvPool pool(g);
    pool.configure(18, 2);
    auto expect = [&](U free, U committed) {
        if (pool.free_pages() != free || pool.committed_pages() != committed ||
            g.buffer_bytes() != baseline + committed * pool.page_bytes())
            throw std::runtime_error("incorrect KV segment or reference accounting");
    };
    expect(18, 0);
    U active[16];
    for (auto& id : active)
        id = pool.take(true);
    expect(2, 16);
    pool.release(active[7], true);
    if (pool.take(true) != active[7]) throw std::runtime_error("allocated past a free KV page");
    expect(2, 16);

    // Cross from the full first segment into the short final segment.
    const U tail = pool.take(true), snapshot = pool.take(false);
    expect(0, 18);
    table[0] = pool.address(active[7]) + KvPool::layer_bytes;
    table[1] = pool.address(tail) + KvPool::layer_bytes;
    pool.bind();
    g.launch("store_kv", {2}, 256, {keys, values, index, table, 255u});
    g.finish();

    // A checkpoint keeps the tail alive after the generation ends.
    pool.retain(tail, false);
    if (!pool.shared(tail)) throw std::runtime_error("missing checkpoint reference");
    for (auto id : active)
        pool.release(id, true);
    pool.release(tail, true);
    pool.trim();
    expect(16, 2);
    pool.retain(tail, true);
    pool.release(tail, false);
    pool.release(snapshot, false);
    pool.bind();
    pool.trim();
    expect(17, 2);
    if (pool.shared(tail)) throw std::runtime_error("leaked checkpoint reference");
    auto data = reinterpret_cast<const float*>(pool.data(tail) + KvPool::layer_bytes);
    check("retained tail", 0, data[0], keys[256], 0);
    pool.release(tail, true);
    pool.trim();
    expect(18, 0);
}

void sampling(GPU& g) {
    constexpr U vocab = 262144, seed = 1205;
    Array logits(g, vocab);
    Array<U> blocks(g, 1024), token(g, 1);
    std::vector<double> ref(vocab);
    for (auto [temperature, min_p] : {std::pair{0.5f, 0.}, {1.5f, 0.}, {1.f, 0.005},
                                      {0.5f, 0.005}, {1.5f, 0.005}, {1.f, 1.}}) {
        // Place the real peak in the final block. Disabled controls with larger
        // scores must not raise the threshold. Test ties at min_p=1 as well.
        std::fill_n(logits.data, vocab, 0.f);
        logits[9] = logits[32] = 100;
        logits[vocab - 1] = 10;
        logits[37] = min_p == 1 ? 10 : 5;
        logits[1100] = 7;
        for (U i = 0; i < vocab; ++i) {
            if (i == 9 || i == 32 || std::exp((logits[i] - 10.) / temperature) < min_p) {
                ref[i] = -std::numeric_limits<double>::infinity();
                continue;
            }
            U x = seed + i * 747796405u;
            x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
            x ^= x >> 22;
            double u = ((x >> 9) + 0.5) / (1u << 23);
            double gumbel = -std::log(-std::log(u));
            ref[i] = logits[i] + temperature * gumbel;
        }
        g.launch("mask_tool_tokens", {1}, 1, {logits, Arg(9, 32)});
        float offset = -std::numeric_limits<float>::infinity();
        if (min_p > 0) {
            offset = float(temperature * std::log(min_p));
            g.launch("sample_peaks", {256}, 256, {logits, blocks});
        }
        g.launch("sample_logits", {1024}, 256,
                 {logits, Arg(seed, std::bit_cast<U>(temperature)), blocks, Arg(std::bit_cast<U>(offset))});
        g.launch("best_block", {1024}, 256, {logits, blocks});
        g.launch("best_token", {1}, 256, {logits, blocks, token});
        g.finish();
        for (U i = 0; i < vocab; ++i)
            if (std::isfinite(ref[i]))
                check("sample_logits", i, logits[i], ref[i]);
            else if (logits[i] != ref[i])
                throw std::runtime_error("min-p retained an excluded token");
        check("sample_token", 0, token[0], std::max_element(ref.begin(), ref.end()) - ref.begin(), 0);
    }
}
} // namespace

int main(int argc, char** argv) try {
    GPU gpu(nano_shader(argc > 1 ? argv[1] : "kernels/nano.metal"));
    residual(gpu);
    norm(gpu);
    moe(gpu);
    for (U n : {2u, 3u, 4u}) {
        conv(gpu, n);
        delta(gpu, n);
    }
    delta_blocks(gpu);
    tiled_conv(gpu);
    attention(gpu, 0);
    attention(gpu, 510);
    attention(gpu, 2047);
    attention(gpu, 4097);
    tiled_attention_limits(gpu);
    head_norm(gpu);
    greedy(gpu);
    draft_verification();
    sampling(gpu);
    parallel_projections(gpu);
    failed_batch(gpu);
    failed_parallel_batch(gpu);
    resize_buffer(gpu);
    batched_attention(gpu);
    remap_page(gpu);
    long_selection(gpu);
    fused_selection(gpu);
    tiled_index(gpu);
    pool_lifecycle(gpu);
    std::cout << gpu.name() << " core kernels passed, max normalized error " << worst << "\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
